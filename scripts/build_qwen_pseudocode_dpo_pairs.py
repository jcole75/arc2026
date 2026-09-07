#!/usr/bin/env python3
"""Build same-task DPO pairs from exact and demonstration-failed 27B trajectories."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Any

try:
    from build_qwen_pseudocode_code_distill_corpus import (
        assistant_target,
        iter_attempts,
        trim_pseudocode,
    )
    from build_verified_opencode_teacher_corpus import (
        atomic_json,
        canonicalize_and_audit,
        execute_canonical_solver,
        sha256,
    )
except ModuleNotFoundError:
    from scripts.build_qwen_pseudocode_code_distill_corpus import (
        assistant_target,
        iter_attempts,
        trim_pseudocode,
    )
    from scripts.build_verified_opencode_teacher_corpus import (
        atomic_json,
        canonicalize_and_audit,
        execute_canonical_solver,
        sha256,
    )


SCHEMA = "qwen-pseudocode-code-dpo-pairs-v1"
CODE_FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def stage_content(record: dict[str, Any], name: str) -> str:
    for stage in record.get("stages") or []:
        if stage.get("name") == name and isinstance(stage.get("content"), str):
            return stage["content"]
    return ""


def extract_python(value: str) -> str:
    matches = CODE_FENCE.findall(value or "")
    return (matches[-1] if matches else value).strip()


def load_sft(path: Path) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    result = {}
    for row in rows:
        messages = row.get("messages") or []
        verification = row.get("verification") or {}
        task_id = row.get("task_id")
        if (
            row.get("schema") != "qwen-pseudocode-code-distill-corpus-v1"
            or not isinstance(task_id, str)
            or len(messages) != 2
            or verification.get("all_exact") is not True
            or verification.get("query_outputs_present_in_sandbox") is not False
        ):
            raise ValueError(f"invalid exact SFT row for {task_id!r}")
        if task_id in result:
            raise ValueError(f"duplicate exact SFT task: {task_id}")
        result[task_id] = row
    return result


def training_verification(source: str, task: dict[str, Any], timeout: float) -> dict[str, Any]:
    inputs = [row["input"] for row in task["train"]]
    expected = [row["output"] for row in task["train"]]
    execution = execute_canonical_solver(source, inputs=inputs, timeout_seconds=timeout)
    outputs = execution.get("outputs")
    exact = (
        isinstance(outputs, list)
        and len(outputs) == len(expected)
        and [actual == target for actual, target in zip(outputs, expected, strict=True)]
    )
    return {
        "execution_ok": execution.get("ok") is True,
        "all_training_exact": bool(exact and all(exact)),
        "exact_training_pairs": sum(exact) if isinstance(exact, list) else 0,
        "training_pairs": len(expected),
        "query_labels_used": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite {args.output_dir}")

    payload = json.loads(args.records.read_text())
    exact = load_sft(args.sft)
    challenges = json.loads(args.challenges.read_text())
    plan = json.loads(args.plan.read_text())
    forbidden = set(plan.get("benchmark_excluded_task_ids") or [])
    if forbidden & set(exact):
        raise SystemExit("benchmark task leaked into exact corpus")

    counts: Counter[str] = Counter()
    pairs = []
    rejections = []
    seen = set()
    for attempt in iter_attempts(payload):
        counts["attempts"] += 1
        task_id = str(attempt.get("task_id") or "")
        reason = None
        rows = attempt.get("raw_records") or []
        record = rows[0] if rows and isinstance(rows[0], dict) else {}
        if task_id not in exact:
            reason = "no_exact_sibling"
        elif task_id in forbidden:
            reason = "benchmark_overlap"
        elif attempt.get("view") != "identity":
            reason = "non_identity_view"
        elif attempt.get("training_verified") is True or record.get("training_ok_final") is not False:
            reason = "not_demonstration_failed"
        elif (record.get("audit") or {}).get("protocol_clean") is not True:
            reason = "protocol_not_clean"
        elif task_id in seen:
            reason = "duplicate_task"

        pseudocode = trim_pseudocode(stage_content(record, "pseudocode_prepass"))
        raw_source = str(record.get("solver_source_final") or stage_content(record, "pseudocode_code_seed"))
        source = extract_python(raw_source)
        canonical = None
        details = []
        if reason is None and len(pseudocode) < 20:
            reason = "missing_pseudocode"
        if reason is None:
            # No query output is supplied: negatives are defined only by visible
            # demonstration failure and static protocol safety.
            canonical, details = canonicalize_and_audit(
                source, task_id=task_id, public_test_outputs=[]
            )
            if canonical is None:
                reason = "static_audit"
        verification = None
        if reason is None:
            verification = training_verification(canonical, challenges[task_id], args.timeout_seconds)
            if not verification["execution_ok"]:
                reason = "not_executable"
            elif verification["all_training_exact"]:
                reason = "unexpected_training_exact"
        if reason is not None:
            counts[f"rejected:{reason}"] += 1
            rejections.append({
                "task_id": task_id,
                "attempt_index": attempt.get("attempt_index"),
                "reason": reason,
                "details": details,
            })
            continue

        chosen = exact[task_id]
        pair = {
            "schema": SCHEMA,
            "pair_type": "exact_vs_demonstration_failed_identity_sibling",
            "task_id": task_id,
            "prompt": chosen["messages"][0]["content"],
            "chosen": chosen["messages"][1]["content"],
            "rejected": assistant_target(pseudocode, canonical),
            "chosen_verification": chosen["verification"],
            "rejected_verification": verification,
            "provenance": {
                "chosen_solver_sha256": chosen["solver_sha256"],
                "rejected_attempt_index": attempt.get("attempt_index"),
                "rejected_view": attempt.get("view"),
            },
        }
        pairs.append(pair)
        seen.add(task_id)
        counts["selected_pairs"] += 1

    args.output_dir.mkdir(parents=True)
    pair_path = args.output_dir / "dpo_pairs.jsonl"
    pair_path.write_text("".join(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n" for row in pairs))
    (args.output_dir / "rejections.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n" for row in rejections)
    )
    receipt = {
        "schema": SCHEMA,
        "status": "complete",
        "inputs": {
            "records_sha256": sha256(args.records),
            "sft_sha256": sha256(args.sft),
            "challenges_sha256": sha256(args.challenges),
            "plan_sha256": sha256(args.plan),
        },
        "policy": {
            "same_task_pairs": True,
            "identity_view_only": True,
            "chosen_host_exact": True,
            "rejected_fails_visible_demonstrations": True,
            "query_labels_used_for_negative_selection": False,
            "benchmark_overlap_allowed": False,
        },
        "counts": dict(sorted(counts.items())),
        "selected_pairs": len(pairs),
        "selected_task_ids": sorted(seen),
        "benchmark_overlap": sorted(seen & forbidden),
    }
    atomic_json(args.output_dir / "receipt.json", receipt)
    manifest = [
        f"{sha256(path)}  {path.name}"
        for path in sorted(args.output_dir.iterdir())
        if path.name != "SHA256SUMS"
    ]
    (args.output_dir / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
