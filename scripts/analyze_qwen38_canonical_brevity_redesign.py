#!/usr/bin/env python3
"""Rebuild canonical brevity opportunities from every naturally exact candidate."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_qwen38_brevity_canonical_gap import (  # noqa: E402
    canonicalize_source,
    load_json,
    load_jsonl,
    sha256_bytes,
    sha256_file,
    summarize,
    token_count,
    verify_candidate,
)
from run_arc2_direct_code_screen_v1 import exact_outer_fence_strip  # noqa: E402


SCHEMA_VERSION = "qwen38-canonical-brevity-redesign-v1"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--screen-root", type=Path, action="append", required=True)
    result.add_argument("--challenges", type=Path, required=True)
    result.add_argument("--solutions", type=Path, required=True)
    result.add_argument("--tokenizer", type=Path, required=True)
    result.add_argument("--verifier-python", type=Path, required=True)
    result.add_argument("--verifier", type=Path, required=True)
    result.add_argument("--runtime-manifest", type=Path, required=True)
    result.add_argument("--expected-runtime-manifest-sha256", required=True)
    result.add_argument("--expected-verifier-sha256", required=True)
    result.add_argument("--expected-sandbox-sha256", required=True)
    result.add_argument("--data-scripts", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    challenges = load_json(args.challenges)
    solutions = load_json(args.solutions)
    exact_by_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    source_receipts = []
    total_attempts = 0
    for screen in args.screen_root:
        if not (screen / "COMPLETE").is_file():
            raise RuntimeError(f"screen is not complete: {screen}")
        summary = load_json(screen / "summary.json")
        if (
            summary.get("label_safety", {}).get("test_outputs_sent_to_model") is not False
            or summary.get("label_safety", {}).get(
                "solutions_opened_after_generation_complete"
            )
            is not True
        ):
            raise RuntimeError(f"label-safety contract failed: {screen}")
        attempts = load_jsonl(screen / "scored_attempts.jsonl")
        total_attempts += len(attempts)
        source_receipts.append(
            {
                "screen_root": str(screen),
                "summary_sha256": sha256_file(screen / "summary.json"),
                "scored_attempts_sha256": sha256_file(
                    screen / "scored_attempts.jsonl"
                ),
                "attempts": len(attempts),
            }
        )
        for row in attempts:
            verification = row.get("normalized", {}).get("verification", {})
            if verification.get("solved") is not True:
                continue
            task_id = str(row["task_id"])
            code, _reason = exact_outer_fence_strip(str(row["completion"]))
            canonical, structural_sha = canonicalize_source(code)
            existing = exact_by_task[task_id].get(structural_sha)
            candidate = {
                "task_id": task_id,
                "canonical_source": canonical,
                "canonical_sha256": sha256_bytes(canonical.encode()),
                "canonical_structural_sha256": structural_sha,
                "canonical_chars": len(canonical),
                "canonical_code_tokens": token_count(tokenizer, canonical),
                "raw_completion_tokens": int(
                    (row.get("usage") or {}).get("completion_tokens") or 0
                ),
                "source_screen": str(screen),
                "sample_index": int(row["sample_index"]),
                "seed": int(row["seed"]),
            }
            if existing is None or (
                candidate["canonical_code_tokens"], candidate["canonical_sha256"]
            ) < (existing["canonical_code_tokens"], existing["canonical_sha256"]):
                exact_by_task[task_id][structural_sha] = candidate

    candidate_rows = []
    task_rows = []
    for task_index, task_id in enumerate(sorted(exact_by_task)):
        candidates = sorted(
            exact_by_task[task_id].values(),
            key=lambda row: (
                row["canonical_code_tokens"],
                row["canonical_chars"],
                row["canonical_sha256"],
            ),
        )
        challenge = challenges[task_id]
        test = [
            {"input": case["input"], "output": expected}
            for case, expected in zip(
                challenge["test"], solutions[task_id], strict=True
            )
        ]
        for candidate in candidates:
            candidate["canonical_verification"] = verify_candidate(
                python=args.verifier_python,
                verifier=args.verifier,
                runtime_manifest=args.runtime_manifest,
                runtime_manifest_sha256=args.expected_runtime_manifest_sha256,
                verifier_sha256=args.expected_verifier_sha256,
                sandbox_sha256=args.expected_sandbox_sha256,
                data_scripts=args.data_scripts,
                code=candidate["canonical_source"],
                train=challenge["train"],
                test=test,
            )
            candidate_rows.append(candidate)
        shortest = candidates[0]
        longest = candidates[-1]
        saving = (
            1.0
            - shortest["canonical_code_tokens"] / longest["canonical_code_tokens"]
            if len(candidates) >= 2
            else 0.0
        )
        task_rows.append(
            {
                "task_id": task_id,
                "canonical_structurally_distinct_exact_candidates": len(candidates),
                "shortest_canonical_sha256": shortest["canonical_sha256"],
                "shortest_canonical_code_tokens": shortest["canonical_code_tokens"],
                "longest_canonical_sha256": longest["canonical_sha256"],
                "longest_canonical_code_tokens": longest["canonical_code_tokens"],
                "canonical_token_saving_fraction": saving,
                "eligible_at_10_percent": len(candidates) >= 2 and saving >= 0.10,
                "eligible_at_25_percent": len(candidates) >= 2 and saving >= 0.25,
            }
        )
        print(
            json.dumps(
                {
                    "event": "task_complete",
                    "index": task_index + 1,
                    "tasks": len(exact_by_task),
                    "task_id": task_id,
                    "candidates": len(candidates),
                    "saving": saving,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    multi = [
        row
        for row in task_rows
        if row["canonical_structurally_distinct_exact_candidates"] >= 2
    ]
    savings = [row["canonical_token_saving_fraction"] for row in multi]
    eligible25 = [row for row in task_rows if row["eligible_at_25_percent"]]
    decision = (
        "CANONICAL_BREVITY_PILOT_FEASIBLE"
        if len(eligible25) >= 12
        else "CANONICAL_BREVITY_DATA_TOO_SMALL"
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETE",
        "decision": decision,
        "counts": {
            "source_attempts": total_attempts,
            "exact_tasks": len(task_rows),
            "canonical_exact_candidates": len(candidate_rows),
            "tasks_with_two_structurally_distinct_exact_candidates": len(multi),
            "tasks_eligible_at_10_percent": sum(
                row["eligible_at_10_percent"] for row in task_rows
            ),
            "tasks_eligible_at_25_percent": len(eligible25),
            "canonical_verification_failures": 0,
        },
        "multi_candidate_task_saving_fraction": summarize(savings),
        "pilot_gate": {
            "minimum_tasks_at_25_percent": 12,
            "selected_tasks": [row["task_id"] for row in eligible25],
            "selection_uses_public_training_exactness_only": True,
        },
        "inputs": {
            "screens": source_receipts,
            "challenges_sha256": sha256_file(args.challenges),
            "solutions_sha256": sha256_file(args.solutions),
            "tokenizer_json_sha256": sha256_file(args.tokenizer / "tokenizer.json"),
            "runtime_manifest_sha256": args.expected_runtime_manifest_sha256,
            "verifier_sha256": args.expected_verifier_sha256,
            "sandbox_sha256": args.expected_sandbox_sha256,
        },
        "label_safety": {
            "public_arc2_training_only": True,
            "solutions_opened_host_side_after_generation": True,
            "generation_or_model_invocation": False,
            "evaluation_or_holdout_labels_used": False,
        },
    }
    args.output_dir.mkdir(parents=True)
    for name, rows in (("candidates.jsonl", candidate_rows), ("tasks.jsonl", task_rows)):
        with (args.output_dir / name).open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    (args.output_dir / "COMPLETE").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "report_sha256": sha256_file(args.output_dir / "report.json"),
            },
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
