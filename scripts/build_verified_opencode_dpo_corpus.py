#!/usr/bin/env python3
"""Build label-safe OpenCode solver preferences from public ARC-2 training tasks."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_verified_opencode_teacher_corpus as teacher  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def classify_candidate(
    candidate: dict[str, Any],
    task: dict[str, Any],
    expected_test: list[Any],
    *,
    timeout_seconds: float,
) -> dict[str, Any]:
    expected_train = [row["output"] for row in task["train"]]
    inputs = [row["input"] for row in task["train"]] + [
        row["input"] for row in task["test"]
    ]
    execution = teacher.execute_canonical_solver(
        candidate["source"],
        inputs=inputs,
        timeout_seconds=timeout_seconds,
    )
    comparison = teacher.compare_outputs(
        execution.get("outputs"), expected_train, expected_test
    )
    return {
        **candidate,
        "execution_ok": bool(execution["ok"]),
        "timed_out": bool(execution["timed_out"]),
        **comparison,
    }


def preference_row(
    *,
    task_id: str,
    task: dict[str, Any],
    pair_type: str,
    chosen: dict[str, Any],
    rejected: dict[str, Any],
) -> dict[str, Any]:
    return {
        "format_version": "verified-opencode-dpo-pair-v1",
        "task_id": task_id,
        "pair_type": pair_type,
        "prompt": teacher.prompt_for_task(task),
        "chosen": chosen["source"],
        "rejected": rejected["source"],
        "chosen_sha256": chosen["sha256"],
        "rejected_sha256": rejected["sha256"],
        "chosen_chars": len(chosen["source"]),
        "rejected_chars": len(rejected["source"]),
        "chosen_verification": {
            key: chosen[key]
            for key in ("execution_ok", "all_exact", "train_exact", "test_exact")
        },
        "rejected_verification": {
            key: rejected[key]
            for key in ("execution_ok", "all_exact", "train_exact", "test_exact")
        },
        "label_policy": "public_arc2_training_labels_used_host_side_for_pair_selection",
    }


def main() -> int:  # noqa: PLR0912
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, action="append", required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--forbidden-holdout-challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite output directory: {args.output_dir}")
    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    forbidden = set(json.loads(args.forbidden_holdout_challenges.read_text()))
    if set(challenges) != set(solutions):
        raise SystemExit("public training challenge/solution task IDs differ")
    if forbidden.intersection(challenges):
        raise SystemExit("public training tasks overlap forbidden evaluation holdout")

    candidates: dict[tuple[str, str], dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    input_receipts = []
    for record_path in args.records:
        rows = teacher.load_records(record_path)
        input_receipts.append(
            {
                "path": str(record_path.resolve()),
                "sha256": sha256_file(record_path),
                "rows": len(rows),
            }
        )
        for row_index, row in enumerate(rows):
            counts["record_rows"] += 1
            task_id = str(row.get("task_id") or row.get("task_group_id") or "")
            if task_id not in challenges or task_id in forbidden:
                counts["rejected_nonpublic_or_forbidden"] += 1
                continue
            if row.get("training_ok_final") is not True:
                # A training-failing but executable solver is a useful natural
                # negative once it is independently re-run below.  Do not trust
                # the stored status for classification, and do not discard the
                # exact error mode DPO is intended to prefer against.
                counts["prior_training_failure_candidates"] += 1
            audit = row.get("audit") or {}
            if not isinstance(audit, dict) or audit.get("protocol_clean") is not True:
                counts["rejected_prior_protocol"] += 1
                continue
            raw_source = str(row.get("solver_source_final") or "")
            canonical, _reasons = teacher.canonicalize_and_audit(
                raw_source,
                task_id=task_id,
                public_test_outputs=solutions[task_id],
            )
            if canonical is None:
                counts["rejected_static_audit"] += 1
                continue
            source_sha = teacher.text_sha256(canonical)
            candidate = candidates.setdefault(
                (task_id, source_sha),
                {
                    "task_id": task_id,
                    "source": canonical,
                    "sha256": source_sha,
                    "provenance": [],
                },
            )
            candidate["provenance"].append(
                {"path": str(record_path.resolve()), "row_index": row_index}
            )

    classified = []
    for candidate in candidates.values():
        classified.append(
            classify_candidate(
                candidate,
                challenges[candidate["task_id"]],
                solutions[candidate["task_id"]],
                timeout_seconds=args.timeout_seconds,
            )
        )
    counts["unique_static_candidates"] = len(classified)
    counts["exact_candidates"] = sum(bool(row["all_exact"]) for row in classified)
    counts["executable_wrong_candidates"] = sum(
        bool(row["execution_ok"] and not row["all_exact"]) for row in classified
    )

    classified_path = args.output_dir / "classified_candidates.jsonl"

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in classified:
        by_task[candidate["task_id"]].append(candidate)

    pairs = []
    for task_id, task_candidates in sorted(by_task.items()):
        exact = sorted(
            (row for row in task_candidates if row["all_exact"]),
            key=lambda row: (len(row["source"]), row["sha256"]),
        )
        wrong = sorted(
            (
                row
                for row in task_candidates
                if row["execution_ok"] and not row["all_exact"]
            ),
            key=lambda row: (
                not row["train_exact"],
                len(row["source"]),
                row["sha256"],
            ),
        )
        if exact and wrong:
            pairs.append(
                preference_row(
                    task_id=task_id,
                    task=challenges[task_id],
                    pair_type=(
                        "exact_over_train_exact_test_wrong"
                        if wrong[0]["train_exact"]
                        else "exact_over_executable_wrong"
                    ),
                    chosen=exact[0],
                    rejected=wrong[0],
                )
            )
        if len(exact) >= 2 and len(exact[0]["source"]) < len(exact[-1]["source"]):
            pairs.append(
                preference_row(
                    task_id=task_id,
                    task=challenges[task_id],
                    pair_type="shorter_exact_over_longer_exact",
                    chosen=exact[0],
                    rejected=exact[-1],
                )
            )

    counts.update(row["pair_type"] for row in pairs)
    args.output_dir.mkdir(parents=True)
    with classified_path.open("w") as handle:
        for row in sorted(classified, key=lambda item: (item["task_id"], item["sha256"])):
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    pair_path = args.output_dir / "dpo_pairs.jsonl"
    with pair_path.open("w") as handle:
        for row in pairs:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    receipt = {
        "format_version": "verified-opencode-dpo-corpus-v1",
        "status": "complete",
        "counts": dict(sorted(counts.items())),
        "pair_tasks": len({row["task_id"] for row in pairs}),
        "pair_count": len(pairs),
        "policy": {
            "public_arc2_training_only": True,
            "forbidden_holdout_overlap": False,
            "query_labels_for_evaluation_or_holdout_used": False,
            "public_training_labels_used_host_side_for_pair_selection": True,
            "sandbox_network_isolated": True,
            "preference_order": [
                "exact_over_train_exact_test_wrong",
                "exact_over_executable_wrong",
                "shorter_exact_over_longer_exact",
            ],
        },
        "diagnostics": {
            "exact_task_ids": sorted(
                {row["task_id"] for row in classified if row["all_exact"]}
            ),
            "executable_wrong_task_ids": sorted(
                {
                    row["task_id"]
                    for row in classified
                    if row["execution_ok"] and not row["all_exact"]
                }
            ),
            "exact_and_wrong_task_ids": sorted(
                {
                    task_id
                    for task_id, task_candidates in by_task.items()
                    if any(row["all_exact"] for row in task_candidates)
                    and any(
                        row["execution_ok"] and not row["all_exact"]
                        for row in task_candidates
                    )
                }
            ),
            "pair_types": dict(Counter(row["pair_type"] for row in pairs)),
        },
        "inputs": {
            "records": input_receipts,
            "challenges_sha256": sha256_file(args.challenges),
            "solutions_sha256": sha256_file(args.solutions),
            "forbidden_holdout_challenges_sha256": sha256_file(
                args.forbidden_holdout_challenges
            ),
            "builder_sha256": sha256_file(Path(__file__)),
        },
    }
    atomic_json(args.output_dir / "receipt.json", receipt)
    manifest = []
    for path in sorted(args.output_dir.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            manifest.append(f"{sha256_file(path)}  {path.name}")
    (args.output_dir / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
