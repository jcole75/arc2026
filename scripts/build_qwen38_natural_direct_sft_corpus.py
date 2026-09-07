#!/usr/bin/env python3
"""Build task-disjoint compact SFT examples from naturally exact ARC programs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_qwen38_natural_direct_dpo_pairs import (  # noqa: E402
    normalized_candidate,
    split_for_task,
)
from run_arc2_direct_code_screen_v1 import (  # noqa: E402
    PROMPT_PREFIX,
    sha256_file,
)


SCHEMA = "qwen38-natural-direct-sft-v1"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:  # noqa: PLR0912
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-root", type=Path, action="append", required=True)
    parser.add_argument("--plan", type=Path, action="append", required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--forbidden-holdout-challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--split-seed", type=int, default=20260901)
    parser.add_argument("--minimum-exact-tasks", type=int, default=24)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if len(args.screen_root) != len(args.plan):
        raise ValueError("provide exactly one --plan per --screen-root")
    if not 0 < args.validation_fraction < 0.5:
        raise ValueError("validation fraction must be in (0,.5)")

    challenges = json.loads(args.challenges.read_text())
    forbidden = set(json.loads(args.forbidden_holdout_challenges.read_text()))
    attempts: list[dict[str, Any]] = []
    source_inputs = []
    for root, plan in zip(args.screen_root, args.plan, strict=True):
        if not (root / "COMPLETE").is_file():
            raise RuntimeError(f"screen is not complete: {root}")
        summary = json.loads((root / "summary.json").read_text())
        if summary["label_safety"]["test_outputs_sent_to_model"] is not False:
            raise RuntimeError(f"test outputs were model-visible: {root}")
        if summary["label_safety"]["solutions_opened_after_generation_complete"] is not True:
            raise RuntimeError(f"solutions were not deferred: {root}")
        rows = load_jsonl(root / "scored_attempts.jsonl")
        attempts.extend(rows)
        source_inputs.append(
            {
                "root": str(root),
                "attempts": len(rows),
                "summary_sha256": sha256_file(root / "summary.json"),
                "attempts_sha256": sha256_file(root / "scored_attempts.jsonl"),
                "plan_sha256": sha256_file(plan),
            }
        )

    by_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in attempts:
        candidate = normalized_candidate(row)
        task_id = candidate["task_id"]
        if task_id not in challenges or task_id in forbidden:
            raise RuntimeError("source task is not permitted public training data")
        if candidate["execution_ok"] and candidate["all_exact"]:
            by_task[task_id].setdefault(candidate["code_sha256"], candidate)

    rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    selection = []
    for task_id, candidates_by_hash in sorted(by_task.items()):
        candidates = sorted(
            candidates_by_hash.values(),
            key=lambda row: (
                row["completion_tokens"],
                row["chars"],
                row["code_sha256"],
            ),
        )
        chosen = candidates[0]
        split = split_for_task(task_id, args.validation_fraction, args.split_seed)
        prompt = PROMPT_PREFIX + json.dumps(challenges[task_id], separators=(",", ":"))
        row = {
            "format_version": SCHEMA,
            "task_id": task_id,
            "split": split,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": chosen["code"]},
            ],
            "code_sha256": chosen["code_sha256"],
            "code_chars": chosen["chars"],
            "completion_tokens": chosen["completion_tokens"],
            "candidate_count": len(candidates),
            "provenance": {
                key: chosen[key]
                for key in ("sample_index", "seed", "normalization_reason", "usage")
            },
            "verification": {
                "execution_ok": chosen["execution_ok"],
                "all_exact": chosen["all_exact"],
                "train_exact": chosen["train_exact"],
                "test_exact": chosen["test_exact"],
            },
            "label_policy": "public_arc2_training_labels_used_host_side_after_generation_for_selection",
        }
        rows_by_split[split].append(row)
        selection.append(
            {
                "task_id": task_id,
                "split": split,
                "candidate_count": len(candidates),
                "chosen_sha256": chosen["code_sha256"],
                "completion_tokens": chosen["completion_tokens"],
                "code_chars": chosen["chars"],
            }
        )

    exact_tasks = len(selection)
    status = "PASS" if exact_tasks >= args.minimum_exact_tasks else "INSUFFICIENT_EXACT_TASKS"
    args.output_dir.mkdir(parents=True)
    for split, rows in rows_by_split.items():
        with (args.output_dir / f"{split}.jsonl").open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    with (args.output_dir / "selection.jsonl").open("w") as handle:
        for row in selection:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    receipt = {
        "schema_version": SCHEMA,
        "status": status,
        "counts": {
            "source_attempts": len(attempts),
            "exact_tasks": exact_tasks,
            "train_tasks": len(rows_by_split["train"]),
            "validation_tasks": len(rows_by_split["validation"]),
            "source_exact_candidates": sum(len(rows) for rows in by_task.values()),
        },
        "gate": {"minimum_exact_tasks": args.minimum_exact_tasks, "passed": status == "PASS"},
        "selection": "fewest completion tokens, then fewest canonical code characters, then code SHA256",
        "policy": {
            "public_arc2_training_only": True,
            "evaluation_or_holdout_labels_used": False,
            "solutions_deferred_until_after_generation": True,
            "task_disjoint_train_validation": True,
            "assistant_only_loss_required": True,
        },
        "inputs": {
            "sources": source_inputs,
            "challenges_sha256": sha256_file(args.challenges),
            "forbidden_holdout_challenges_sha256": sha256_file(
                args.forbidden_holdout_challenges
            ),
            "builder_sha256": sha256_file(Path(__file__)),
        },
        "completion_tokens": dict(Counter(row["completion_tokens"] for row in selection)),
    }
    atomic_json(args.output_dir / "receipt.json", receipt)
    manifest = [
        f"{sha256_file(path)}  {path.name}"
        for path in sorted(args.output_dir.iterdir())
        if path.is_file() and path.name != "SHA256SUMS"
    ]
    (args.output_dir / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
