#!/usr/bin/env python3
"""Build task-disjoint natural DPO pairs from a completed direct-code screen."""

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

from run_arc2_direct_code_screen_v1 import (  # noqa: E402
    PROMPT_PREFIX,
    exact_outer_fence_strip,
    sha256_file,
    sha256_text,
)


SCHEMA = "qwen38-natural-direct-dpo-pairs-v1"


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def split_for_task(task_id: str, validation_fraction: float, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{task_id}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    return "validation" if bucket < validation_fraction else "train"


def normalized_candidate(row: dict[str, Any]) -> dict[str, Any]:
    code, reason = exact_outer_fence_strip(str(row["completion"]))
    verification = row["normalized"]["verification"]
    if sha256_text(code) != row["normalized"]["code_sha256"]:
        raise RuntimeError("normalized code hash mismatch")
    completion_tokens = (row.get("usage") or {}).get("completion_tokens")
    if not isinstance(completion_tokens, int) or completion_tokens <= 0:
        raise RuntimeError("missing positive completion-token accounting")
    return {
        "task_id": str(row["task_id"]),
        "sample_index": int(row["sample_index"]),
        "seed": int(row["seed"]),
        "code": code,
        "code_sha256": sha256_text(code),
        "chars": len(code),
        "completion_tokens": completion_tokens,
        "normalization_reason": reason,
        "execution_ok": bool(verification["execution_ok"]),
        "all_exact": bool(verification["solved"]),
        "train_exact": bool(verification["demo_exact"]),
        "test_exact": bool(verification["test_exact"]),
        "test_query_exact": list(map(bool, verification["test_query_exact"])),
        "usage": row.get("usage") or {},
    }


def make_pair(
    task_id: str,
    prompt: str,
    chosen: dict[str, Any],
    rejected: dict[str, Any],
    split: str,
    pair_type: str | None = None,
) -> dict[str, Any]:
    if pair_type is None:
        pair_type = (
            "natural_exact_over_train_exact_test_wrong"
            if rejected["train_exact"] and not rejected["test_exact"]
            else "natural_exact_over_executable_wrong"
        )
    return {
        "format_version": SCHEMA,
        "task_id": task_id,
        "split": split,
        "pair_type": pair_type,
        "prompt": prompt,
        "chosen": chosen["code"],
        "rejected": rejected["code"],
        "chosen_sha256": chosen["code_sha256"],
        "rejected_sha256": rejected["code_sha256"],
        "chosen_chars": chosen["chars"],
        "rejected_chars": rejected["chars"],
        "chosen_completion_tokens": chosen["completion_tokens"],
        "rejected_completion_tokens": rejected["completion_tokens"],
        "chosen_provenance": {
            key: chosen[key]
            for key in ("sample_index", "seed", "normalization_reason", "usage")
        },
        "rejected_provenance": {
            key: rejected[key]
            for key in ("sample_index", "seed", "normalization_reason", "usage")
        },
        "chosen_verification": {
            key: chosen[key]
            for key in ("execution_ok", "all_exact", "train_exact", "test_exact")
        },
        "rejected_verification": {
            key: rejected[key]
            for key in ("execution_ok", "all_exact", "train_exact", "test_exact")
        },
        "label_policy": "public_arc2_training_labels_used_host_side_after_generation_for_pair_selection",
    }


def main() -> int:  # noqa: PLR0912, PLR0915
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--screen-root",
        type=Path,
        action="append",
        required=True,
        help="Completed scored screen root; repeat to merge independent samples.",
    )
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--forbidden-holdout-challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--plan",
        type=Path,
        action="append",
        required=True,
        help="Preregistered plan corresponding positionally to each screen root.",
    )
    parser.add_argument("--max-pairs-per-task", type=int, default=2)
    parser.add_argument("--minimum-mixed-tasks", type=int, default=24)
    parser.add_argument(
        "--pair-lane",
        choices=("correctness", "brevity"),
        default="correctness",
        help="Keep correctness and correct-program brevity as independent objectives.",
    )
    parser.add_argument(
        "--minimum-token-saving-fraction",
        type=float,
        default=0.10,
        help="For brevity pairs, require chosen to use at least this fraction fewer tokens.",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    parser.add_argument("--split-seed", type=int, default=20260901)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if not (1 <= args.max_pairs_per_task <= 8):
        raise ValueError("max pairs per task must be in [1,8]")
    if not 0 < args.validation_fraction < 0.5:
        raise ValueError("validation fraction must be in (0,.5)")
    if not 0 < args.minimum_token_saving_fraction < 1:
        raise ValueError("minimum token saving fraction must be in (0,1)")
    if len(args.screen_root) != len(args.plan):
        raise ValueError("provide exactly one --plan per --screen-root")

    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    forbidden = set(json.loads(args.forbidden_holdout_challenges.read_text()))
    task_ids: list[str] = []
    attempts: list[dict[str, Any]] = []
    source_inputs: list[dict[str, Any]] = []
    for screen_root, plan in zip(args.screen_root, args.plan, strict=True):
        if not (screen_root / "COMPLETE").is_file():
            raise RuntimeError(f"screen is not terminal COMPLETE: {screen_root}")
        summary = json.loads((screen_root / "summary.json").read_text())
        source_attempts = load_jsonl(screen_root / "scored_attempts.jsonl")
        source_task_ids = list(map(str, summary["task_ids"]))
        if not source_task_ids or len(source_attempts) % len(source_task_ids):
            raise RuntimeError(f"attempt count is not divisible by task count: {screen_root}")
        source_samples = len(source_attempts) // len(source_task_ids)
        if source_samples < 2:
            raise RuntimeError("natural pair mining requires at least two attempts per task")
        source_counts = Counter(str(row["task_id"]) for row in source_attempts)
        if set(source_counts) != set(source_task_ids) or set(source_counts.values()) != {
            source_samples
        }:
            raise RuntimeError(f"per-task sample count drift: {screen_root}")
        if summary["label_safety"]["test_outputs_sent_to_model"] is not False:
            raise RuntimeError(f"screen label-safety contract failed: {screen_root}")
        if summary["label_safety"]["solutions_opened_after_generation_complete"] is not True:
            raise RuntimeError(f"solutions were not deferred: {screen_root}")
        for task_id in source_task_ids:
            if task_id not in task_ids:
                task_ids.append(task_id)
        attempts.extend(source_attempts)
        source_inputs.append(
            {
                "screen_root": str(screen_root),
                "tasks": len(source_task_ids),
                "attempts": len(source_attempts),
                "samples_per_task": source_samples,
                "screen_summary_sha256": sha256_file(screen_root / "summary.json"),
                "scored_attempts_sha256": sha256_file(screen_root / "scored_attempts.jsonl"),
                "plan_sha256": sha256_file(plan),
            }
        )

    observed_counts = Counter(str(row["task_id"]) for row in attempts)
    if set(task_ids) - set(challenges) or set(task_ids) - set(solutions):
        raise RuntimeError("screen task missing from public training data")
    if set(task_ids) & forbidden:
        raise RuntimeError("public mining panel overlaps forbidden holdout")

    by_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in attempts:
        candidate = normalized_candidate(row)
        by_task[candidate["task_id"]].setdefault(candidate["code_sha256"], candidate)

    pairs: list[dict[str, Any]] = []
    task_diagnostics: list[dict[str, Any]] = []
    for task_id in task_ids:
        candidates = list(by_task[task_id].values())
        exact = sorted(
            (row for row in candidates if row["execution_ok"] and row["all_exact"]),
            key=lambda row: (
                row["completion_tokens"],
                row["chars"],
                row["code_sha256"],
            ),
        )
        wrong = sorted(
            (row for row in candidates if row["execution_ok"] and not row["all_exact"]),
            key=lambda row: (
                not bool(row["train_exact"] and not row["test_exact"]),
                -sum(row["test_query_exact"]),
                row["chars"],
                row["code_sha256"],
            ),
        )
        split = split_for_task(task_id, args.validation_fraction, args.split_seed)
        prompt = PROMPT_PREFIX + json.dumps(challenges[task_id], separators=(",", ":"))
        if args.pair_lane == "correctness" and exact and wrong:
            chosen = min(exact, key=lambda row: (row["chars"], row["code_sha256"]))
            for rejected in wrong[: args.max_pairs_per_task]:
                pairs.append(make_pair(task_id, prompt, chosen, rejected, split))
        brevity_rejected = []
        if args.pair_lane == "brevity" and len(exact) >= 2:
            chosen = exact[0]
            brevity_rejected = sorted(
                (
                    row
                    for row in exact[1:]
                    if chosen["completion_tokens"]
                    <= (1.0 - args.minimum_token_saving_fraction)
                    * row["completion_tokens"]
                ),
                key=lambda row: (-row["completion_tokens"], -row["chars"], row["code_sha256"]),
            )
            for rejected in brevity_rejected[: args.max_pairs_per_task]:
                pairs.append(
                    make_pair(
                        task_id,
                        prompt,
                        chosen,
                        rejected,
                        split,
                        pair_type="natural_shorter_exact_over_longer_exact",
                    )
                )
        eligible = bool(exact and wrong) if args.pair_lane == "correctness" else bool(brevity_rejected)
        task_diagnostics.append(
            {
                "task_id": task_id,
                "split": split,
                "samples": observed_counts[task_id],
                "unique_candidates": len(candidates),
                "exact_candidates": len(exact),
                "executable_wrong_candidates": len(wrong),
                "mixed": bool(exact and wrong),
                "brevity_eligible": bool(brevity_rejected),
                "pair_lane_eligible": eligible,
            }
        )

    mixed_tasks = sum(row["mixed"] for row in task_diagnostics)
    eligible_tasks = sum(row["pair_lane_eligible"] for row in task_diagnostics)
    status = "PASS" if eligible_tasks >= args.minimum_mixed_tasks else "INSUFFICIENT_PAIR_TASKS"
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "dpo_pairs.jsonl").open("w") as handle:
        for row in pairs:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    with (args.output_dir / "task_diagnostics.jsonl").open("w") as handle:
        for row in task_diagnostics:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    receipt = {
        "schema_version": SCHEMA,
        "status": status,
        "counts": {
            "tasks": len(task_ids),
            "attempts": len(attempts),
            "minimum_samples_per_task": min(observed_counts.values()),
            "maximum_samples_per_task": max(observed_counts.values()),
            "mixed_tasks": mixed_tasks,
            "eligible_tasks": eligible_tasks,
            "pairs": len(pairs),
            "train_tasks": len({row["task_id"] for row in pairs if row["split"] == "train"}),
            "validation_tasks": len(
                {row["task_id"] for row in pairs if row["split"] == "validation"}
            ),
        },
        "pair_types": dict(Counter(row["pair_type"] for row in pairs)),
        "gate": {
            "minimum_mixed_tasks": args.minimum_mixed_tasks,
            "minimum_pair_tasks": args.minimum_mixed_tasks,
            "maximum_pairs_per_task": args.max_pairs_per_task,
            "pair_lane": args.pair_lane,
            "minimum_token_saving_fraction": args.minimum_token_saving_fraction,
            "passed": status == "PASS",
        },
        "policy": {
            "public_arc2_training_only": True,
            "task_disjoint_train_validation": True,
            "evaluation_or_holdout_labels_used": False,
            "solutions_deferred_until_after_generation": True,
            "nonexecutables_excluded_from_primary_correctness_lane": True,
            "pair_lane": args.pair_lane,
            "both_candidates_exact_in_brevity_lane": args.pair_lane == "brevity",
        },
        "inputs": {
            "source_screens": source_inputs,
            "challenges_sha256": sha256_file(args.challenges),
            "solutions_sha256": sha256_file(args.solutions),
            "forbidden_holdout_challenges_sha256": sha256_file(
                args.forbidden_holdout_challenges
            ),
            "builder_sha256": sha256_file(Path(__file__)),
        },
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
