#!/usr/bin/env python3
"""Host-verify and score a frozen native-write proposal screen."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for import_root in (ROOT, SCRIPTS):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from scripts import eval_opencode_precommit_reconcile_arc2 as protocol  # noqa: E402

from src.modules import opencode_arc_runner as harness  # noqa: E402


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_candidate(candidate: Any, answer: Any) -> bool:
    return candidate == answer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists() or args.scratch_root.exists():
        raise SystemExit("output and scratch root must not already exist")
    generated = load(args.generated)
    if generated.get("status") != "complete":
        raise SystemExit("proposal generation is not complete")
    if generated.get("label_safety") != {
        "solutions_file_accepted": False,
        "test_inputs_in_model_messages": False,
        "generated_code_executed": False,
        "training_outputs_used": True,
    }:
        raise SystemExit("proposal generation label-safety receipt mismatch")
    challenges = load(args.challenges)
    solutions = load(args.solutions)
    expected_challenges_sha = generated["inputs"]["challenges_sha256"]
    if file_sha256(args.challenges) != expected_challenges_sha:
        raise SystemExit("challenge hash mismatch")
    task_ids = list(map(str, generated["inputs"]["task_ids"]))
    if not set(task_ids) <= set(challenges) or not set(task_ids) <= set(solutions):
        raise SystemExit("generated task panel does not match scoring inputs")

    args.scratch_root.mkdir(parents=True)
    scored: list[dict[str, Any]] = []
    for index, row in enumerate(generated.get("records") or []):
        task_id = str(row["task_id"])
        item = {
            "task_id": task_id,
            "seed": int(row["seed"]),
            "native_write_valid": bool((row.get("native_write") or {}).get("valid")),
            "training_ok": False,
            "candidates": None,
            "error": (row.get("native_write") or {}).get("error"),
            "usage": row.get("usage") or {},
        }
        source = (row.get("native_write") or {}).get("source")
        if item["native_write_valid"] and isinstance(source, str):
            scratch = args.scratch_root / f"{index:04d}-{task_id}-{row['seed']}"
            harness.seed_task_code_workspace(
                challenges[task_id],
                scratch,
                base_url="http://127.0.0.1:1",
                model_id="host-only",
                include_test_inputs=True,
            )
            (scratch / "solver.py").write_text(source, encoding="utf-8")
            result = protocol.execute_task_solver(
                scratch,
                bwrap_bin=args.bwrap_bin,
                sandbox=True,
                sandbox_network_mode="isolated",
            )
            item["training_ok"] = bool(result.get("training_ok"))
            item["candidates"] = result.get("candidates")
            item["error"] = result.get("error")
            shutil.rmtree(scratch)
        gold = solutions[task_id]
        candidates = item.get("candidates")
        hits = (
            [score_candidate(candidate, answer) for candidate, answer in zip(candidates, gold, strict=True)]
            if isinstance(candidates, list) and len(candidates) == len(gold)
            else [False] * len(gold)
        )
        item["query_hits"] = hits
        item["official_points"] = sum(hits) / len(hits)
        item["exact_task"] = all(hits)
        scored.append(item)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        grouped[row["task_id"]].append(row)
    task_rows = []
    for task_id in task_ids:
        rows = grouped[task_id]
        query_count = len(solutions[task_id])
        union_hits = [any(row["query_hits"][i] for row in rows) for i in range(query_count)]
        task_rows.append(
            {
                "task_id": task_id,
                "samples": len(rows),
                "training_pass_samples": sum(row["training_ok"] for row in rows),
                "native_write_valid_samples": sum(row["native_write_valid"] for row in rows),
                "union_query_hits": union_hits,
                "union_official_points": sum(union_hits) / query_count,
                "union_exact_task": all(union_hits),
            }
        )
    report = {
        "format_version": 1,
        "protocol": "qwen38-native-write-proposal-host-score-v1",
        "inputs": {
            "generated_sha256": file_sha256(args.generated),
            "challenges_sha256": file_sha256(args.challenges),
            "solutions_sha256": file_sha256(args.solutions),
            "model_id": generated["inputs"]["model_id"],
            "seeds": generated["inputs"]["seeds"],
        },
        "label_safety": {
            "solutions_used_by_generation_or_adaptation": False,
            "test_inputs_in_model_messages": False,
            "host_execution_after_model_sessions_frozen": True,
            "verifier_or_score_returned_to_model": False,
        },
        "summary": {
            "tasks": len(task_ids),
            "queries": sum(len(solutions[task_id]) for task_id in task_ids),
            "samples": len(scored),
            "native_write_valid_samples": sum(row["native_write_valid"] for row in scored),
            "training_pass_samples": sum(row["training_ok"] for row in scored),
            "solve_at_k_official_points": sum(row["union_official_points"] for row in task_rows),
            "solve_at_k_exact_tasks": sum(row["union_exact_task"] for row in task_rows),
            "solve_at_k_query_hits": sum(sum(row["union_query_hits"]) for row in task_rows),
            "completion_tokens": int(generated["counts"]["completion_tokens"]),
            "generation_wall_seconds": float(generated["wall_seconds"]),
        },
        "tasks": task_rows,
        "samples": scored,
        "promotion": False,
        "promotion_blocker": "Requires matched checkpoint selection and production OpenCode fallback confirmation.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
