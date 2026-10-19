#!/usr/bin/env python3
"""Rank sampled ARC programs using original and augmented visible pairs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Callable

from run_arc2_direct_code_screen_v1 import exact_outer_fence_strip


def rotate90(grid: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in zip(*grid[::-1])]


def transpose(grid: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in zip(*grid)]


def apply_n(grid: list[list[int]], operation: Callable[[list[list[int]]], list[list[int]]], n: int) -> list[list[int]]:
    result = grid
    for _ in range(n):
        result = operation(result)
    return result


def augmentations(pair: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    transforms: list[tuple[str, Callable[[list[list[int]]], list[list[int]]]]] = [
        ("rot90", lambda grid: rotate90(grid)),
        ("rot180", lambda grid: apply_n(grid, rotate90, 2)),
        ("rot270", lambda grid: apply_n(grid, rotate90, 3)),
        ("transpose", transpose),
        ("transpose_rot90", lambda grid: rotate90(transpose(grid))),
        ("transpose_rot180", lambda grid: apply_n(transpose(grid), rotate90, 2)),
        ("transpose_rot270", lambda grid: apply_n(transpose(grid), rotate90, 3)),
    ]
    return [
        (name, {"input": fn(pair["input"]), "output": fn(pair["output"])})
        for name, fn in transforms
    ]


def diagnostic(command: list[str], code: str, train: list[dict[str, Any]]) -> dict[str, Any]:
    completed = subprocess.run(
        command,
        input=json.dumps({"code": code, "train": train}, separators=(",", ":")),
        text=True,
        capture_output=True,
        timeout=max(60.0, 5.0 * len(train) + 15.0),
        check=False,
    )
    if completed.returncode != 0:
        return {
            "schema_version": "arc2-candidate-output-diagnostic-v1",
            "syntax_ok": False,
            "contract_ok": False,
            "pairs": [],
            "error": f"diagnostic_rc:{completed.returncode}:{completed.stderr[-1000:]}",
        }
    return json.loads(completed.stdout)


def aggregate(value: dict[str, Any]) -> dict[str, Any]:
    pairs = value.get("pairs") or []
    valid = [row for row in pairs if row.get("normalized_grid") is not None]
    return {
        "pair_count": len(pairs),
        "valid_output_count": len(valid),
        "exact_count": sum(bool(row.get("exact")) for row in pairs),
        "contract_exact_count": sum(bool(row.get("contract_exact")) for row in pairs),
        "mean_pixel_accuracy": (
            sum(float(row.get("pixel_accuracy") or 0.0) for row in pairs) / len(pairs)
            if pairs else 0.0
        ),
        "maximum_pixel_accuracy": max((float(row.get("pixel_accuracy") or 0.0) for row in pairs), default=0.0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored-attempts", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--diagnostic-python", type=Path, required=True)
    parser.add_argument("--verifier-module", type=Path, required=True)
    parser.add_argument("--sandbox-module", type=Path, required=True)
    parser.add_argument("--expected-verifier-sha256", required=True)
    parser.add_argument("--expected-sandbox-sha256", required=True)
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--memory-mb", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--augmentation", choices=("d4", "none"), default="d4")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    challenges = json.loads(args.challenges.read_text())
    attempts = [json.loads(line) for line in args.scored_attempts.read_text().splitlines() if line.strip()]
    command = [
        str(args.diagnostic_python), str(args.diagnostic),
        "--verifier-module", str(args.verifier_module),
        "--sandbox-module", str(args.sandbox_module),
        "--expected-verifier-sha256", args.expected_verifier_sha256,
        "--expected-sandbox-sha256", args.expected_sandbox_sha256,
        "--timeout", str(args.timeout), "--memory-mb", str(args.memory_mb),
    ]
    ranked: dict[str, list[dict[str, Any]]] = {}
    def evaluate(item):
        index, attempt = item
        task_id = str(attempt["task_id"])
        code, _reason = exact_outer_fence_strip(str(attempt["completion"]))
        original_pairs = challenges[task_id]["train"]
        augmented_pairs: list[dict[str, Any]] = []
        augmented_meta: list[dict[str, Any]] = []
        if args.augmentation == "d4":
            for pair_index, pair in enumerate(original_pairs):
                for name, augmented in augmentations(pair):
                    augmented_pairs.append(augmented)
                    augmented_meta.append({"source_pair_index": pair_index, "transform": name})
        original = diagnostic(command, code, original_pairs)
        augmented = diagnostic(command, code, augmented_pairs) if augmented_pairs else {
            "schema_version": "arc2-candidate-output-diagnostic-v1",
            "syntax_ok": True,
            "contract_ok": True,
            "pairs": [],
            "error": None,
        }
        for row, meta in zip(augmented.get("pairs") or [], augmented_meta, strict=False):
            row.update(meta)
        original_summary = aggregate(original)
        augmented_summary = aggregate(augmented)
        rank_key = (
            original_summary["exact_count"],
            original_summary["mean_pixel_accuracy"],
            original_summary["valid_output_count"],
            augmented_summary["exact_count"],
            augmented_summary["mean_pixel_accuracy"],
            -len(code),
        )
        near_augmented = sorted(
            (
                row for row in augmented.get("pairs") or []
                if row.get("normalized_grid") is not None and not row.get("exact")
            ),
            key=lambda row: -float(row.get("pixel_accuracy") or 0.0),
        )[:4]
        candidate = {
                "task_id": task_id,
                "sample_index": int(attempt["sample_index"]),
                "candidate_code": code,
                "candidate_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "rank_key": list(rank_key),
                "eligible_for_repair": bool(
                    original.get("syntax_ok") and original.get("contract_ok")
                    and original_summary["valid_output_count"] >= 1
                ),
                "original_summary": original_summary,
                "augmented_summary": augmented_summary,
                "original_diagnostic": original,
                "augmented_near_miss_diagnostics": near_augmented,
            }
        print(f"[aug-select] {index}/{len(attempts)} {task_id} sample={attempt['sample_index']}", flush=True)
        return task_id, candidate

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for task_id, candidate in pool.map(evaluate, enumerate(attempts, 1)):
            ranked.setdefault(task_id, []).append(candidate)
    selections = []
    for task_id in sorted(ranked):
        candidates = sorted(ranked[task_id], key=lambda row: tuple(row["rank_key"]), reverse=True)
        eligible = [row for row in candidates if row["eligible_for_repair"]]
        selected = eligible[0] if eligible else None
        selections.append(
            {
                "task_id": task_id,
                "selected": selected,
                "candidate_summaries": [
                    {key: row[key] for key in (
                        "sample_index", "candidate_code_sha256", "rank_key", "eligible_for_repair",
                        "original_summary", "augmented_summary",
                    )}
                    for row in candidates
                ],
            }
        )
    result = {
        "schema": "arc2-multiseq-augmented-selection-v1",
        "status": "COMPLETE",
        "ranking": (
            "original exact count, original mean pixel, original valid count, augmented exact count, "
            "augmented mean pixel, shorter code"
        ),
        "augmentation": (
            "seven non-identity D4 transforms per visible pair; secondary rank only"
            if args.augmentation == "d4" else
            "none; original training pairs only"
        ),
        "task_count": len(selections),
        "candidate_count": len(attempts),
        "workers": args.workers,
        "selected_count": sum(row["selected"] is not None for row in selections),
        "selections": selections,
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "task_count", "candidate_count", "selected_count")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
