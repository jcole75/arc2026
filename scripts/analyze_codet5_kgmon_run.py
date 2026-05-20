#!/usr/bin/env python3
"""Analyze CodeT5 runs that preserve per-sample kgmon metadata."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.posthoc_codet5_likelihood_rerank import (  # noqa: E402
    _solution_for_task_key,
)
from src.modules.grid_utils import is_grid  # noqa: E402
from src.modules.scoring import rowwise_pixel_accuracy  # noqa: E402


@dataclass
class Candidate:
    grid: list[list[int]]
    votes: int = 0
    samples: list[dict[str, Any]] = field(default_factory=list)
    first_seen: int = 0

    @property
    def kgmon(self) -> float:
        if not self.samples:
            return float(self.votes)
        aug_values: list[float] = []
        for sample in self.samples:
            scores = sample.get("score_aug") or []
            if scores:
                aug_values.append(float(np.mean([float(score) for score in scores])))
            elif sample.get("beam_score") is not None:
                aug_values.append(float(sample.get("beam_score") or 0.0))
            else:
                aug_values.append(0.0)
        aug_score = float(np.mean(aug_values)) if aug_values else 0.0
        return float(len(self.samples) - aug_score)

    @property
    def full_probmul_3(self) -> float:
        if not self.samples:
            return float(self.votes)
        baseline = 3.0
        inf_score = float(
            np.sum([baseline - float(sample.get("beam_score", baseline)) for sample in self.samples])
        )
        aug_terms: list[float] = []
        for sample in self.samples:
            scores = sample.get("score_aug") or []
            if scores:
                aug_terms.append(float(np.sum([baseline - float(score) for score in scores])))
            else:
                aug_terms.append(baseline - float(sample.get("beam_score", baseline)))
        return inf_score + (float(np.mean(aug_terms)) if aug_terms else 0.0)


def _load_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def _grid_key(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _parse_grid_key(raw: str) -> list[list[int]] | None:
    try:
        parsed = ast.literal_eval(raw)
    except Exception:
        return None
    return parsed if is_grid(parsed) else None


def _load_candidates(run_log: Path) -> dict[str, list[Candidate]]:
    data = _load_json(run_log)
    vote_metadata = ((data.get("scoring_results") or {}).get("vote_metadata") or {})
    out: dict[str, list[Candidate]] = {}
    first_seen = 0
    for task_key, meta in vote_metadata.items():
        if not isinstance(meta, dict):
            continue
        sample_metadata = meta.get("sample_metadata") or {}
        grouped: dict[tuple[tuple[int, ...], ...], Candidate] = {}
        for raw_grid, votes in (meta.get("vote_counts") or {}).items():
            grid = _parse_grid_key(raw_grid)
            if grid is None:
                continue
            key = _grid_key(grid)
            first_seen += 1
            cand = grouped.setdefault(key, Candidate(grid=grid, first_seen=first_seen))
            try:
                cand.votes += int(votes)
            except Exception:
                cand.votes += 1
            smeta = sample_metadata.get(raw_grid)
            if isinstance(smeta, dict) and isinstance(smeta.get("samples"), list):
                cand.samples.extend(sample for sample in smeta["samples"] if isinstance(sample, dict))
        out[task_key] = list(grouped.values())
    return out


def _rank(candidates: list[Candidate], method: str) -> list[Candidate]:
    if method == "kgmon":
        return sorted(candidates, key=lambda cand: (-cand.kgmon, cand.first_seen))
    if method == "full_probmul_3":
        return sorted(candidates, key=lambda cand: (-cand.full_probmul_3, cand.first_seen))
    return sorted(candidates, key=lambda cand: (-cand.votes, cand.first_seen))


def _evaluate(pool: dict[str, list[Candidate]], solutions: dict[str, Any], method: str) -> dict[str, Any]:
    items = top1 = top2 = topmax = 0
    pix1 = pix2 = 0.0
    top2_keys: list[str] = []
    topmax_keys: list[str] = []
    correct_ranks: dict[str, int | None] = {}
    has_sample_meta = 0
    total_candidates = 0
    total_samples = 0
    for task_key, candidates in pool.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        ranked = _rank(candidates, method)
        attempt_1 = ranked[0].grid if ranked else []
        attempt_2 = ranked[1].grid if len(ranked) > 1 else []
        is_top1 = attempt_1 == correct
        is_top2 = bool(is_top1) or attempt_2 == correct
        correct_rank = None
        for rank_idx, cand in enumerate(ranked, start=1):
            if cand.grid == correct:
                correct_rank = rank_idx
                break
        correct_ranks[task_key] = correct_rank
        in_pool = correct_rank is not None
        p1 = rowwise_pixel_accuracy(attempt_1, correct) if is_grid(attempt_1) else 0.0
        p2 = max(p1, rowwise_pixel_accuracy(attempt_2, correct) if is_grid(attempt_2) else 0.0)
        items += 1
        top1 += int(is_top1)
        top2 += int(is_top2)
        topmax += int(in_pool)
        pix1 += p1
        pix2 += p2
        if is_top2:
            top2_keys.append(task_key)
        if in_pool:
            topmax_keys.append(task_key)
        total_candidates += len(candidates)
        for cand in candidates:
            if cand.samples:
                has_sample_meta += 1
                total_samples += len(cand.samples)
    return {
        "method": method,
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "top_max_count": topmax,
        "pixel_top1": pix1 / items if items else 0.0,
        "pixel_top2": pix2 / items if items else 0.0,
        "top2_solved_keys": top2_keys,
        "topmax_solved_keys": topmax_keys,
        "correct_ranks": correct_ranks,
        "total_candidates": total_candidates,
        "candidates_with_sample_metadata": has_sample_meta,
        "total_sample_records": total_samples,
    }


def _write_report(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "codet5_kgmon_run_analysis.json").write_text(json.dumps(payload, indent=2))
    lines = [
        "# CodeT5 KGMon Run Analysis",
        "",
        f"Run log: `{payload['run_log']}`",
        "",
        "| Method | Top1 | Top2 | Top-max | Pixel top2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in payload["results"]:
        lines.append(
            f"| {row['method']} | {row['top1_count']}/{row['items']} | "
            f"{row['top2_count']}/{row['items']} | {row['top_max_count']}/{row['items']} | "
            f"{row['pixel_top2']:.4f} |"
        )
    if payload["results"] and payload["results"][0].get("items", 0) <= 20:
        task_keys = sorted(payload["results"][0].get("correct_ranks", {}).keys())
        lines.extend(
            [
                "",
                "## Correct Candidate Rank",
                "",
                "| Task | " + " | ".join(row["method"] for row in payload["results"]) + " |",
                "|---" + "|---:" * len(payload["results"]) + "|",
            ]
        )
        for task_key in task_keys:
            ranks = []
            for row in payload["results"]:
                rank = row.get("correct_ranks", {}).get(task_key)
                ranks.append(str(rank) if rank is not None else "-")
            lines.append(f"| {task_key} | " + " | ".join(ranks) + " |")
    stats = payload["metadata_stats"]
    lines.extend(
        [
            "",
            "## Metadata",
            "",
            f"- Candidates: {stats['total_candidates']}",
            f"- Candidates with sample metadata: {stats['candidates_with_sample_metadata']}",
            f"- Sample records: {stats['total_sample_records']}",
            "",
        ]
    )
    (output_dir / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-log", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/codet5_kgmon_run"))
    args = parser.parse_args()

    pool = _load_candidates(args.run_log)
    solutions = _load_json(args.solutions)
    results = [_evaluate(pool, solutions, method) for method in ("vote", "kgmon", "full_probmul_3")]
    stats = {
        "total_candidates": sum(len(cands) for cands in pool.values()),
        "candidates_with_sample_metadata": sum(1 for cands in pool.values() for cand in cands if cand.samples),
        "total_sample_records": sum(len(cand.samples) for cands in pool.values() for cand in cands),
    }
    payload = {
        "run_log": str(args.run_log),
        "solutions": str(args.solutions),
        "results": results,
        "metadata_stats": stats,
    }
    _write_report(args.output_dir, payload)
    for row in results:
        print(
            f"{row['method']}: top1={row['top1_count']}/{row['items']} "
            f"top2={row['top2_count']}/{row['items']} "
            f"topmax={row['top_max_count']}/{row['items']} pix2={row['pixel_top2']:.4f}"
        )
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
