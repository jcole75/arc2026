#!/usr/bin/env python3
"""Validate the submission-path consensus postprocessor on saved pools."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_qwen_codet5_slot2_selector import DEFAULT_QWEN_ROOT, _load_pool  # noqa: E402
from scripts.analyze_qwen_codet5_union import _rank  # noqa: E402
from scripts.posthoc_codet5_likelihood_rerank import _effective_votes, _solution_for_task_key  # noqa: E402
from src.modules.consensus_synthesis import synthesize_consensus_attempts  # noqa: E402
from src.modules.grid_utils import is_grid  # noqa: E402
from src.modules.scoring import rowwise_pixel_accuracy  # noqa: E402


DEFAULT_CODET5_CACHE = Path("reports/codet5_rerank_arc15_qwen50_emit128/candidate_table_cache.pkl")
DEFAULT_OUTPUT = Path("reports/consensus_submission_postprocessor_validation_qwen50")


def _samples(count: int) -> list[dict[str, Any]]:
    return [{} for _ in range(max(0, int(count)))]


def _prediction_items(candidates: list[Any]) -> list[dict[str, Any]]:
    """Convert saved union candidates into submission-handler-like predictions."""
    items: list[dict[str, Any]] = []
    qwen_ranked = _rank(candidates, "qwen_soft")
    codet5_ranked = _rank(candidates, "codet5_symbolic_vote")
    for cand in qwen_ranked:
        if cand.qwen is None:
            continue
        qwen_score = float(cand.features.get("qwen_rank_score", 0.0)) - 0.5 * float(
            cand.features.get("soft_fixed_color_count_ratio", 0.0)
        )
        items.append(
            {
                "final_decoded_grid": cand.grid,
                "candidate_metadata": {
                    "model_basename": "nvarc_qwen_saved_pool",
                    "selection_score": qwen_score,
                    "selection_algorithm": "qwen_soft",
                    "symbolic_rejected": bool(cand.features.get("symbolic_rejected", 0.0)),
                    "samples": _samples(getattr(cand.qwen, "votes", 1)),
                },
            }
        )
    for cand in codet5_ranked:
        if cand.codet5 is None:
            continue
        items.append(
            {
                "final_decoded_grid": cand.grid,
                "candidate_metadata": {
                    "model_basename": "codet5_saved_pool",
                    "selection_score": float(cand.features.get("codet5_rank_score", 0.0)),
                    "selection_algorithm": "codet5_symbolic_vote",
                    "symbolic_rejected": bool(cand.features.get("symbolic_rejected", 0.0)),
                    "samples": _samples(_effective_votes(cand.codet5)),
                },
            }
        )
    return items


def _evaluate(pool: dict[str, list[Any]], solutions: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    items = top1 = top2 = topmax = 0
    baseline_top1 = baseline_top2 = baseline_topmax = 0
    pix1_total = pix2_total = baseline_pix2_total = 0.0
    solved: list[str] = []
    baseline_solved: list[str] = []
    synthesized_sources: dict[str, int] = {}

    for task_key, candidates in pool.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        qwen_ranked = _rank(candidates, "qwen_soft")
        baseline_1 = qwen_ranked[0].grid if qwen_ranked else []
        baseline_2 = qwen_ranked[1].grid if len(qwen_ranked) > 1 else []
        predictions = _prediction_items(candidates)
        attempts, info = synthesize_consensus_attempts(predictions, settings)
        while len(attempts) < 2:
            attempts.append([])
        attempt_1, attempt_2 = attempts[:2]

        is_top1 = attempt_1 == correct
        is_top2 = is_top1 or attempt_2 == correct
        baseline_is_top1 = baseline_1 == correct
        baseline_is_top2 = baseline_is_top1 or baseline_2 == correct
        in_pool = any(cand.grid == correct for cand in candidates) or any(grid == correct for grid in attempts)
        baseline_in_pool = any(cand.grid == correct for cand in qwen_ranked)
        pix1 = rowwise_pixel_accuracy(attempt_1, correct) if is_grid(attempt_1) else 0.0
        pix2 = max(pix1, rowwise_pixel_accuracy(attempt_2, correct) if is_grid(attempt_2) else 0.0)
        baseline_pix1 = rowwise_pixel_accuracy(baseline_1, correct) if is_grid(baseline_1) else 0.0
        baseline_pix2 = max(
            baseline_pix1,
            rowwise_pixel_accuracy(baseline_2, correct) if is_grid(baseline_2) else 0.0,
        )

        items += 1
        top1 += int(is_top1)
        top2 += int(is_top2)
        topmax += int(in_pool)
        baseline_top1 += int(baseline_is_top1)
        baseline_top2 += int(baseline_is_top2)
        baseline_topmax += int(baseline_in_pool)
        pix1_total += pix1
        pix2_total += pix2
        baseline_pix2_total += baseline_pix2
        if is_top2:
            solved.append(task_key)
        if baseline_is_top2:
            baseline_solved.append(task_key)
        source = str(info.get("slot2_source") or "unknown")
        synthesized_sources[source] = synthesized_sources.get(source, 0) + 1

    return {
        "items": items,
        "baseline": {
            "top1_count": baseline_top1,
            "top2_count": baseline_top2,
            "top_max_count": baseline_topmax,
            "pixel_top2": baseline_pix2_total / items if items else 0.0,
            "top2_solved_keys": baseline_solved,
        },
        "consensus": {
            "top1_count": top1,
            "top2_count": top2,
            "top_max_count": topmax,
            "pixel_top1": pix1_total / items if items else 0.0,
            "pixel_top2": pix2_total / items if items else 0.0,
            "top2_solved_keys": solved,
            "slot2_sources": dict(sorted(synthesized_sources.items())),
        },
    }


def _write_report(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "consensus_submission_postprocessor_validation.json").write_text(json.dumps(payload, indent=2))
    baseline = payload["result"]["baseline"]
    consensus = payload["result"]["consensus"]
    baseline_solved = set(baseline["top2_solved_keys"])
    consensus_solved = set(consensus["top2_solved_keys"])
    lines = [
        "# Consensus Submission Postprocessor Validation",
        "",
        "This validates the production submission-path consensus function on a saved Qwen+CodeT5 candidate pool.",
        "",
        "| Method | Top1 | Top2 | Top-max | Pixel top2 |",
        "|---|---:|---:|---:|---:|",
        f"| Qwen soft baseline | {baseline['top1_count']}/{payload['result']['items']} | "
        f"{baseline['top2_count']}/{payload['result']['items']} | {baseline['top_max_count']}/{payload['result']['items']} | "
        f"{baseline['pixel_top2']:.4f} |",
        f"| Submission consensus | {consensus['top1_count']}/{payload['result']['items']} | "
        f"{consensus['top2_count']}/{payload['result']['items']} | {consensus['top_max_count']}/{payload['result']['items']} | "
        f"{consensus['pixel_top2']:.4f} |",
        "",
        f"- Gains: {', '.join(sorted(consensus_solved - baseline_solved)) or 'none'}.",
        f"- Losses: {', '.join(sorted(baseline_solved - consensus_solved)) or 'none'}.",
        f"- Slot2 sources: `{consensus['slot2_sources']}`.",
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-root", type=Path, default=DEFAULT_QWEN_ROOT)
    parser.add_argument("--codet5-cache", type=Path, default=DEFAULT_CODET5_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--symbolic-rules", default="zero_violation")
    args = parser.parse_args()

    settings = {
        "qwen_top_k": 4,
        "codet5_top_k": 16,
        "qwen_weight_mode": "rank",
        "codet5_weight_mode": "votes",
        "codet5_min_agreement": 0.90,
        "codet5_margin": -0.05,
        "min_group_size": 2,
    }
    pool, solutions = _load_pool(args.qwen_root, args.codet5_cache, args.symbolic_rules)
    payload = {
        "inputs": {
            "qwen_root": str(args.qwen_root),
            "codet5_cache": str(args.codet5_cache),
            "symbolic_rules": args.symbolic_rules,
        },
        "settings": settings,
        "result": _evaluate(pool, solutions, settings),
    }
    _write_report(args.output_dir, payload)
    baseline = payload["result"]["baseline"]
    consensus = payload["result"]["consensus"]
    print(
        f"baseline top2={baseline['top2_count']}/{payload['result']['items']} "
        f"pix2={baseline['pixel_top2']:.4f}"
    )
    print(
        f"consensus top2={consensus['top2_count']}/{payload['result']['items']} "
        f"pix2={consensus['pixel_top2']:.4f}"
    )
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
