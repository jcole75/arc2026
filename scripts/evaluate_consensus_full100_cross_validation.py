#!/usr/bin/env python3
"""Cross-validate consensus synthesis on the saved ARC 1.5 hard100 CodeT5 pool."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_qwen_codet5_union import _load_codet5_pool  # noqa: E402
from scripts.posthoc_codet5_likelihood_rerank import _effective_votes, _ranked, _solution_for_task_key  # noqa: E402
from src.modules.consensus_synthesis import synthesize_consensus_attempts  # noqa: E402
from src.modules.grid_utils import is_grid  # noqa: E402
from src.modules.scoring import rowwise_pixel_accuracy  # noqa: E402


DEFAULT_CODET5_CACHE = Path("reports/codet5_rerank_hard100/candidate_table_cache.pkl")
DEFAULT_OUTPUT = Path("reports/consensus_full100_cross_validation")


def _samples(count: int) -> list[dict[str, Any]]:
    return [{} for _ in range(max(0, int(count)))]


def _prediction_items(candidates: list[Any]) -> list[dict[str, Any]]:
    ranked = _ranked(candidates, "vote", symbolic=True)
    denom = max(1, len(ranked) - 1)
    items: list[dict[str, Any]] = []
    for idx, cand in enumerate(ranked):
        rank_score = 1.0 - (idx / denom)
        items.append(
            {
                "final_decoded_grid": cand.grid,
                "candidate_metadata": {
                    "model_basename": "codet5_saved_pool",
                    "selection_score": rank_score,
                    "selection_algorithm": "codet5_symbolic_vote",
                    "symbolic_rejected": bool(cand.rejected_by),
                    "samples": _samples(_effective_votes(cand)),
                },
            }
        )
    return items


def _pixel2(attempt_1: Any, attempt_2: Any, correct: list[list[int]]) -> float:
    pix1 = rowwise_pixel_accuracy(attempt_1, correct) if is_grid(attempt_1) else 0.0
    pix2 = rowwise_pixel_accuracy(attempt_2, correct) if is_grid(attempt_2) else 0.0
    return max(pix1, pix2)


def _evaluate(
    per_key_candidates: dict[str, list[Any]],
    solutions: dict[str, Any],
    settings: dict[str, Any],
) -> dict[str, Any]:
    items = 0
    baseline_top1 = baseline_top2 = baseline_topmax = 0
    consensus_top1 = consensus_top2 = consensus_topmax = 0
    baseline_pix2_total = consensus_pix2_total = 0.0
    baseline_solved: list[str] = []
    consensus_solved: list[str] = []
    baseline_topmax_keys: list[str] = []
    consensus_topmax_keys: list[str] = []
    synthesized_exact_keys: list[str] = []
    slot2_sources: dict[str, int] = {}
    task_rows: dict[str, dict[str, Any]] = {}

    for task_key in sorted(per_key_candidates, key=lambda key: int(key.split("_")[1])):
        candidates = per_key_candidates[task_key]
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue

        baseline_ranked = _ranked(candidates, "vote", symbolic=True)
        baseline_1 = baseline_ranked[0].grid if baseline_ranked else []
        baseline_2 = baseline_ranked[1].grid if len(baseline_ranked) > 1 else []
        baseline_in_pool = any(cand.grid == correct for cand in baseline_ranked)

        attempts, info = synthesize_consensus_attempts(_prediction_items(candidates), settings)
        while len(attempts) < 2:
            attempts.append([])
        attempt_1, attempt_2 = attempts[:2]
        consensus_grids = attempts[:2]
        consensus_in_pool = baseline_in_pool or any(grid == correct for grid in consensus_grids)

        baseline_is_top1 = baseline_1 == correct
        baseline_is_top2 = baseline_is_top1 or baseline_2 == correct
        consensus_is_top1 = attempt_1 == correct
        consensus_is_top2 = consensus_is_top1 or attempt_2 == correct

        items += 1
        baseline_top1 += int(baseline_is_top1)
        baseline_top2 += int(baseline_is_top2)
        baseline_topmax += int(baseline_in_pool)
        consensus_top1 += int(consensus_is_top1)
        consensus_top2 += int(consensus_is_top2)
        consensus_topmax += int(consensus_in_pool)
        baseline_pix2_total += _pixel2(baseline_1, baseline_2, correct)
        consensus_pix2_total += _pixel2(attempt_1, attempt_2, correct)

        if baseline_is_top2:
            baseline_solved.append(task_key)
        if consensus_is_top2:
            consensus_solved.append(task_key)
        if baseline_in_pool:
            baseline_topmax_keys.append(task_key)
        if consensus_in_pool:
            consensus_topmax_keys.append(task_key)
        if not baseline_in_pool and any(grid == correct for grid in consensus_grids):
            synthesized_exact_keys.append(task_key)
        source = str(info.get("slot2_source") or "unknown")
        slot2_sources[source] = slot2_sources.get(source, 0) + 1
        task_rows[task_key] = {
            "baseline_top1": bool(baseline_is_top1),
            "baseline_top2": bool(baseline_is_top2),
            "consensus_top1": bool(consensus_is_top1),
            "consensus_top2": bool(consensus_is_top2),
            "baseline_topmax": bool(baseline_in_pool),
            "consensus_topmax": bool(consensus_in_pool),
            "slot2_source": source,
            "qwen_consensus_agreement": info.get("qwen_consensus_agreement"),
            "codet5_consensus_agreement": info.get("codet5_consensus_agreement"),
        }

    return {
        "items": items,
        "baseline": {
            "name": "codet5_symbolic_vote",
            "top1_count": baseline_top1,
            "top2_count": baseline_top2,
            "top_max_count": baseline_topmax,
            "pixel_top2": baseline_pix2_total / items if items else 0.0,
            "top2_solved_keys": baseline_solved,
            "topmax_solved_keys": baseline_topmax_keys,
        },
        "consensus": {
            "name": "production_consensus_synthesis",
            "top1_count": consensus_top1,
            "top2_count": consensus_top2,
            "top_max_count": consensus_topmax,
            "pixel_top2": consensus_pix2_total / items if items else 0.0,
            "top2_solved_keys": consensus_solved,
            "topmax_solved_keys": consensus_topmax_keys,
            "synthesized_exact_new_keys": synthesized_exact_keys,
            "slot2_sources": dict(sorted(slot2_sources.items())),
        },
        "tasks": task_rows,
    }


def _write_report(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "consensus_full100_cross_validation.json").write_text(json.dumps(payload, indent=2))
    result = payload["result"]
    baseline = result["baseline"]
    consensus = result["consensus"]
    baseline_solved = set(baseline["top2_solved_keys"])
    consensus_solved = set(consensus["top2_solved_keys"])
    baseline_topmax = set(baseline["topmax_solved_keys"])
    consensus_topmax = set(consensus["topmax_solved_keys"])
    gains = sorted(consensus_solved - baseline_solved)
    losses = sorted(baseline_solved - consensus_solved)
    topmax_gains = sorted(consensus_topmax - baseline_topmax)
    delta = consensus["top2_count"] - baseline["top2_count"]
    if delta >= 0 and not losses:
        interpretation = (
            f"- This validates as a CodeT5-only postprocessor on hard100: exact top2 improves by {delta} "
            "with no losses."
        )
    else:
        interpretation = (
            f"- This does not validate as a CodeT5-only postprocessor on hard100: exact top2 changes by {delta} "
            f"with {len(losses)} losses."
        )

    lines = [
        "# Consensus Full100 Cross-Validation",
        "",
        "This replays the production consensus-synthesis postprocessor on the saved ARC 1.5 hard100 CodeT5 candidate cache. No GPU generation was run.",
        "",
        "| Method | Top1 | Top2 | Top-max | Pixel top2 |",
        "|---|---:|---:|---:|---:|",
        f"| CodeT5 symbolic vote baseline | {baseline['top1_count']}/{result['items']} | "
        f"{baseline['top2_count']}/{result['items']} | {baseline['top_max_count']}/{result['items']} | "
        f"{baseline['pixel_top2']:.4f} |",
        f"| Consensus synthesis | {consensus['top1_count']}/{result['items']} | "
        f"{consensus['top2_count']}/{result['items']} | {consensus['top_max_count']}/{result['items']} | "
        f"{consensus['pixel_top2']:.4f} |",
        "",
        f"- Top2 gains: {', '.join(gains) or 'none'}.",
        f"- Top2 losses: {', '.join(losses) or 'none'}.",
        f"- Top-max gains from synthesized grids: {', '.join(topmax_gains) or 'none'}.",
        f"- Slot2 sources: `{consensus['slot2_sources']}`.",
        "",
        "## Interpretation",
        "",
        interpretation,
        "- The source-specific consensus helper only uses a Qwen consensus branch when explicit Qwen candidates are present; this CodeT5-only replay therefore uses CodeT5 consensus plus fallback ranking.",
        "- Full-100 validation of the exact Qwen+CodeT5 setting still needs a full-100 Qwen candidate pool; the saved Qwen runs currently cover at most 50 ARC 1.5 hard tasks.",
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codet5-cache", type=Path, default=DEFAULT_CODET5_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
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
    per_key_candidates, solutions = _load_codet5_pool(args.codet5_cache)
    payload = {
        "inputs": {"codet5_cache": str(args.codet5_cache)},
        "settings": settings,
        "result": _evaluate(per_key_candidates, solutions, settings),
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
