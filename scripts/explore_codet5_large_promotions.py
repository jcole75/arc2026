#!/usr/bin/env python3
"""Explore top-max to top-2 promotions for the current CodeT5-large ARC2 pool."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_codet5_candidate_rerank import (
    _effective_votes,
    _filter_mask,
    _score_from_weights,
    _solution_for_task_key,
)
from src.modules.grid_utils import is_grid
from src.modules.scoring import rowwise_pixel_accuracy


def _grid_key(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _task_weight(solutions: dict[str, Any], task_key: str) -> float:
    task_id, _, suffix = task_key.rpartition("_")
    if not task_id or not suffix.isdigit():
        task_id = task_key
    outputs = solutions.get(task_id)
    if isinstance(outputs, list) and outputs:
        return 1.0 / len(outputs)
    return 1.0


def _evaluate(
    name: str,
    first_scores: np.ndarray,
    second_scores: np.ndarray,
    cache: dict[str, Any],
    *,
    second_mask: np.ndarray | None = None,
    base_top2: set[str] | None = None,
) -> dict[str, Any]:
    refs = cache["refs"]
    row_dicts = cache["row_dicts"]
    per_key_candidates = cache["per_key_candidates"]
    key_to_rows = cache["key_to_rows"]
    solutions = cache["solutions"]

    top1 = top2 = topmax = 0
    top1_points = top2_points = topmax_points = 0.0
    pixel1_total = pixel2_total = 0.0
    solved_top2: set[str] = set()
    topmax_keys: set[str] = set()
    selected: dict[str, list[int]] = {}

    for task_key, row_indices in key_to_rows.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        candidates = per_key_candidates[task_key]
        weight = _task_weight(solutions, task_key)

        first_order: list[tuple[float, int, int, int]] = []
        for row_idx in row_indices:
            ref = refs[row_idx]
            cand = candidates[ref.cand_index]
            first_order.append((float(first_scores[row_idx]), _effective_votes(cand), -cand.original_rank, row_idx))
        first_order.sort(reverse=True)
        if not first_order:
            continue

        first_row = first_order[0][3]
        first_cand = candidates[refs[first_row].cand_index]
        first_key = _grid_key(first_cand.grid)
        second_order: list[tuple[float, int, int, int]] = []
        for row_idx in row_indices:
            if row_idx == first_row:
                continue
            if second_mask is not None and not bool(second_mask[row_idx]):
                continue
            ref = refs[row_idx]
            cand = candidates[ref.cand_index]
            if _grid_key(cand.grid) == first_key:
                continue
            second_order.append((float(second_scores[row_idx]), _effective_votes(cand), -cand.original_rank, row_idx))
        if not second_order:
            for _score, _votes, _rank, row_idx in first_order[1:]:
                ref = refs[row_idx]
                cand = candidates[ref.cand_index]
                if _grid_key(cand.grid) != first_key:
                    second_order.append((float(second_scores[row_idx]), _effective_votes(cand), -cand.original_rank, row_idx))
                    break
        second_order.sort(reverse=True)

        selected_rows = [first_row]
        if second_order:
            selected_rows.append(second_order[0][3])
        selected[task_key] = selected_rows

        first_grid = first_cand.grid
        second_grid = candidates[refs[selected_rows[1]].cand_index].grid if len(selected_rows) > 1 else []
        match1 = first_grid == correct
        match2 = match1 or second_grid == correct
        in_pool = any(cand.grid == correct for cand in candidates)
        if match1:
            top1 += 1
            top1_points += weight
        if match2:
            top2 += 1
            top2_points += weight
            solved_top2.add(task_key)
        if in_pool:
            topmax += 1
            topmax_points += weight
            topmax_keys.add(task_key)
        pix1 = rowwise_pixel_accuracy(first_grid, correct) if is_grid(first_grid) else 0.0
        pix2 = max(pix1, rowwise_pixel_accuracy(second_grid, correct) if is_grid(second_grid) else 0.0)
        pixel1_total += pix1
        pixel2_total += pix2

    items = len(key_to_rows) or 1
    gains: list[str] = []
    losses: list[str] = []
    if base_top2 is not None:
        gains = sorted(solved_top2 - base_top2)
        losses = sorted(base_top2 - solved_top2)
    return {
        "name": name,
        "items": len(key_to_rows),
        "top1_items": top1,
        "top2_items": top2,
        "topmax_items": topmax,
        "top1_points": top1_points,
        "top2_points": top2_points,
        "topmax_points": topmax_points,
        "pixel_top1": pixel1_total / items,
        "pixel_top2": pixel2_total / items,
        "top2_solved": sorted(solved_top2),
        "topmax_solved": sorted(topmax_keys),
        "gains_vs_base": gains,
        "losses_vs_base": losses,
        "selected": selected,
    }


def _strip(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in {"top2_solved", "topmax_solved", "selected"}}


def _vote_rank_array(cache: dict[str, Any]) -> np.ndarray:
    refs = cache["refs"]
    per_key_candidates = cache["per_key_candidates"]
    key_to_rows = cache["key_to_rows"]
    ranks = np.zeros(len(refs), dtype=np.int32)
    for task_key, row_indices in key_to_rows.items():
        candidates = per_key_candidates[task_key]
        ordered = sorted(
            row_indices,
            key=lambda row_idx: (
                -_effective_votes(candidates[refs[row_idx].cand_index]),
                candidates[refs[row_idx].cand_index].original_rank,
            ),
        )
        for rank, row_idx in enumerate(ordered, start=1):
            ranks[row_idx] = rank
    return ranks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=Path("reports/codet5_large_arc2eval_current_rerank_20260602/candidate_table_cache.pkl"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/codet5_large_arc2eval_promotion_search_20260602"))
    args = parser.parse_args()

    with args.cache_path.open("rb") as f:
        cache = pickle.load(f)

    row_dicts: list[dict[str, float]] = cache["row_dicts"]
    vote_ranks = _vote_rank_array(cache)
    vote_scores = _score_from_weights(row_dicts, {"vote_rank_pct": -1.0})
    hand02_scores = _score_from_weights(
        row_dicts,
        {"vote_rank_pct": 1.0, "kgmon_rank_pct": -1.0, "soft_penalty_pct": -0.25},
    )
    shape_scores = _score_from_weights(
        row_dicts,
        {"vote_rank_pct": -1.0, "shape_color_vote_share": 0.75, "topk_same_shape_weighted_sim": 0.5},
    )
    prior_shape_scores = _score_from_weights(
        row_dicts,
        {"vote_rank_pct": -1.0, "shape_color_vote_share": 1.0, "color_prior_pct": -0.25, "size_prior_pct": -0.25},
    )

    vote = _evaluate("vote", vote_scores, vote_scores, cache)
    hand02 = _evaluate("hand02_full", hand02_scores, hand02_scores, cache, base_top2=set(vote["top2_solved"]))

    score_bank = {
        "vote": vote_scores,
        "hand02": hand02_scores,
        "shape": shape_scores,
        "prior_shape": prior_shape_scores,
    }
    masks: dict[str, np.ndarray | None] = {
        "none": None,
        "symbolic": _filter_mask(row_dicts, "symbolic"),
        "strict": _filter_mask(row_dicts, "strict"),
    }
    for max_rank in (2, 3, 4, 5, 8, 13, 20, 50):
        masks[f"rank_lte_{max_rank}"] = vote_ranks <= max_rank
    for min_votes in (1, 2, 3, 4):
        masks[f"votes_gte_{min_votes}"] = np.asarray(
            [row.get("log_votes", 0.0) >= np.log1p(min_votes) - 1e-8 for row in row_dicts],
            dtype=bool,
        )
    for min_shape_color in (0.8, 0.9, 0.97, 1.0):
        masks[f"shape_color_gte_{min_shape_color:g}".replace(".", "p")] = np.asarray(
            [row.get("shape_color_vote_share", 0.0) >= min_shape_color for row in row_dicts],
            dtype=bool,
        )
    for min_sim in (0.90, 0.95, 0.97):
        masks[f"topk_sim_gte_{min_sim:g}".replace(".", "p")] = np.asarray(
            [row.get("topk_weighted_sim", 0.0) >= min_sim for row in row_dicts],
            dtype=bool,
        )

    rows: list[dict[str, Any]] = [vote, hand02]
    for first_name, second_name, mask_name in product(score_bank, score_bank, masks):
        rows.append(
            _evaluate(
                f"slot2_first={first_name}_second={second_name}_mask={mask_name}",
                score_bank[first_name],
                score_bank[second_name],
                cache,
                second_mask=masks[mask_name],
                base_top2=set(vote["top2_solved"]),
            )
        )

    # In-sample oracle diagnostics for the remaining gap: nearest score ranks of correct candidates.
    refs = cache["refs"]
    per_key_candidates = cache["per_key_candidates"]
    key_to_rows = cache["key_to_rows"]
    solutions = cache["solutions"]
    oracle_gap: list[dict[str, Any]] = []
    for task_key in sorted(set(vote["topmax_solved"]) - set(vote["top2_solved"])):
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        candidates = per_key_candidates[task_key]
        correct_rows = [
            row_idx
            for row_idx in key_to_rows[task_key]
            if candidates[refs[row_idx].cand_index].grid == correct
        ]
        if not correct_rows:
            continue
        row_idx = correct_rows[0]
        cand = candidates[refs[row_idx].cand_index]
        features = row_dicts[row_idx]
        oracle_gap.append(
            {
                "task_key": task_key,
                "vote_rank": int(vote_ranks[row_idx]),
                "votes": _effective_votes(cand),
                "original_rank": cand.original_rank,
                "shape_color_vote_share": features.get("shape_color_vote_share"),
                "topk_weighted_sim": features.get("topk_weighted_sim"),
                "soft_penalty": features.get("soft_penalty"),
                "shape_prior": features.get("shape_prior"),
            }
        )

    rows_sorted = sorted(rows, key=lambda row: (row["top2_items"], row["top1_items"], -len(row.get("losses_vs_base", [])), row["pixel_top2"]), reverse=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "baseline": _strip(vote),
        "hand02": _strip(hand02),
        "best": [_strip(row) for row in rows_sorted[:30]],
        "oracle_gap": oracle_gap,
    }
    (args.output_dir / "promotion_search.json").write_text(json.dumps(payload, indent=2))

    lines = [
        "# CodeT5-Large ARC2 Promotion Search",
        "",
        f"Baseline vote: {vote['top1_items']}/{vote['items']} top1, {vote['top2_items']}/{vote['items']} top2, {vote['topmax_items']}/{vote['items']} top-max.",
        f"Hand02 full rerank: {hand02['top1_items']}/{hand02['items']} top1, {hand02['top2_items']}/{hand02['items']} top2.",
        "",
        "## Best Policies",
        "",
        "| Policy | Top1 | Top2 | Top-max | Pixel@2 | Gains | Losses |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows_sorted[:20]:
        lines.append(
            f"| {row['name']} | {row['top1_items']}/{row['items']} | {row['top2_items']}/{row['items']} | "
            f"{row['topmax_items']}/{row['items']} | {row['pixel_top2']:.4f} | "
            f"{len(row.get('gains_vs_base', []))} | {len(row.get('losses_vs_base', []))} |"
        )
    lines.extend(["", "## Vote Top-Max Gap", ""])
    for row in oracle_gap:
        lines.append(
            f"- `{row['task_key']}`: vote rank `{row['vote_rank']}`, original rank `{row['original_rank']}`, votes `{row['votes']}`, "
            f"shape_color `{row['shape_color_vote_share']:.3f}`, sim `{row['topk_weighted_sim']:.3f}`"
        )
    lines.append("")
    (args.output_dir / "summary.md").write_text("\n".join(lines))
    for row in rows_sorted[:10]:
        print(row["name"], row["top1_items"], row["top2_items"], "gains", len(row.get("gains_vs_base", [])), "losses", len(row.get("losses_vs_base", [])))
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
