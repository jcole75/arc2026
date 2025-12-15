"""Vote-based pixel refinement utilities.

Provides a lightweight second-stage refinement that swaps risky pixels
from the top-voted color to the runner-up based purely on vote statistics
(no ground truth at inference time).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, List, Sequence, Tuple

import pandas as pd


@dataclass
class PixelStats:
    top_color: Any
    second_color: Any
    top_votes: int
    second_votes: int
    top_share: float
    second_share: float
    vote_margin: float
    total_votes: int


def build_vote_counters(predictions: Sequence[Sequence[Sequence[Any]]]) -> list[list[Counter]]:
    """Aggregate per-pixel vote counts from a list of predicted grids."""
    if not predictions:
        return []
    rows = len(predictions[0])
    cols = len(predictions[0][0]) if rows else 0
    counters: list[list[Counter]] = [[Counter() for _ in range(cols)] for _ in range(rows)]
    for grid in predictions:
        if len(grid) != rows:
            continue
        for r, row in enumerate(grid):
            if len(row) != cols:
                break
            for c, val in enumerate(row):
                counters[r][c][val] += 1
    return counters


def counter_stats(counter: Counter) -> PixelStats:
    """Compute top/runner stats for a pixel Counter."""
    if not counter:
        return PixelStats(
            top_color=None,
            second_color=None,
            top_votes=0,
            second_votes=0,
            top_share=0.0,
            second_share=0.0,
            vote_margin=0.0,
            total_votes=0,
        )
    most_common = counter.most_common()
    top_color, top_votes = most_common[0]
    second_color, second_votes = (most_common[1] if len(most_common) > 1 else (None, 0))
    total = max(1, sum(counter.values()))
    top_share = top_votes / total
    second_share = second_votes / total
    return PixelStats(
        top_color=top_color,
        second_color=second_color,
        top_votes=top_votes,
        second_votes=second_votes,
        top_share=top_share,
        second_share=second_share,
        vote_margin=top_share - second_share,
        total_votes=total,
    )


def _risk_score(stats: PixelStats) -> float:
    """Heuristic risk score: higher when votes are diffuse or margin is small."""
    if stats.second_votes == 0:
        return 0.0
    return max(0.0, 0.8 - stats.top_share) + max(0.0, 0.3 - stats.vote_margin)


def refine_with_runner_up(
    counters: list[list[Counter]],
    max_swap_ratio: float = 0.03,
    high_risk_margin: float = 0.04,
    high_risk_share: float = 0.42,
    close_runner_margin: float = 0.03,
    close_runner_second_share: float = 0.4,
) -> tuple[list[list[Any]], list[list[Any]], dict]:
    """Create base (top-vote) and refined (selective runner-up) grids.

    Returns (base_grid, refined_grid, info).
    """
    if not counters or not counters[0]:
        return [], [], {"swaps": 0}
    rows, n_cols = len(counters), len(counters[0])
    base_grid: list[list[Any]] = [[None for _ in range(n_cols)] for _ in range(rows)]
    refined_grid: list[list[Any]] = [[None for _ in range(n_cols)] for _ in range(rows)]

    candidates: List[tuple[float, Tuple[int, int], PixelStats]] = []

    for r in range(rows):
        for c in range(n_cols):
            stats = counter_stats(counters[r][c])
            base_grid[r][c] = stats.top_color
            refined_grid[r][c] = stats.top_color
            risk = _risk_score(stats)

            # Identify swap candidates when votes are very diffuse
            if stats.second_votes > 0 and stats.top_share < high_risk_share and stats.vote_margin < high_risk_margin:
                candidates.append((risk, (r, c), stats))

    # Apply swaps to highest-risk pixels, capped by ratio
    max_swaps = int(max_swap_ratio * rows * n_cols)
    candidates.sort(key=lambda x: -x[0])
    swaps = 0
    for risk, (r, c), stats in candidates:
        if swaps >= max_swaps or risk <= 0:
            break
        # Guardrail: require runner-up to be reasonably close
        close_runner = stats.vote_margin <= close_runner_margin and stats.second_share >= close_runner_second_share
        if stats.second_votes < 1 or not close_runner:
            continue
        refined_grid[r][c] = stats.second_color
        swaps += 1

    total_cells = rows * n_cols
    info = {"swaps": swaps, "total": total_cells, "swap_ratio": swaps / float(total_cells or 1)}
    return base_grid, refined_grid, info


def counters_from_diff_map(diff_map: Sequence[Sequence[dict]]) -> list[list[Counter]]:
    """Rebuild per-pixel vote counters from diff_map entries (correct_votes + variants)."""
    counters: list[list[Counter]] = []
    for row in diff_map:
        counter_row: list[Counter] = []
        for cell in row:
            ctr = Counter()
            correct_votes = cell.get("correct_votes") or 0
            color = cell.get("color")
            if correct_votes:
                ctr[color] += int(correct_votes)
            for v in cell.get("variants") or []:
                votes = int(v.get("votes") or 0)
                ctr[v.get("color")] += votes
            counter_row.append(ctr)
        counters.append(counter_row)
    return counters


def stats_to_features(stats: PixelStats) -> list[float]:
    """Feature vector for risk models."""
    return [
        stats.top_share,
        stats.second_share,
        stats.vote_margin,
        stats.top_votes,
        stats.second_votes,
        stats.total_votes,
    ]


def refine_with_model(
    counters: list[list[Counter]],
    model,
    threshold: float,
    max_swap_ratio: float = 0.05,
    min_second_share: float = 0.25,
    feature_cols: list[str] | None = None,
) -> tuple[list[list[Any]], list[list[Any]], dict]:
    """Refine using a trained model that scores risk of top prediction being wrong."""
    if not counters or not counters[0]:
        return [], [], {"swaps": 0}
    rows, n_cols = len(counters), len(counters[0])
    base_grid: list[list[Any]] = [[None for _ in range(n_cols)] for _ in range(rows)]
    refined_grid: list[list[Any]] = [[None for _ in range(n_cols)] for _ in range(rows)]

    candidates: list[tuple[float, tuple[int, int], PixelStats]] = []

    for r in range(rows):
        for c in range(n_cols):
            stats = counter_stats(counters[r][c])
            base_grid[r][c] = stats.top_color
            refined_grid[r][c] = stats.top_color
            if stats.second_votes <= 0:
                continue
            feats = stats_to_features(stats)
            feat_names = feature_cols or getattr(model, "feature_names_in_", None)
            if feat_names is not None:
                prob_wrong = float(model.predict_proba(pd.DataFrame([feats], columns=feat_names))[0][1])
            else:
                prob_wrong = float(model.predict_proba([feats])[0][1])
            if prob_wrong >= threshold and stats.second_share >= min_second_share:
                candidates.append((prob_wrong, (r, c), stats))

    max_swaps = int(max_swap_ratio * rows * n_cols)
    candidates.sort(key=lambda x: -x[0])
    swaps = 0
    for prob, (r, c), stats in candidates:
        if swaps >= max_swaps:
            break
        refined_grid[r][c] = stats.second_color
        swaps += 1

    total_cells = rows * n_cols
    info = {"swaps": swaps, "total": total_cells, "swap_ratio": swaps / float(total_cells or 1)}
    return base_grid, refined_grid, info
