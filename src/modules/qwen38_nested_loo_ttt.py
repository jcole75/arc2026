"""Label-safe nested leave-one-demonstration-out planning for Qwen TTT.

This module contains no model or solution-file code.  It separates three
different objects which the first light-TTT prototype conflated:

* inner adaptation rows, built only from the non-held-out demonstrations;
* an outer validation query whose target is the held-out demonstration output;
* final adaptation rows built from every visible demonstration after an update
  budget has been selected from outer-fold performance.

The real ARC test outputs are neither accepted nor represented by these data
structures.  A later runner may use the selected budget to fit a task adapter
and then generate label-free test candidates.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from src.modules.arc_tools import GEOM_TRANSFORMS
from src.modules.qwen38_light_ttt_airv import (
    DEFAULT_VIEWS,
    Grid,
    InferenceRow,
    TttRow,
    direct_grid_prompt,
    normalize_grid,
)


@dataclass(frozen=True)
class NestedLooFold:
    """One outer LOO fold with adaptation data disjoint from its target."""

    task_id: str
    heldout_train_index: int
    adaptation_train_indices: tuple[int, ...]
    adaptation_rows: tuple[TttRow, ...]
    validation_rows: tuple[InferenceRow, ...]
    validation_targets: tuple[Grid, ...]


@dataclass(frozen=True)
class LooStepMetric:
    """Train-only validation evidence for one candidate optimizer budget."""

    updates: int
    exact_folds: int
    total_folds: int
    exact_tasks: int
    total_tasks: int
    pixel_accuracy: float
    mean_target_nll: float


def _views(values: Iterable[str]) -> tuple[str, ...]:
    result = tuple(values)
    if not result or len(result) != len(set(result)):
        raise ValueError("views must be a non-empty unique sequence")
    unknown = [value for value in result if value not in GEOM_TRANSFORMS]
    if unknown:
        raise ValueError(f"unknown views: {unknown}")
    return result


def _forward(grid: Grid, view: str) -> Grid:
    transform, _inverse = GEOM_TRANSFORMS[view]
    return transform(grid)


def _validated_pairs(task_id: str, task: Any) -> list[dict[str, Grid]]:
    if not isinstance(task, dict):
        raise ValueError(f"missing task {task_id}")
    tests = task.get("test")
    if not isinstance(tests, list) or not tests:
        raise ValueError(f"task {task_id} has no test inputs")
    for test_index, test in enumerate(tests):
        if not isinstance(test, dict) or set(test) != {"input"}:
            raise ValueError(
                f"task {task_id} test {test_index} must contain only a label-free input"
            )
        if normalize_grid(test["input"]) is None:
            raise ValueError(f"task {task_id} test {test_index} has an invalid input")
    raw_pairs = task.get("train")
    if not isinstance(raw_pairs, list) or len(raw_pairs) < 2:
        raise ValueError(f"task {task_id} needs at least two demonstrations")
    pairs: list[dict[str, Grid]] = []
    for pair_index, pair in enumerate(raw_pairs):
        if not isinstance(pair, dict):
            raise ValueError(f"task {task_id} train pair {pair_index} is invalid")
        input_grid = normalize_grid(pair.get("input"))
        output_grid = normalize_grid(pair.get("output"))
        if input_grid is None or output_grid is None:
            raise ValueError(f"task {task_id} train pair {pair_index} is invalid")
        pairs.append({"input": input_grid, "output": output_grid})
    return pairs


def _adaptation_rows(
    task_id: str,
    indexed_pairs: list[tuple[int, dict[str, Grid]]],
    views: tuple[str, ...],
) -> tuple[TttRow, ...]:
    """Build inner LOO rows, including a defined one-pair fallback.

    When an ARC task has only two demonstrations, an outer fold leaves one
    adaptation pair.  There is no inner LOO split in that case, so the sole
    visible pair becomes a direct supervised row with no examples in its
    prompt.  The outer held-out pair remains completely unseen and therefore
    still gives an honest update-budget validation signal.
    """

    rows: list[TttRow] = []
    for local_index, (original_index, query_pair) in enumerate(indexed_pairs):
        support = [pair for index, (_original, pair) in enumerate(indexed_pairs) if index != local_index]
        for view in views:
            transformed_support = [
                {
                    "input": _forward(pair["input"], view),
                    "output": _forward(pair["output"], view),
                }
                for pair in support
            ]
            rows.append(
                TttRow(
                    task_id=task_id,
                    heldout_train_index=original_index,
                    view=view,
                    prompt=direct_grid_prompt(
                        transformed_support,
                        _forward(query_pair["input"], view),
                    ),
                    target=_forward(query_pair["output"], view),
                )
            )
    return tuple(rows)


def build_nested_loo_folds(
    challenges: dict[str, Any],
    task_ids: Iterable[str],
    *,
    views: Iterable[str] = DEFAULT_VIEWS,
) -> list[NestedLooFold]:
    """Build outer folds without ever placing the held-out pair in adaptation."""

    view_order = _views(views)
    folds: list[NestedLooFold] = []
    for raw_task_id in task_ids:
        task_id = str(raw_task_id)
        pairs = _validated_pairs(task_id, challenges.get(task_id))
        for heldout_index, heldout in enumerate(pairs):
            indexed_remaining = [
                (index, pair) for index, pair in enumerate(pairs) if index != heldout_index
            ]
            validation_rows: list[InferenceRow] = []
            validation_targets: list[Grid] = []
            for view in view_order:
                transformed_support = [
                    {
                        "input": _forward(pair["input"], view),
                        "output": _forward(pair["output"], view),
                    }
                    for _index, pair in indexed_remaining
                ]
                validation_rows.append(
                    InferenceRow(
                        task_id=task_id,
                        test_index=heldout_index,
                        view=view,
                        prompt=direct_grid_prompt(
                            transformed_support,
                            _forward(heldout["input"], view),
                        ),
                    )
                )
                validation_targets.append(_forward(heldout["output"], view))
            folds.append(
                NestedLooFold(
                    task_id=task_id,
                    heldout_train_index=heldout_index,
                    adaptation_train_indices=tuple(index for index, _pair in indexed_remaining),
                    adaptation_rows=_adaptation_rows(task_id, indexed_remaining, view_order),
                    validation_rows=tuple(validation_rows),
                    validation_targets=tuple(validation_targets),
                )
            )
    return folds


def build_final_all_demo_rows(
    challenges: dict[str, Any],
    task_id: str,
    *,
    views: Iterable[str] = DEFAULT_VIEWS,
) -> tuple[TttRow, ...]:
    """Build the final refit pool after the budget is selected by outer LOO."""

    view_order = _views(views)
    pairs = _validated_pairs(task_id, challenges.get(task_id))
    return _adaptation_rows(task_id, list(enumerate(pairs)), view_order)


def choose_loo_update_budget(metrics: Iterable[LooStepMetric]) -> LooStepMetric:
    """Choose only from train-label evidence, preferring the cheaper exact tie."""

    rows = list(metrics)
    if not rows:
        raise ValueError("at least one LOO metric row is required")
    seen: set[int] = set()
    for row in rows:
        if row.updates < 0 or row.updates in seen:
            raise ValueError("update counts must be unique and non-negative")
        seen.add(row.updates)
        if not 0 <= row.exact_folds <= row.total_folds or row.total_folds <= 0:
            raise ValueError("invalid fold counts")
        if not 0 <= row.exact_tasks <= row.total_tasks or row.total_tasks <= 0:
            raise ValueError("invalid task counts")
        if not 0.0 <= row.pixel_accuracy <= 1.0:
            raise ValueError("pixel_accuracy must be in [0, 1]")
        if row.mean_target_nll < 0.0:
            raise ValueError("mean_target_nll must be non-negative")
    return max(
        rows,
        key=lambda row: (
            row.exact_tasks,
            row.exact_folds,
            row.pixel_accuracy,
            -row.mean_target_nll,
            -row.updates,
        ),
    )


def ttpo_rescue_is_admissible(
    *,
    loo_candidate_present: bool,
    ttpo_votes: int,
    total_views: int,
    loo_exact_folds: int,
    ttpo_exact_folds: int,
) -> bool:
    """Conservatively gate self-training after the supervised LOO path.

    TTPO may fill an unresolved task, but it may never overwrite an existing
    LOO candidate and may not regress any labeled outer fold.
    """

    if total_views < 4 or not 0 <= ttpo_votes <= total_views:
        raise ValueError("invalid TTPO vote counts")
    if loo_exact_folds < 0 or ttpo_exact_folds < 0:
        raise ValueError("fold counts must be non-negative")
    return (
        not loo_candidate_present
        and ttpo_votes * 4 >= total_views * 3
        and ttpo_exact_folds >= loo_exact_folds
    )
