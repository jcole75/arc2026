"""Label-safe data and voting primitives for a light Qwen3.8 TTT/AIRV gate.

The module deliberately has no solution-file input. Test-time training examples
come only from leave-one-out views of a task's visible training pairs. Inference
records contain transformed test inputs but never test outputs. A separate
offline scorer is responsible for loading hidden evaluation labels.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
import json
from typing import Any

from src.modules.arc_tools import GEOM_TRANSFORMS


Grid = list[list[int]]
DEFAULT_VIEWS = ("identity", "rot90", "rot180", "rot270")


@dataclass(frozen=True)
class TttRow:
    task_id: str
    heldout_train_index: int
    view: str
    prompt: str
    target: Grid


@dataclass(frozen=True)
class InferenceRow:
    task_id: str
    test_index: int
    view: str
    prompt: str


def normalize_grid(value: Any) -> Grid | None:
    if not isinstance(value, list) or not value or len(value) > 30:
        return None
    width: int | None = None
    rows: Grid = []
    for raw_row in value:
        if not isinstance(raw_row, list) or not raw_row or len(raw_row) > 30:
            return None
        if width is None:
            width = len(raw_row)
        elif len(raw_row) != width:
            return None
        row: list[int] = []
        for cell in raw_row:
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                return None
            row.append(int(cell))
        rows.append(row)
    return rows


def grid_key(grid: Grid) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(row) for row in grid)


def _shape(grid: Grid) -> tuple[int, int]:
    return len(grid), len(grid[0])


def _compact_grid(grid: Grid) -> str:
    return "\n".join("".join(str(cell) for cell in row) for row in grid)


def direct_grid_prompt(train_pairs: list[dict[str, Grid]], query: Grid) -> str:
    parts = [
        "Infer one transformation shared by every training pair.",
        "Return only the final query output as a JSON 2D integer array.",
        "Training examples:",
    ]
    for index, pair in enumerate(train_pairs, start=1):
        input_grid = normalize_grid(pair.get("input"))
        output_grid = normalize_grid(pair.get("output"))
        if input_grid is None or output_grid is None:
            raise ValueError(f"invalid training pair {index - 1}")
        in_rows, in_cols = _shape(input_grid)
        out_rows, out_cols = _shape(output_grid)
        parts.extend(
            [
                f"Example {index} input (shape {in_rows}x{in_cols}):",
                _compact_grid(input_grid),
                f"Example {index} output (shape {out_rows}x{out_cols}):",
                _compact_grid(output_grid),
            ]
        )
    query_grid = normalize_grid(query)
    if query_grid is None:
        raise ValueError("invalid query grid")
    rows, cols = _shape(query_grid)
    parts.extend(
        [
            f"Query input (shape {rows}x{cols}):",
            _compact_grid(query_grid),
            "Query output:",
        ]
    )
    return "\n".join(parts)


def _check_views(views: Iterable[str]) -> tuple[str, ...]:
    values = tuple(views)
    if not values or len(values) != len(set(values)):
        raise ValueError("views must be a non-empty unique sequence")
    unknown = [view for view in values if view not in GEOM_TRANSFORMS]
    if unknown:
        raise ValueError(f"unknown AIRV views: {unknown}")
    return values


def _forward(grid: Grid, view: str) -> Grid:
    forward, _inverse = GEOM_TRANSFORMS[view]
    return forward(grid)


def inverse_grid(grid: Any, view: str) -> Grid | None:
    normalized = normalize_grid(grid)
    if normalized is None or view not in GEOM_TRANSFORMS:
        return None
    _forward_transform, inverse = GEOM_TRANSFORMS[view]
    return inverse(normalized)


def build_leave_one_out_ttt_rows(
    challenges: dict[str, Any],
    task_ids: Iterable[str],
    *,
    views: Iterable[str] = DEFAULT_VIEWS,
) -> list[TttRow]:
    """Build training-only TTT rows without accepting any solution object."""
    view_order = _check_views(views)
    rows: list[TttRow] = []
    for task_id in task_ids:
        task = challenges.get(task_id)
        if not isinstance(task, dict):
            raise ValueError(f"missing task {task_id}")
        raw_pairs = task.get("train")
        if not isinstance(raw_pairs, list) or len(raw_pairs) < 2:
            raise ValueError(f"task {task_id} needs at least two training pairs")
        pairs: list[dict[str, Grid]] = []
        for pair_index, pair in enumerate(raw_pairs):
            if not isinstance(pair, dict):
                raise ValueError(f"task {task_id} training pair {pair_index} is invalid")
            input_grid = normalize_grid(pair.get("input"))
            output_grid = normalize_grid(pair.get("output"))
            if input_grid is None or output_grid is None:
                raise ValueError(f"task {task_id} training pair {pair_index} is invalid")
            pairs.append({"input": input_grid, "output": output_grid})
        for heldout_index, heldout in enumerate(pairs):
            support = [pair for index, pair in enumerate(pairs) if index != heldout_index]
            for view in view_order:
                transformed_support = [
                    {"input": _forward(pair["input"], view), "output": _forward(pair["output"], view)}
                    for pair in support
                ]
                query = _forward(heldout["input"], view)
                target = _forward(heldout["output"], view)
                rows.append(
                    TttRow(
                        task_id=str(task_id),
                        heldout_train_index=heldout_index,
                        view=view,
                        prompt=direct_grid_prompt(transformed_support, query),
                        target=target,
                    )
                )
    return rows


def build_inference_rows(
    challenges: dict[str, Any],
    task_ids: Iterable[str],
    *,
    views: Iterable[str] = DEFAULT_VIEWS,
) -> list[InferenceRow]:
    """Build challenges-only inference rows; returned objects have no target."""
    view_order = _check_views(views)
    rows: list[InferenceRow] = []
    for task_id in task_ids:
        task = challenges.get(task_id)
        if not isinstance(task, dict):
            raise ValueError(f"missing task {task_id}")
        raw_pairs = task.get("train")
        raw_tests = task.get("test")
        if not isinstance(raw_pairs, list) or not isinstance(raw_tests, list) or not raw_tests:
            raise ValueError(f"task {task_id} has invalid train/test data")
        pairs: list[dict[str, Grid]] = []
        for pair_index, pair in enumerate(raw_pairs):
            if not isinstance(pair, dict):
                raise ValueError(f"task {task_id} training pair {pair_index} is invalid")
            input_grid = normalize_grid(pair.get("input"))
            output_grid = normalize_grid(pair.get("output"))
            if input_grid is None or output_grid is None:
                raise ValueError(f"task {task_id} training pair {pair_index} is invalid")
            pairs.append({"input": input_grid, "output": output_grid})
        for test_index, test in enumerate(raw_tests):
            if not isinstance(test, dict):
                raise ValueError(f"task {task_id} test row {test_index} is invalid")
            query = normalize_grid(test.get("input"))
            if query is None:
                raise ValueError(f"task {task_id} test input {test_index} is invalid")
            for view in view_order:
                transformed_pairs = [
                    {"input": _forward(pair["input"], view), "output": _forward(pair["output"], view)}
                    for pair in pairs
                ]
                rows.append(
                    InferenceRow(
                        task_id=str(task_id),
                        test_index=test_index,
                        view=view,
                        prompt=direct_grid_prompt(transformed_pairs, _forward(query, view)),
                    )
                )
    return rows


def _index_canonical_predictions(
    records: Iterable[dict[str, Any]],
    task_set: set[str],
    view_order: tuple[str, ...],
) -> dict[tuple[str, str, int], Grid]:
    order = {view: index for index, view in enumerate(view_order)}
    indexed: dict[tuple[str, str, int], Grid] = {}
    duplicates: set[tuple[str, str, int]] = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        task_id = str(record.get("task_id"))
        view = str(record.get("view"))
        test_index = record.get("test_index")
        if task_id not in task_set or view not in order:
            continue
        if isinstance(test_index, bool) or not isinstance(test_index, int):
            continue
        canonical = inverse_grid(record.get("prediction"), view)
        if canonical is None:
            continue
        key = (task_id, view, test_index)
        if key in indexed:
            duplicates.add(key)
            continue
        indexed[key] = canonical
    for key in duplicates:
        indexed.pop(key, None)
    return indexed


def _canonical_test_inputs(task_id: str, task: Any) -> list[Grid]:
    if not isinstance(task, dict):
        raise ValueError(f"missing task {task_id}")
    tests = task.get("test")
    if not isinstance(tests, list) or not tests:
        raise ValueError(f"task {task_id} has no test inputs")
    canonical_inputs: list[Grid] = []
    for test in tests:
        value = normalize_grid(test.get("input") if isinstance(test, dict) else None)
        if value is None:
            raise ValueError(f"task {task_id} has an invalid test input")
        canonical_inputs.append(value)
    return canonical_inputs


def _task_bundles(
    task_id: str,
    view_order: tuple[str, ...],
    indexed: dict[tuple[str, str, int], Grid],
    canonical_inputs: list[Grid],
) -> dict[tuple[tuple[tuple[int, ...], ...], ...], list[str]]:
    bundles: dict[tuple[tuple[tuple[int, ...], ...], ...], list[str]] = {}
    for view in view_order:
        outputs = [indexed.get((task_id, view, test_index)) for test_index in range(len(canonical_inputs))]
        if any(output is None for output in outputs):
            continue
        complete_outputs = [output for output in outputs if output is not None]
        if all(
            grid_key(output) == grid_key(input_grid)
            for output, input_grid in zip(complete_outputs, canonical_inputs, strict=True)
        ):
            continue
        bundle_key = tuple(grid_key(output) for output in complete_outputs)
        bundles.setdefault(bundle_key, []).append(view)
    return bundles


def _rank_bundles(
    bundles: dict[tuple[tuple[tuple[int, ...], ...], ...], list[str]],
    order: dict[str, int],
) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for bundle_key, supporting_views in bundles.items():
        sorted_views = sorted(set(supporting_views), key=order.__getitem__)
        ranked.append(
            {
                "outputs": [[list(row) for row in grid] for grid in bundle_key],
                "votes": len(sorted_views),
                "views": sorted_views,
                "representative_view": sorted_views[0],
            }
        )
    ranked.sort(
        key=lambda row: (
            -int(row["votes"]),
            row["representative_view"] != "identity",
            order[str(row["representative_view"])],
            json.dumps(row["outputs"], separators=(",", ":")),
        )
    )
    return ranked


def rank_whole_task_candidates(
    records: Iterable[dict[str, Any]],
    challenges: dict[str, Any],
    task_ids: Iterable[str],
    *,
    views: Iterable[str] = DEFAULT_VIEWS,
    minimum_votes: int = 3,
) -> dict[str, dict[str, Any]]:
    """Inverse views and vote over coherent whole-task output bundles.

    A view participates only when it has one valid prediction for every query
    in the task. A candidate that copies every query input is treated as an
    unresolved placeholder rather than a valid vote.
    """
    view_order = _check_views(views)
    if minimum_votes <= 0 or minimum_votes > len(view_order):
        raise ValueError("minimum_votes must be within the view count")
    order = {view: index for index, view in enumerate(view_order)}
    task_set = {str(task_id) for task_id in task_ids}
    indexed = _index_canonical_predictions(records, task_set, view_order)

    results: dict[str, dict[str, Any]] = {}
    for task_id in sorted(task_set):
        canonical_inputs = _canonical_test_inputs(task_id, challenges.get(task_id))
        bundles = _task_bundles(task_id, view_order, indexed, canonical_inputs)
        ranked = _rank_bundles(bundles, order)
        eligible = [row for row in ranked if int(row["votes"]) >= minimum_votes]
        complete_views = sum(
            1
            for view in view_order
            if all((task_id, view, index) in indexed for index in range(len(canonical_inputs)))
        )
        results[task_id] = {
            "task_id": task_id,
            "query_count": len(canonical_inputs),
            "minimum_votes": minimum_votes,
            "complete_views": complete_views,
            "ranked_candidates": ranked,
            "attempt_1": eligible[0]["outputs"] if eligible else None,
            "attempt_2": eligible[1]["outputs"] if len(eligible) > 1 else None,
            "accepted": bool(eligible),
        }
    return results


def rows_as_dicts(rows: Iterable[TttRow | InferenceRow]) -> list[dict[str, Any]]:
    return [asdict(row) for row in rows]
