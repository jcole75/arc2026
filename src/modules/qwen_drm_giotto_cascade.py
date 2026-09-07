"""Label-free merge policy for the Qwen -> DRM -> Giotto cascade.

Qwen remains the primary source. DRM may replace only slots classified as
missing or probably invalid before any fallback runs. For a query where Qwen
produced neither attempt, DRM owns attempt 1 and Giotto owns attempt 2. A
second DRM candidate is retained only when Giotto has not committed a usable,
distinct candidate yet.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


try:
    from .qwen_drm_ensemble import (
        ATTEMPTS,
        HARD_MISSING_REASONS,
        PLACEHOLDER_GRID,
        as_arc_grid,
        clone_grid,
        grids_equal,
        is_placeholder_grid,
        is_valid_arc_grid,
        query_base_key,
    )
except ImportError:  # pragma: no cover - notebook writes both modules beside each other
    from qwen_drm_ensemble import (
        ATTEMPTS,
        HARD_MISSING_REASONS,
        PLACEHOLDER_GRID,
        as_arc_grid,
        clone_grid,
        grids_equal,
        is_placeholder_grid,
        is_valid_arc_grid,
        query_base_key,
    )


def _row_attempts(row: Any) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        return {attempt: None for attempt in ATTEMPTS}
    return {attempt: row.get(attempt) for attempt in ATTEMPTS}


def _reason(status: Mapping[str, Any], attempt: str) -> str:
    details = status.get(attempt)
    if isinstance(details, Mapping):
        return str(details.get("reason") or "").strip().lower()
    if attempt in set(status.get("empty") or []):
        return "placeholder"
    return "kept"


def qwen_unanswered_base_keys(
    slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[str]:
    """Return query keys for which both original Qwen slots are hard holes."""
    keys: list[str] = []
    for task_id, rows in slot_report.items():
        for query_index, status in enumerate(rows):
            if all(_reason(status, attempt) in HARD_MISSING_REASONS for attempt in ATTEMPTS):
                keys.append(
                    str(status.get("base_key") or query_base_key(str(task_id), query_index))
                )
    return keys


def _usable_candidates(
    candidates: Sequence[Any] | None,
    *,
    query_input: Any,
) -> list[list[list[int]]]:
    usable: list[list[list[int]]] = []
    for candidate in candidates or []:
        normalized = as_arc_grid(candidate)
        if normalized is None or is_placeholder_grid(normalized):
            continue
        if grids_equal(normalized, query_input):
            continue
        if any(grids_equal(normalized, existing) for existing in usable):
            continue
        usable.append(normalized)
    return usable


def _first_distinct(
    candidates: Sequence[Any],
    *,
    excluded: Sequence[Any],
) -> list[list[int]] | None:
    for candidate in candidates:
        if any(grids_equal(candidate, other) for other in excluded if is_valid_arc_grid(other)):
            continue
        return clone_grid(candidate)
    return None


def _validate_slot_report(
    slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
    challenges: Mapping[str, Any],
) -> None:
    for task_id, task in challenges.items():
        rows = slot_report.get(task_id)
        expected = len(task.get("test", []))
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            raise ValueError(f"frozen Qwen slot report is missing task: {task_id}")
        if len(rows) != expected:
            raise ValueError(
                f"frozen Qwen slot report row mismatch: {task_id} "
                f"observed={len(rows)} expected={expected}"
            )
        if not all(isinstance(row, Mapping) for row in rows):
            raise ValueError(f"frozen Qwen slot report has an invalid row: {task_id}")


def merge_qwen_drm_giotto(  # noqa: PLR0912 - explicit two-stage merge policy
    qwen_submission: Mapping[str, Any],
    drm_candidates: Mapping[str, Sequence[Any]] | None,
    giotto_candidates: Mapping[str, Sequence[Any]] | None,
    challenges: Mapping[str, Any],
    slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, list[dict[str, list[list[int]]]]], dict[str, Any]]:
    """Merge completed fallback candidates without pre-vacating Qwen grids.

    Only the frozen pre-fallback ``slot_report`` decides which Qwen slots are
    replaceable. This prevents a later fallback from broadening its own scope.
    Giotto is consulted only for queries where both original Qwen attempts were
    hard holes.
    """
    drm_candidates = drm_candidates or {}
    giotto_candidates = giotto_candidates or {}
    _validate_slot_report(slot_report, challenges)
    unanswered = set(qwen_unanswered_base_keys(slot_report))
    merged: dict[str, list[dict[str, list[list[int]]]]] = {}
    sources: dict[str, dict[str, str]] = {}
    stats = {
        "task_count": len(challenges),
        "query_count": sum(len(task.get("test", [])) for task in challenges.values()),
        "qwen_unanswered_query_count": len(unanswered),
        "drm_attempt_1": 0,
        "drm_attempt_2": 0,
        "giotto_attempt_2": 0,
        "unchanged_qwen_slots": 0,
        "remaining_replaceable_slots": 0,
    }

    for task_id, task in challenges.items():
        qwen_rows = qwen_submission.get(task_id)
        if not isinstance(qwen_rows, list):
            qwen_rows = []
        report_rows = slot_report.get(task_id, [])
        output_rows: list[dict[str, list[list[int]]]] = []
        for query_index, query in enumerate(task.get("test", [])):
            base_key = query_base_key(str(task_id), query_index)
            qwen = _row_attempts(qwen_rows[query_index] if query_index < len(qwen_rows) else None)
            status = (
                report_rows[query_index]
                if query_index < len(report_rows)
                else {"kept": [], "empty": list(ATTEMPTS)}
            )
            row = {
                attempt: (
                    clone_grid(qwen[attempt])
                    if is_valid_arc_grid(qwen[attempt])
                    else clone_grid(PLACEHOLDER_GRID)
                )
                for attempt in ATTEMPTS
            }
            source = {attempt: "qwen" for attempt in ATTEMPTS}
            drm = _usable_candidates(drm_candidates.get(base_key), query_input=query["input"])
            giotto = _usable_candidates(
                giotto_candidates.get(base_key),
                query_input=query["input"],
            )

            if base_key in unanswered:
                first = _first_distinct(drm, excluded=[qwen["attempt_1"], qwen["attempt_2"]])
                if first is not None:
                    row["attempt_1"] = first
                    source["attempt_1"] = "drm"
                    stats["drm_attempt_1"] += 1

                second = _first_distinct(
                    giotto,
                    excluded=[row["attempt_1"], qwen["attempt_1"], qwen["attempt_2"]],
                )
                if second is not None:
                    row["attempt_2"] = second
                    source["attempt_2"] = "giotto"
                    stats["giotto_attempt_2"] += 1
                else:
                    drm_second = _first_distinct(
                        drm,
                        excluded=[row["attempt_1"], qwen["attempt_1"], qwen["attempt_2"]],
                    )
                    if drm_second is not None:
                        row["attempt_2"] = drm_second
                        source["attempt_2"] = "drm"
                        stats["drm_attempt_2"] += 1
            else:
                remaining = list(drm)
                for attempt in ATTEMPTS:
                    if attempt in set(status.get("kept") or []):
                        stats["unchanged_qwen_slots"] += 1
                        continue
                    original = qwen.get(attempt)
                    chosen = _first_distinct(
                        remaining,
                        excluded=[original, row["attempt_1"], row["attempt_2"]],
                    )
                    if chosen is None:
                        stats["remaining_replaceable_slots"] += 1
                        continue
                    remaining = [grid for grid in remaining if not grids_equal(grid, chosen)]
                    row[attempt] = chosen
                    source[attempt] = "drm"
                    stats[f"drm_{attempt}"] += 1

            for attempt in ATTEMPTS:
                if (
                    source[attempt] == "qwen"
                    and attempt in set(status.get("kept") or [])
                    and not grids_equal(row[attempt], qwen[attempt])
                ):
                    raise RuntimeError(f"retained Qwen slot changed: {base_key}/{attempt}")
            output_rows.append(row)
            sources[base_key] = source
        merged[str(task_id)] = output_rows

    stats["sources"] = sources
    return merged, stats
