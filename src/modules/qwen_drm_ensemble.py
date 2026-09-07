"""Label-free Qwen-primary / DRM-fallback ensemble helpers.

Qwen 93k is the primary solver. DRM is only allowed to write into slots that
Qwen left empty, copied the query input into, or that a conservative
occurrence filter later vacated. DRM copy-input fallbacks are never
promoted into those holes.
"""

from __future__ import annotations

import bz2
from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import pickle
from typing import Any


PLACEHOLDER_GRID: list[list[int]] = [[0]]
ATTEMPTS = ("attempt_1", "attempt_2")
HARD_MISSING_REASONS = frozenset({"invalid", "placeholder"})
SOFT_INVALID_REASONS = frozenset({"copy_input", "low_occurrence"})


def as_arc_grid(grid: Any) -> list[list[int]] | None:  # noqa: PLR0912
    """Return a rectangular ARC grid, or None if ``grid`` is not one.

    NVARC decode sidecars store ``solution`` as a NumPy array (and sometimes as
    a list of NumPy rows / NumPy integer cells). Accept those shapes so
    occurrence counting can actually see the decoded grids.
    """
    if grid is None:
        return None
    if not isinstance(grid, (list, tuple)) and hasattr(grid, "tolist"):
        try:
            grid = grid.tolist()
        except Exception:
            return None
    if not isinstance(grid, (list, tuple)) or not grid or len(grid) > 30:
        return None
    rows: list[list[int]] = []
    width = None
    for row in grid:
        if not isinstance(row, (list, tuple)) and hasattr(row, "tolist"):
            try:
                row = row.tolist()
            except Exception:
                return None
        if not isinstance(row, (list, tuple)) or not row or len(row) > 30:
            return None
        if width is None:
            width = len(row)
        elif len(row) != width:
            return None
        converted: list[int] = []
        for cell in row:
            if isinstance(cell, bool) or not isinstance(cell, Integral):
                return None
            value = int(cell)
            if not 0 <= value <= 9:
                return None
            converted.append(value)
        rows.append(converted)
    return rows


def is_valid_arc_grid(grid: Any) -> bool:
    """Return True for a rectangular ARC grid with colors 0-9 and size 1-30."""
    return as_arc_grid(grid) is not None


def clone_grid(grid: Sequence[Sequence[int]]) -> list[list[int]]:
    normalized = as_arc_grid(grid)
    if normalized is not None:
        return normalized
    return [list(row) for row in grid]


def grid_key(grid: Any) -> tuple[tuple[int, ...], ...] | None:
    normalized = as_arc_grid(grid)
    if normalized is None:
        return None
    return tuple(tuple(row) for row in normalized)


def grids_equal(left: Any, right: Any) -> bool:
    left_key = grid_key(left)
    right_key = grid_key(right)
    return left_key is not None and left_key == right_key


def is_placeholder_grid(grid: Any) -> bool:
    """Qwen initializes unfilled slots with ``[[0]]``."""
    return grid_key(grid) == grid_key(PLACEHOLDER_GRID)


def query_base_key(task_id: str, query_index: int) -> str:
    return f"{task_id}_{query_index}"


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp")
    temporary.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def load_qwen_occurrence_counts(output_dir: str | Path) -> dict[str, dict[tuple[tuple[int, ...], ...], int]]:
    """Count decoded Qwen grids per ``{task_id}_{query_index}`` base key."""
    root = Path(output_dir)
    counts: dict[str, dict[tuple[tuple[int, ...], ...], int]] = {}
    if not root.is_dir():
        return counts
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        name = path.name
        if name.startswith(".") or name.endswith(".tmp") or name.endswith(".lock"):
            continue
        try:
            with bz2.BZ2File(path) as handle:
                outputs = pickle.load(handle)
        except Exception:
            continue
        if not isinstance(outputs, list):
            continue
        base_key = name.split(".", 1)[0]
        bucket = counts.setdefault(base_key, {})
        for sample in outputs:
            if not isinstance(sample, dict):
                continue
            key = grid_key(sample.get("solution"))
            if key is None:
                continue
            bucket[key] = bucket.get(key, 0) + 1
    return counts


def _row_attempts(row: Any) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        return {"attempt_1": None, "attempt_2": None}
    return {
        "attempt_1": row.get("attempt_1"),
        "attempt_2": row.get("attempt_2"),
    }


def classify_qwen_slots(
    submission: Mapping[str, Any],
    challenges: Mapping[str, Any],
    *,
    occurrence_counts: Mapping[str, Mapping[tuple[tuple[int, ...], ...], int]] | None = None,
    min_occurrences_attempt_1: int = 1,
    min_occurrences_attempt_2: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    """Mark each Qwen attempt as keep or empty.

    A written ``[[0]]`` is treated as empty unless that exact grid was actually
    decoded for the query. A grid that equals the query input is always empty
    so DRM can try a non-copy answer. When decode sidecars are missing,
    ``[[0]]`` and copy-input stay empty and any other valid grid is kept.
    Slot 2 defaults to a slightly stricter occurrence floor so singleton
    seconds can be handed to DRM.
    """
    counts = occurrence_counts or {}
    report: dict[str, list[dict[str, Any]]] = {}
    for task_id, task in challenges.items():
        rows = submission.get(task_id)
        if not isinstance(rows, list):
            rows = []
        task_rows: list[dict[str, Any]] = []
        for query_index, query in enumerate(task["test"]):
            attempts = _row_attempts(rows[query_index] if query_index < len(rows) else None)
            base_key = query_base_key(task_id, query_index)
            decoded = dict(counts.get(base_key, {}))
            have_counts = bool(decoded)
            query_input = query["input"]
            slot_status: dict[str, Any] = {
                "base_key": base_key,
                "attempt_1": None,
                "attempt_2": None,
                "empty": [],
                "kept": [],
            }
            floors = {
                "attempt_1": max(1, int(min_occurrences_attempt_1)),
                "attempt_2": max(1, int(min_occurrences_attempt_2)),
            }
            # Slot 2's extra floor only applies when this query actually decoded.
            if not have_counts:
                floors["attempt_2"] = 1
            for attempt in ATTEMPTS:
                grid = attempts[attempt]
                key = grid_key(grid)
                occurrences = decoded.get(key, 0) if key is not None else 0
                decoded_placeholder = is_placeholder_grid(grid) and occurrences == 0
                copy_input = key is not None and grids_equal(grid, query_input)
                if key is None:
                    reason = "invalid"
                elif decoded_placeholder if have_counts else is_placeholder_grid(grid):
                    reason = "placeholder"
                elif copy_input:
                    reason = "copy_input"
                elif have_counts and occurrences < floors[attempt]:
                    reason = "low_occurrence"
                else:
                    reason = "kept"
                keep = reason == "kept"
                slot_status[attempt] = {
                    "grid": clone_grid(grid) if key is not None else None,
                    "occurrences": occurrences,
                    "keep": keep,
                    "copy_input": copy_input,
                    "reason": reason,
                }
                if keep:
                    slot_status["kept"].append(attempt)
                else:
                    slot_status["empty"].append(attempt)
            task_rows.append(slot_status)
        report[task_id] = task_rows
    return report


def remaining_task_ids(slot_report: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    return [task_id for task_id, rows in slot_report.items() if any(row.get("empty") for row in rows)]


def prioritize_drm_task_ids(
    slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[str]]:
    """Return disjoint DRM queues in top-2 recovery order.

    A parent enters ``both_missing`` when at least one of its query rows has
    neither Qwen attempt.  Only after those parents are exhausted do we spend
    compute on ``missing_second`` parents, where attempt 1 is present but a
    second candidate is genuinely absent.  Parents with only attempt 1 missing
    are intentionally not scheduled by this bounded fallback policy.
    """
    both_missing: list[str] = []
    missing_second: list[str] = []
    for task_id, rows in slot_report.items():
        empty_sets = [set(row.get("empty") or []) for row in rows]
        if any(empty == set(ATTEMPTS) for empty in empty_sets):
            both_missing.append(task_id)
        elif any("attempt_2" in empty and "attempt_1" not in empty for empty in empty_sets):
            missing_second.append(task_id)
    return {
        "both_missing": both_missing,
        "missing_second": missing_second,
        "ordered": [*both_missing, *missing_second],
    }


def _slot_reason(row: Mapping[str, Any], attempt: str) -> str:
    details = row.get(attempt)
    if isinstance(details, Mapping):
        reason = str(details.get("reason") or "").strip().lower()
        if reason:
            return reason
    if attempt in set(row.get("empty") or []):
        return "placeholder"
    return "kept"


def prioritize_fallback_items(
    slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Return disjoint item-level fallback queues.

    Hard holes are ordered before label-free soft-invalid candidates.  Each
    target names one original test item, so a fallback runner never has to
    process an already-answered sibling item from the same ARC challenge.
    """
    queues: dict[str, list[dict[str, Any]]] = {
        "both_missing": [],
        "missing_second": [],
        "missing_first": [],
        "invalid": [],
    }
    for task_id, rows in slot_report.items():
        for test_index, row in enumerate(rows):
            reasons = {attempt: _slot_reason(row, attempt) for attempt in ATTEMPTS}
            hard_slots = [attempt for attempt, reason in reasons.items() if reason in HARD_MISSING_REASONS]
            soft_slots = [attempt for attempt, reason in reasons.items() if reason in SOFT_INVALID_REASONS]
            if set(hard_slots) == set(ATTEMPTS):
                priority = "both_missing"
            elif "attempt_2" in hard_slots:
                priority = "missing_second"
            elif "attempt_1" in hard_slots:
                priority = "missing_first"
            elif soft_slots:
                priority = "invalid"
            else:
                continue
            queues[priority].append(
                {
                    "task_id": str(task_id),
                    "test_index": int(test_index),
                    "base_key": str(row.get("base_key") or query_base_key(str(task_id), test_index)),
                    "priority": priority,
                    "hard_slots": hard_slots,
                    "soft_slots": soft_slots,
                    "replaceable_slots": [
                        attempt for attempt in ATTEMPTS if reasons[attempt] != "kept"
                    ],
                    "reasons": reasons,
                }
            )
    core = [
        *queues["both_missing"],
        *queues["missing_second"],
        *queues["missing_first"],
    ]
    return {
        **queues,
        "core": core,
        "ordered": [*core, *queues["invalid"]],
    }


def limit_fallback_items(
    targets: Sequence[Mapping[str, Any]],
    allowed_task_ids: Sequence[str] | None,
) -> list[dict[str, Any]]:
    if allowed_task_ids is None:
        return [dict(target) for target in targets]
    allowed = {str(task_id) for task_id in allowed_task_ids}
    return [dict(target) for target in targets if str(target.get("task_id")) in allowed]


def group_fallback_targets_by_task(
    targets: Sequence[Mapping[str, Any]],
    task_group_size: int,
) -> list[list[dict[str, Any]]]:
    """Pack item targets without ever splitting an original ARC task.

    ``task_group_size`` counts parent challenges, not test queries.  All target
    rows for the same challenge stay in the same group even when they were
    separated in the incoming priority order.
    """
    group_size = max(1, int(task_group_size))
    targets_by_task: dict[str, list[dict[str, Any]]] = {}
    task_order: list[str] = []
    for raw_target in targets:
        target = dict(raw_target)
        task_id = str(target.get("task_id") or "")
        if not task_id:
            raise ValueError("Fallback target has no task_id")
        if task_id not in targets_by_task:
            targets_by_task[task_id] = []
            task_order.append(task_id)
        targets_by_task[task_id].append(target)
    return [
        [
            target
            for task_id in task_order[start : start + group_size]
            for target in targets_by_task[task_id]
        ]
        for start in range(0, len(task_order), group_size)
    ]


def write_itemized_fallback_challenges(
    challenges: Mapping[str, Any],
    targets: Sequence[Mapping[str, Any]],
    destination: str | Path,
    *,
    manifest_destination: str | Path | None = None,
    synthetic_prefix: str = "fallback",
) -> dict[str, Any]:
    """Write one synthetic single-query challenge per fallback test item."""
    selected: dict[str, Any] = {}
    items: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for ordinal, raw_target in enumerate(targets):
        target = dict(raw_target)
        task_id = str(target.get("task_id") or "")
        test_index = int(target.get("test_index", -1))
        task = challenges.get(task_id)
        if not isinstance(task, Mapping):
            raise KeyError(f"Unknown fallback task id: {task_id!r}")
        tests = task.get("test")
        if not isinstance(tests, Sequence) or isinstance(tests, (str, bytes)):
            raise ValueError(f"Challenge {task_id!r} has no test list")
        if not 0 <= test_index < len(tests):
            raise IndexError(f"Fallback test index out of range: {task_id}[{test_index}]")
        synthetic_id = f"{synthetic_prefix}_{ordinal:05d}_{task_id}_q{test_index}"
        if synthetic_id in selected:
            raise ValueError(f"Duplicate synthetic fallback id: {synthetic_id}")
        selected[synthetic_id] = {
            "train": task.get("train", []),
            "test": [tests[test_index]],
        }
        item = {
            **target,
            "synthetic_id": synthetic_id,
            "task_id": task_id,
            "test_index": test_index,
        }
        items[synthetic_id] = item
        order.append(synthetic_id)
    if not selected:
        raise ValueError("itemized fallback challenge subset is empty")
    challenge_path = atomic_write_json(destination, selected)
    manifest = {
        "format_version": 1,
        "challenge_path": str(challenge_path),
        "target_count": len(order),
        "order": order,
        "items": items,
    }
    manifest_path = (
        Path(manifest_destination)
        if manifest_destination
        else challenge_path.with_name("item_manifest.json")
    )
    atomic_write_json(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def write_taskwise_fallback_challenges(
    challenges: Mapping[str, Any],
    targets: Sequence[Mapping[str, Any]],
    destination: str | Path,
    *,
    manifest_destination: str | Path | None = None,
    synthetic_prefix: str = "fallback",
    compact_ids: bool = False,
) -> dict[str, Any]:
    """Write one full-test synthetic challenge per targeted parent task.

    CodeT5 TTT is task-scoped.  Keeping every original test query under one
    synthetic challenge lets the runtime deduplicate siblings for TTT and
    keeps task-group size independent of query count.  The manifest still
    records the exact target indices so answered siblings can be decoded but
    can never be merged back into the primary submission.
    """
    targets_by_task: dict[str, dict[int, dict[str, Any]]] = {}
    task_order: list[str] = []
    for raw_target in targets:
        target = dict(raw_target)
        task_id = str(target.get("task_id") or "")
        test_index = int(target.get("test_index", -1))
        task = challenges.get(task_id)
        if not isinstance(task, Mapping):
            raise KeyError(f"Unknown fallback task id: {task_id!r}")
        tests = task.get("test")
        if not isinstance(tests, Sequence) or isinstance(tests, (str, bytes)):
            raise ValueError(f"Challenge {task_id!r} has no test list")
        if not 0 <= test_index < len(tests):
            raise IndexError(f"Fallback test index out of range: {task_id}[{test_index}]")
        if task_id not in targets_by_task:
            targets_by_task[task_id] = {}
            task_order.append(task_id)
        if test_index in targets_by_task[task_id]:
            raise ValueError(f"Duplicate fallback target: {task_id}[{test_index}]")
        targets_by_task[task_id][test_index] = target

    selected: dict[str, Any] = {}
    items: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    test_item_count = 0
    for ordinal, task_id in enumerate(task_order):
        task = challenges[task_id]
        tests = list(task.get("test") or [])
        if compact_ids:
            digest = hashlib.sha1(task_id.encode("utf-8")).hexdigest()[:8]
            synthetic_id = f"a{ordinal:05d}{digest}"
        else:
            synthetic_id = f"{synthetic_prefix}_{ordinal:05d}_{task_id}"
        selected[synthetic_id] = {
            "train": task.get("train", []),
            "test": tests,
        }
        target_map = targets_by_task[task_id]
        target_indices = sorted(target_map)
        items[synthetic_id] = {
            "synthetic_id": synthetic_id,
            "task_id": task_id,
            "target_test_indices": target_indices,
            "targets": {str(index): target_map[index] for index in target_indices},
        }
        order.append(synthetic_id)
        test_item_count += len(tests)

    if not selected:
        raise ValueError("taskwise fallback challenge subset is empty")
    challenge_path = atomic_write_json(destination, selected)
    manifest = {
        "format_version": 2,
        "mode": "taskwise",
        "challenge_path": str(challenge_path),
        "target_count": sum(len(index_map) for index_map in targets_by_task.values()),
        "task_count": len(order),
        "test_item_count": test_item_count,
        "order": order,
        "items": items,
    }
    manifest_path = (
        Path(manifest_destination)
        if manifest_destination
        else challenge_path.with_name("task_manifest.json")
    )
    atomic_write_json(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def write_itemized_fallback_solutions(
    solutions: Mapping[str, Any],
    manifest: Mapping[str, Any],
    destination: str | Path,
) -> Path | None:
    selected: dict[str, Any] = {}
    for synthetic_id in manifest.get("order", []):
        item = (manifest.get("items") or {}).get(synthetic_id, {})
        task_id = str(item.get("task_id") or "")
        test_index = int(item.get("test_index", -1))
        rows = solutions.get(task_id)
        if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)) and 0 <= test_index < len(rows):
            selected[str(synthetic_id)] = [rows[test_index]]
    if not selected:
        return None
    return atomic_write_json(destination, selected)


def write_taskwise_fallback_solutions(
    solutions: Mapping[str, Any],
    manifest: Mapping[str, Any],
    destination: str | Path,
) -> Path | None:
    """Mirror complete parent-task solution rows for local CodeT5 checks."""
    selected: dict[str, Any] = {}
    for synthetic_id in manifest.get("order", []):
        item = (manifest.get("items") or {}).get(synthetic_id, {})
        task_id = str(item.get("task_id") or "")
        rows = solutions.get(task_id)
        if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)) and rows:
            selected[str(synthetic_id)] = list(rows)
    if not selected:
        return None
    return atomic_write_json(destination, selected)


def refresh_slot_report_after_fallback(
    primary_submission: Mapping[str, Any],
    merged_submission: Mapping[str, Any],
    challenges: Mapping[str, Any],
    original_slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Mark committed replacements while retaining original primary evidence."""
    refreshed: dict[str, list[dict[str, Any]]] = {}
    for task_id, task in challenges.items():
        primary_rows = primary_submission.get(task_id)
        merged_rows = merged_submission.get(task_id)
        if not isinstance(primary_rows, list):
            primary_rows = []
        if not isinstance(merged_rows, list):
            merged_rows = []
        original_rows = original_slot_report.get(task_id, [])
        output_rows: list[dict[str, Any]] = []
        for test_index, query in enumerate(task.get("test", [])):
            primary_attempts = _row_attempts(
                primary_rows[test_index] if test_index < len(primary_rows) else None
            )
            merged_attempts = _row_attempts(
                merged_rows[test_index] if test_index < len(merged_rows) else None
            )
            original = dict(original_rows[test_index]) if test_index < len(original_rows) else {}
            row = {
                "base_key": str(original.get("base_key") or query_base_key(task_id, test_index)),
                "attempt_1": None,
                "attempt_2": None,
                "empty": [],
                "kept": [],
            }
            for attempt in ATTEMPTS:
                original_details = original.get(attempt)
                details = dict(original_details) if isinstance(original_details, Mapping) else {}
                merged_grid = merged_attempts.get(attempt)
                changed = not grids_equal(merged_grid, primary_attempts.get(attempt))
                replacement_is_usable = (
                    changed
                    and is_valid_arc_grid(merged_grid)
                    and not is_placeholder_grid(merged_grid)
                    and not grids_equal(merged_grid, query.get("input"))
                )
                if replacement_is_usable:
                    details.update(
                        {
                            "grid": clone_grid(merged_grid),
                            "keep": True,
                            "copy_input": False,
                            "reason": "fallback",
                        }
                    )
                elif not details:
                    details = {
                        "grid": clone_grid(merged_grid) if is_valid_arc_grid(merged_grid) else None,
                        "occurrences": 0,
                        "keep": False,
                        "copy_input": grids_equal(merged_grid, query.get("input")),
                        "reason": "invalid",
                    }
                row[attempt] = details
                if bool(details.get("keep")):
                    row["kept"].append(attempt)
                else:
                    row["empty"].append(attempt)
            output_rows.append(row)
        refreshed[task_id] = output_rows
    return refreshed


def limit_task_ids(task_ids: Sequence[str], allowed: Sequence[str] | None) -> list[str]:
    """Keep remaining DRM work inside an explicit public/editor key list."""
    if allowed is None:
        return list(task_ids)
    allowed_set = {str(task_id) for task_id in allowed}
    return [task_id for task_id in task_ids if task_id in allowed_set]


FULL_TTT_EPOCHS_PER_PARENT = 3500
FULL_TTT_MAX_STEPS = 3500
FULL_TTT_AUGMENTATION_POOL = 300
# Holdout30 / Kaggle auto cohort size where joint TTT was much stronger than
# one-task adaptation. Interactive leftovers are scaled against this.
INTERACTIVE_TTT_REFERENCE_GROUP = 30
INTERACTIVE_TTT_MIN_EPOCHS = 50
INTERACTIVE_TTT_MIN_STEPS = 50
INTERACTIVE_TTT_MIN_AUG_POOL = 32
HIDDEN_TTT_TASKS_PER_GPU = 30
HIDDEN_TTT_PREFERRED_GROUP = 25
HIDDEN_TTT_MIN_SPLIT = 15


def interactive_ttt_budget(
    leftover_task_count: int,
    *,
    full_epochs: int = FULL_TTT_EPOCHS_PER_PARENT,
    full_max_steps: int = FULL_TTT_MAX_STEPS,
    full_aug_pool: int = FULL_TTT_AUGMENTATION_POOL,
    reference_group_size: int = INTERACTIVE_TTT_REFERENCE_GROUP,
    min_epochs: int = INTERACTIVE_TTT_MIN_EPOCHS,
    min_steps: int = INTERACTIVE_TTT_MIN_STEPS,
    min_aug_pool: int = INTERACTIVE_TTT_MIN_AUG_POOL,
) -> dict[str, int]:
    """Scale TTT examples down for leftover interactive tasks.

    One leftover task gets about ``full_budget / 30`` examples, matching the
    per-task share of the winning 30-task group without running that group.
    """
    leftover = max(0, int(leftover_task_count))
    if leftover <= 0:
        return {"epochs": 0, "max_steps": 0, "aug_pool": 0}
    scale = min(1.0, leftover / max(1, int(reference_group_size)))
    return {
        "epochs": max(int(min_epochs), round(full_epochs * scale)),
        "max_steps": max(int(min_steps), round(full_max_steps * scale)),
        "aug_pool": max(int(min_aug_pool), round(full_aug_pool * scale)),
    }


def hidden_ttt_group_count(
    leftover_count: int,
    *,
    gpu_count: int,
    max_group: int = HIDDEN_TTT_TASKS_PER_GPU,
    preferred_group: int = HIDDEN_TTT_PREFERRED_GROUP,
    min_split: int = HIDDEN_TTT_MIN_SPLIT,
) -> int:
    """How many leftover-only TTT groups to form.

    Prefers clean 15-25 task groups. Stays in one GPU wave when a 30-cap
    packing still fits. Does not invent pad tasks.
    """
    leftover = max(0, int(leftover_count))
    if leftover <= 0:
        return 0
    n_gpus = max(1, int(gpu_count))
    max_group = max(1, int(max_group))
    preferred = min(max_group, max(1, int(preferred_group)))
    min_split = max(1, int(min_split))
    one_wave = n_gpus * max_group
    if leftover <= preferred:
        return 1
    n_groups = math.ceil(leftover / preferred)
    if n_groups > n_gpus:
        n_groups = math.ceil(leftover / max_group)
        if leftover <= one_wave:
            n_groups = min(n_groups, n_gpus)
    while n_groups > 1 and math.ceil(leftover / n_groups) < min_split:
        n_groups -= 1
    return max(1, n_groups)


def plan_hidden_drm_tasks(
    *,
    all_task_ids: Sequence[str],
    remaining_ids: Sequence[str],
    gpu_count: int,
    tasks_per_gpu: int = HIDDEN_TTT_TASKS_PER_GPU,
    preferred_group: int = HIDDEN_TTT_PREFERRED_GROUP,
    min_split: int = HIDDEN_TTT_MIN_SPLIT,
    seed: int = 0,
) -> dict[str, Any]:
    """Pack Qwen-empty parents into leftover-only TTT groups.

    Already-answered tasks are never added. Groups prefer 15-25 parents and
    never exceed ``tasks_per_gpu`` (30). Two 15s are used for a 30-leftover
    set when at least two GPUs are free so both 3500-step jobs run in one
    wave. AIRV is the same leftover list.
    """
    del seed
    known_set = set(all_task_ids)
    needed = [task_id for task_id in remaining_ids if task_id in known_set]
    empty = {
        "ttt_ids": [],
        "airv_ids": [],
        "groups": [],
        "group_size": 0,
        "padded_task_count": 0,
        "wave_count": 0,
    }
    if not needed:
        return empty
    n_gpus = max(1, int(gpu_count))
    n_groups = hidden_ttt_group_count(
        len(needed),
        gpu_count=n_gpus,
        max_group=max(1, int(tasks_per_gpu)),
        preferred_group=preferred_group,
        min_split=min_split,
    )
    groups: list[list[str]] = [[] for _ in range(n_groups)]
    for index, task_id in enumerate(needed):
        groups[index % n_groups].append(task_id)
    ttt_ids = [task_id for group in groups for task_id in group]
    return {
        "ttt_ids": ttt_ids,
        "airv_ids": list(needed),
        "groups": groups,
        "group_size": max(len(group) for group in groups),
        "padded_task_count": 0,
        "wave_count": math.ceil(len(groups) / n_gpus),
    }


def select_drm_adaptation_ids(
    *,
    all_task_ids: Sequence[str],
    remaining_ids: Sequence[str],
    interactive: bool,
    eval_only_keys: Sequence[str] | None = None,
) -> list[str]:
    """Choose the parent tasks DRM jointly adapts on.

    Hidden reruns keep the full suite so TTT stays a large group. Interactive
    editor runs adapt on the whole ``EVAL_ONLY_KEYS`` group (four public
    tasks here), not just the empty leftovers, so TTT is not a one-task job.
    Merge still writes DRM only into empty Qwen slots. If Qwen left no empty
    slots, DRM is skipped in both modes.
    """
    leftover = list(remaining_ids)
    if not leftover:
        return []
    known = set(all_task_ids)
    if interactive:
        if eval_only_keys:
            return [task_id for task_id in eval_only_keys if task_id in known]
        return list(leftover)
    return list(all_task_ids)


def empty_submission(challenges: Mapping[str, Any]) -> dict[str, list[dict[str, list[list[int]]]]]:
    return {
        task_id: [
            {"attempt_1": clone_grid(PLACEHOLDER_GRID), "attempt_2": clone_grid(PLACEHOLDER_GRID)} for _ in task["test"]
        ]
        for task_id, task in challenges.items()
    }


def write_remaining_challenges(
    challenges: Mapping[str, Any],
    task_ids: Sequence[str],
    destination: str | Path,
) -> Path:
    selected = {task_id: challenges[task_id] for task_id in task_ids if task_id in challenges}
    if not selected:
        raise ValueError("remaining challenge subset is empty")
    return atomic_write_json(destination, selected)


def apply_qwen_slot_filter(
    submission: Mapping[str, Any],
    challenges: Mapping[str, Any],
    slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[dict[str, list[list[int]]]]]:
    """Return a Qwen submission with vacated slots reset to the placeholder."""
    filtered: dict[str, list[dict[str, list[list[int]]]]] = {}
    for task_id, task in challenges.items():
        rows = submission.get(task_id)
        if not isinstance(rows, list):
            rows = []
        output_rows: list[dict[str, list[list[int]]]] = []
        report_rows = slot_report.get(task_id, [])
        for query_index, _query in enumerate(task["test"]):
            attempts = _row_attempts(rows[query_index] if query_index < len(rows) else None)
            status = report_rows[query_index] if query_index < len(report_rows) else {}
            row = {}
            for attempt in ATTEMPTS:
                keep = attempt in status.get("kept", [])
                grid = attempts[attempt]
                row[attempt] = clone_grid(grid) if keep and is_valid_arc_grid(grid) else clone_grid(PLACEHOLDER_GRID)
            output_rows.append(row)
        filtered[task_id] = output_rows
    return filtered


def interactive_drm_replica_count(leftover_task_count: int, gpu_count: int) -> int:
    """Use every GPU on the leftover set via independent seed replicas."""
    if leftover_task_count <= 0 or gpu_count <= 0:
        return 0
    return max(1, int(gpu_count))


def pool_drm_submissions(
    submissions: Sequence[Mapping[str, Any]],
    challenges: Mapping[str, Any],
) -> dict[str, list[dict[str, list[list[int]]]]]:
    """Vote distinct non-copy-input DRM grids across seed replicas."""
    pooled: dict[str, list[dict[str, list[list[int]]]]] = {}
    for task_id, task in challenges.items():
        rows: list[dict[str, list[list[int]]]] = []
        for query_index, query in enumerate(task["test"]):
            counts: dict[tuple[tuple[int, ...], ...], tuple[int, list[list[int]]]] = {}
            for submission in submissions:
                task_rows = submission.get(task_id)
                if not isinstance(task_rows, list) or query_index >= len(task_rows):
                    continue
                attempts = _row_attempts(task_rows[query_index])
                for attempt in ATTEMPTS:
                    usable = _usable_drm_grid(attempts[attempt], query["input"])
                    if usable is None:
                        continue
                    key = grid_key(usable)
                    if key is None:
                        continue
                    if key not in counts:
                        counts[key] = (1, usable)
                    else:
                        counts[key] = (counts[key][0] + 1, counts[key][1])
            ranked = [grid for _key, (_votes, grid) in sorted(counts.items(), key=lambda item: (-item[1][0], item[0]))]
            rows.append(
                {
                    "attempt_1": clone_grid(ranked[0]) if ranked else clone_grid(PLACEHOLDER_GRID),
                    "attempt_2": clone_grid(ranked[1]) if len(ranked) > 1 else clone_grid(PLACEHOLDER_GRID),
                }
            )
        pooled[task_id] = rows
    return pooled


def load_drm_replica_submissions(output_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(output_dir)
    paths = sorted(root.glob("replica_*/submission.json"))
    if not paths:
        single = root / "submission.json"
        paths = [single] if single.is_file() else []
    loaded: list[dict[str, Any]] = []
    for path in paths:
        try:
            payload = load_json(path)
        except Exception:
            continue
        if isinstance(payload, dict) and payload:
            loaded.append(payload)
    return loaded


def load_drm_progress_submissions(output_dir: str | Path) -> list[dict[str, Any]]:
    """Load atomic per-priority submissions written by the DRM runner."""
    root = Path(output_dir)
    loaded: list[dict[str, Any]] = []
    for path in sorted(root.glob("priority_*/submission.json")):
        try:
            payload = load_json(path)
        except Exception:
            continue
        if isinstance(payload, dict) and payload:
            loaded.append(payload)
    return loaded


def combine_disjoint_drm_submissions(
    submissions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Combine disjoint priority phases without changing DRM candidate order."""
    combined: dict[str, Any] = {}
    for submission in submissions:
        for task_id, rows in submission.items():
            if task_id in combined and combined[task_id] != rows:
                raise ValueError(f"DRM priority phases overlap for task {task_id}")
            combined[task_id] = rows
    return combined


def _usable_drm_grid(grid: Any, query_input: Any) -> list[list[int]] | None:
    if not is_valid_arc_grid(grid):
        return None
    if grids_equal(grid, query_input):
        return None
    if is_placeholder_grid(grid):
        return None
    return clone_grid(grid)


def remap_itemized_fallback_candidates(
    fallback_submission: Mapping[str, Any],
    manifest: Mapping[str, Any] | str | Path,
) -> dict[str, list[list[list[int]]]]:
    """Map synthetic single-query fallback rows back to original base keys."""
    manifest_payload = load_json(manifest) if isinstance(manifest, (str, Path)) else manifest
    items = manifest_payload.get("items") if isinstance(manifest_payload, Mapping) else {}
    order = manifest_payload.get("order") if isinstance(manifest_payload, Mapping) else []
    if not isinstance(items, Mapping):
        items = {}
    if not isinstance(order, Sequence) or isinstance(order, (str, bytes)):
        order = list(items)
    candidates: dict[str, list[list[list[int]]]] = {}
    for synthetic_id in order:
        item = items.get(str(synthetic_id))
        if not isinstance(item, Mapping):
            continue
        task_id = str(item.get("task_id") or "")
        test_index = int(item.get("test_index", -1))
        if not task_id or test_index < 0:
            continue
        rows = fallback_submission.get(str(synthetic_id))
        if not isinstance(rows, list) or not rows:
            continue
        attempts = _row_attempts(rows[0])
        bucket = candidates.setdefault(query_base_key(task_id, test_index), [])
        for attempt in ATTEMPTS:
            grid = attempts.get(attempt)
            if not is_valid_arc_grid(grid) or is_placeholder_grid(grid):
                continue
            normalized = clone_grid(grid)
            if not any(grids_equal(normalized, existing) for existing in bucket):
                bucket.append(normalized)
    return candidates


def remap_taskwise_fallback_candidates(
    fallback_submission: Mapping[str, Any],
    manifest: Mapping[str, Any] | str | Path,
) -> dict[str, list[list[list[int]]]]:
    """Map only targeted rows from full parent-task fallback submissions."""
    manifest_payload = load_json(manifest) if isinstance(manifest, (str, Path)) else manifest
    items = manifest_payload.get("items") if isinstance(manifest_payload, Mapping) else {}
    order = manifest_payload.get("order") if isinstance(manifest_payload, Mapping) else []
    if not isinstance(items, Mapping):
        items = {}
    if not isinstance(order, Sequence) or isinstance(order, (str, bytes)):
        order = list(items)
    candidates: dict[str, list[list[list[int]]]] = {}
    for synthetic_id in order:
        item = items.get(str(synthetic_id))
        if not isinstance(item, Mapping):
            continue
        task_id = str(item.get("task_id") or "")
        target_indices = item.get("target_test_indices")
        rows = fallback_submission.get(str(synthetic_id))
        if not task_id or not isinstance(rows, list):
            continue
        if not isinstance(target_indices, Sequence) or isinstance(target_indices, (str, bytes)):
            continue
        for raw_index in target_indices:
            test_index = int(raw_index)
            if test_index < 0 or test_index >= len(rows):
                continue
            attempts = _row_attempts(rows[test_index])
            bucket = candidates.setdefault(query_base_key(task_id, test_index), [])
            for attempt in ATTEMPTS:
                grid = attempts.get(attempt)
                if not is_valid_arc_grid(grid) or is_placeholder_grid(grid):
                    continue
                normalized = clone_grid(grid)
                if not any(grids_equal(normalized, existing) for existing in bucket):
                    bucket.append(normalized)
    return candidates


def combine_fallback_candidate_maps(
    candidate_maps: Sequence[Mapping[str, Sequence[Any]]],
) -> dict[str, list[list[list[int]]]]:
    combined: dict[str, list[list[list[int]]]] = {}
    for candidate_map in candidate_maps:
        for base_key, grids in candidate_map.items():
            bucket = combined.setdefault(str(base_key), [])
            for grid in grids:
                if not is_valid_arc_grid(grid) or is_placeholder_grid(grid):
                    continue
                normalized = clone_grid(grid)
                if not any(grids_equal(normalized, existing) for existing in bucket):
                    bucket.append(normalized)
    return combined


def _submission_candidate_map(
    submission: Mapping[str, Any],
    challenges: Mapping[str, Any],
) -> dict[str, list[list[list[int]]]]:
    candidates: dict[str, list[list[list[int]]]] = {}
    for task_id, task in challenges.items():
        rows = submission.get(task_id)
        if not isinstance(rows, list):
            continue
        for query_index, _query in enumerate(task.get("test", [])):
            if query_index >= len(rows):
                continue
            attempts = _row_attempts(rows[query_index])
            bucket = candidates.setdefault(query_base_key(task_id, query_index), [])
            for attempt in ATTEMPTS:
                grid = attempts.get(attempt)
                if not is_valid_arc_grid(grid) or is_placeholder_grid(grid):
                    continue
                normalized = clone_grid(grid)
                if not any(grids_equal(normalized, existing) for existing in bucket):
                    bucket.append(normalized)
    return candidates


def merge_qwen_with_fallback_candidates(  # noqa: PLR0912
    qwen_submission: Mapping[str, Any],
    fallback_candidates: Mapping[str, Sequence[Any]] | None,
    challenges: Mapping[str, Any],
    slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, list[dict[str, list[list[int]]]]], dict[str, Any]]:
    """Preserve primary slots until distinct valid fallback candidates exist."""
    fallback_candidates = fallback_candidates or {}
    merged: dict[str, list[dict[str, list[list[int]]]]] = {}
    filled_attempt_1 = 0
    filled_attempt_2 = 0
    skipped_copy_input = 0
    skipped_duplicate = 0
    unchanged_queries = 0
    remaining_empty = 0
    remaining_replaceable = 0
    remaining_task_set: set[str] = set()

    for task_id, task in challenges.items():
        qwen_rows = qwen_submission.get(task_id)
        if not isinstance(qwen_rows, list):
            qwen_rows = []
        report_rows = slot_report.get(task_id, [])
        output_rows: list[dict[str, list[list[int]]]] = []
        for query_index, query in enumerate(task["test"]):
            qwen_attempts = _row_attempts(qwen_rows[query_index] if query_index < len(qwen_rows) else None)
            status = (
                report_rows[query_index] if query_index < len(report_rows) else {"kept": [], "empty": list(ATTEMPTS)}
            )
            query_input = query["input"]
            row: dict[str, list[list[int]]] = {}
            for attempt in ATTEMPTS:
                # Soft-invalid primary grids (for example a copy of the query)
                # remain in the scored submission until a replacement exists.
                if is_valid_arc_grid(qwen_attempts[attempt]):
                    row[attempt] = clone_grid(qwen_attempts[attempt])
                else:
                    row[attempt] = clone_grid(PLACEHOLDER_GRID)

            drm_candidates: list[list[list[int]]] = []
            for candidate in fallback_candidates.get(query_base_key(task_id, query_index), []):
                usable = _usable_drm_grid(candidate, query_input)
                if usable is None:
                    if is_valid_arc_grid(candidate) and grids_equal(candidate, query_input):
                        skipped_copy_input += 1
                    continue
                if any(grids_equal(usable, existing) for existing in drm_candidates):
                    continue
                drm_candidates.append(usable)

            filled_this_query = False
            for attempt in ATTEMPTS:
                if attempt in status.get("kept", []):
                    continue
                chosen = None
                while drm_candidates:
                    candidate = drm_candidates.pop(0)
                    if any(
                        grids_equal(candidate, row[other]) and other != attempt
                        for other in ATTEMPTS
                        if is_valid_arc_grid(row.get(other))
                    ):
                        skipped_duplicate += 1
                        continue
                    chosen = candidate
                    break
                if chosen is None:
                    remaining_replaceable += 1
                    remaining_task_set.add(task_id)
                    if not is_valid_arc_grid(row[attempt]) or is_placeholder_grid(row[attempt]):
                        remaining_empty += 1
                    continue
                row[attempt] = chosen
                filled_this_query = True
                if attempt == "attempt_1":
                    filled_attempt_1 += 1
                else:
                    filled_attempt_2 += 1
            if not filled_this_query:
                unchanged_queries += 1
            output_rows.append(row)
        merged[task_id] = output_rows

    stats = {
        "task_count": len(challenges),
        "query_count": sum(len(task["test"]) for task in challenges.values()),
        "filled_attempt_1": filled_attempt_1,
        "filled_attempt_2": filled_attempt_2,
        "skipped_copy_input": skipped_copy_input,
        "skipped_duplicate": skipped_duplicate,
        "unchanged_queries": unchanged_queries,
        "remaining_empty_slots": remaining_empty,
        "remaining_replaceable_slots": remaining_replaceable,
        "remaining_task_ids": sorted(remaining_task_set),
    }
    return merged, stats


def merge_qwen_with_drm(
    qwen_submission: Mapping[str, Any],
    drm_submission: Mapping[str, Any] | None,
    challenges: Mapping[str, Any],
    slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, list[dict[str, list[list[int]]]]], dict[str, Any]]:
    """Compatibility wrapper for a full-shape DRM submission."""
    candidate_map = _submission_candidate_map(drm_submission or {}, challenges)
    return merge_qwen_with_fallback_candidates(
        qwen_submission,
        candidate_map,
        challenges,
        slot_report,
    )


def summarize_slot_report(slot_report: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    empty_first = 0
    empty_second = 0
    empty_both = 0
    kept_both = 0
    query_count = 0
    for rows in slot_report.values():
        for row in rows:
            query_count += 1
            empty = set(row.get("empty") or [])
            if empty == set(ATTEMPTS):
                empty_both += 1
            elif "attempt_1" in empty:
                empty_first += 1
            elif "attempt_2" in empty:
                empty_second += 1
            else:
                kept_both += 1
    return {
        "query_count": query_count,
        "kept_both": kept_both,
        "empty_attempt_1_only": empty_first,
        "empty_attempt_2_only": empty_second,
        "empty_both": empty_both,
        "remaining_task_count": len(remaining_task_ids(slot_report)),
        "remaining_task_ids": remaining_task_ids(slot_report),
    }
