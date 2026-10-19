"""Select low-confidence NVARC answers for an ARCsmith second attempt.

The admission decision is deliberately label-free.  It uses the same KGMon
getter that the NVARC decoder used, applied to the decoded sidecar samples for
the grid currently in ``attempt_1``.  A low KGMon score is weak confidence:
the decoder's score is higher-is-better, so selected rows are the bottom
fraction after the score has been verified to be finite and top-1 consistent.

This helper only annotates the frozen slot report.  It never changes an
existing ``kept`` or ``empty`` slot.  Any row with a retained first answer
and a finite, top-1-consistent KGMon score enters the ranking, even if its
second answer is empty.  Rows without a retained first answer have no
top-answer grid to score and remain unscored holes.  For a row whose two
primary answers are already kept, ARCsmith may use only ``attempt_2`` and
must preserve both answers when its new valid grid duplicates either
baseline grid.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
import hashlib
import json
import math
from typing import Any


DEFAULT_FRACTION = 0.25
_EPS = 1e-9


def _to_builtin(value: Any) -> Any:
    """Convert numpy-like values into JSON-compatible Python values."""
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _to_builtin(tolist())
    if isinstance(value, Mapping):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(_to_builtin(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _grid_key(grid: Any) -> tuple[tuple[int, ...], ...] | None:
    """Return a structural key; a legitimate ``[[0]]`` is accepted."""
    grid = _to_builtin(grid)
    if not isinstance(grid, list) or not grid or not all(isinstance(row, list) and row for row in grid):
        return None
    width = len(grid[0])
    if width <= 0 or len(grid) > 30 or width > 30:
        return None
    if any(len(row) != width for row in grid):
        return None
    if any(type(cell) is not int or not 0 <= cell <= 9 for row in grid for cell in row):
        return None
    return tuple(tuple(row) for row in grid)


def _grid_list(grid: Any) -> list[list[int]]:
    key = _grid_key(grid)
    if key is None:
        raise ValueError("expected a rectangular integer ARC grid")
    return [list(row) for row in key]


def _query_key(task_id: str, test_index: int) -> str:
    return f"{task_id}_{test_index}"


def _slot_map(slots: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return mutable slot mapping and the optional report wrapper."""
    if not isinstance(slots, Mapping):
        raise TypeError("slots must be a mapping or a slot-report mapping")
    if "slots" in slots:
        raw = slots.get("slots")
        if not isinstance(raw, Mapping):
            raise ValueError("slot report 'slots' must be a mapping")
        report = deepcopy(dict(slots))
        return report["slots"], report
    return deepcopy(dict(slots)), None


def _decoded_map(decoded_results: Any) -> Mapping[str, Any]:
    if hasattr(decoded_results, "decoded_results"):
        decoded_results = decoded_results.decoded_results
    if not isinstance(decoded_results, Mapping):
        raise TypeError("decoded_results must be a mapping or ArcDecoder-like object")
    return decoded_results


def _samples_for_query(decoded_results: Mapping[str, Any], query: str) -> list[dict[str, Any]]:
    """Flatten sidecar samples whose base key is exactly this query."""
    found: list[dict[str, Any]] = []
    exact = []
    for key, raw in decoded_results.items():
        key_text = str(key)
        base = key_text.split(".", 1)[0]
        if base == query:
            exact.append(raw)
    # A direct base-key entry is the normal ArcDecoder representation.  If a
    # caller supplies view-suffixed keys, the same base-prefix path works too.
    for raw in exact:
        values = raw.values() if isinstance(raw, Mapping) else raw
        if isinstance(values, (Mapping, str, bytes)):
            continue
        try:
            iterator = iter(values)
        except TypeError:
            continue
        for sample in iterator:
            if isinstance(sample, Mapping):
                found.append(dict(sample))
    return found


def _score_metadata_status(sample: Mapping[str, Any]) -> str:
    """Classify whether a sample has finite metadata the decoder can score."""
    values = sample.get("score_aug")
    if values is not None:
        # The live decoder commonly writes a numpy array.  Normalize it before
        # testing emptiness; ``numpy_array != []`` is ambiguous and can raise.
        values = _to_builtin(values)
    if values is not None and values != []:
        if not isinstance(values, (list, tuple)):
            return "invalid_score_metadata"
        try:
            finite = [float(v) for v in values]
        except (TypeError, ValueError):
            return "invalid_score_metadata"
        if not finite or not all(math.isfinite(v) for v in finite):
            return "nonfinite_score"
        # ArcDecoder.load_decoded_results fills a missing score with
        # score_aug=[999.0].  With no beam_score field this is provenance for
        # missing metadata, not a real calibrated augmentation score.
        if "beam_score" not in sample and all(
            math.isclose(value, 999.0, rel_tol=0.0, abs_tol=_EPS) for value in finite
        ):
            return "score_aug_sentinel"
        return "score_aug"
    if "beam_score" not in sample:
        return "missing_score_metadata"
    try:
        beam = float(sample["beam_score"])
    except (TypeError, ValueError):
        return "invalid_score_metadata"
    # The decoder uses 999.0 when no usable augmented score exists.  That is
    # a missing-score sentinel, not a calibrated confidence value.
    if math.isclose(beam, 999.0, rel_tol=0.0, abs_tol=_EPS):
        return "beam_score_sentinel"
    return "beam_score" if math.isfinite(beam) else "nonfinite_score"


def _candidate_groups(
    samples: Iterable[Mapping[str, Any]],
) -> tuple[dict[tuple[tuple[int, ...], ...], list[dict[str, Any]]], Counter[str], int]:
    groups: dict[tuple[tuple[int, ...], ...], list[dict[str, Any]]] = defaultdict(list)
    status_counts: Counter[str] = Counter()
    invalid_grid_count = 0
    for sample in samples:
        status = _score_metadata_status(sample)
        status_counts[status] += 1
        key = _grid_key(sample.get("solution"))
        if key is None:
            invalid_grid_count += 1
            continue
        groups[key].append(dict(sample))
    return dict(groups), status_counts, invalid_grid_count


def _score_group(
    samples: list[dict[str, Any]],
    getter_kgmon: Callable[[Iterable[Mapping[str, Any]]], Any],
) -> tuple[float | None, str | None]:
    metadata_errors = []
    for sample in samples:
        status = _score_metadata_status(sample)
        if status not in {"score_aug", "beam_score"}:
            metadata_errors.append(status)
    if metadata_errors:
        return None, f"metadata_unknown:{metadata_errors[0]}"
    try:
        score = float(getter_kgmon(samples))
    except Exception as exc:  # a sidecar can be malformed; admission must fail closed
        return None, f"getter_error:{type(exc).__name__}"
    if not math.isfinite(score):
        return None, "nonfinite_score"
    return score, None


def _attempt_grid(row: Mapping[str, Any], attempt: str) -> Any:
    info = row.get(attempt)
    if isinstance(info, Mapping) and "grid" in info:
        return info.get("grid")
    return None


def _challenge_inputs(challenges: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build an input-only digest payload; never inspect train/test outputs."""
    payload = []
    for task_id in sorted(challenges):
        task = challenges[task_id] if isinstance(challenges[task_id], Mapping) else {}
        train = task.get("train", [])
        tests = task.get("test", [])
        payload.append(
            {
                "task_id": str(task_id),
                "train": [{"input": _to_builtin(pair.get("input"))} for pair in train if isinstance(pair, Mapping)],
                "test": [{"input": _to_builtin(pair.get("input"))} for pair in tests if isinstance(pair, Mapping)],
            }
        )
    return payload


def _validate_frozen_slots(  # noqa: PLR0912
    slots: Mapping[str, Any],
    submission: Mapping[str, Any],
    challenges: Mapping[str, Any],
) -> None:
    """Fail closed if the slot report is stale before adding annotations.

    This is intentionally local so the helper can be bundled without relying
    on the larger ensemble module.  It binds every recorded grid to the
    current baseline submission and verifies the kept/empty partition.
    """
    if set(slots) != set(challenges) or set(slots) != set(submission):
        raise ValueError("slot report task IDs do not match the current submission/challenges")
    for task_id in sorted(challenges):
        task = challenges[task_id]
        tests = task.get("test", []) if isinstance(task, Mapping) else []
        baseline_rows = submission.get(task_id)
        slot_rows = slots.get(task_id)
        if not isinstance(tests, list) or not isinstance(baseline_rows, list) or not isinstance(slot_rows, list):
            raise ValueError(f"{task_id}: malformed task/test/slot rows")
        if len(tests) != len(baseline_rows) or len(tests) != len(slot_rows):
            raise ValueError(f"{task_id}: slot report is stale or has the wrong test count")
        for test_index, (baseline_row, slot_row) in enumerate(zip(baseline_rows, slot_rows, strict=True)):
            if not isinstance(baseline_row, Mapping) or not isinstance(slot_row, Mapping):
                raise ValueError(f"{task_id}:{test_index}: malformed baseline or slot row")
            kept = slot_row.get("kept")
            empty = slot_row.get("empty")
            if not isinstance(kept, list) or not isinstance(empty, list):
                raise ValueError(f"{task_id}:{test_index}: malformed kept/empty slots")
            if set(kept) | set(empty) != {"attempt_1", "attempt_2"} or set(kept) & set(empty):
                raise ValueError(f"{task_id}:{test_index}: invalid kept/empty partition")
            if "replaceable" in slot_row or "replaceable_slots" in slot_row or "kgmon_admission" in slot_row:
                raise ValueError(f"{task_id}:{test_index}: slot report already contains admission annotations")
            for attempt in ("attempt_1", "attempt_2"):
                details = slot_row.get(attempt)
                if not isinstance(details, Mapping):
                    raise ValueError(f"{task_id}:{test_index}: missing {attempt} slot details")
                if not isinstance(details.get("keep"), bool) or bool(details["keep"]) != (attempt in kept):
                    raise ValueError(f"{task_id}:{test_index}: {attempt} keep bookkeeping disagrees")
                recorded = details.get("grid")
                baseline = baseline_row.get(attempt)
                recorded_key = _grid_key(recorded) if recorded is not None else None
                baseline_key = _grid_key(baseline) if baseline is not None else None
                if recorded is not None and recorded_key is None:
                    raise ValueError(f"{task_id}:{test_index}: malformed {attempt} slot grid")
                if baseline is not None and baseline_key is None:
                    raise ValueError(f"{task_id}:{test_index}: malformed baseline {attempt} grid")
                if attempt in kept and (recorded_key is None or baseline_key is None or recorded_key != baseline_key):
                    raise ValueError(f"{task_id}:{test_index}: slot report grid does not match current baseline")


def prepare_kgmon_admission(  # noqa: PLR0912, PLR0915
    submission: Mapping[str, Any],
    challenges: Mapping[str, Any],
    slots: Mapping[str, Any],
    decoded_results: Any,
    getter_kgmon: Callable[[Iterable[Mapping[str, Any]]], Any],
    fraction: float = DEFAULT_FRACTION,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Annotate the lowest-confidence scored first answers for ARCsmith.

    ``submission`` and ``slots`` are treated as the frozen NVARC baseline.
    ``decoded_results`` should be the ``ArcDecoder.decoded_results`` mapping,
    before labels are available.  The returned slot report retains every
    baseline field and adds ``kgmon_admission`` only to selected rows.
    """
    try:
        fraction = float(fraction)
    except (TypeError, ValueError) as exc:
        raise ValueError("fraction must be a finite number in (0, 1]") from exc
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be a finite number in (0, 1]")
    if not isinstance(submission, Mapping) or not isinstance(challenges, Mapping):
        raise TypeError("submission and challenges must be mappings")

    new_slots, wrapped = _slot_map(slots)
    # Validate the frozen report before any annotation can mutate it.  A
    # report from a different NVARC run must never authorize replacements in
    # the current submission.
    _validate_frozen_slots(new_slots, submission, challenges)
    decoded = _decoded_map(decoded_results)
    rows: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    excluded_counts: Counter[str] = Counter()
    holes: list[str] = []

    for task_id in sorted(submission):
        task_rows = submission.get(task_id)
        if not isinstance(task_rows, list):
            continue
        slot_rows = new_slots.get(task_id)
        if not isinstance(slot_rows, list):
            for test_index in range(len(task_rows)):
                excluded.append({"task_id": task_id, "test_index": test_index, "reason": "slot_report_missing"})
                excluded_counts["slot_report_missing"] += 1
            continue
        for test_index, baseline_row in enumerate(task_rows):
            query = _query_key(str(task_id), test_index)
            if test_index >= len(slot_rows) or not isinstance(slot_rows[test_index], Mapping):
                reason = "slot_row_missing"
                excluded.append({"task_id": task_id, "test_index": test_index, "query": query, "reason": reason})
                excluded_counts[reason] += 1
                continue
            slot_row = slot_rows[test_index]
            empty = list(slot_row.get("empty", []))
            if empty:
                # Record every existing hole, including attempt-1-only holes
                # and rows excluded from KGMon ranking, so the receipt's order
                # is complete.  Missing rows never enter the ranking cohort.
                holes.append(query)
            if "attempt_1" not in slot_row.get("kept", []):
                reason = "no_retained_first_answer"
                excluded.append(
                    {
                        "task_id": task_id,
                        "test_index": test_index,
                        "query": query,
                        "reason": reason,
                        "excluded_reason": reason,
                        "missing_slots": empty,
                    }
                )
                excluded_counts[reason] += 1
                continue
            baseline_grid = baseline_row.get("attempt_1") if isinstance(baseline_row, Mapping) else None
            baseline_key = _grid_key(baseline_grid)
            if baseline_key is None:
                reason = "invalid_primary_grid"
                excluded.append({"task_id": task_id, "test_index": test_index, "query": query, "reason": reason})
                excluded_counts[reason] += 1
                continue

            samples = _samples_for_query(decoded, query)
            groups, status_counts, invalid_grid_count = _candidate_groups(samples)
            if baseline_key not in groups:
                reason = "baseline_grid_not_found"
                excluded.append({"task_id": task_id, "test_index": test_index, "query": query, "reason": reason,
                                 "decoded_sample_count": len(samples), "distinct_candidate_count": len(groups),
                                 "invalid_grid_count": invalid_grid_count})
                excluded_counts[reason] += 1
                continue

            group_scores: dict[tuple[tuple[int, ...], ...], float] = {}
            score_errors: Counter[str] = Counter()
            for grid_key, group in groups.items():
                score, error = _score_group(group, getter_kgmon)
                if score is None:
                    score_errors[error or "unknown_score"] += 1
                else:
                    group_scores[grid_key] = score
            baseline_score, baseline_error = _score_group(groups[baseline_key], getter_kgmon)
            row_base = {
                "task_id": task_id,
                "test_index": test_index,
                "query": query,
                "baseline_grid": _grid_list(baseline_grid),
                "score_sample_count": len(groups[baseline_key]),
                "decoded_sample_count": len(samples),
                "distinct_candidate_count": len(groups),
                "finite_candidate_count": len(group_scores),
                "unknown_candidate_count": len(groups) - len(group_scores),
                "score_metadata_counts": dict(status_counts),
                "invalid_grid_count": invalid_grid_count,
                "score": baseline_score,
                "top1_score": baseline_score,
            }
            if baseline_error is not None:
                reason = (
                    "baseline_score_unknown"
                    if baseline_error.startswith("metadata_unknown:")
                    or baseline_error in {"missing_score_metadata", "nonfinite_score"}
                    else baseline_error
                )
                row_base.update({"eligible": False, "selected": False, "excluded_reason": reason})
                excluded.append(row_base)
                excluded_counts[reason] += 1
                continue
            if score_errors:
                reason = "competing_score_unknown"
                row_base.update({"eligible": False, "selected": False, "excluded_reason": reason,
                                 "score_errors": dict(score_errors)})
                excluded.append(row_base)
                excluded_counts[reason] += 1
                continue

            max_score = max(group_scores.values())
            higher = [grid for grid, score in group_scores.items() if score > baseline_score + _EPS]
            if higher:
                reason = "baseline_not_top1"
                row_base.update({"eligible": False, "selected": False, "excluded_reason": reason,
                                 "max_candidate_score": max_score,
                                 "higher_candidate_count": len(higher)})
                excluded.append(row_base)
                excluded_counts[reason] += 1
                continue

            ties = sum(abs(score - max_score) <= _EPS for score in group_scores.values())
            row_base.update({"eligible": True, "selected": False, "excluded_reason": None,
                             "max_candidate_score": max_score, "top1_tie_count": ties,
                             "tie_for_top1": ties > 1})
            rows.append(row_base)

    select_count = math.ceil(fraction * len(rows)) if rows else 0
    ranked = sorted(rows, key=lambda item: (float(item["score"]), str(item["task_id"]), int(item["test_index"])))
    selected = ranked[:select_count]
    selected_keys = {(item["task_id"], item["test_index"]) for item in selected}
    boundary_score = float(selected[-1]["score"]) if selected else None
    # A tie matters when the next ranked row has the same score as the last
    # admitted row, even if the total number of tied rows does not exceed the
    # cutoff because some tied rows may be above the boundary.
    boundary_tie = bool(
        selected
        and len(ranked) > select_count
        and abs(float(ranked[select_count]["score"]) - boundary_score) <= _EPS
    )

    for item in rows:
        item["selected"] = (item["task_id"], item["test_index"]) in selected_keys
        if item["selected"]:
            task_id, test_index = item["task_id"], item["test_index"]
            slot_row = new_slots[task_id][test_index]
            attempt_2_kept = "attempt_2" in slot_row.get("kept", []) and "attempt_2" not in slot_row.get("empty", [])
            admission = {
                "selected": True,
                "metric": "score_kgmon",
                "top1_score": float(item["score"]),
                "top1_grid": deepcopy(item["baseline_grid"]),
                "sample_count": int(item["score_sample_count"]),
                "top1_tie_count": int(item["top1_tie_count"]),
                "replacement_guard": {
                    "slot": "attempt_2",
                    "require_new_valid_grid": True,
                    "preserve_if_duplicate": True,
                    "must_differ_from_baseline_attempts": (
                        ["attempt_1", "attempt_2"] if attempt_2_kept else ["attempt_1"]
                    ),
                },
            }
            slot_row["kgmon_admission"] = admission
            if attempt_2_kept:
                slot_row["replaceable"] = ["attempt_2"]
                item["admission_mode"] = "replace_attempt_2_only"
                item["replaceable"] = ["attempt_2"]
            else:
                item["admission_mode"] = "existing_hole_priority"
                item["replaceable"] = []

    selected_order = [
        {"task_id": item["task_id"], "test_index": item["test_index"], "query": item["query"],
         "score": float(item["score"]), "admission_mode": item.get("admission_mode"),
         "replaceable": item.get("replaceable", [])}
        for item in selected
    ]
    selected_task_order = list(dict.fromkeys(item["task_id"] for item in selected))
    selected_queries = {item["query"] for item in selected}
    hole_order = [query for query in holes if query not in selected_queries]

    # Keep the report shape supplied by the caller, including all unrelated
    # receipt fields.  Only selected rows gain annotations.
    output_slots: dict[str, Any] = wrapped if wrapped is not None else new_slots
    unknown_counts: Counter[str] = Counter()
    for item in rows + excluded:
        for status, count in (item.get("score_metadata_counts") or {}).items():
            if status not in {"score_aug", "beam_score"}:
                unknown_counts[status] += int(count)
        for error, count in (item.get("score_errors") or {}).items():
            unknown_counts[error] += int(count)
        reason = item.get("excluded_reason")
        if reason in {"getter_error", "nonfinite_score"} or (
            isinstance(reason, str) and reason.startswith("getter_error:")
        ):
            unknown_counts[reason] += 1
    unknown_score_count = sum(unknown_counts.values())
    receipt = {
        "format_version": 1,
        "eligibility_policy": "retained-first-answer-with-finite-kgmon-v2",
        "metric": "score_kgmon",
        "score_direction": "higher_is_better; select_lowest_scores_first",
        "fraction": fraction,
        "eligible_count": len(rows),
        "select_count": select_count,
        "selected_count": len(selected),
        "selected_query_ids": [item["query"] for item in selected],
        "selected_task_order": selected_task_order,
        "selected_order": selected_order,
        "existing_hole_order_after_selected": hole_order,
        "boundary_score": boundary_score,
        "boundary_tie": boundary_tie,
        "cutoff_score": boundary_score,
        "cutoff_tie": boundary_tie,
        "all_rows": rows + excluded,
        "scores": rows + excluded,
        "selected_ids": [item["query"] for item in selected],
        "excluded": excluded,
        "excluded_counts": dict(excluded_counts),
        "unknown_counts": dict(unknown_counts),
        "unknown_score_count": unknown_score_count,
        "labels_used_for_selection": False,
        "label_use": False,
        "label_free": True,
        "baseline_submission_sha256": _sha256(submission),
        "challenge_input_only_sha256": _sha256(_challenge_inputs(challenges)),
        "input_only_challenge_sha256": _sha256(_challenge_inputs(challenges)),
        "challenge_digest_scope": "train/test input fields only; outputs omitted",
        "slot_report_baseline_sha256": _sha256(slots),
        "replacement_policy": (
            "replace attempt_2 only with a new valid grid differing from every "
            "existing baseline attempt; otherwise preserve baseline"
        ),
    }
    return output_slots, receipt


__all__ = ["DEFAULT_FRACTION", "prepare_kgmon_admission"]
