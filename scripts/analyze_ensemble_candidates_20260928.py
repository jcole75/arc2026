#!/usr/bin/env python3
"""Compare saved ARC top-two submissions with label-blind merge policies.

The merge stage only sees challenge structure and saved predictions.  Solutions
are loaded after every merged submission has been written and hashed.  This
keeps the output candidates frozen before any score-dependent report is made.

The script is deliberately host-side and deterministic.  It does not launch
models, choose a runtime dispatch, or modify an input submission.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any


METHODS = ("primary", "hole_fill", "one_each_distinct", "rank_vote", "low_quartile")
ATTEMPT_KEYS = ("attempt_1", "attempt_2")
SLOT_ROW_KEYS = ("kept", "empty", "attempt_1", "attempt_2")
SLOT_META_KEYS = ("grid", "occurrences", "copy_input", "keep")
SLOT_ROW_ALLOWED_EXTRAS = ("kgmon_admission", "replaceable")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read JSON from {path}: {exc}") from exc


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_json(value: Any) -> str:
    return _sha256_bytes(_canonical_json(value))


def _production_sha256(value: Any) -> str:
    """Match ``arcsmith_kgmon_admission._sha256`` for bound receipts.

    The production helper hashes compact, sorted JSON without the newline that
    this report writer uses for its canonical files.  A slot report may carry
    that digest, so validating it with ``_sha256_json`` would reject a valid
    baseline (or accept a stale one if both sides used different serializers).
    """
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_empty_grid(grid: Any) -> bool:
    return grid is None or grid == []


def _validate_grid(grid: Any, *, path: str, allow_empty: bool) -> None:
    if _is_empty_grid(grid):
        if allow_empty:
            return
        raise ValueError(f"{path}: empty grid is not allowed")
    if not isinstance(grid, list) or not grid:
        raise ValueError(f"{path}: expected a non-empty list of rows")
    if len(grid) > 30:
        raise ValueError(f"{path}: grid height exceeds 30")
    width: int | None = None
    for row_index, row in enumerate(grid):
        if not isinstance(row, list) or not row:
            raise ValueError(f"{path}: row {row_index} must be a non-empty list")
        if width is None:
            width = len(row)
            if width > 30:
                raise ValueError(f"{path}: grid width exceeds 30")
        elif len(row) != width:
            raise ValueError(f"{path}: grid is not rectangular")
        for col_index, cell in enumerate(row):
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                raise ValueError(f"{path}[{row_index}][{col_index}]: expected ARC color 0..9")


def _validate_challenges(challenges: Any) -> dict[str, Any]:
    if not isinstance(challenges, dict) or not challenges:
        raise ValueError("challenges: expected a non-empty task mapping")
    for task_id, task in challenges.items():
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("challenges: task IDs must be non-empty strings")
        if not isinstance(task, dict) or set(task) != {"train", "test"}:
            raise ValueError(f"challenges[{task_id}]: expected exactly train and test fields")
        if not isinstance(task["train"], list) or not isinstance(task["test"], list) or not task["test"]:
            raise ValueError(f"challenges[{task_id}]: train/test must be lists and test cannot be empty")
        for test_index, test_case in enumerate(task["test"]):
            if not isinstance(test_case, dict) or set(test_case) != {"input"}:
                raise ValueError(f"challenges[{task_id}].test[{test_index}]: expected exactly input")
            _validate_grid(
                test_case["input"],
                path=f"challenges[{task_id}].test[{test_index}].input",
                allow_empty=False,
            )
    return challenges


def _validate_submission(
    submission: Any,
    challenges: dict[str, Any],
    *,
    name: str,
    allow_empty: bool,
) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(submission, dict):
        raise ValueError(f"{name}: expected a task mapping")
    expected_tasks = set(challenges)
    if set(submission) != expected_tasks:
        missing = sorted(expected_tasks - set(submission))
        extra = sorted(set(submission) - expected_tasks)
        raise ValueError(f"{name}: task IDs differ; missing={missing[:3]} extra={extra[:3]}")
    for task_id, rows in submission.items():
        if not isinstance(rows, list) or len(rows) != len(challenges[task_id]["test"]):
            raise ValueError(
                f"{name}[{task_id}]: expected {len(challenges[task_id]['test'])} query rows"
            )
        for query_index, row in enumerate(rows):
            if not isinstance(row, dict) or set(row) != set(ATTEMPT_KEYS):
                raise ValueError(f"{name}[{task_id}][{query_index}]: expected exactly attempt_1 and attempt_2")
            for attempt in ATTEMPT_KEYS:
                _validate_grid(
                    row[attempt],
                    path=f"{name}[{task_id}][{query_index}].{attempt}",
                    allow_empty=allow_empty,
                )
    return submission


def _grid_key(grid: Any) -> str:
    return json.dumps(grid, sort_keys=True, separators=(",", ":"))


def _copy_grid(grid: Any) -> Any:
    return copy.deepcopy(grid)


def _query_key(task_id: str, query_index: int) -> str:
    return f"{task_id}::{query_index}"


def _slot_key(task_id: str, query_index: int, attempt: str) -> str:
    return f"{task_id}::{query_index}::{attempt}"


def _validate_slot_report(  # noqa: PLR0912
    slot_report: Any,
    primary: dict[str, list[dict[str, Any]]],
    challenges: dict[str, Any],
) -> set[str]:
    """Validate bound slot provenance and honor authoritative kept/empty status.

    Production preserves valid nonzero candidates even when occurrence
    sidecars are absent. Grid equality with the input alone is not a fallback.
    """
    if not isinstance(slot_report, dict) or not isinstance(slot_report.get("slots"), dict):
        raise ValueError("primary_slot_report: expected an object with a slots mapping")
    bound_baseline = slot_report.get("baseline_submission_sha256")
    if bound_baseline is not None and (
        not isinstance(bound_baseline, str) or bound_baseline != _production_sha256(primary)
    ):
        raise ValueError("primary_slot_report: baseline submission digest does not match primary")
    slots = slot_report["slots"]
    if set(slots) != set(challenges):
        missing = sorted(set(challenges) - set(slots))
        extra = sorted(set(slots) - set(challenges))
        raise ValueError(f"primary_slot_report.slots: task IDs differ; missing={missing[:3]} extra={extra[:3]}")

    missing_slots: set[str] = set()
    for task_id, challenge in challenges.items():
        rows = slots[task_id]
        if not isinstance(rows, list) or len(rows) != len(challenge["test"]):
            raise ValueError(
                f"primary_slot_report.slots[{task_id}]: expected {len(challenge['test'])} query rows"
            )
        for query_index, row in enumerate(rows):
            if not isinstance(row, dict) or not set(SLOT_ROW_KEYS).issubset(row):
                raise ValueError(
                    f"primary_slot_report.slots[{task_id}][{query_index}]: "
                    f"missing one of {', '.join(SLOT_ROW_KEYS)}"
                )
            extras = set(row).difference(SLOT_ROW_KEYS)
            if extras.difference(SLOT_ROW_ALLOWED_EXTRAS):
                raise ValueError(
                    f"primary_slot_report.slots[{task_id}][{query_index}]: "
                    f"unexpected annotation keys {sorted(extras.difference(SLOT_ROW_ALLOWED_EXTRAS))}"
                )
            kept = row["kept"]
            empty = row["empty"]
            if (
                not isinstance(kept, list)
                or not isinstance(empty, list)
                or set(kept) & set(empty)
                or set(kept) | set(empty) != set(ATTEMPT_KEYS)
                or any(attempt not in ATTEMPT_KEYS for attempt in [*kept, *empty])
                ):
                raise ValueError(
                    f"primary_slot_report.slots[{task_id}][{query_index}]: kept/empty must partition attempts"
                )
            replaceable = row.get("replaceable")
            if replaceable is not None:
                if not isinstance(replaceable, list) or any(
                    attempt not in ATTEMPT_KEYS for attempt in replaceable
                ):
                    raise ValueError(
                        f"primary_slot_report.slots[{task_id}][{query_index}]: "
                        "replaceable must be a list of attempt names"
                    )
                if set(replaceable) - {"attempt_2"}:
                    raise ValueError(
                        f"primary_slot_report.slots[{task_id}][{query_index}]: "
                        "only attempt_2 may be replaceable"
                    )
                if replaceable and set(kept) != set(ATTEMPT_KEYS):
                    raise ValueError(
                        f"primary_slot_report.slots[{task_id}][{query_index}]: "
                        "replaceable attempt_2 requires both primary slots"
                    )
            admission = row.get("kgmon_admission")
            if admission is not None:
                if not isinstance(admission, dict) or admission.get("metric") != "score_kgmon":
                    raise ValueError(
                        f"primary_slot_report.slots[{task_id}][{query_index}]: invalid kgmon admission"
                    )
                admitted_score = _extract_score(admission)
                if admitted_score is None:
                    raise ValueError(
                        f"primary_slot_report.slots[{task_id}][{query_index}]: "
                        "kgmon top1_score must be finite"
                    )
                admitted_grid = admission.get("top1_grid")
                if _grid_key(admitted_grid) != _grid_key(row["attempt_1"]["grid"]):
                    raise ValueError(
                        f"primary_slot_report.slots[{task_id}][{query_index}]: "
                        "kgmon top1_grid is not bound to attempt_1"
                    )
            for attempt in ATTEMPT_KEYS:
                metadata = row[attempt]
                if not isinstance(metadata, dict) or set(metadata) != set(SLOT_META_KEYS):
                    raise ValueError(
                        f"primary_slot_report.slots[{task_id}][{query_index}].{attempt}: "
                        f"expected exactly {', '.join(SLOT_META_KEYS)}"
                    )
                _validate_grid(
                    metadata["grid"],
                    path=f"primary_slot_report.slots[{task_id}][{query_index}].{attempt}.grid",
                    allow_empty=False,
                )
                primary_grid = primary[task_id][query_index][attempt]
                if _grid_key(metadata["grid"]) != _grid_key(primary_grid):
                    raise ValueError(
                        f"primary_slot_report.slots[{task_id}][{query_index}].{attempt}.grid "
                        "does not match primary submission"
                    )
                occurrences = metadata["occurrences"]
                if isinstance(occurrences, bool) or not isinstance(occurrences, int) or occurrences < 0:
                    raise ValueError(
                        f"primary_slot_report.slots[{task_id}][{query_index}].{attempt}.occurrences "
                        "must be a non-negative integer"
                    )
                if not isinstance(metadata["copy_input"], bool) or not isinstance(metadata["keep"], bool):
                    raise ValueError(
                        f"primary_slot_report.slots[{task_id}][{query_index}].{attempt}: "
                        "copy_input and keep must be booleans"
                    )
                if metadata["keep"] != (attempt in kept):
                    raise ValueError("slot keep flag contradicts kept/empty partition")
                if metadata["grid"] == [[0]] and occurrences == 0 and metadata["keep"]:
                    raise ValueError("undecoded zero placeholder cannot be marked kept")
                if not metadata["keep"]:
                    missing_slots.add(_slot_key(task_id, query_index, attempt))
    return missing_slots


def _source_candidates(
    primary: dict[str, list[dict[str, Any]]],
    secondaries: list[dict[str, list[dict[str, Any]]]],
    task_id: str,
    query_index: int,
    primary_missing_slots: set[str] | None = None,
) -> list[Any]:
    missing = primary_missing_slots or set()
    rows = [primary[task_id][query_index], *(secondary[task_id][query_index] for secondary in secondaries)]
    candidates: list[Any] = []
    for source_index, row in enumerate(rows):
        for attempt in ATTEMPT_KEYS:
            if source_index == 0 and _slot_key(task_id, query_index, attempt) in missing:
                continue
            grid = row[attempt]
            if not _is_empty_grid(grid) and _grid_key(grid) not in {_grid_key(item) for item in candidates}:
                candidates.append(_copy_grid(grid))
    return candidates


def _secondary_candidates(
    secondaries: list[dict[str, list[dict[str, Any]]]], task_id: str, query_index: int
) -> list[Any]:
    candidates: list[Any] = []
    seen: set[str] = set()
    for secondary in secondaries:
        row = secondary[task_id][query_index]
        for attempt in ATTEMPT_KEYS:
            grid = row[attempt]
            if _is_empty_grid(grid):
                continue
            key = _grid_key(grid)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(_copy_grid(grid))
    return candidates


def _first_distinct(candidates: list[Any], excluded: list[Any]) -> Any | None:
    excluded_keys = {_grid_key(grid) for grid in excluded if not _is_empty_grid(grid)}
    for candidate in candidates:
        if _grid_key(candidate) not in excluded_keys:
            return _copy_grid(candidate)
    return None


def _merge_primary(primary: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    return copy.deepcopy(primary)


def _merge_hole_fill(
    primary: dict[str, list[dict[str, Any]]],
    secondaries: list[dict[str, list[dict[str, Any]]]],
    primary_missing_slots: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    # This method is also used as the common first phase for every other
    # policy.  With a slot report, [[0]] can be a real answer, so only the
    # explicit occurrence map decides which slots need filling.
    return _hole_filled_merge(primary, secondaries, primary_missing_slots or set())


def _fill_missing_slots(
    secondaries: list[dict[str, list[dict[str, Any]]]],
    result: dict[str, list[dict[str, Any]]],
    primary_missing_slots: set[str],
) -> set[str]:
    """Fill every explicitly missing primary slot from secondary candidates.

    A valid primary slot is retained.  If both primary slots are missing, the
    first secondary candidate is used for slot one and a distinct candidate is
    preferred for slot two; a duplicate is allowed when it is the only real
    candidate.  A missing slot with no secondary candidate remains the valid
    ``[[0]]`` sentinel and is marked unfilled for scoring.
    """
    filled: set[str] = set()
    for task_id, rows in result.items():
        for query_index, row in enumerate(rows):
            candidates = _secondary_candidates(secondaries, task_id, query_index)
            if not candidates:
                continue
            attempt1_key = _slot_key(task_id, query_index, "attempt_1")
            attempt2_key = _slot_key(task_id, query_index, "attempt_2")
            if attempt1_key in primary_missing_slots:
                fill = _first_distinct(candidates, [row["attempt_2"]])
                if fill is None:
                    fill = _copy_grid(candidates[0])
                row["attempt_1"] = fill
                filled.add(attempt1_key)
            if attempt2_key in primary_missing_slots:
                fill = _first_distinct(candidates, [row["attempt_1"]])
                if fill is None:
                    fill = _copy_grid(candidates[0])
                row["attempt_2"] = fill
                filled.add(attempt2_key)
    return filled


def _hole_filled_merge(
    primary: dict[str, list[dict[str, Any]]],
    secondaries: list[dict[str, list[dict[str, Any]]]],
    primary_missing_slots: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    result = _merge_primary(primary)
    filled = _fill_missing_slots(secondaries, result, primary_missing_slots)
    return result, filled


def _merge_one_each_distinct(
    primary: dict[str, list[dict[str, Any]]],
    secondaries: list[dict[str, list[dict[str, Any]]]],
    primary_missing_slots: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    return _merge_one_each_distinct_with_missing(primary, secondaries, primary_missing_slots or set())


def _merge_one_each_distinct_with_missing(
    primary: dict[str, list[dict[str, Any]]],
    secondaries: list[dict[str, list[dict[str, Any]]]],
    primary_missing_slots: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    result, filled = _hole_filled_merge(primary, secondaries, primary_missing_slots)
    for task_id, rows in result.items():
        for query_index, row in enumerate(rows):
            candidates = _secondary_candidates(secondaries, task_id, query_index)
            fill = _first_distinct(candidates, [row["attempt_1"]])
            if fill is not None:
                row["attempt_2"] = fill
    return result, filled


def _merge_rank_vote(
    primary: dict[str, list[dict[str, Any]]],
    secondaries: list[dict[str, list[dict[str, Any]]]],
    primary_missing_slots: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    return _merge_rank_vote_with_missing(primary, secondaries, primary_missing_slots or set())


def _merge_rank_vote_with_missing(
    primary: dict[str, list[dict[str, Any]]],
    secondaries: list[dict[str, list[dict[str, Any]]]],
    primary_missing_slots: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    result, filled = _hole_filled_merge(primary, secondaries, primary_missing_slots)
    sources = [primary, *secondaries]
    for task_id, rows in result.items():
        for query_index, row in enumerate(rows):
            scores: dict[str, list[float]] = {}
            grids: dict[str, Any] = {}
            for source_index, source in enumerate(sources):
                source_row = source[task_id][query_index]
                seen: set[str] = set()
                for rank, attempt in enumerate(ATTEMPT_KEYS, start=1):
                    if source_index == 0 and _slot_key(task_id, query_index, attempt) in primary_missing_slots:
                        continue
                    grid = source_row[attempt]
                    if _is_empty_grid(grid):
                        continue
                    key = _grid_key(grid)
                    if key in seen:
                        continue
                    seen.add(key)
                    grids[key] = _copy_grid(grid)
                    # Every source has equal weight; earlier rank receives a
                    # small deterministic tie-break contribution.
                    scores.setdefault(key, []).append(1.0 + (1.0 / (rank * 1000.0)) - source_index / 1_000_000.0)
            primary_first_key = _grid_key(row["attempt_1"])
            ranked = sorted(
                (key for key in scores if key != primary_first_key),
                key=lambda key: (sum(scores[key]), len(scores[key]), key),
                reverse=True,
            )
            if ranked:
                row["attempt_2"] = grids[ranked[0]]
    return result, filled


def _extract_score(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        score = float(value)
    elif isinstance(value, dict):
        score = None
        for key in (
            "top1_score",
            "actual_top1_kgmon",
            "top1_kgmon",
            "kgmon",
            "score",
            "value",
        ):
            if key in value and isinstance(value[key], (int, float)) and not isinstance(value[key], bool):
                score = float(value[key])
                break
        if score is None:
            return None
    else:
        return None
    return score if math.isfinite(score) else None


def _production_kgmon_scores(payload, primary, challenges):
    """Bind the actual production receipt and ignore explicitly excluded rows."""
    if primary is None or challenges is None:
        raise ValueError("production KGMon receipt requires primary and challenges")
    if payload.get("baseline_submission_sha256") != _production_sha256(primary):
        raise ValueError("KGMon receipt baseline digest does not match primary")
    inputs = [
        {"task_id": task_id,
         "train": [{"input": pair["input"]} for pair in challenges[task_id]["train"]],
         "test": [{"input": pair["input"]} for pair in challenges[task_id]["test"]]}
        for task_id in sorted(challenges)
    ]
    if payload.get("challenge_input_only_sha256") != _production_sha256(inputs):
        raise ValueError("KGMon receipt challenge digest does not match panel")
    if payload.get("labels_used_for_selection") is not False or payload.get("fraction") != 0.25:
        raise ValueError("KGMon receipt must be label-free with fraction 0.25")
    rows = payload.get("all_rows")
    if not isinstance(rows, list):
        raise ValueError("KGMon receipt all_rows must be a list")
    result, ranked = {}, []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("KGMon receipt contains a non-record row")
        # A finite baseline score can still be ineligible: for example another
        # candidate has an unknown score, or the baseline is not actually top1.
        if row.get("eligible") is not True:
            continue
        task_id, index = row.get("task_id"), row.get("test_index")
        if (task_id not in primary or type(index) is not int
                or not 0 <= index < len(primary[task_id])):
            raise ValueError("KGMon eligible row has invalid task/query identity")
        query = f"{task_id}_{index}"
        score = _extract_score(row.get("score"))
        if (row.get("query") != query or score is None
                or row.get("top1_score") != score
                or row.get("baseline_grid") != primary[task_id][index]["attempt_1"]
                or type(row.get("score_sample_count")) is not int
                or row["score_sample_count"] < 1):
            raise ValueError("KGMon eligible row is not bound to a finite returned top1")
        key = _query_key(task_id, index)
        if key in result:
            raise ValueError("duplicate KGMon eligible query")
        result[key] = score
        ranked.append((score, task_id, index, query))
    ranked.sort()
    count = math.ceil(len(ranked) * 0.25)
    selected = [row[3] for row in ranked[:count]]
    if (payload.get("eligible_count") != len(ranked)
            or payload.get("selected_count") != count
            or payload.get("selected_query_ids") != selected):
        raise ValueError("KGMon receipt selection does not match eligible cohort")
    return result


def _load_kgmon_scores(path: Path | None, *, primary=None, challenges=None) -> dict[str, float]:
    if path is None:
        return {}
    payload = _read_json(path)
    if isinstance(payload, dict) and "kgmon_admission" in payload:
        nested = payload["kgmon_admission"]
        if not isinstance(nested, dict) or nested.get("metric") != "score_kgmon":
            raise ValueError("wrapped KGMon receipt is missing its production admission")
        return _production_kgmon_scores(nested, primary, challenges)
    if isinstance(payload, dict) and payload.get("metric") == "score_kgmon":
        return _production_kgmon_scores(payload, primary, challenges)
    result: dict[str, float] = {}

    def add_record(row: dict[str, Any], fallback_index: int) -> None:
        """Add a helper/admission record without assuming one query schema.

        The frozen admission helper emits ``task_id`` + ``test_index`` and a
        ``query`` string such as ``task_id_0``.  Downloaded admission reports
        may instead wrap rows under ``records`` and use ``query`` as the
        integer test index.  Store the canonical key plus common separators so
        the score lookup remains independent of that serialization detail.
        """
        score = _extract_score(row)
        if score is None:
            return
        task_id = row.get("task_id") or row.get("task")
        query_value = row.get("query")
        query_index = None
        if isinstance(query_value, int) and not isinstance(query_value, bool):
            query_index = query_value
        if query_index is None:
            for field in ("query_index", "test_index", "task_index", "index"):
                candidate = row.get(field)
                if isinstance(candidate, int) and not isinstance(candidate, bool):
                    query_index = candidate
                    break
        if isinstance(task_id, str) and task_id:
            if isinstance(query_value, str) and query_value:
                # A fully qualified query id is already useful as-is.  A
                # numeric string is treated as a test index below.
                if not query_value.isdigit():
                    result[query_value] = score
                    if query_value.startswith(f"{task_id}_"):
                        result[f"{task_id}::{query_value.rsplit('_', 1)[-1]}"] = score
                    return
                query_index = int(query_value)
            if query_index is not None:
                canonical = _query_key(task_id, query_index)
                result[canonical] = score
                result[f"{task_id}_{query_index}"] = score
                result[f"{task_id}/{query_index}"] = score
                result[f"{task_id}:{query_index}"] = score
                return
        # Keep unqualified rows available for callers that intentionally use
        # positional keys, while _kgmon_score will never confuse them with a
        # task/query lookup.
        result[str(fallback_index)] = score

    def visit(value: Any, fallback_index: int = 0) -> None:
        if isinstance(value, list):
            for index, row in enumerate(value):
                if isinstance(row, dict):
                    add_record(row, fallback_index + index)
                else:
                    visit(row, fallback_index + index)
            return
        if not isinstance(value, dict):
            return
        # A record can itself be nested under a records/rows wrapper.  Do not
        # treat the wrapper metadata as a score map.
        if _extract_score(value) is not None:
            add_record(value, fallback_index)
        for key, child in value.items():
            if key in {"records", "rows", "scores", "query_scores", "by_query", "admissions"}:
                visit(child, fallback_index)
                continue
            score = _extract_score(child)
            if score is not None:
                result[str(key)] = score
            elif isinstance(child, (dict, list)):
                visit(child, fallback_index)

    if isinstance(payload, (dict, list)):
        visit(payload)
        return result
    raise ValueError(f"KGMon scores at {path} must be a mapping or record list")


def _kgmon_score(scores: dict[str, float], task_id: str, query_index: int) -> float | None:
    query_key = _query_key(task_id, query_index)
    for key in (query_key, f"{task_id}/{query_index}", f"{task_id}:{query_index}"):
        if key in scores:
            return scores[key]
    # Admission receipts use ``query=task_index`` and serialize the resulting
    # id as ``task_id_0``.  Keep this alias explicit rather than relying on a
    # broad prefix match that could merge distinct task IDs.
    return scores.get(f"{task_id}_{query_index}")


def _novel_secondary_candidate(
    primary_row: dict[str, Any],
    secondaries: list[dict[str, list[dict[str, Any]]]],
    task_id: str,
    query_index: int,
    primary_missing_slots: set[str] | None = None,
) -> Any | None:
    missing = primary_missing_slots or set()
    excluded = [
        primary_row[attempt]
        for attempt in ATTEMPT_KEYS
        if _slot_key(task_id, query_index, attempt) not in missing
    ]
    candidates: list[Any] = []
    for secondary in secondaries:
        row = secondary[task_id][query_index]
        candidates.extend(_copy_grid(row[attempt]) for attempt in ATTEMPT_KEYS if not _is_empty_grid(row[attempt]))
    return _first_distinct(candidates, excluded)


def _merge_low_quartile(
    primary: dict[str, list[dict[str, Any]]],
    secondaries: list[dict[str, list[dict[str, Any]]]],
    kgmon_scores: dict[str, float],
    primary_missing_slots: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], set[str]]:
    missing = primary_missing_slots or set()
    result, filled = _hole_filled_merge(primary, secondaries, missing)
    eligible: list[tuple[float, str, int]] = []
    for task_id, rows in primary.items():
        for query_index, _row in enumerate(rows):
            if any(_slot_key(task_id, query_index, attempt) in missing for attempt in ATTEMPT_KEYS):
                # Low-quartile routing is only for fully answered primary
                # pairs.  Missing-only work was already handled above.
                continue
            score = _kgmon_score(kgmon_scores, task_id, query_index)
            # The quartile denominator is the complete, finite-score primary
            # cohort.  Candidate novelty is a replacement guard applied only
            # after selection; a duplicate/absent secondary must not move the
            # quartile cutoff or cause a different query to be selected.
            if score is not None:
                eligible.append((score, task_id, query_index))
    eligible.sort(key=lambda item: (item[0], item[1], item[2]))
    selected_count = math.ceil(len(eligible) * 0.25) if eligible else 0
    selected = eligible[:selected_count]
    selected_keys = {_query_key(task_id, query_index) for _score, task_id, query_index in selected}
    replacement_keys: list[str] = []
    selected_without_novel: list[str] = []
    for _score, task_id, query_index in selected:
        row = result[task_id][query_index]
        candidate = _novel_secondary_candidate(
            row, secondaries, task_id, query_index, missing
        )
        if candidate is not None:
            row["attempt_2"] = candidate
            replacement_keys.append(_query_key(task_id, query_index))
        else:
            selected_without_novel.append(_query_key(task_id, query_index))
    return result, {
        "available": bool(kgmon_scores),
        "eligible_count": len(eligible),
        "selected_count": selected_count,
        "selected_query_keys": sorted(selected_keys),
        "eligible_query_keys": [_query_key(task_id, query_index) for _score, task_id, query_index in eligible],
        "replacement_query_keys": sorted(replacement_keys),
        "selected_without_novel_candidate": sorted(selected_without_novel),
    }, filled


def build_merges(
    challenges: dict[str, Any],
    primary: dict[str, list[dict[str, Any]]],
    secondaries: list[dict[str, list[dict[str, Any]]]],
    kgmon_scores: dict[str, float] | None = None,
    primary_slot_report: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """Build all methods without reading labels or solutions."""
    _validate_challenges(challenges)
    _validate_submission(primary, challenges, name="primary", allow_empty=False)
    for index, secondary in enumerate(secondaries):
        _validate_submission(secondary, challenges, name=f"secondary[{index}]", allow_empty=True)
    primary_missing_slots = (
        _validate_slot_report(primary_slot_report, primary, challenges)
        if primary_slot_report is not None
        else set()
    )
    hole_fill, hole_filled = _merge_hole_fill(primary, secondaries, primary_missing_slots)
    one_each, one_each_filled = _merge_one_each_distinct(
        primary, secondaries, primary_missing_slots
    )
    rank_vote, rank_vote_filled = _merge_rank_vote(primary, secondaries, primary_missing_slots)
    low_quartile, low_quartile_info, low_quartile_filled = _merge_low_quartile(
        primary, secondaries, kgmon_scores or {}, primary_missing_slots
    )
    methods = {
        "primary": _merge_primary(primary),
        "hole_fill": hole_fill,
        "one_each_distinct": one_each,
        "rank_vote": rank_vote,
        "low_quartile": low_quartile,
    }
    filled_by_method = {
        "primary": set(),
        "hole_fill": hole_filled,
        "one_each_distinct": one_each_filled,
        "rank_vote": rank_vote_filled,
        "low_quartile": low_quartile_filled,
    }
    for name, submission in methods.items():
        _validate_submission(submission, challenges, name=name, allow_empty=False)
    return methods, {
        "primary_missing_slots": sorted(primary_missing_slots),
        "primary_missing_slot_count": len(primary_missing_slots),
        "method_missing_slots": {
            name: sorted(primary_missing_slots - filled_by_method[name]) for name in METHODS
        },
        "low_quartile": low_quartile_info,
    }


def _load_solutions(path: Path, challenges: dict[str, Any]) -> dict[str, list[Any]]:
    solutions = _read_json(path)
    if not isinstance(solutions, dict) or set(solutions) != set(challenges):
        raise ValueError("solutions: task IDs must exactly match challenges")
    for task_id, rows in solutions.items():
        if not isinstance(rows, list) or len(rows) != len(challenges[task_id]["test"]):
            raise ValueError(f"solutions[{task_id}]: query count differs from challenges")
        for query_index, grid in enumerate(rows):
            _validate_grid(grid, path=f"solutions[{task_id}][{query_index}]", allow_empty=False)
    return solutions


def _score_submission(
    submission: dict[str, list[dict[str, Any]]],
    solutions: dict[str, list[Any]],
    missing_slots: set[str] | None = None,
) -> dict[str, Any]:
    missing = missing_slots or set()
    query_count = 0
    top1_hits: list[str] = []
    top2_hits: list[str] = []
    task_rows: dict[str, dict[str, float]] = {}
    for task_id, rows in submission.items():
        top1 = top2 = 0
        for query_index, row in enumerate(rows):
            key = _query_key(task_id, query_index)
            target = solutions[task_id][query_index]
            first_hit = (
                _slot_key(task_id, query_index, "attempt_1") not in missing
                and row["attempt_1"] == target
            )
            second_hit = first_hit or (
                _slot_key(task_id, query_index, "attempt_2") not in missing
                and row["attempt_2"] == target
            )
            query_count += 1
            top1 += int(first_hit)
            top2 += int(second_hit)
            if first_hit:
                top1_hits.append(key)
            if second_hit:
                top2_hits.append(key)
        task_rows[task_id] = {
            "top1_hits": float(top1),
            "top2_hits": float(top2),
            "query_count": float(len(rows)),
            "top1_rate": top1 / len(rows),
            "top2_rate": top2 / len(rows),
        }
    task_count = len(task_rows)
    return {
        "query_count": query_count,
        "task_count": task_count,
        "top1_query_hits": len(top1_hits),
        "top2_query_hits": len(top2_hits),
        "top1_query_rate": len(top1_hits) / query_count,
        "top2_query_rate": len(top2_hits) / query_count,
        "top1_task_macro": sum(row["top1_rate"] for row in task_rows.values()) / task_count,
        "top2_task_macro": sum(row["top2_rate"] for row in task_rows.values()) / task_count,
        "top1_query_keys": top1_hits,
        "top2_query_keys": top2_hits,
        "task_rows": task_rows,
    }


def _compare_to_primary(primary_score: dict[str, Any], score: dict[str, Any]) -> dict[str, Any]:
    primary_top1 = set(primary_score["top1_query_keys"])
    primary_top2 = set(primary_score["top2_query_keys"])
    method_top1 = set(score["top1_query_keys"])
    method_top2 = set(score["top2_query_keys"])
    task_ids = sorted(set(primary_score["task_rows"]) | set(score["task_rows"]))
    task_delta_top1 = {
        task_id: score["task_rows"][task_id]["top1_rate"] - primary_score["task_rows"][task_id]["top1_rate"]
        for task_id in task_ids
    }
    task_delta_top2 = {
        task_id: score["task_rows"][task_id]["top2_rate"] - primary_score["task_rows"][task_id]["top2_rate"]
        for task_id in task_ids
    }
    return {
        "added_top1_query_keys": sorted(method_top1 - primary_top1),
        "lost_top1_query_keys": sorted(primary_top1 - method_top1),
        "added_top2_query_keys": sorted(method_top2 - primary_top2),
        "lost_top2_query_keys": sorted(primary_top2 - method_top2),
        "delta_top1_query_rate": score["top1_query_rate"] - primary_score["top1_query_rate"],
        "delta_top2_query_rate": score["top2_query_rate"] - primary_score["top2_query_rate"],
        "delta_top1_task_macro": score["top1_task_macro"] - primary_score["top1_task_macro"],
        "delta_top2_task_macro": score["top2_task_macro"] - primary_score["top2_task_macro"],
        "task_delta_top1": task_delta_top1,
        "task_delta_top2": task_delta_top2,
    }


def _protected_slots(
    primary: dict[str, list[dict[str, Any]]],
    merged: dict[str, list[dict[str, Any]]],
    primary_missing_slots: set[str] | None = None,
) -> dict[str, Any]:
    missing = primary_missing_slots or set()
    changed = []
    valid_slot_count = 0
    changed_valid_slots = []
    for task_id, rows in primary.items():
        for query_index, row in enumerate(rows):
            for attempt in ATTEMPT_KEYS:
                if _slot_key(task_id, query_index, attempt) in missing:
                    continue
                valid_slot_count += 1
                if merged[task_id][query_index][attempt] != row[attempt]:
                    changed_valid_slots.append(_slot_key(task_id, query_index, attempt))
            if (
                _slot_key(task_id, query_index, "attempt_1") not in missing
                and merged[task_id][query_index]["attempt_1"] != row["attempt_1"]
            ):
                changed.append(_query_key(task_id, query_index))
    return {
        "primary_attempt_1_query_count": sum(len(rows) for rows in primary.values()),
        "changed_query_keys": changed,
        "all_primary_attempt_1_protected": not changed,
        "primary_valid_slot_count": valid_slot_count,
        "changed_valid_slot_keys": changed_valid_slots,
        "all_primary_valid_slots_protected": not changed_valid_slots,
        "missing_primary_slot_count": len(missing),
    }


def _oracle_union(
    submissions: list[dict[str, list[dict[str, Any]]]],
    solutions: dict[str, list[Any]],
    primary_missing_slots: set[str] | None = None,
) -> dict[str, Any]:
    missing = primary_missing_slots or set()
    hit_keys: list[str] = []
    task_rows: dict[str, list[bool]] = {}
    for task_id, _rows in submissions[0].items():
        task_hits: list[bool] = []
        for query_index, target in enumerate(solutions[task_id]):
            candidates = []
            for source_index, submission in enumerate(submissions):
                row = submission[task_id][query_index]
                for attempt in ATTEMPT_KEYS:
                    if source_index == 0 and _slot_key(task_id, query_index, attempt) in missing:
                        continue
                    candidates.append(row[attempt])
            hit = any(candidate == target for candidate in candidates)
            task_hits.append(hit)
            if hit:
                hit_keys.append(_query_key(task_id, query_index))
        task_rows[task_id] = task_hits
    query_count = sum(len(hits) for hits in task_rows.values())
    task_macro = sum(sum(hits) / len(hits) for hits in task_rows.values()) / len(task_rows)
    rate = len(hit_keys) / query_count
    return {
        "upper_bound": True,
        "query_count": query_count,
        "task_count": len(task_rows),
        "top1_query_hits": len(hit_keys),
        "top2_query_hits": len(hit_keys),
        "top1_query_rate": rate,
        "top2_query_rate": rate,
        "top1_task_macro": task_macro,
        "top2_task_macro": task_macro,
        "query_keys": hit_keys,
    }


def freeze_and_score(
    *,
    challenges: dict[str, Any],
    primary: dict[str, list[dict[str, Any]]],
    secondaries: list[dict[str, list[dict[str, Any]]]],
    output_dir: Path,
    solutions_path: Path | None = None,
    kgmon_path: Path | None = None,
    primary_slot_report_path: Path | None = None,
) -> dict[str, Any]:
    """Write/hash frozen merges, then optionally load solutions and score them."""
    challenges = _validate_challenges(challenges)
    _validate_submission(primary, challenges, name="primary", allow_empty=False)
    secondary_payloads = secondaries
    kgmon_scores = _load_kgmon_scores(kgmon_path, primary=primary, challenges=challenges)
    primary_slot_report = (
        _read_json(primary_slot_report_path) if primary_slot_report_path is not None else None
    )
    methods, merge_info = build_merges(
        challenges,
        primary,
        secondary_payloads,
        kgmon_scores,
        primary_slot_report,
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    method_paths: dict[str, str] = {}
    method_hashes: dict[str, str] = {}
    for name, submission in methods.items():
        path = output_dir / f"{name}.json"
        encoded = _canonical_json(submission)
        path.write_bytes(encoded)
        method_paths[name] = str(path)
        method_hashes[name] = _sha256_bytes(encoded)

    report: dict[str, Any] = {
        "schema_version": "ensemble-candidate-audit-20260928-v1",
        "inputs": {
            "challenge_sha256": _sha256_json(challenges),
            "primary_sha256": _sha256_json(primary),
            "secondary_sha256": [_sha256_json(item) for item in secondary_payloads],
            "primary_slot_report": str(primary_slot_report_path) if primary_slot_report_path else None,
            "primary_slot_report_sha256": (
                _sha256_json(primary_slot_report) if primary_slot_report is not None else None
            ),
            "kgmon": str(kgmon_path) if kgmon_path else None,
        },
        "frozen_merges": {
            "paths": method_paths,
            "sha256": method_hashes,
            "solutions_loaded_after_hash": solutions_path is not None,
        },
        "merge_info": merge_info,
        "scoring": None,
    }
    if solutions_path is None:
        (output_dir / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    # Deliberately after all merged JSON files and hashes have been frozen.
    solutions = _load_solutions(solutions_path, challenges)
    method_missing_slots = {
        name: set(slots) for name, slots in merge_info.get("method_missing_slots", {}).items()
    }
    scores = {
        name: _score_submission(submission, solutions, method_missing_slots.get(name, set()))
        for name, submission in methods.items()
    }
    primary_score = scores["primary"]
    for name, score in scores.items():
        score["comparison_to_primary"] = _compare_to_primary(primary_score, score)
        score["protected_primary_slots"] = _protected_slots(
            primary, methods[name], set(merge_info.get("primary_missing_slots", []))
        )
    scores["oracle_union_upper_bound"] = _oracle_union(
        [primary, *secondary_payloads],
        solutions,
        set(merge_info.get("primary_missing_slots", [])),
    )
    report["scoring"] = {
        "solutions_sha256": _sha256_json(solutions),
        "methods": scores,
        "oracle_union_upper_bound": scores.pop("oracle_union_upper_bound"),
    }
    (output_dir / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--secondary", type=Path, action="append", required=True)
    parser.add_argument("--solutions", type=Path)
    parser.add_argument("--kgmon", type=Path)
    parser.add_argument("--primary-slot-report", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    challenges = _validate_challenges(_read_json(args.challenges))
    primary = _validate_submission(_read_json(args.primary), challenges, name="primary", allow_empty=False)
    secondaries = [
        _validate_submission(_read_json(path), challenges, name=f"secondary[{index}]", allow_empty=True)
        for index, path in enumerate(args.secondary)
    ]
    report = freeze_and_score(
        challenges=challenges,
        primary=primary,
        secondaries=secondaries,
        output_dir=args.output_dir,
        solutions_path=args.solutions,
        kgmon_path=args.kgmon,
        primary_slot_report_path=args.primary_slot_report,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
