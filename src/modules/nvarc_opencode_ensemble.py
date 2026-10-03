"""Label-free NVARC-primary / OpenCode-fallback submission helpers.

The primary NVARC submission is authoritative. OpenCode is scheduled only for
tasks containing query rows where NVARC left one or both Kaggle attempts empty.
Each task remains atomic: one transform is inferred and applied to all of its
test inputs. Neither fallback candidate may replace a retained NVARC grid.
"""

from __future__ import annotations

import bz2
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import pickle
from typing import Any

from src.modules.arc_tools import GEOM_TRANSFORMS


ATTEMPTS = ("attempt_1", "attempt_2")
PLACEHOLDER_GRID: list[list[int]] = [[0]]


@dataclass(frozen=True)
class AIRVCandidate:
    """One inverse-transformed candidate from one independent task rollout."""

    grid: list[list[int]]
    view: str
    source: str
    training_verified: bool
    attempt_rank: int

    @property
    def key(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(row) for row in self.grid)


@dataclass(frozen=True)
class AIRVTaskCandidate:
    """One coherent inverse-transformed candidate for every queried test row."""

    grids: tuple[list[list[int]], ...]
    view: str
    source: str
    training_verified: bool
    attempt_rank: int

    @property
    def key(self) -> tuple[tuple[tuple[int, ...], ...], ...]:
        return tuple(tuple(tuple(row) for row in grid) for grid in self.grids)


def transform_task_for_view(task: Mapping[str, Any], view: str) -> dict[str, Any]:
    """Transform train pairs and label-free test inputs as one atomic task."""
    if view not in GEOM_TRANSFORMS:
        raise ValueError(f"unknown AIRV view: {view}")
    forward, _inverse = GEOM_TRANSFORMS[view]
    return {
        "train": [
            {"input": forward(pair["input"]), "output": forward(pair["output"])} for pair in task.get("train", [])
        ],
        # Deliberately project only the input field. Hidden/evaluation labels
        # cannot enter an AIRV workspace, resume manifest, or voting decision.
        "test": [{"input": forward(pair["input"])} for pair in task.get("test", [])],
    }


def inverse_grid_from_view(grid: Any, view: str) -> list[list[int]] | None:
    normalized = as_arc_grid(grid)
    if normalized is None or view not in GEOM_TRANSFORMS:
        return None
    _forward, inverse = GEOM_TRANSFORMS[view]
    return as_arc_grid(inverse(normalized))


def route_airv_views(job: Mapping[str, Any], mode: str) -> list[str]:
    """Route one whole task without consulting candidates, labels, or scores."""
    if mode == "single":
        return ["identity"]
    if mode == "adaptive_two_pass":
        # The two-pass policy itself lives in the evaluator: both passes use
        # the untransformed whole task.  Returning identity keeps this helper
        # total for callers that only need a label-free route description.
        return ["identity"]
    if mode not in {"adaptive2", "progressive2"}:
        raise ValueError(f"unknown OpenCode AIRV mode: {mode}")
    both_empty = any(set(query.get("empty_slots") or []) == set(ATTEMPTS) for query in job.get("queries") or [])
    return ["identity", "rot90"] if both_empty else ["identity"]


def visible_task_cost(task: Mapping[str, Any]) -> tuple[int, int, int]:
    """Return a deterministic label-free SJF cost for one whole ARC task.

    Only visible training inputs/outputs and test inputs contribute.  Test
    outputs are deliberately ignored even if a local fixture accidentally
    contains them.
    """

    def cells(grid: Any) -> int:
        normalized = as_arc_grid(grid)
        return sum(len(row) for row in normalized) if normalized is not None else 0

    train = list(task.get("train") or [])
    test = list(task.get("test") or [])
    cell_count = sum(
        cells(pair.get("input")) + cells(pair.get("output")) for pair in train if isinstance(pair, Mapping)
    ) + sum(cells(pair.get("input")) for pair in test if isinstance(pair, Mapping))
    return cell_count, len(train) + len(test), len(test)


def build_progressive_view_plan(
    jobs: Sequence[Mapping[str, Any]],
    challenges: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Plan progressive2 phases with stable, label-free shortest-job-first order."""

    def ordered(priority: int) -> list[Mapping[str, Any]]:
        return sorted(
            (job for job in jobs if int(job.get("priority", 1)) == priority),
            key=lambda job: (
                visible_task_cost(challenges[str(job["task_id"])]),
                int(job.get("task_order", 0)),
                str(job["task_id"]),
            ),
        )

    phase_a = ordered(0)
    phase_b = ordered(1)
    plan: list[dict[str, Any]] = []
    for phase, view, phase_jobs in (
        ("A", "identity", phase_a),
        ("B", "identity", phase_b),
        ("C", "rot90", phase_a),
    ):
        for phase_order, job in enumerate(phase_jobs):
            cost = visible_task_cost(challenges[str(job["task_id"])])
            plan.append(
                {
                    "phase": phase,
                    "view": view,
                    "task_id": str(job["task_id"]),
                    "phase_order": phase_order,
                    "visible_cell_count": cost[0],
                    "visible_pair_count": cost[1],
                    "test_count": cost[2],
                    "job": dict(job),
                }
            )
    return plan


def reconstruct_airv_view_records(
    task_id: str,
    query_specs: Sequence[Mapping[str, Any]],
    aggregate_records: Any,
    view: str,
) -> tuple[list[Mapping[str, Any]], list[str]]:
    """Recover one clean raw whole-task view from an atomic saved aggregate.

    Resume never trusts a partial set of outer rows or duplicate/mismatched
    nested rows.  This lets progressive2 reuse a committed identity rollout
    without rerunning it while still failing closed on malformed checkpoints.
    """
    outer_by_index, outer_errors = validate_airv_view_records(task_id, query_specs, aggregate_records)
    if outer_errors:
        return [], [f"aggregate_{error}" for error in outer_errors]
    raw_rows: list[Mapping[str, Any]] = []
    errors: list[str] = []
    for spec in query_specs:
        test_index = int(spec["test_index"])
        outer = outer_by_index[test_index]
        view_records = outer.get("airv_view_records")
        raw = view_records.get(view) if isinstance(view_records, Mapping) else None
        if not isinstance(raw, Mapping):
            errors.append(f"missing_nested_{view}_test_index_{test_index}")
            continue
        raw_index = raw.get("test_index")
        if isinstance(raw_index, bool) or not isinstance(raw_index, Integral) or int(raw_index) != test_index:
            errors.append(f"nested_{view}_wrong_test_index_{test_index}")
            continue
        raw_rows.append(raw)
    if errors:
        return [], sorted(set(errors))
    _validated, raw_errors = validate_airv_view_records(task_id, query_specs, raw_rows)
    if raw_errors:
        return [], [f"nested_{view}_{error}" for error in raw_errors]
    return raw_rows, []


def rank_airv_candidates(
    candidates: Sequence[AIRVCandidate],
    *,
    view_order: Sequence[str],
) -> list[dict[str, Any]]:
    """Vote once per view and use deterministic label-free tie breakers."""
    order = {view: index for index, view in enumerate(view_order)}
    by_key: dict[tuple[tuple[int, ...], ...], list[AIRVCandidate]] = {}
    for candidate in candidates:
        by_key.setdefault(candidate.key, []).append(candidate)
    ranked: list[dict[str, Any]] = []
    for key, rows in by_key.items():
        supporting_views = sorted({row.view for row in rows}, key=lambda view: order.get(view, 10_000))
        representative = min(
            rows,
            key=lambda row: (
                not row.training_verified,
                row.view != "identity",
                order.get(row.view, 10_000),
                row.attempt_rank,
            ),
        )
        ranked.append(
            {
                "grid": [list(row) for row in key],
                "votes": len(supporting_views),
                "views": supporting_views,
                "training_verified_views": sorted(
                    {row.view for row in rows if row.training_verified},
                    key=lambda view: order.get(view, 10_000),
                ),
                "representative_source": representative.source,
                "representative_view": representative.view,
            }
        )
    ranked.sort(
        key=lambda row: (
            -int(row["votes"]),
            not bool(row["training_verified_views"]),
            row["representative_view"] != "identity",
            order.get(str(row["representative_view"]), 10_000),
            grid_key(row["grid"]),
        )
    )
    return ranked


def rank_airv_task_candidates(
    candidates: Sequence[AIRVTaskCandidate],
    *,
    view_order: Sequence[str],
    test_indices: Sequence[int],
) -> list[dict[str, Any]]:
    """Vote over whole-task candidate bundles, never query-by-query mixtures."""
    order = {view: index for index, view in enumerate(view_order)}
    by_key: dict[tuple[tuple[tuple[int, ...], ...], ...], list[AIRVTaskCandidate]] = {}
    for candidate in candidates:
        if len(candidate.grids) != len(test_indices):
            continue
        by_key.setdefault(candidate.key, []).append(candidate)
    ranked: list[dict[str, Any]] = []
    for key, rows in by_key.items():
        supporting_views = sorted({row.view for row in rows}, key=lambda view: order.get(view, 10_000))
        representative = min(
            rows,
            key=lambda row: (
                not row.training_verified,
                row.view != "identity",
                order.get(row.view, 10_000),
                row.attempt_rank,
            ),
        )
        ranked.append(
            {
                "outputs": [
                    {
                        "test_index": int(test_index),
                        "grid": [list(grid_row) for grid_row in grid],
                    }
                    for test_index, grid in zip(test_indices, key, strict=True)
                ],
                "votes": len(supporting_views),
                "views": supporting_views,
                "training_verified_views": sorted(
                    {row.view for row in rows if row.training_verified},
                    key=lambda view: order.get(view, 10_000),
                ),
                "representative_source": representative.source,
                "representative_view": representative.view,
                "representative_attempt_rank": representative.attempt_rank,
            }
        )
    ranked.sort(
        key=lambda row: (
            -int(row["votes"]),
            not bool(row["training_verified_views"]),
            row["representative_view"] != "identity",
            order.get(str(row["representative_view"]), 10_000),
            int(row["representative_attempt_rank"]),
            tuple(grid_key(output["grid"]) for output in row["outputs"]),
        )
    )
    return ranked


def validate_airv_view_records(
    task_id: str,
    query_specs: Sequence[Mapping[str, Any]],
    records: Any,
) -> tuple[dict[int, Mapping[str, Any]], list[str]]:
    """Reject a duplicate, partial, cross-task, or non-atomic view as a unit."""
    if not isinstance(records, list):
        return {}, ["records_not_a_list"]
    expected = {int(spec["test_index"]) for spec in query_specs}
    by_index: dict[int, Mapping[str, Any]] = {}
    errors: list[str] = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            errors.append(f"record_{position}_not_an_object")
            continue
        if str(record.get("task_id")) != task_id:
            errors.append(f"record_{position}_wrong_task_id")
            continue
        test_index = record.get("test_index")
        if isinstance(test_index, bool) or not isinstance(test_index, Integral):
            errors.append(f"record_{position}_invalid_test_index")
            continue
        test_index = int(test_index)
        if test_index not in expected:
            errors.append(f"record_{position}_unexpected_test_index")
            continue
        if test_index in by_index:
            errors.append(f"duplicate_test_index_{test_index}")
            continue
        audit = record.get("audit") or {}
        if not (
            isinstance(audit, Mapping)
            and audit.get("protocol_clean")
            and audit.get("task_grouped")
            and audit.get("shared_solver_across_test_inputs")
        ):
            errors.append(f"record_{position}_unclean_or_not_task_grouped")
        by_index[test_index] = record
    missing = sorted(expected.difference(by_index))
    if missing:
        errors.append(f"missing_test_indices_{','.join(map(str, missing))}")
    if len(records) != len(expected):
        errors.append(f"record_count_{len(records)}_expected_{len(expected)}")
    return ({} if errors else by_index), sorted(set(errors))


def aggregate_airv_view_records(  # noqa: PLR0912
    task_id: str,
    query_specs: Sequence[Mapping[str, Any]],
    views: Sequence[str],
    records_by_view: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Inverse-transform and vote only after every required view validates."""
    validated: dict[str, dict[int, Mapping[str, Any]]] = {}
    validation_errors: dict[str, list[str]] = {}
    for view in views:
        rows, errors = validate_airv_view_records(task_id, query_specs, records_by_view.get(view))
        validated[view] = rows
        validation_errors[view] = errors
    all_views_clean = all(not validation_errors[view] for view in views)
    test_indices = [int(spec["test_index"]) for spec in query_specs]
    task_candidates: list[AIRVTaskCandidate] = []
    if all_views_clean:
        for view in views:
            for rank, attempt in enumerate(ATTEMPTS, start=1):
                grids: list[list[list[int]]] = []
                sources: list[str] = []
                training_verified = True
                for test_index in test_indices:
                    record = validated[view][test_index]
                    grid = inverse_grid_from_view(record.get(attempt), view)
                    if grid is None:
                        break
                    source = str(record.get(f"{attempt}_source") or attempt)
                    grids.append(grid)
                    sources.append(source)
                    training_verified = (
                        training_verified and bool(record.get("training_ok_final")) and source == "final_code"
                    )
                if len(grids) == len(test_indices):
                    task_candidates.append(
                        AIRVTaskCandidate(
                            grids=tuple(grids),
                            view=view,
                            source="+".join(dict.fromkeys(sources)),
                            training_verified=training_verified,
                            attempt_rank=rank,
                        )
                    )
    ranked_task_candidates = rank_airv_task_candidates(
        task_candidates,
        view_order=views,
        test_indices=test_indices,
    )
    output: list[dict[str, Any]] = []
    for query_spec in query_specs:
        test_index = int(query_spec["test_index"])
        stages: list[dict[str, Any]] = []
        tool_trace: list[dict[str, Any]] = []
        view_audits: dict[str, Any] = {}
        view_records: dict[str, Any] = {}
        seconds = 0.0
        if all_views_clean:
            for view in views:
                record = validated[view][test_index]
                view_records[view] = record
                audit = dict(record.get("audit") or {})
                audit["airv_view_usable"] = True
                view_audits[view] = audit
                if isinstance(record.get("seconds"), (int, float)):
                    seconds += float(record["seconds"])
                for stage in record.get("stages") or []:
                    stages.append({**stage, "name": f"airv:{view}:{stage.get('name', 'stage')}"})
                for call in record.get("tool_trace") or []:
                    tool_trace.append({**call, "airv_view": view})
        else:
            for view in views:
                raw_rows = records_by_view.get(view)
                raw_record = (
                    next(
                        (row for row in raw_rows if isinstance(row, Mapping) and row.get("test_index") == test_index),
                        {},
                    )
                    if isinstance(raw_rows, list)
                    else {}
                )
                if raw_record:
                    view_records[view] = raw_record
                    for stage in raw_record.get("stages") or []:
                        stages.append({**stage, "name": f"airv:{view}:{stage.get('name', 'stage')}"})
                    for call in raw_record.get("tool_trace") or []:
                        tool_trace.append({**call, "airv_view": view})
                view_audits[view] = {
                    **dict(raw_record.get("audit") or {}),
                    "protocol_clean": False,
                    "airv_view_usable": False,
                    "airv_validation_errors": validation_errors[view],
                }
        ranked = []
        for task_candidate in ranked_task_candidates:
            grid = next(
                (row["grid"] for row in task_candidate["outputs"] if int(row["test_index"]) == test_index),
                None,
            )
            if grid is not None:
                ranked.append(
                    {
                        **task_candidate,
                        "grid": grid,
                        "task_atomic_bundle": True,
                    }
                )
        first = ranked[0]["grid"] if ranked else None
        second = ranked[1]["grid"] if len(ranked) > 1 else None
        attempted_blocked: list[dict[str, Any]] = []
        successful_forbidden: list[dict[str, Any]] = []
        protected_inputs: list[dict[str, Any]] = []
        protected_fixtures: list[dict[str, Any]] = []
        preflights: dict[str, Any] = {}
        host_feedback: list[dict[str, Any]] = []
        for view, view_record in view_records.items():
            view_audit = view_audits.get(view) or {}
            attempted_blocked.extend(
                {**row, "airv_view": view} for row in view_audit.get("attempted_but_blocked") or []
            )
            successful_forbidden.extend(
                {**row, "airv_view": view} for row in view_audit.get("successful_forbidden_execution") or []
            )
            protected_inputs.extend(
                {"airv_view": view, "value": value} for value in view_audit.get("protected_input_mutations") or []
            )
            protected_fixtures.extend(
                {"airv_view": view, "value": value} for value in view_audit.get("protected_fixture_mutations") or []
            )
            if isinstance(view_audit.get("workspace_preflight"), Mapping):
                preflights[view] = view_audit["workspace_preflight"]
            host_feedback.extend({**row, "airv_view": view} for row in view_record.get("host_execution_feedback") or [])
        workspace_preflight = {
            "passed": all_views_clean
            and len(preflights) == len(views)
            and all(bool(row.get("passed")) for row in preflights.values()),
            "airv_view_preflights": preflights,
            "label_free_test_projection": all_views_clean
            and len(preflights) == len(views)
            and all(bool(row.get("label_free_test_projection")) for row in preflights.values()),
        }
        output.append(
            {
                "task_id": task_id,
                "task_group_id": task_id,
                "test_index": test_index,
                "attempt_1": first,
                "attempt_2": second,
                "attempt_1_source": (
                    "airv_vote_verified"
                    if first is not None and ranked and ranked[0].get("training_verified_views")
                    else "airv_vote"
                    if first is not None
                    else None
                ),
                "attempt_2_source": (
                    "airv_runner_up_verified"
                    if second is not None and len(ranked) > 1 and ranked[1].get("training_verified_views")
                    else "airv_runner_up"
                    if second is not None
                    else None
                ),
                "airv_views": list(views),
                "airv_ranked_candidates": ranked,
                "airv_view_records": view_records,
                "airv_view_errors": {
                    view: row.get("error")
                    for view, row in view_records.items()
                    if isinstance(row.get("error"), str) and row.get("error")
                },
                "seconds": round(seconds, 2),
                "error": None if all_views_clean else "required AIRV view failed closed",
                "runtime_recovery_ran": any(bool(row.get("runtime_recovery_ran")) for row in view_records.values()),
                "training_ok_final": bool(view_records)
                and all(bool(row.get("training_ok_final")) for row in view_records.values()),
                "solver_source_final": "\n\n".join(
                    f"# AIRV view: {view}\n{row.get('solver_source_final') or ''}" for view, row in view_records.items()
                ),
                "host_execution_feedback": host_feedback,
                "stages": stages,
                "tool_trace": tool_trace,
                "audit": {
                    "protocol_clean": all_views_clean,
                    "task_grouped": True,
                    "shared_solver_across_test_inputs": True,
                    "airv_separate_transformed_rollouts": True,
                    "airv_host_inverse_transform": True,
                    "airv_required_views_complete": all_views_clean,
                    "airv_view_validation_errors": validation_errors,
                    "view_audits": view_audits,
                    "workspace_preflight": workspace_preflight,
                    "attempted_but_blocked": attempted_blocked,
                    "successful_forbidden_execution": successful_forbidden,
                    "protected_input_mutations": protected_inputs,
                    "protected_fixture_mutations": protected_fixtures,
                },
                "settings": {"airv_views": list(views)},
            }
        )
    return output


def as_arc_grid(grid: Any) -> list[list[int]] | None:  # noqa: PLR0912
    """Normalize a rectangular ARC grid, including NumPy-like containers."""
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
    width: int | None = None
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


def grid_key(grid: Any) -> tuple[tuple[int, ...], ...] | None:
    normalized = as_arc_grid(grid)
    return tuple(tuple(row) for row in normalized) if normalized is not None else None


def grids_equal(left: Any, right: Any) -> bool:
    left_key = grid_key(left)
    return left_key is not None and left_key == grid_key(right)


def is_placeholder_grid(grid: Any) -> bool:
    return grid_key(grid) == ((0,),)


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def empty_submission(challenges: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    return {
        task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _query in task.get("test", [])]
        for task_id, task in challenges.items()
    }


def _row_attempts(row: Any) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        return {"attempt_1": None, "attempt_2": None}
    return {attempt: row.get(attempt) for attempt in ATTEMPTS}


def _row_replaceable(row: Any) -> set[str]:
    """Return explicitly authorized replacement slots for one NVARC row.

    ``replaceable`` is the canonical field.  ``replaceable_slots`` is accepted
    as a compatibility alias for older fallback manifests, but a row carrying
    both fields must agree before the merge can use it.
    """
    if not isinstance(row, Mapping):
        return set()
    direct = row.get("replaceable")
    alias = row.get("replaceable_slots")
    if direct is not None and alias is not None and direct != alias:
        raise ValueError("replaceable and replaceable_slots disagree")
    raw = direct if direct is not None else alias
    if raw is None:
        return set()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError("replaceable slots must be a list")
    try:
        return set(raw)
    except TypeError as exc:
        raise ValueError("replaceable slots must contain strings") from exc


def _finite_kgmon_score(value: Any) -> float | None:
    """Normalize a JSON/Python numeric KGMon score, rejecting bool/NaN."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    score = float(value)
    return score if math.isfinite(score) else None


def query_base_key(task_id: str, query_index: int) -> str:
    return f"{task_id}_{query_index}"


def load_nvarc_occurrence_counts(
    output_dir: str | Path,
) -> dict[str, dict[tuple[tuple[int, ...], ...], int]]:
    """Count NVARC decoded grids from its bz2/pickle inference sidecars."""
    root = Path(output_dir)
    counts: dict[str, dict[tuple[tuple[int, ...], ...], int]] = {}
    if not root.is_dir():
        return counts
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.name.startswith(".") or path.name.endswith((".tmp", ".lock")):
            continue
        try:
            with bz2.BZ2File(path) as handle:
                outputs = pickle.load(handle)
        except Exception:
            continue
        if not isinstance(outputs, list):
            continue
        bucket = counts.setdefault(path.name.split(".", 1)[0], {})
        for sample in outputs:
            if not isinstance(sample, Mapping):
                continue
            key = grid_key(sample.get("solution"))
            if key is not None:
                bucket[key] = bucket.get(key, 0) + 1
    return counts


def classify_nvarc_slots(
    submission: Mapping[str, Any],
    challenges: Mapping[str, Any],
    *,
    occurrence_counts: Mapping[str, Mapping[tuple[tuple[int, ...], ...], int]] | None = None,
    min_occurrences_attempt_1: int = 1,
    min_occurrences_attempt_2: int = 1,
    preserve_all_valid_candidates: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Classify retained and objectively empty NVARC attempt slots.

    ``preserve_all_valid_candidates`` is the conservative submission policy:
    every structurally valid NVARC candidate is authoritative unless it is an
    undecoded ``[[0]]`` placeholder.  In particular, query-input copies and
    candidates missing from occurrence sidecars remain untouched.  This mode
    is intended for a holes-only fallback that must never turn a real primary
    candidate into work for OpenCode.
    """
    counts = occurrence_counts or {}
    report: dict[str, list[dict[str, Any]]] = {}
    for task_id, task in challenges.items():
        submission_rows = submission.get(task_id)
        if not isinstance(submission_rows, list):
            submission_rows = []
        report_rows: list[dict[str, Any]] = []
        for query_index, query in enumerate(task.get("test", [])):
            attempts = _row_attempts(submission_rows[query_index] if query_index < len(submission_rows) else None)
            decoded = dict(counts.get(query_base_key(task_id, query_index), {}))
            have_counts = bool(decoded)
            floors = {
                "attempt_1": max(1, int(min_occurrences_attempt_1)),
                "attempt_2": max(1, int(min_occurrences_attempt_2)),
            }
            if not have_counts:
                floors["attempt_2"] = 1
            row_status: dict[str, Any] = {"kept": [], "empty": []}
            for attempt in ATTEMPTS:
                grid = attempts[attempt]
                key = grid_key(grid)
                occurrences = decoded.get(key, 0) if key is not None else 0
                copy_input = key is not None and grids_equal(grid, query.get("input"))
                placeholder = is_placeholder_grid(grid) and occurrences == 0
                if preserve_all_valid_candidates:
                    keep = key is not None and not placeholder
                elif have_counts:
                    keep = key is not None and not placeholder and not copy_input and occurrences >= floors[attempt]
                else:
                    keep = key is not None and not is_placeholder_grid(grid) and not copy_input
                row_status[attempt] = {
                    "grid": as_arc_grid(grid),
                    "occurrences": occurrences,
                    "copy_input": copy_input,
                    "keep": keep,
                }
                row_status["kept" if keep else "empty"].append(attempt)
            report_rows.append(row_status)
        report[task_id] = report_rows
    return report


def validate_slot_report(  # noqa: PLR0912
    slot_report: Any,
    challenges: Mapping[str, Any],
    *,
    baseline_submission: Mapping[str, Any] | None = None,
) -> None:
    """Validate a frozen slot report before it can control a merge.

    A truncated or stale report would otherwise make ``empty_submission``
    silently discard valid NVARC rows.  This check validates structure and the
    report's own keep/empty bookkeeping.  When ``baseline_submission`` is
    supplied, every recorded slot grid is also bound to the current NVARC
    submission, so a same-task/same-shape report from an older run fails closed.
    It never recomputes occurrence thresholds or consults hidden labels.
    """
    if not isinstance(slot_report, Mapping):
        raise ValueError("slot report must be an object")
    if baseline_submission is not None and not isinstance(baseline_submission, Mapping):
        raise ValueError("baseline NVARC submission must be an object")
    if set(slot_report) != set(challenges):
        missing = sorted(set(challenges).difference(slot_report))
        extra = sorted(set(slot_report).difference(challenges))
        raise ValueError(
            "slot report task IDs do not match challenges"
            + (f"; missing={missing}" if missing else "")
            + (f"; extra={extra}" if extra else "")
        )
    for task_id, task in challenges.items():
        expected_count = len(task.get("test") or [])
        rows = slot_report[task_id]
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            raise ValueError(f"{task_id}: slot report rows must be a list")
        if len(rows) != expected_count:
            raise ValueError(f"{task_id}: slot report query count {len(rows)} expected {expected_count}")
        for test_index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise ValueError(f"{task_id}:{test_index}: malformed slot report row")
            try:
                kept = set(row.get("kept") or [])
                empty = set(row.get("empty") or [])
                replaceable = _row_replaceable(row)
            except TypeError as exc:
                raise ValueError(f"{task_id}:{test_index}: invalid kept/empty slots") from exc
            except ValueError as exc:
                raise ValueError(f"{task_id}:{test_index}: {exc}") from exc
            if kept | empty != set(ATTEMPTS) or kept & empty:
                raise ValueError(f"{task_id}:{test_index}: invalid kept/empty slots")
            if replaceable and replaceable != {"attempt_2"}:
                raise ValueError(f"{task_id}:{test_index}: only attempt_2 may be replaceable")
            if replaceable and kept != set(ATTEMPTS):
                raise ValueError(
                    f"{task_id}:{test_index}: replaceable attempt_2 requires both NVARC slots retained"
                )
            baseline_rows = baseline_submission.get(task_id) if baseline_submission is not None else None
            if baseline_submission is not None and (
                not isinstance(baseline_rows, list) or len(baseline_rows) != expected_count
            ):
                raise ValueError(f"{task_id}: baseline query count does not match challenges")
            baseline_row = baseline_rows[test_index] if isinstance(baseline_rows, list) else None
            if baseline_submission is not None and not isinstance(baseline_row, Mapping):
                raise ValueError(f"{task_id}:{test_index}: malformed baseline row")
            baseline_attempts = _row_attempts(baseline_row)
            for attempt in ATTEMPTS:
                details = row.get(attempt)
                if not isinstance(details, Mapping):
                    raise ValueError(f"{task_id}:{test_index}: missing {attempt} details")
                if not isinstance(details.get("keep"), bool):
                    raise ValueError(f"{task_id}:{test_index}: {attempt}.keep must be boolean")
                if bool(details["keep"]) != (attempt in kept):
                    raise ValueError(f"{task_id}:{test_index}: {attempt} keep bookkeeping disagrees")
                if baseline_submission is not None:
                    recorded_raw = details.get("grid")
                    recorded_grid = as_arc_grid(recorded_raw)
                    if recorded_raw is not None and recorded_grid is None:
                        raise ValueError(f"{task_id}:{test_index}: {attempt}.grid is malformed")
                    baseline_grid = as_arc_grid(baseline_attempts[attempt])
                    if baseline_attempts[attempt] is not None and baseline_grid is None:
                        raise ValueError(f"{task_id}:{test_index}: baseline {attempt}.grid is malformed")
                    if details["keep"] and baseline_grid is None:
                        raise ValueError(f"{task_id}:{test_index}: kept {attempt} is missing from baseline")
                    if recorded_grid != baseline_grid:
                        raise ValueError(
                            f"{task_id}:{test_index}: {attempt}.grid does not match the current NVARC baseline"
                        )
            if replaceable:
                admission = row.get("kgmon_admission")
                if not isinstance(admission, Mapping):
                    raise ValueError(f"{task_id}:{test_index}: replaceable row is missing kgmon_admission")
                if admission.get("metric") != "score_kgmon":
                    raise ValueError(f"{task_id}:{test_index}: invalid kgmon admission metric")
                score = _finite_kgmon_score(admission.get("top1_score"))
                if score is None:
                    raise ValueError(f"{task_id}:{test_index}: kgmon top1_score must be finite float")
                admitted_grid = as_arc_grid(admission.get("top1_grid"))
                attempt_1_grid = as_arc_grid(row["attempt_1"].get("grid"))
                if admitted_grid is None or attempt_1_grid is None or admitted_grid != attempt_1_grid:
                    raise ValueError(f"{task_id}:{test_index}: kgmon top1_grid is not bound to attempt_1")


def _retained_slot_payload(
    submission: Mapping[str, Any],
    challenges: Mapping[str, Any],
    slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for task_id, task in challenges.items():
        rows = submission.get(task_id)
        if not isinstance(rows, list):
            rows = []
        status_rows = slot_report.get(task_id, [])
        for test_index, _query in enumerate(task.get("test", [])):
            attempts = _row_attempts(rows[test_index] if test_index < len(rows) else None)
            status = status_rows[test_index] if test_index < len(status_rows) else {}
            replaceable = _row_replaceable(status)
            for attempt in ATTEMPTS:
                if attempt not in status.get("kept", []):
                    continue
                # An explicitly admitted KGMon replacement is the only
                # retained-looking slot that a fallback may overwrite.  The
                # report validator restricts this to attempt_2 and binds the
                # admission to the original attempt_1 grid.
                if attempt in replaceable:
                    continue
                grid = as_arc_grid(attempts[attempt])
                if grid is None:
                    raise ValueError(f"retained NVARC slot became invalid: {task_id}:{test_index}:{attempt}")
                payload.append(
                    {
                        "task_id": task_id,
                        "test_index": test_index,
                        "attempt": attempt,
                        "grid": grid,
                    }
                )
    return payload


def verify_retained_nvarc_slots(
    nvarc_submission: Mapping[str, Any],
    merged_submission: Mapping[str, Any],
    challenges: Mapping[str, Any],
    slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Prove that every retained primary slot is byte-canonical identical."""
    expected = _retained_slot_payload(nvarc_submission, challenges, slot_report)
    actual = _retained_slot_payload(merged_submission, challenges, slot_report)
    expected_json = json.dumps(expected, sort_keys=True, separators=(",", ":"))
    actual_json = json.dumps(actual, sort_keys=True, separators=(",", ":"))
    if actual_json != expected_json:
        raise RuntimeError("merged submission changed at least one retained NVARC slot")
    expected_sha = hashlib.sha256(expected_json.encode()).hexdigest()
    actual_sha = hashlib.sha256(actual_json.encode()).hexdigest()
    return {
        "retained_nvarc_slots": len(expected),
        "retained_nvarc_sha256": expected_sha,
        "retained_output_sha256": actual_sha,
        "retained_nvarc_preserved": True,
    }


def summarize_slot_report(slot_report: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    summary = {
        "query_count": 0,
        "kept_both": 0,
        "empty_attempt_1_only": 0,
        "empty_attempt_2_only": 0,
        "empty_both": 0,
    }
    remaining_tasks: list[str] = []
    replaceable_tasks: list[str] = []
    replaceable_queries = 0
    kgmon_scores: list[float] = []
    for task_id, rows in slot_report.items():
        task_has_hole = False
        task_has_replaceable = False
        for row in rows:
            summary["query_count"] += 1
            empty = set(row.get("empty") or [])
            replaceable = _row_replaceable(row)
            if replaceable:
                replaceable_queries += 1
                task_has_replaceable = True
                admission = row.get("kgmon_admission")
                if isinstance(admission, Mapping):
                    score = _finite_kgmon_score(admission.get("top1_score"))
                    if score is not None:
                        kgmon_scores.append(score)
            task_has_hole = task_has_hole or bool(empty)
            if empty == set(ATTEMPTS):
                summary["empty_both"] += 1
            elif empty == {"attempt_1"}:
                summary["empty_attempt_1_only"] += 1
            elif empty == {"attempt_2"}:
                summary["empty_attempt_2_only"] += 1
            else:
                summary["kept_both"] += 1
        if task_has_hole:
            remaining_tasks.append(task_id)
        if task_has_replaceable:
            replaceable_tasks.append(task_id)
    summary["remaining_task_count"] = len(remaining_tasks)
    summary["remaining_task_ids"] = remaining_tasks
    if replaceable_queries:
        summary.update(
            {
                "replaceable_query_count": replaceable_queries,
                "replaceable_task_count": len(replaceable_tasks),
                "replaceable_task_ids": replaceable_tasks,
                "replaceable_kgmon_min": min(kgmon_scores) if kgmon_scores else None,
            }
        )
    return summary


def build_opencode_jobs(
    slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
    challenges: Mapping[str, Any],
    *,
    allowed_task_ids: Sequence[str] | None = None,
    baseline_submission: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return atomic task jobs, prioritizing tasks with a both-empty query.

    A task is never split across workers: one inferred transform must be used for
    all of its test inputs. ``queries`` records only which final Kaggle rows need
    fallback candidates or an explicitly admitted attempt-2 replacement;
    ``all_test_indices`` records the shared execution set.
    """
    validate_slot_report(
        slot_report,
        challenges,
        baseline_submission=baseline_submission,
    )
    allowed = {str(value) for value in allowed_task_ids} if allowed_task_ids is not None else None
    jobs: list[dict[str, Any]] = []
    for task_order, task_id in enumerate(challenges):
        if allowed is not None and task_id not in allowed:
            continue
        rows = slot_report.get(task_id, [])
        queries: list[dict[str, Any]] = []
        kgmon_scores: list[float] = []
        for test_index, row in enumerate(rows):
            empty = [attempt for attempt in ATTEMPTS if attempt in set(row.get("empty") or [])]
            replaceable = sorted(_row_replaceable(row), key=ATTEMPTS.index)
            if not empty and not replaceable:
                continue
            query = {"test_index": test_index, "empty_slots": empty}
            if replaceable:
                query["replaceable_slots"] = replaceable
            if "attempt_2" in empty or replaceable:
                admission = row.get("kgmon_admission")
                if isinstance(admission, Mapping):
                    score = _finite_kgmon_score(admission.get("top1_score"))
                    if score is not None:
                        query["kgmon_score"] = score
                        kgmon_scores.append(score)
            queries.append(query)
        if not queries:
            continue
        priority = 0 if any(set(row["empty_slots"]) == set(ATTEMPTS) for row in queries) else 1
        job = {
            "task_id": task_id,
            "queries": queries,
            "all_test_indices": list(range(len(challenges[task_id].get("test", [])))),
            "priority": priority,
            "task_order": task_order,
        }
        if kgmon_scores:
            job["kgmon_score"] = min(kgmon_scores)
        jobs.append(job)
    return sorted(jobs, key=lambda job: (job["priority"], job["task_order"]))


def _candidate_source_is_input_copy(
    record: Mapping[str, Any],
    field: str,
) -> bool:
    """Reject candidates explicitly marked as a visible-input copy.

    Shape equality catches the normal copy-input path, but source metadata is
    still useful as a fail-closed guard when a transformed/serialized record
    accidentally changes the grid before merge.  The source fields are
    producer metadata, so accept both the field-specific source and the
    attempt source used by the current protocol.
    """
    source_fields = {
        "code_candidate_final": ("code_candidate_source", "attempt_1_source"),
        "precommit_answer": ("precommit_source", "attempt_2_source"),
        "attempt_1": ("attempt_1_source",),
        "attempt_2": ("attempt_2_source",),
    }
    source = " ".join(str(record.get(name) or "") for name in source_fields.get(field, ())).lower()
    normalized = source.replace("-", "_").replace(" ", "_")
    return "copy_input" in normalized or "input_copy" in normalized


def _candidate_is_verified_execution(
    record: Mapping[str, Any],
    field: str,
) -> bool:
    """Allow a zero grid only with explicit host-execution evidence.

    ``[[0]]`` is both ARC's valid one-cell zero output and this pipeline's
    empty-slot sentinel.  A clean, training-verified host execution can
    disambiguate the two; ordinary guesses, frozen precommit answers, and
    missing provenance cannot.
    """
    if record.get("training_ok_final") is not True:
        return False
    audit = record.get("audit")
    if not isinstance(audit, Mapping) or audit.get("protocol_clean") is not True:
        return False
    source_fields = {
        "code_candidate_final": ("code_candidate_source", "attempt_1_source"),
        "precommit_answer": ("precommit_source", "attempt_2_source"),
        "attempt_1": ("attempt_1_source",),
        "attempt_2": ("attempt_2_source",),
    }
    sources = [
        str(record.get(name) or "").lower().replace("-", "_").replace(" ", "_") for name in source_fields.get(field, ())
    ]
    if any(
        source
        in {
            "final_code",
            "adaptive_second_pass_attempt_1",
            "adaptive_second_pass_code_candidate_final",
            "airv_vote_verified",
            "airv_runner_up_verified",
        }
        for source in sources
    ):
        return True
    if audit.get("independent_task_bundles") is True:
        return any(
            source.startswith("independent_") and source.rsplit(":", 1)[-1] in {"attempt_1", "code_candidate_final"}
            for source in sources
        )
    return False


def _record_candidates(record: Mapping[str, Any], query_input: Any) -> list[list[list[int]]]:
    raw_candidates = (
        ("code_candidate_final", record.get("code_candidate_final")),
        ("precommit_answer", record.get("precommit_answer")),
        ("attempt_1", record.get("attempt_1")),
        ("attempt_2", record.get("attempt_2")),
    )
    candidates: list[list[list[int]]] = []
    for field, candidate in raw_candidates:
        normalized = as_arc_grid(candidate)
        verified_execution = _candidate_is_verified_execution(record, field)
        if (
            normalized is None
            or (is_placeholder_grid(normalized) and not verified_execution)
            or (grids_equal(normalized, query_input) and not verified_execution)
            or _candidate_source_is_input_copy(record, field)
        ):
            continue
        if any(grids_equal(normalized, existing) for existing in candidates):
            continue
        candidates.append(normalized)
    return candidates


def _replacement_record_is_verified(record: Mapping[str, Any]) -> bool:
    """Require provenance that is stronger than ordinary hole filling.

    A KGMon replacement must come from the trained, source-written ARCsmith
    solver.  This deliberately does not reuse the permissive ordinary fallback
    path, which still supports older records and empty-slot recovery.
    """
    audit = record.get("audit")
    if record.get("source_written") is not True or record.get("training_ok_final") is not True:
        return False
    if not isinstance(audit, Mapping) or audit.get("protocol_clean") is not True:
        return False
    if record.get("error") or record.get("timed_out") is True or record.get("pred_present") is False:
        return False
    status = str(record.get("status") or "").strip().lower()
    return status not in {"error", "failed", "timeout", "timed_out", "cancelled"}


def _replacement_candidate(
    record: Mapping[str, Any],
    query_input: Any,
    original_attempts: Mapping[str, Any],
) -> list[list[int]] | None:
    """Return one safe replacement, or preserve the original pair.

    ARCsmith emits one answer per test item.  Treat the first present candidate
    field as that answer: malformed, input-copy, placeholder, or duplicate
    output is a failed replacement, rather than permission to search through
    another field and accidentally overwrite a valid NVARC answer.
    """
    fields = (
        "code_candidate_final",
        "precommit_answer",
        "attempt_1",
        "attempt_2",
    )
    for field in fields:
        raw = record.get(field)
        if raw is None:
            continue
        normalized = as_arc_grid(raw)
        verified_execution = _candidate_is_verified_execution(record, field)
        if (
            normalized is None
            or not verified_execution
            or (is_placeholder_grid(normalized) and not verified_execution)
            or (grids_equal(normalized, query_input) and not verified_execution)
            or _candidate_source_is_input_copy(record, field)
            or grids_equal(normalized, original_attempts.get("attempt_1"))
            or grids_equal(normalized, original_attempts.get("attempt_2"))
        ):
            return None
        return normalized
    return None


def _independent_task_group(
    records: Sequence[Mapping[str, Any]],
    *,
    task_id: str,
    expected_indices: set[int],
    require_clean_protocol: bool,
) -> tuple[dict[int, Mapping[str, Any]], list[str]]:
    """Validate one independent rollout as an atomic saved task group."""
    task_records = [
        record for record in records if isinstance(record, Mapping) and str(record.get("task_id")) == task_id
    ]
    errors: list[str] = []
    if len(task_records) != len(expected_indices):
        errors.append(f"record_count_{len(task_records)}_expected_{len(expected_indices)}")
    by_index: dict[int, Mapping[str, Any]] = {}
    for position, record in enumerate(task_records):
        test_index = record.get("test_index")
        if (
            isinstance(test_index, bool)
            or not isinstance(test_index, Integral)
            or int(test_index) not in expected_indices
        ):
            errors.append(f"record_{position}_invalid_test_index")
            continue
        test_index = int(test_index)
        if test_index in by_index:
            errors.append(f"duplicate_test_index_{test_index}")
            continue
        audit = record.get("audit")
        if not isinstance(audit, Mapping):
            errors.append(f"record_{position}_missing_audit")
        else:
            if require_clean_protocol and not audit.get("protocol_clean"):
                errors.append(f"record_{position}_unclean_protocol")
            if not audit.get("task_grouped") or not audit.get("shared_solver_across_test_inputs"):
                errors.append(f"record_{position}_not_task_grouped")
        by_index[test_index] = record
    missing = sorted(expected_indices.difference(by_index))
    if missing:
        errors.append(f"missing_test_indices_{','.join(map(str, missing))}")
    return ({} if errors else by_index), sorted(set(errors))


def _independent_candidate_bundles(
    group: Mapping[int, Mapping[str, Any]],
    *,
    task: Mapping[str, Any],
    test_indices: Sequence[int],
) -> list[dict[str, Any]]:
    """Build coherent task candidates without mixing fields or replicas.

    A source may have a clean task-wide solver but fail host execution on one
    test row.  Retain its valid rows and represent only the failed row as
    missing.  The source and field remain fixed across the task; coverage is a
    structural, label-free ranking signal and never depends on correctness.
    """
    bundles: list[dict[str, Any]] = []
    seen: set[tuple[tuple[tuple[int, ...], ...] | None, ...]] = set()
    field_order = (
        "code_candidate_final",
        "attempt_1",
        "precommit_answer",
        "attempt_2",
    )
    for field_rank, field in enumerate(field_order):
        grids: list[list[list[int]] | None] = []
        for test_index in test_indices:
            record = group[test_index]
            candidate = as_arc_grid(record.get(field))
            test_rows = task.get("test") or []
            query_input = (
                test_rows[test_index].get("input")
                if test_index < len(test_rows) and isinstance(test_rows[test_index], Mapping)
                else None
            )
            if (
                candidate is None
                or (is_placeholder_grid(candidate) and not _candidate_is_verified_execution(record, field))
                or (grids_equal(candidate, query_input) and not _candidate_is_verified_execution(record, field))
                or _candidate_source_is_input_copy(record, field)
            ):
                grids.append(None)
            else:
                grids.append(candidate)
        coverage = sum(grid is not None for grid in grids)
        if coverage == 0:
            continue
        key = tuple(grid_key(grid) if grid is not None else None for grid in grids)
        if key in seen:
            continue
        seen.add(key)
        bundles.append(
            {
                "field": field,
                "field_rank": field_rank,
                "grids": grids,
                "key": key,
                "coverage": coverage,
            }
        )
    return sorted(
        bundles,
        key=lambda row: (-int(row["coverage"]), int(row["field_rank"])),
    )


def combine_independent_opencode_records(  # noqa: PLR0912
    independent_record_sets: Sequence[Sequence[Mapping[str, Any]]],
    challenges: Mapping[str, Any],
    slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    require_clean_protocol: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pair coherent candidates from independent runs for empty Kaggle slots.

    Source order is frozen before scoring: the highest-coverage valid task
    bundle from replica 0 is attempt 1 and the first distinct bundle from
    replica 1 is attempt 2.  Candidate coverage and field rank are structural,
    label-free tie breakers.  Source and field stay fixed across every queried
    row; a failed row remains empty rather than borrowing a grid from a
    different replica or candidate field.
    """
    stats: dict[str, Any] = {
        "source_count": len(independent_record_sets),
        "planned_task_groups": 0,
        "valid_source_task_groups": 0,
        "rejected_source_task_groups": 0,
        "tasks_with_one_bundle": 0,
        "tasks_with_two_bundles": 0,
        "records_emitted": 0,
    }
    combined: list[dict[str, Any]] = []
    for task_id, task in challenges.items():
        status_rows = slot_report.get(task_id, [])
        expected_indices = {
            test_index
            for test_index, _query in enumerate(task.get("test", []))
            if test_index < len(status_rows) and bool(status_rows[test_index].get("empty"))
        }
        if not expected_indices:
            continue
        stats["planned_task_groups"] += 1
        test_indices = sorted(expected_indices)
        valid_sources: list[dict[str, Any]] = []
        for source_index, source_records in enumerate(independent_record_sets):
            group, errors = _independent_task_group(
                source_records,
                task_id=task_id,
                expected_indices=expected_indices,
                require_clean_protocol=require_clean_protocol,
            )
            if errors:
                stats["rejected_source_task_groups"] += 1
                continue
            bundles = _independent_candidate_bundles(
                group,
                task=task,
                test_indices=test_indices,
            )
            if not bundles:
                stats["rejected_source_task_groups"] += 1
                continue
            stats["valid_source_task_groups"] += 1
            valid_sources.append(
                {
                    "source_index": source_index,
                    "group": group,
                    "bundles": bundles,
                }
            )

        # Prefer one primary bundle per independent replica before considering
        # a replica's lower-ranked internal alternatives.
        ordered_bundles: list[dict[str, Any]] = []
        max_candidates = max((len(source["bundles"]) for source in valid_sources), default=0)
        for candidate_rank in range(max_candidates):
            for source in valid_sources:
                if candidate_rank >= len(source["bundles"]):
                    continue
                ordered_bundles.append(
                    {
                        **source["bundles"][candidate_rank],
                        "source_index": source["source_index"],
                        "candidate_rank": candidate_rank,
                        "group": source["group"],
                    }
                )
        selected: list[dict[str, Any]] = []
        for bundle in ordered_bundles:
            if any(bundle["key"] == existing["key"] for existing in selected):
                continue
            selected.append(bundle)
            if len(selected) == len(ATTEMPTS):
                break
        if not selected:
            continue
        stats["tasks_with_two_bundles" if len(selected) == 2 else "tasks_with_one_bundle"] += 1

        for bundle_index, test_index in enumerate(test_indices):
            source_rows = [source["group"][test_index] for source in valid_sources]
            tool_trace = [
                {**dict(call), "independent_source_index": source["source_index"]}
                for source in valid_sources
                for call in source["group"][test_index].get("tool_trace") or []
                if isinstance(call, Mapping)
            ]
            stages = [
                {**dict(stage), "independent_source_index": source["source_index"]}
                for source in valid_sources
                for stage in source["group"][test_index].get("stages") or []
                if isinstance(stage, Mapping)
            ]
            per_source_seconds = [float(row.get("seconds") or 0.0) for row in source_rows]
            attempts = [
                selected[index]["grids"][bundle_index] if index < len(selected) else None
                for index in range(len(ATTEMPTS))
            ]
            combined.append(
                {
                    "task_id": task_id,
                    "task_group_id": task_id,
                    "test_index": test_index,
                    "attempt_1": attempts[0],
                    "attempt_2": attempts[1],
                    "attempt_1_source": (f"independent_{selected[0]['source_index']}:{selected[0]['field']}"),
                    "attempt_2_source": (
                        f"independent_{selected[1]['source_index']}:{selected[1]['field']}"
                        if len(selected) > 1
                        else None
                    ),
                    "independent_candidate_bundles": [
                        {
                            "source_index": row["source_index"],
                            "candidate_rank": row["candidate_rank"],
                            "field": row["field"],
                            "coverage": row["coverage"],
                        }
                        for row in selected
                    ],
                    "seconds": max(per_source_seconds, default=0.0),
                    "independent_compute_seconds": sum(per_source_seconds),
                    "error": None,
                    "training_ok_final": all(
                        bool(source["group"][test_index].get("training_ok_final")) for source in valid_sources
                    ),
                    "stages": stages,
                    "tool_trace": tool_trace,
                    "audit": {
                        "protocol_clean": True,
                        "task_grouped": True,
                        "shared_solver_across_test_inputs": True,
                        "independent_task_bundles": True,
                        "independent_source_count": len(valid_sources),
                        "label_free_candidate_order": True,
                        "successful_forbidden_execution": [
                            {**dict(event), "independent_source_index": source["source_index"]}
                            for source in valid_sources
                            for event in (
                                source["group"][test_index].get("audit", {}).get("successful_forbidden_execution") or []
                            )
                            if isinstance(event, Mapping)
                        ],
                    },
                }
            )
    combined.sort(key=lambda row: (str(row["task_id"]), int(row["test_index"])))
    stats["records_emitted"] = len(combined)
    return combined, stats


def merge_nvarc_with_opencode(  # noqa: PLR0912,PLR0915
    nvarc_submission: Mapping[str, Any],
    opencode_records: Sequence[Mapping[str, Any]],
    challenges: Mapping[str, Any],
    slot_report: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    require_clean_protocol: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Fill holes or replace admitted second slots with verified novel answers."""
    validate_slot_report(
        slot_report,
        challenges,
        baseline_submission=nvarc_submission,
    )
    merged = empty_submission(challenges)
    stats: dict[str, Any] = {
        "task_count": len(challenges),
        "query_count": sum(len(task.get("test", [])) for task in challenges.values()),
        "record_count": len(opencode_records),
        "records_used": 0,
        "records_rejected_protocol": 0,
        "records_rejected_structure": 0,
        "task_groups_rejected_structure": 0,
        "filled_attempt_1": 0,
        "filled_attempt_2": 0,
        "replaceable_query_count": 0,
        "filled_replaceable_attempt_2": 0,
        "remaining_replaceable_slots": 0,
        "remaining_empty_slots": 0,
    }
    # Revalidate the saved checkpoint at the merge boundary.  A dict
    # comprehension would silently let the last duplicate row win, while a
    # partial/cross-index task could otherwise publish query-by-query.  Reject
    # any malformed or partly unclean task group as one atomic unit.
    records_by_task: dict[str, list[Mapping[str, Any]]] = {}
    for record in opencode_records:
        if not isinstance(record, Mapping) or record.get("task_id") is None:
            continue
        task_id = str(record.get("task_id"))
        if task_id in challenges:
            records_by_task.setdefault(task_id, []).append(record)
    records_by_query: dict[tuple[str, int], Mapping[str, Any]] = {}
    for task_id, task in challenges.items():
        status_rows = slot_report.get(task_id, [])
        expected = {
            test_index
            for test_index, _query in enumerate(task.get("test", []))
            if test_index < len(status_rows)
            and (bool(status_rows[test_index].get("empty")) or bool(_row_replaceable(status_rows[test_index])))
        }
        task_records = records_by_task.get(task_id, [])
        if not expected or not task_records:
            continue
        by_index: dict[int, Mapping[str, Any]] = {}
        structural_error = len(task_records) != len(expected)
        for record in task_records:
            test_index = record.get("test_index")
            if (
                isinstance(test_index, bool)
                or not isinstance(test_index, Integral)
                or int(test_index) not in expected
                or int(test_index) in by_index
            ):
                structural_error = True
                continue
            by_index[int(test_index)] = record
        structural_error = structural_error or set(by_index) != expected
        if structural_error:
            stats["records_rejected_structure"] += len(task_records)
            stats["task_groups_rejected_structure"] += 1
            continue
        # A clean flag alone does not prove that all test rows came from one
        # shared transform.  For multi-test tasks, require the task-group
        # evidence at the merge boundary as well; otherwise query-by-query
        # workers can silently become a published ensemble.  Single-test
        # records remain compatible with older checkpoints where these two
        # vacuous properties were omitted.
        requires_group_evidence = len(task.get("test") or []) > 1
        if any(
            not isinstance(record.get("audit"), Mapping)
            or (
                requires_group_evidence
                and (
                    not record["audit"].get("task_grouped")
                    or not record["audit"].get("shared_solver_across_test_inputs")
                )
            )
            or (require_clean_protocol and not record["audit"].get("protocol_clean"))
            for record in by_index.values()
        ):
            stats["records_rejected_protocol"] += len(task_records)
            continue
        records_by_query.update({(task_id, test_index): record for test_index, record in by_index.items()})
    for task_id, task in challenges.items():
        nvarc_rows = nvarc_submission.get(task_id)
        if not isinstance(nvarc_rows, list):
            nvarc_rows = []
        status_rows = slot_report.get(task_id, [])
        for test_index, query in enumerate(task.get("test", [])):
            attempts = _row_attempts(nvarc_rows[test_index] if test_index < len(nvarc_rows) else None)
            status = status_rows[test_index] if test_index < len(status_rows) else {"kept": [], "empty": list(ATTEMPTS)}
            output_row = merged[task_id][test_index]
            for attempt in ATTEMPTS:
                if attempt in status.get("kept", []):
                    normalized = as_arc_grid(attempts[attempt])
                    if normalized is not None:
                        output_row[attempt] = normalized

            replaceable = _row_replaceable(status)
            if replaceable:
                # A replacement row retains both original answers before any
                # candidate is considered.  The validator restricts this path
                # to attempt_2 with both original slots kept, so a timeout or
                # rejected candidate cannot erase the baseline pair.
                for attempt in replaceable:
                    normalized = as_arc_grid(attempts[attempt])
                    if normalized is not None:
                        output_row[attempt] = normalized
                stats["replaceable_query_count"] += 1
                record = records_by_query.get((task_id, test_index))
                original_attempts = {
                    attempt: as_arc_grid(attempts[attempt]) for attempt in ATTEMPTS
                }
                candidate = (
                    _replacement_candidate(record, query.get("input"), original_attempts)
                    if record is not None and _replacement_record_is_verified(record)
                    else None
                )
                if candidate is not None:
                    output_row["attempt_2"] = candidate
                    stats["filled_attempt_2"] += 1
                    stats["filled_replaceable_attempt_2"] += 1
                    stats["records_used"] += 1
                else:
                    stats["remaining_replaceable_slots"] += 1
                # A KGMon replacement is a complete one-answer decision.  Do
                # not let ordinary hole-filling logic broaden it to attempt_1.
                continue

            record = records_by_query.get((task_id, test_index))
            candidates = _record_candidates(record or {}, query.get("input"))
            used_record = False
            filled_slots: set[str] = set()
            for attempt in ATTEMPTS:
                if attempt not in status.get("empty", []):
                    continue
                filled_slot = False
                while candidates:
                    candidate = candidates.pop(0)
                    other = "attempt_2" if attempt == "attempt_1" else "attempt_1"
                    other_is_unfilled_placeholder = (
                        other in status.get("empty", [])
                        and other not in filled_slots
                        and is_placeholder_grid(output_row.get(other))
                    )
                    if not other_is_unfilled_placeholder and grids_equal(candidate, output_row.get(other)):
                        continue
                    output_row[attempt] = candidate
                    stats[f"filled_{attempt}"] += 1
                    used_record = True
                    filled_slot = True
                    filled_slots.add(attempt)
                    break
                if not filled_slot and is_placeholder_grid(output_row[attempt]):
                    stats["remaining_empty_slots"] += 1
            if used_record:
                stats["records_used"] += 1
    stats.update(
        verify_retained_nvarc_slots(
            nvarc_submission,
            merged,
            challenges,
            slot_report,
        )
    )
    return merged, stats
