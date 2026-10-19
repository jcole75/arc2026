"""Small public-only ARCsmith routing canary.

The canary supplies inputs and training examples only.  The solver records are
created by the real fallback runner; ``audit_canary`` treats a missing or
unverified record as a failed canary and always saves its report.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from scripts.arcsmith_kgmon_admission_20260927 import prepare_kgmon_admission

from src.modules.nvarc_opencode_ensemble import (
    build_opencode_jobs,
    classify_nvarc_slots,
    merge_nvarc_with_opencode,
)


SCHEMA = "arcsmith-kgmon-gpu-canary-v1"
ANSWERED_IDS = [f"f000000{i}" for i in range(8)]
MISSING_ID = "f0000008"
CANARY_IDS = [*ANSWERED_IDS, MISSING_ID]
NOVEL_ID = ANSWERED_IDS[0]
DUPLICATE_ID = ANSWERED_IDS[1]
CONTROL_IDS = ANSWERED_IDS[2:]
EXPECTED_GRID = [[3]]


def _write(root: Path, name: str, value: Any) -> Path:
    path = root / name
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _task(index: int) -> dict[str, Any]:
    offset = index % 10
    return {
        # Three varied inputs make the constant-output rule unambiguous while
        # keeping the fixture tiny and entirely label-free at test time.
        "train": [
            {"input": [[1]], "output": deepcopy(EXPECTED_GRID)},
            {"input": [[2, 4], [6, 8]], "output": deepcopy(EXPECTED_GRID)},
            {"input": [[9, 0, 5]], "output": deepcopy(EXPECTED_GRID)},
        ],
        # Deliberately omit test output/labels.  The real runner must infer it.
        "test": [{
            "input": [
                [(offset + 1) % 10, (offset + 2) % 10, (offset + 4) % 10],
                [(offset + 3) % 10, (offset + 5) % 10, (offset + 6) % 10],
            ],
        }],
    }


def _baseline(task_id: str) -> list[dict[str, Any]]:
    if task_id == DUPLICATE_ID:
        first = [[3]]
    elif task_id == MISSING_ID:
        first = [[0]]
    else:
        first = [[7]]
    return [{"attempt_1": first, "attempt_2": [[8]]}]


def _candidate_field(record: Mapping[str, Any]) -> tuple[str | None, Any]:
    for field in ("code_candidate_final", "precommit_answer", "attempt_1", "attempt_2"):
        if record.get(field) is not None:
            return field, record[field]
    return None, None


def _records_payload(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads((root / "records.json").read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or not isinstance(payload.get("records"), list):
        raise ValueError("records.json has no records list")
    records = [row for row in payload["records"] if isinstance(row, Mapping)]
    metadata = payload.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("records.json has no metadata object")
    return records, dict(metadata)


def prepare_canary(
    directory: str | Path,
    getter_kgmon: Callable[..., Any],
) -> dict[str, Any]:
    """Create the synthetic public panel and its label-free admission plan."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    challenges = {task_id: _task(index) for index, task_id in enumerate(ANSWERED_IDS)}
    challenges[MISSING_ID] = _task(8)
    submission = {task_id: _baseline(task_id) for task_id in CANARY_IDS}

    # One decoded top candidate per answered item is enough to rank the cohort.
    # The first two are artificially low KGMon scores; this is a routing fixture,
    # not an NVARC measurement.  The missing-only task has no decoded score.
    score_aug = [10.0, 9.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0]
    decoded = {
        f"{task_id}_0": [{"solution": deepcopy(submission[task_id][0]["attempt_1"]),
                           "score_aug": [score_aug[index]]}]
        for index, task_id in enumerate(ANSWERED_IDS)
    }
    slots = classify_nvarc_slots(
        submission,
        challenges,
        preserve_all_valid_candidates=True,
    )
    admitted_slots, admission = prepare_kgmon_admission(
        submission,
        challenges,
        slots,
        decoded,
        getter_kgmon,
        fraction=0.25,
    )
    jobs = build_opencode_jobs(
        admitted_slots,
        challenges,
        baseline_submission=submission,
    )
    paths = {
        "challenges": str(_write(root, "challenges.json", challenges)),
        "baseline": str(_write(root, "baseline.json", submission)),
        "decoded": str(_write(root, "decoded_results.json", decoded)),
        "slots": str(_write(root, "slots.json", admitted_slots)),
        "admission": str(_write(root, "admission.json", admission)),
        "jobs": str(_write(root, "jobs.json", jobs)),
    }
    job_ids = [str(job["task_id"]) for job in jobs]
    plan = {
        "schema": SCHEMA,
        "task_ids": CANARY_IDS,
        "job_ids": job_ids,
        "answered_task_ids": ANSWERED_IDS,
        "selected_query_ids": admission.get("selected_query_ids", []),
        "missing_only_task_ids": [MISSING_ID],
        "novel_task_id": NOVEL_ID,
        "duplicate_task_id": DUPLICATE_ID,
        "control_task_ids": CONTROL_IDS,
        "expected_grid": EXPECTED_GRID,
        "fraction": 0.25,
        "label_free": True,
        "test_outputs_supplied": False,
        "saved_solver_supplied": False,
        "paths": paths,
    }
    _write(root, "CANARY_PLAN.json", plan)
    return {
        **plan,
        "directory": str(root),
        "challenges": challenges,
        "baseline": submission,
        "decoded": decoded,
        "slots": admitted_slots,
        "admission": admission,
        "jobs": jobs,
    }


def _verified_record(record: Mapping[str, Any]) -> bool:
    audit = record.get("audit")
    return (
        record.get("source_written") is True
        and record.get("training_ok_final") is True
        and isinstance(audit, Mapping)
        and audit.get("protocol_clean") is True
    )


def _record_map(records: list[Mapping[str, Any]]) -> dict[tuple[str, int], Mapping[str, Any]]:
    result: dict[tuple[str, int], Mapping[str, Any]] = {}
    for record in records:
        try:
            key = (str(record["task_id"]), int(record["test_index"]))
        except (KeyError, TypeError, ValueError):
            continue
        if key in result:
            raise ValueError(f"duplicate record for {key[0]}:{key[1]}")
        result[key] = record
    return result


def _pair(submission: Mapping[str, Any], task_id: str) -> tuple[Any, Any]:
    row = submission[task_id][0]
    return row.get("attempt_1"), row.get("attempt_2")


def _replay_variant(
    baseline: Mapping[str, Any],
    records: list[Mapping[str, Any]],
    challenges: Mapping[str, Any],
    slots: Mapping[str, Any],
    variant: str,
) -> bool:
    mutated = deepcopy(records)
    row = next(record for record in mutated if str(record.get("task_id")) == NOVEL_ID)
    if variant == "old_attempt_1":
        row["code_candidate_final"] = [[7]]
    elif variant == "old_attempt_2":
        row["code_candidate_final"] = [[8]]
    elif variant == "absent":
        for field in ("code_candidate_final", "precommit_answer", "attempt_1", "attempt_2"):
            row.pop(field, None)
    elif variant == "error":
        row["error"] = "canary synthetic error"
    else:
        raise ValueError(variant)
    merged, _stats = merge_nvarc_with_opencode(baseline, mutated, challenges, slots)
    return _pair(merged, NOVEL_ID) == _pair(baseline, NOVEL_ID)


def audit_canary(directory: str | Path) -> dict[str, Any]:
    """Audit live canary artifacts and always persist a JSON report."""
    root = Path(directory)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "directory": str(root),
        "status": "error",
        "passed": False,
        "checks": {"audit_completed": False},
        "replay": {},
    }
    try:
        plan = json.loads((root / "CANARY_PLAN.json").read_text(encoding="utf-8"))
        baseline = json.loads((root / "baseline.json").read_text(encoding="utf-8"))
        challenges = json.loads((root / "challenges.json").read_text(encoding="utf-8"))
        slots = json.loads((root / "slots.json").read_text(encoding="utf-8"))
        jobs = json.loads((root / "jobs.json").read_text(encoding="utf-8"))
        records, metadata = _records_payload(root)
        final = json.loads((root / "submission.json").read_text(encoding="utf-8"))
        by_record = _record_map(records)
        expected_records = [(task_id, 0) for task_id in (NOVEL_ID, DUPLICATE_ID, MISSING_ID)]
        expected_selected = {f"{task_id}_0" for task_id in ANSWERED_IDS[:2]}
        actual_selected = set(plan.get("selected_query_ids", []))
        report["checks"]["selected_query_ids_exact"] = actual_selected == expected_selected
        actual_job_ids = {
            str(job.get("task_id")) for job in jobs if isinstance(job, Mapping) and job.get("task_id") is not None
        }
        plan_job_ids = {str(value) for value in plan.get("job_ids", [])}
        report["checks"]["job_ids_are_actual_valid_hex"] = bool(plan_job_ids) and all(
            len(job_id) == 8 and all(char in "0123456789abcdef" for char in job_id.lower())
            for job_id in plan_job_ids
        ) and plan_job_ids == actual_job_ids
        report["checks"]["job_ids_do_not_overlap_real_panel"] = not (
            plan_job_ids & {"0934a4d8", "36a08778", "981571dc", "aa4ec2a5"}
        )
        report["checks"]["verified_training_records"] = all(
            key in by_record and _verified_record(by_record[key]) for key in expected_records
        )
        report["checks"]["record_candidate_fields"] = all(
            _candidate_field(by_record[key])[0] is not None for key in expected_records if key in by_record
        )
        report["checks"]["novel_attempt2"] = (
            _pair(final, NOVEL_ID)[0] == _pair(baseline, NOVEL_ID)[0]
            and _pair(final, NOVEL_ID)[1] == EXPECTED_GRID
            and _pair(final, NOVEL_ID)[1] not in _pair(baseline, NOVEL_ID)
        )
        duplicate_record = by_record[DUPLICATE_ID, 0]
        duplicate_field, duplicate_candidate = _candidate_field(duplicate_record)
        duplicate_matches_baseline = duplicate_field is not None and any(
            duplicate_candidate == baseline[DUPLICATE_ID][0].get(attempt)
            for attempt in ("attempt_1", "attempt_2")
        )
        report["checks"]["duplicate_preserved"] = (
            _pair(final, DUPLICATE_ID) == _pair(baseline, DUPLICATE_ID)
            and duplicate_matches_baseline
        )
        report["checks"]["missing_filled"] = (
            _pair(final, MISSING_ID)[0] == EXPECTED_GRID
            and _pair(final, MISSING_ID)[1] == _pair(baseline, MISSING_ID)[1]
        )
        report["checks"]["all_other_baselines_protected"] = all(
            _pair(final, task_id) == _pair(baseline, task_id)
            for task_id in CONTROL_IDS
        )
        phases = metadata.get("job_dispatch_phases")
        selected = next((row for row in phases or [] if row.get("phase") == "selected_kgmon"), None)
        missing = next((row for row in phases or [] if row.get("phase") == "missing_answers"), None)
        report["checks"]["phase_barrier"] = bool(
            selected
            and missing
            and selected.get("exhausted") is True
            and set(selected.get("planned_task_ids", [])) == set(ANSWERED_IDS[:2])
            and set(selected.get("completed_task_ids", [])) == set(ANSWERED_IDS[:2])
            and set(missing.get("planned_task_ids", [])) == {MISSING_ID}
            and float(missing.get("started_unix", 0)) >= float(selected.get("finished_unix", 0))
        )
        report["metadata"] = {
            "job_dispatch_phases": phases,
            "concurrency": metadata.get("concurrency"),
            "job_order": metadata.get("job_order"),
        }
        report["replay"] = {
            variant: _replay_variant(baseline, records, challenges, slots, variant)
            for variant in ("old_attempt_1", "old_attempt_2", "absent", "error")
        }
        report["checks"]["invalid_replacement_replays_preserve_pair"] = all(report["replay"].values())
        recomputed, recomputed_stats = merge_nvarc_with_opencode(
            baseline,
            records,
            challenges,
            slots,
        )
        report["checks"]["final_matches_verified_merge"] = recomputed == final
        report["merge_stats"] = recomputed_stats
        report["checks"]["audit_completed"] = True
        report["passed"] = all(report["checks"].values())
        report["status"] = "passed" if report["passed"] else "failed"
    except Exception as exc:  # The saved report is the canary's terminal artifact.
        report["error"] = f"{type(exc).__name__}: {exc}"
    _write(root, "CANARY_AUDIT.json", report)
    return report


__all__ = ["audit_canary", "prepare_canary"]
