#!/usr/bin/env python3
"""Score a frozen Kaggle L4 diagnostic on the host.

The notebook deliberately has no query labels.  This scorer runs after the
visible Kaggle artifact is frozen, validates the label-free panel, final
submission, records, and terminal receipt, and uses the separate host-only
solutions file to compute the score.  Missing tasks and queries receive zero
credit.  The report keeps infrastructure failures and budget censoring
separate from correctness and charges the complete outer clock (startup,
canary, inference, and archiving) when it computes rates.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tarfile
from typing import Any


EXPECTED_RUN_ID = "opencode_kaggle_l4_solver3_training_public_diagnostic_20260909_proot_v5"
ATTEMPTS = ("attempt_1", "attempt_2")
RUNNING_STATUSES = {
    "starting",
    "training_starting",
    "training_running",
    "public_starting",
    "public_running",
    "running",
}


@dataclass(frozen=True)
class Blob:
    """Bytes read from one immutable input, retaining its display source."""

    source: str
    raw: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()


def _json(blob: Blob, label: str) -> Any:
    try:
        value = json.loads(blob.raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label}: invalid JSON from {blob.source}: {exc}") from exc
    return value


def _finite_number(value: Any, *, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} is not numeric: {value!r}") from exc
    if not (result >= 0.0 and result < float("inf")):
        raise ValueError(f"{field} is not a finite non-negative number: {value!r}")
    return result


def _valid_grid(value: Any) -> bool:
    if not isinstance(value, list) or not value or len(value) > 30:
        return False
    width: int | None = None
    for row in value:
        if not isinstance(row, list) or not row or len(row) > 30:
            return False
        if width is None:
            width = len(row)
        elif len(row) != width:
            return False
        if any(isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9 for cell in row):
            return False
    return True


def _candidate(value: Any) -> Any | None:
    # [[0]] is a valid ARC grid.  Missing rows/attempts are represented by
    # absent keys or None, rather than by treating any particular grid as empty.
    return value if _valid_grid(value) else None


class ArtifactReader:
    """Read known files directly or from a downloaded diagnostic tarball."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        if self.root.is_file():
            self.archive = self.root
            self.directory: Path | None = None
        else:
            self.directory = self.root
            self.archive = self.root / "diagnostic_artifacts.tar.gz"
        self._members: dict[str, tarfile.TarInfo] | None = None

    def _archive_members(self) -> dict[str, tarfile.TarInfo]:
        if self._members is None:
            if not self.archive.is_file():
                self._members = {}
            else:
                with tarfile.open(self.archive, "r:gz") as archive:
                    self._members = {
                        member.name.lstrip("./"): member for member in archive.getmembers() if member.isfile()
                    }
        return self._members

    def read(self, candidates: list[str], *, required: bool) -> Blob | None:
        if self.directory is not None:
            for relative in candidates:
                path = self.directory / relative
                if path.is_file():
                    return Blob(str(path), path.read_bytes())
        members = self._archive_members()
        if members:
            with tarfile.open(self.archive, "r:gz") as archive:
                for relative in candidates:
                    normalized = relative.lstrip("./")
                    member = members.get(normalized)
                    if member is None:
                        continue
                    stream = archive.extractfile(member)
                    if stream is None:
                        continue
                    return Blob(f"{self.archive}::{normalized}", stream.read())
        if required:
            raise FileNotFoundError(f"none of {candidates!r} exists under {self.root} or its diagnostic archive")
        return None


def _path_blob(path: Path) -> Blob:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return Blob(str(resolved), resolved.read_bytes())


def _validate_receipt(receipt: Mapping[str, Any], *, expected_run_id: str) -> dict[str, Any]:  # noqa: PLR0912
    run_id = receipt.get("run_id")
    if run_id != expected_run_id:
        raise ValueError(f"run id mismatch: expected {expected_run_id!r}, got {run_id!r}")
    status = str(receipt.get("status") or "")
    if not status or status in RUNNING_STATUSES:
        raise ValueError(f"receipt is not terminal: status={status!r}")
    if receipt.get("query_labels_read") is not False:
        raise ValueError("terminal receipt does not prove query_labels_read=false")
    if receipt.get("embedded_payload_contains_query_labels") is not False:
        raise ValueError("terminal receipt does not prove embedded payload is label-free")
    if receipt.get("solver_query_labels_available") is not False:
        raise ValueError("terminal receipt does not prove solver_query_labels_available=false")
    if receipt.get("host_scoring_performed") is not False:
        raise ValueError("terminal receipt is already host-scored")
    if receipt.get("official_score_available") is not False:
        raise ValueError("terminal receipt claims an official score")

    elapsed = receipt.get("elapsed_seconds")
    if elapsed is None:
        started = receipt.get("started_unix")
        finished = receipt.get("finished_unix")
        if started is None or finished is None:
            raise ValueError("terminal receipt has no complete outer elapsed clock")
        elapsed = _finite_number(finished, field="finished_unix") - _finite_number(started, field="started_unix")
        if elapsed < 0:
            raise ValueError("finished_unix precedes started_unix")
        elapsed_source = "finished_unix-minus-started_unix"
    else:
        elapsed = _finite_number(elapsed, field="elapsed_seconds")
        elapsed_source = "receipt.elapsed_seconds"

    public_ids = receipt.get("public_task_ids")
    if (
        not isinstance(public_ids, list)
        or not public_ids
        or any(not isinstance(task_id, str) for task_id in public_ids)
    ):
        raise ValueError("terminal receipt has no ordered public_task_ids")
    if len(set(public_ids)) != len(public_ids):
        raise ValueError("terminal receipt public_task_ids contain duplicates")

    public_panel = (receipt.get("panels") or {}).get("public") or {}
    panel_hash = public_panel.get("sha256")
    if not isinstance(panel_hash, str) or len(panel_hash) != 64:
        raise ValueError("terminal receipt has no public panel hash")

    phases = receipt.get("phases")
    if phases is not None and not isinstance(phases, Mapping):
        raise ValueError("terminal receipt phases is not an object")
    return {
        "run_id": run_id,
        "status": status,
        "elapsed_seconds": elapsed,
        "elapsed_source": elapsed_source,
        "public_task_ids": list(public_ids),
        "public_panel_hash": panel_hash,
        "phases": dict(phases or {}),
        "error": receipt.get("error"),
        "watchdog_fired": receipt.get("watchdog_fired") is True,
    }


def _validate_panel(  # noqa: PLR0912
    panel: Any,
    *,
    receipt_info: Mapping[str, Any],
    panel_blob: Blob,
) -> tuple[list[str], dict[str, int], str]:
    if not isinstance(panel, dict) or not panel:
        raise ValueError("panel must be a non-empty JSON object")
    task_ids = list(panel)
    if task_ids != receipt_info["public_task_ids"]:
        raise ValueError("panel task order/IDs differ from terminal receipt")

    standard_hash = panel_blob.sha256
    receipt_hash = receipt_info["public_panel_hash"]
    if receipt_hash == standard_hash:
        hash_kind = "sha256"
    else:
        raise ValueError(f"public panel hash mismatch: receipt={receipt_hash}, sha256={standard_hash}")

    query_counts: dict[str, int] = {}
    for task_id, task in panel.items():
        if not isinstance(task, dict) or set(task) != {"train", "test"}:
            raise ValueError(f"malformed panel task {task_id}: expected train/test")
        if not isinstance(task["train"], list) or not isinstance(task["test"], list) or not task["test"]:
            raise ValueError(f"malformed panel task {task_id}: train/test must be lists with a test query")
        for pair in task["train"]:
            if not isinstance(pair, dict) or set(pair) != {"input", "output"}:
                raise ValueError(f"training pair schema mismatch for {task_id}")
            if not _valid_grid(pair["input"]) or not _valid_grid(pair["output"]):
                raise ValueError(f"invalid training grid for {task_id}")
        for pair in task["test"]:
            if not isinstance(pair, dict) or set(pair) != {"input"}:
                raise ValueError(f"test pair is not label-free for {task_id}")
            if not _valid_grid(pair["input"]):
                raise ValueError(f"invalid test input grid for {task_id}")
        query_counts[str(task_id)] = len(task["test"])
    return task_ids, query_counts, hash_kind


def _validate_solutions(
    solutions: Any,
    *,
    task_ids: list[str],
    query_counts: Mapping[str, int],
) -> dict[str, list[Any]]:
    if not isinstance(solutions, dict):
        raise ValueError("solutions must be a JSON object")
    selected: dict[str, list[Any]] = {}
    for task_id in task_ids:
        targets = solutions.get(task_id)
        if not isinstance(targets, list) or len(targets) != query_counts[task_id]:
            raise ValueError(f"solution query count mismatch for {task_id}: expected {query_counts[task_id]}")
        if any(not _valid_grid(target) for target in targets):
            raise ValueError(f"invalid solution grid for {task_id}")
        selected[task_id] = targets
    return selected


def _validate_submission(
    submission: Any,
    *,
    task_ids: list[str],
    query_counts: Mapping[str, int],
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    if not isinstance(submission, dict):
        raise ValueError("submission must be a JSON object")
    expected = set(task_ids)
    extra_tasks = sorted(set(submission) - expected)
    if extra_tasks:
        raise ValueError(f"submission contains tasks outside frozen panel: {extra_tasks}")
    rows: dict[str, list[Any]] = {}
    invalid_rows: list[str] = []
    for task_id, value in submission.items():
        if not isinstance(value, list):
            raise ValueError(f"submission rows for {task_id} are not a list")
        if len(value) > query_counts[task_id]:
            raise ValueError(f"submission has extra queries for {task_id}")
        normalized: list[Any] = []
        for index, row in enumerate(value):
            if not isinstance(row, dict):
                invalid_rows.append(f"{task_id}:{index}:row")
                normalized.append({})
                continue
            unknown = sorted(set(row) - set(ATTEMPTS))
            if unknown:
                raise ValueError(f"submission row {task_id}:{index} has extra fields {unknown}")
            normalized.append(row)
        rows[task_id] = normalized
    return rows, {
        "present_task_ids": [task_id for task_id in task_ids if task_id in rows],
        "invalid_row_keys": invalid_rows,
    }


def _validate_records(
    records_payload: Any,
    *,
    task_ids: list[str],
    query_counts: Mapping[str, int],
) -> dict[tuple[str, int], dict[str, Any]]:
    if not isinstance(records_payload, dict) or not isinstance(records_payload.get("records"), list):
        raise ValueError("records payload must contain a records list")
    expected = set(task_ids)
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for position, row in enumerate(records_payload["records"]):
        if not isinstance(row, dict):
            raise ValueError(f"record {position} is not an object")
        raw_task = row.get("task_id")
        if not isinstance(raw_task, str) or raw_task not in expected:
            raise ValueError(f"record {position} task is outside frozen panel: {raw_task!r}")
        raw_index = row.get("test_index")
        if isinstance(raw_index, bool) or not isinstance(raw_index, int):
            raise ValueError(f"record {position} has a non-integer test_index")
        if not 0 <= raw_index < query_counts[raw_task]:
            raise ValueError(f"record {position} test_index is outside {raw_task} query range")
        key = (raw_task, raw_index)
        if key in by_key:
            raise ValueError(f"duplicate record query: {raw_task}:{raw_index}")
        by_key[key] = row
    return by_key


def _run_outcome(receipt_info: Mapping[str, Any]) -> dict[str, Any]:
    status = str(receipt_info["status"])
    phases = receipt_info.get("phases") or {}
    training = phases.get("training") if isinstance(phases, Mapping) else None
    training = training if isinstance(training, Mapping) else {}
    public = phases.get("public_random15") if isinstance(phases, Mapping) else None
    public = public if isinstance(public, Mapping) else {}
    outcome_class = str(public.get("outcome_class") or "")
    status_lower = status.lower()
    training_outcome_class = str(training.get("outcome_class") or "")
    training_budget_censored = bool(training.get("timed_out") is True or training_outcome_class == "budget_censored")
    public_budget_censored = bool(public.get("timed_out") is True or outcome_class == "budget_censored")
    budget_censored = bool(
        "censor" in status_lower
        or receipt_info.get("watchdog_fired") is True
        or training_budget_censored
        or public_budget_censored
    )
    infrastructure_failure = bool(
        status_lower in {"error", "failed", "public_phase_failed"}
        or receipt_info.get("error")
        or training_outcome_class == "runner_infrastructure_or_protocol_failure"
        or outcome_class in {"runner_infrastructure_or_protocol_failure", "public_phase_failed"}
        # A cleanly timed-out canary is a budget outcome, even though the
        # runner suppresses the public phase with this status.
        or (status_lower == "training_canary_failed_public_suppressed" and not training_budget_censored)
    )
    return {
        "receipt_status": status,
        "training_phase_outcome_class": training_outcome_class or None,
        "public_phase_outcome_class": outcome_class or None,
        "infrastructure_failure": infrastructure_failure,
        "budget_censored": budget_censored,
        "public_phase_attempted": bool(public) or status.startswith("public_"),
        "error": receipt_info.get("error"),
        "interpretation": (
            "Correctness is host-scored from whatever final submission was preserved; "
            "infrastructure and budget outcomes are reported independently."
        ),
    }


def score_payloads(  # noqa: PLR0913
    *,
    receipt: Mapping[str, Any],
    receipt_blob: Blob,
    panel: Any,
    panel_blob: Blob,
    submission: Any | None,
    submission_blob: Blob | None,
    records_payload: Any | None,
    records_blob: Blob | None,
    solutions: Any,
    solutions_blob: Blob,
    expected_run_id: str = EXPECTED_RUN_ID,
    extra_source_hashes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate frozen artifacts and compute host-only official equivalents."""

    receipt_info = _validate_receipt(receipt, expected_run_id=expected_run_id)
    task_ids, query_counts, panel_hash_kind = _validate_panel(panel, receipt_info=receipt_info, panel_blob=panel_blob)
    submission_rows: dict[str, list[Any]] = {}
    submission_meta = {"present_task_ids": [], "invalid_row_keys": []}
    if submission is not None:
        submission_rows, submission_meta = _validate_submission(
            submission, task_ids=task_ids, query_counts=query_counts
        )
    record_map: dict[tuple[str, int], dict[str, Any]] = {}
    if records_payload is not None:
        record_map = _validate_records(records_payload, task_ids=task_ids, query_counts=query_counts)
    targets = _validate_solutions(solutions, task_ids=task_ids, query_counts=query_counts)

    task_rows: list[dict[str, Any]] = []
    top1_points = 0.0
    top2_points = 0.0
    query_top1 = query_top2 = available_queries = 0
    missing_queries: list[str] = []
    for task_id in task_ids:
        expected_queries = query_counts[task_id]
        predicted_rows = submission_rows.get(task_id, [])
        hits1 = hits2 = available = 0
        query_rows: list[dict[str, Any]] = []
        for index, target in enumerate(targets[task_id]):
            row = predicted_rows[index] if index < len(predicted_rows) else {}
            first = _candidate(row.get("attempt_1")) if isinstance(row, dict) else None
            second = _candidate(row.get("attempt_2")) if isinstance(row, dict) else None
            hit1 = first == target
            hit2 = hit1 or second == target
            has_prediction = first is not None or second is not None
            hits1 += int(hit1)
            hits2 += int(hit2)
            available += int(has_prediction)
            if not has_prediction:
                missing_queries.append(f"{task_id}:{index}")
            query_rows.append(
                {
                    "test_index": index,
                    "available": has_prediction,
                    "top1": hit1,
                    "top2": hit2,
                    "record_present": (task_id, index) in record_map,
                    "record_error": record_map.get((task_id, index), {}).get("error"),
                }
            )
        p1 = hits1 / expected_queries
        p2 = hits2 / expected_queries
        top1_points += p1
        top2_points += p2
        query_top1 += hits1
        query_top2 += hits2
        available_queries += available
        record_indices = {index for (record_task, index) in record_map if record_task == task_id}
        missing_record_indices = sorted(set(range(expected_queries)) - record_indices)
        submission_count = len(predicted_rows)
        status = "complete" if submission_count == expected_queries else "partial" if submission_count else "missing"
        task_rows.append(
            {
                "task_id": task_id,
                "status": status,
                "status_basis": "submission row coverage, not solver completion or correctness",
                "expected_queries": expected_queries,
                "submission_queries": submission_count,
                "record_queries": len(record_indices),
                "missing_record_indices": missing_record_indices,
                "available_queries": available,
                "top1_hits": hits1,
                "top2_hits": hits2,
                "top1_points": p1,
                "top2_points": p2,
                "fully_solved_top1": hits1 == expected_queries,
                "fully_solved_top2": hits2 == expected_queries,
                "queries": query_rows,
            }
        )

    task_count = len(task_ids)
    query_count = sum(query_counts.values())
    elapsed = receipt_info["elapsed_seconds"]
    top1_rate = top1_points / task_count
    top2_rate = top2_points / task_count
    task_statuses = [row["status"] for row in task_rows]
    coverage_status = (
        "full"
        if all(status == "complete" for status in task_statuses)
        else "partial"
        if any(status != "missing" for status in task_statuses)
        else "empty"
    )
    source_hashes = {
        "receipt": receipt_blob.sha256,
        "panel": panel_blob.sha256,
        "solutions": solutions_blob.sha256,
        "submission": submission_blob.sha256 if submission_blob is not None else None,
        "records": records_blob.sha256 if records_blob is not None else None,
        "scorer": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if extra_source_hashes:
        source_hashes.update(extra_source_hashes)

    records_meta = {
        "available": records_payload is not None,
        "record_count": len(record_map),
        "recorded_task_ids": sorted({task_id for task_id, _index in record_map}),
        "recorded_query_count": len(record_map),
    }
    outcome = _run_outcome(receipt_info)
    return {
        "schema": "opencode-kaggle-l4-host-score-v1",
        "score_status": "host_scored",
        "run_id": receipt_info["run_id"],
        "panel": {
            "task_ids": task_ids,
            "task_count": task_count,
            "query_count": query_count,
            "sha256": panel_blob.sha256,
            "receipt_hash": receipt_info["public_panel_hash"],
            "receipt_hash_kind": panel_hash_kind,
        },
        "coverage": {
            "status": coverage_status,
            "expected_tasks": task_count,
            "submission_available": submission is not None,
            "submission_task_count": len(submission_meta["present_task_ids"]),
            "submission_task_ids": submission_meta["present_task_ids"],
            "missing_task_ids": [task_id for task_id in task_ids if task_id not in submission_rows],
            "expected_queries": query_count,
            "available_queries": available_queries,
            "missing_queries": missing_queries,
            "invalid_submission_rows": submission_meta["invalid_row_keys"],
        },
        "records": records_meta,
        "scores": {
            "official_top1_points": top1_points,
            "official_top2_points": top2_points,
            "official_top1_rate": top1_rate,
            "official_top2_rate": top2_rate,
            "official_equivalent_top1": top1_rate,
            "official_equivalent_top2": top2_rate,
            "query_top1_hits": query_top1,
            "query_top2_hits": query_top2,
            "query_count": query_count,
            "fully_solved_tasks_top1": sum(row["fully_solved_top1"] for row in task_rows),
            "fully_solved_tasks_top2": sum(row["fully_solved_top2"] for row in task_rows),
            "score_denominator": "full frozen public panel; missing tasks and queries score zero",
        },
        "timing": {
            "startup_inclusive_elapsed_seconds": elapsed,
            "startup_inclusive_elapsed_source": receipt_info["elapsed_source"],
            "startup_inclusive_includes_startup_canary_inference_archive": True,
            "official_top1_points_per_startup_inclusive_hour": (
                top1_points * 3600.0 / elapsed if elapsed > 0 else None
            ),
            "official_top2_points_per_startup_inclusive_hour": (
                top2_points * 3600.0 / elapsed if elapsed > 0 else None
            ),
        },
        "run_outcome": outcome,
        "tasks": task_rows,
        "source_hashes": source_hashes,
        "host_scoring": {
            "query_labels_sent_to_solver": False,
            "candidate_selection_changed_by_scoring": False,
            "external_competition_score": False,
            "scope": "visible Kaggle diagnostic artifact; not Kaggle publicScore/privateScore",
        },
    }


def _load_optional(reader: ArtifactReader, explicit: Path | None, candidates: list[str]) -> Blob | None:
    if explicit is not None:
        return _path_blob(explicit)
    return reader.read(candidates, required=False)


def score_paths(
    *,
    receipt_path: Path,
    panel_path: Path,
    solutions_path: Path,
    submission_path: Path | None = None,
    records_path: Path | None = None,
    expected_run_id: str = EXPECTED_RUN_ID,
    extra_source_hashes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Convenience wrapper for explicit files, useful to callers and tests."""

    receipt_blob = _path_blob(receipt_path)
    panel_blob = _path_blob(panel_path)
    solutions_blob = _path_blob(solutions_path)
    submission_blob = _path_blob(submission_path) if submission_path is not None else None
    records_blob = _path_blob(records_path) if records_path is not None else None
    return score_payloads(
        receipt=_json(receipt_blob, "receipt"),
        receipt_blob=receipt_blob,
        panel=_json(panel_blob, "panel"),
        panel_blob=panel_blob,
        submission=_json(submission_blob, "submission") if submission_blob is not None else None,
        submission_blob=submission_blob,
        records_payload=_json(records_blob, "records") if records_blob is not None else None,
        records_blob=records_blob,
        solutions=_json(solutions_blob, "solutions"),
        solutions_blob=solutions_blob,
        expected_run_id=expected_run_id,
        extra_source_hashes=extra_source_hashes,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, help="Downloaded run directory or diagnostic_artifacts.tar.gz")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--expected-run-id", default=EXPECTED_RUN_ID)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite score report: {args.output}")

    if args.run_root is not None:
        reader = ArtifactReader(args.run_root)
        receipt_blob = (
            _path_blob(args.receipt) if args.receipt is not None else reader.read(["FINAL_RECEIPT.json"], required=True)
        )
        submission_blob = _load_optional(
            reader,
            args.submission,
            ["public_random15/submission.json", "public/submission.json", "public/pilot/submission.json"],
        )
        records_blob = _load_optional(
            reader,
            args.records,
            ["public_random15/records.json", "public/records.json", "public/pilot/records.json"],
        )
        archive_hashes = {}
        if reader.archive.is_file():
            archive_hashes["artifact_archive"] = hashlib.sha256(reader.archive.read_bytes()).hexdigest()
    else:
        if args.receipt is None:
            raise SystemExit("--receipt is required when --run-root is omitted")
        receipt_blob = _path_blob(args.receipt)
        submission_blob = _path_blob(args.submission) if args.submission is not None else None
        records_blob = _path_blob(args.records) if args.records is not None else None
        archive_hashes = {}

    panel_blob = _path_blob(args.panel)
    solutions_blob = _path_blob(args.solutions)
    report = score_payloads(
        receipt=_json(receipt_blob, "receipt"),
        receipt_blob=receipt_blob,
        panel=_json(panel_blob, "panel"),
        panel_blob=panel_blob,
        submission=_json(submission_blob, "submission") if submission_blob is not None else None,
        submission_blob=submission_blob,
        records_payload=_json(records_blob, "records") if records_blob is not None else None,
        records_blob=records_blob,
        solutions=_json(solutions_blob, "solutions"),
        solutions_blob=solutions_blob,
        expected_run_id=args.expected_run_id,
        extra_source_hashes=archive_hashes,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
