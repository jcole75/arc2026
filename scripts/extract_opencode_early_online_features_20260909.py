#!/usr/bin/env python3
"""Extract label-safe, as-of features from immutable early-worker receipts.

This module is deliberately a host-side telemetry reader.  It reads only the
receipt and COMPLETE marker for each published early candidate.  It never
opens a candidate payload, a solution file, a query grid, or a score curve,
and it has no selection or routing side effects.  A receipt is usable only
when its immutable completion bindings are valid and both its receipt and
COMPLETE publication times are inside the requested ``[run_start, as_of]``
window.  Missing observations are represented by ``None``/``unknown``.

The output is suitable for online triage, not for claiming ARC correctness.
Training metrics are copied from the receipt's training-only verifier record;
they are intentionally not converted into public or hidden labels.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any

try:  # Works both as ``python -m scripts...`` and direct CLI invocation.
    from scripts import opencode_early_answer_worker as worker
except ModuleNotFoundError:  # pragma: no cover - exercised by the CLI smoke
    import opencode_early_answer_worker as worker


SCHEMA_VERSION = "opencode-early-online-features-v1"
COMPLETE_SCHEMA_VERSION = "opencode-early-answer-complete-v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class FeatureInputError(ValueError):
    """The fixed extraction contract is invalid."""


def _finite_unix(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FeatureInputError(f"{label} must be a finite Unix timestamp")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise FeatureInputError(f"{label} must be a finite Unix timestamp")
    return result


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise FeatureInputError(f"{label} must be a lowercase SHA-256 hex string")
    return value


def _task_ids(values: Sequence[str]) -> list[str]:
    if isinstance(values, (str, bytes)):
        values = [values]  # type: ignore[list-item]
    result: list[str] = []
    for value in values:
        if not isinstance(value, str) or not worker.TASK_ID_RE.fullmatch(value):
            raise FeatureInputError(f"invalid task id: {value!r}")
        if value not in result:
            result.append(value)
    if not result:
        raise FeatureInputError("at least one task id is required")
    return result


def _json_artifact(path: Path, label: str) -> tuple[Mapping[str, Any], bytes]:
    """Read one stable JSON artifact through the worker's safe read helper."""
    try:
        data = worker._read_stable_file(path, label)  # type: ignore[attr-defined]
    except Exception as exc:  # worker uses a closed integrity exception type
        raise FeatureInputError(f"{label} is not a stable regular file") from exc
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        raise FeatureInputError(f"{label} is not valid JSON") from exc
    if not isinstance(value, Mapping):
        raise FeatureInputError(f"{label} must contain a JSON object")
    return value, data


def _resolved_bound_path(value: Any, *, base: Path, root: Path, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise FeatureInputError(f"{label} is missing")
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    try:
        resolved = path.resolve(strict=False)
        resolved.relative_to(root.resolve())
    except (OSError, ValueError) as exc:
        raise FeatureInputError(f"{label} escapes worker root") from exc
    return resolved


def _safe_candidate_path(path: Path, *, root: Path, label: str) -> None:
    """Validate existence without reading the candidate payload."""
    try:
        if path.is_symlink() or not path.is_file():
            raise FeatureInputError(f"{label} must be a regular non-symlink file")
        path.resolve(strict=True).relative_to(root.resolve())
    except (OSError, ValueError) as exc:
        raise FeatureInputError(f"{label} is not a safe worker-root file") from exc


def _timestamp(value: Any, label: str) -> float:
    try:
        return _finite_unix(value, label)
    except FeatureInputError:
        raise


def _metric_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise FeatureInputError(f"{label} must be a non-negative integer")
    return value


def _training_fit(receipt: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return only training-only counts/rates; never inspect predictions."""
    metrics = receipt.get("training_metrics")
    if not isinstance(metrics, Mapping):
        return None
    try:
        exact_pairs = _metric_int(metrics.get("exact_pairs"), "exact_pairs")
        pair_count = _metric_int(metrics.get("pair_count"), "pair_count")
        cell_correct = _metric_int(metrics.get("cell_correct"), "cell_correct")
        cell_count = _metric_int(metrics.get("cell_count"), "cell_count")
    except FeatureInputError:
        return None
    if pair_count <= 0 or cell_count <= 0:
        return None
    if exact_pairs > pair_count or cell_correct > cell_count:
        return None
    exact_rate = exact_pairs / pair_count
    cell_rate = cell_correct / cell_count
    return {
        "exact_pairs": exact_pairs,
        "pair_count": pair_count,
        "exact_pair_rate": exact_rate,
        "cell_correct": cell_correct,
        "cell_count": cell_count,
        "cell_rate": cell_rate,
    }


def _fit_key(fit: Mapping[str, Any]) -> tuple[float, float, int, int]:
    # ARC pair exactness is the primary training-only signal; cell rate breaks
    # ties.  Counts make equal-rate records deterministic without changing
    # the meaning of the two rates.
    return (
        float(fit["exact_pair_rate"]),
        float(fit["cell_rate"]),
        int(fit["exact_pairs"]),
        int(fit["cell_correct"]),
    )


def _empty_task() -> dict[str, Any]:
    return {
        "status": "unknown",
        "receipt_count": 0,
        "candidate_count": 0,
        "first_source_elapsed_seconds": None,
        "first_published_candidate_elapsed_seconds": None,
        "first_source_timestamp_basis": None,
        "best_training_exact_pairs": None,
        "best_training_pair_count": None,
        "best_training_exact_pair_rate": None,
        "best_training_cell_correct": None,
        "best_training_cell_count": None,
        "best_training_cell_rate": None,
        "best_training": None,
        "time_since_last_training_improvement_seconds": None,
        "last_training_improvement_elapsed_seconds": None,
        "last_training_improvement_published_unix": None,
        "later_regression_count": None,
        "latest_training_fit": None,
        "latest_candidate_id": None,
        "training_metrics_status": "unknown",
        "training_receipt_count": 0,
        "ignored_receipt_count": 0,
    }


def _receipt_timestamp_window(
    receipt: Mapping[str, Any], marker: Mapping[str, Any], *, run_start: float, as_of: float
) -> tuple[float, float, float | None, str]:
    """Validate lifecycle timestamps and return publication/source times."""
    # These two immutable publication timestamps are the minimum COMPLETE
    # evidence.  Requiring both closes the race where a future receipt is
    # visible while its marker or its receipt was written after the cutoff.
    published = _timestamp(receipt.get("candidate_published_unix"), "candidate_published_unix")
    marker_published = _timestamp(marker.get("published_unix"), "COMPLETE.published_unix")
    if published < run_start or marker_published < run_start:
        raise FeatureInputError("receipt publication is before run start")
    if published > as_of or marker_published > as_of:
        raise FeatureInputError("receipt publication is after as-of cutoff")

    # If present, lifecycle timestamps must also be in the same window.  We
    # do not require optional historical fields so older valid receipts remain
    # usable, but never use a timestamp that is outside the as-of boundary.
    for key in ("execution_started_unix", "execution_finished_unix", "publication_started_unix"):
        if key in receipt and receipt.get(key) is not None:
            value = _timestamp(receipt[key], key)
            if value < run_start or value > as_of:
                raise FeatureInputError(f"{key} is outside the extraction window")

    source_value = receipt.get("source_observed_unix")
    if source_value is not None:
        source = _timestamp(source_value, "source_observed_unix")
        if source < run_start or source > as_of:
            raise FeatureInputError("source_observed_unix is outside the extraction window")
        return published, marker_published, source, "source_observed_unix"
    execution_started = receipt.get("execution_started_unix")
    if execution_started is not None:
        source = _timestamp(execution_started, "execution_started_unix")
        if source < run_start or source > as_of:
            raise FeatureInputError("execution_started_unix is outside the extraction window")
        return published, marker_published, source, "execution_started_unix"
    return published, marker_published, None, "unavailable"


def _verify_receipt(
    receipt_path: Path,
    *,
    root: Path,
    task_id: str,
    panel_sha256: str,
    run_start: float,
    as_of: float,
) -> dict[str, Any]:
    """Verify one immutable receipt/COMPLETE pair without reading its payload."""
    receipt, receipt_bytes = _json_artifact(receipt_path, "candidate receipt")
    if receipt.get("schema_version") != worker.CANDIDATE_SCHEMA_VERSION:
        raise FeatureInputError("unsupported receipt schema")
    if receipt.get("status") not in {"published", "published_partial"}:
        raise FeatureInputError("receipt is not a published candidate")
    if receipt.get("candidate_published") is not True:
        raise FeatureInputError("receipt does not affirm candidate publication")
    for flag in (
        "query_labels_or_solutions_loaded",
        "scoring_performed",
        "model_feedback_sent",
    ):
        if receipt.get(flag) is not False:
            raise FeatureInputError(f"receipt is not label-safe: {flag}")
    if receipt.get("task_id") != task_id:
        raise FeatureInputError("receipt task binding mismatch")
    if receipt.get("challenge_manifest_sha256") != panel_sha256:
        raise FeatureInputError("challenge panel binding mismatch")
    candidate_id = receipt.get("candidate_id")
    if not isinstance(candidate_id, str) or not _SHA256_RE.fullmatch(candidate_id):
        raise FeatureInputError("candidate id is not a SHA-256 identifier")
    if receipt_path.name != f"{candidate_id}.receipt.json":
        raise FeatureInputError("receipt filename does not match candidate id")
    candidate_sha256 = receipt.get("candidate_sha256")
    if not isinstance(candidate_sha256, str) or not _SHA256_RE.fullmatch(candidate_sha256):
        raise FeatureInputError("receipt candidate hash is missing")

    task_dir = receipt_path.parent
    expected_receipt = receipt_path.resolve(strict=True)
    # Keep the lexical paths for safe-file checks: resolving first would hide
    # a symlink and defeat the worker helper's non-symlink guarantee.  Use
    # resolved copies only for comparing producer-declared path bindings.
    expected_candidate_path = task_dir / f"{candidate_id}.candidate.json"
    expected_marker_path = task_dir / f"{candidate_id}.COMPLETE.json"
    expected_candidate = expected_candidate_path.resolve(strict=False)
    expected_marker = expected_marker_path.resolve(strict=False)
    # The worker writes the marker beside the receipt.  Do not accept an
    # arbitrary marker named by a receipt field.
    marker, _marker_bytes = _json_artifact(expected_marker_path, "candidate COMPLETE marker")
    if marker.get("schema_version") != COMPLETE_SCHEMA_VERSION:
        raise FeatureInputError("unsupported COMPLETE marker schema")
    if marker.get("status") != "complete" or marker.get("candidate_id") != candidate_id:
        raise FeatureInputError("COMPLETE marker identity is invalid")
    if marker.get("receipt_sha256") != worker.sha256_bytes(receipt_bytes):
        raise FeatureInputError("COMPLETE marker does not bind receipt bytes")
    if marker.get("candidate_sha256") != candidate_sha256:
        raise FeatureInputError("COMPLETE marker does not bind candidate hash")
    marker_receipt = _resolved_bound_path(
        marker.get("receipt_path"),
        base=expected_marker_path.parent,
        root=root,
        label="marker receipt_path",
    )
    marker_candidate = _resolved_bound_path(
        marker.get("candidate_path"),
        base=expected_marker_path.parent,
        root=root,
        label="marker candidate_path",
    )
    if marker_receipt != expected_receipt or marker_candidate != expected_candidate:
        raise FeatureInputError("COMPLETE marker paths do not match receipt identity")
    receipt_declared = _resolved_bound_path(
        receipt.get("receipt_path"), base=receipt_path.parent, root=root, label="receipt_path"
    )
    submission_candidate = _resolved_bound_path(
        receipt.get("submission_candidate_path"),
        base=receipt_path.parent,
        root=root,
        label="submission_candidate_path",
    )
    if receipt_declared != expected_receipt or submission_candidate != expected_candidate:
        raise FeatureInputError("receipt paths do not match candidate identity")
    # This checks only the immutable artifact's existence and type.  Its
    # bytes are intentionally never opened, so query grids cannot enter this
    # feature extractor.
    _safe_candidate_path(expected_candidate_path, root=root, label="candidate payload")
    published, marker_published, source, source_basis = _receipt_timestamp_window(
        receipt, marker, run_start=run_start, as_of=as_of
    )
    fit = _training_fit(receipt)
    return {
        "candidate_id": candidate_id,
        "candidate_published_unix": published,
        "marker_published_unix": marker_published,
        "source_unix": source,
        "source_timestamp_basis": source_basis,
        "training_fit": fit,
    }


def _task_features(
    task_id: str,
    verified: Sequence[Mapping[str, Any]],
    *,
    run_start: float,
    as_of: float,
    ignored_count: int,
) -> dict[str, Any]:
    result = _empty_task()
    result["ignored_receipt_count"] = ignored_count
    ordered = sorted(
        verified,
        key=lambda item: (float(item["candidate_published_unix"]), str(item["candidate_id"])),
    )
    result["receipt_count"] = len(ordered)
    result["candidate_count"] = len(ordered)
    if not ordered:
        return result
    result["status"] = "observed"
    result["latest_candidate_id"] = ordered[-1]["candidate_id"]
    source_observations = [item for item in ordered if item.get("source_unix") is not None]
    if source_observations:
        first_source = min(source_observations, key=lambda item: item["source_unix"])
        result["first_source_elapsed_seconds"] = first_source["source_unix"] - run_start
        result["first_source_timestamp_basis"] = first_source["source_timestamp_basis"]
    result["first_published_candidate_elapsed_seconds"] = (
        ordered[0]["candidate_published_unix"] - run_start
    )

    fits = [item["training_fit"] for item in ordered]
    valid_fits = [fit for fit in fits if fit is not None]
    result["training_receipt_count"] = len(valid_fits)
    if len(valid_fits) != len(ordered):
        result["training_metrics_status"] = "partial" if valid_fits else "unknown"
    else:
        result["training_metrics_status"] = "complete"
    if not valid_fits:
        return result

    # Report best exact-pair rate and best cell rate independently.  The
    # nested record is the best lexicographic training fit used for the
    # improvement/regression telemetry.
    best_exact = max(valid_fits, key=lambda fit: (fit["exact_pair_rate"], fit["exact_pairs"]))
    best_cell = max(valid_fits, key=lambda fit: (fit["cell_rate"], fit["cell_correct"]))
    best_fit = max(valid_fits, key=_fit_key)
    result.update({
        "best_training_exact_pairs": best_exact["exact_pairs"],
        "best_training_pair_count": best_exact["pair_count"],
        "best_training_exact_pair_rate": best_exact["exact_pair_rate"],
        "best_training_cell_correct": best_cell["cell_correct"],
        "best_training_cell_count": best_cell["cell_count"],
        "best_training_cell_rate": best_cell["cell_rate"],
        "best_training": dict(best_fit),
    })
    latest_fit = ordered[-1].get("training_fit")
    result["latest_training_fit"] = dict(latest_fit) if latest_fit is not None else None

    # If any receipt lacks a fit, a missing intermediate observation could
    # hide an improvement or regression.  Keep those temporal features
    # unknown rather than treating an unavailable metric as failure.
    if len(valid_fits) != len(ordered):
        return result
    best_seen: tuple[float, float, int, int] | None = None
    last_improvement: Mapping[str, Any] | None = None
    regression_count = 0
    for item in ordered:
        fit = item["training_fit"]
        assert fit is not None
        current_key = _fit_key(fit)
        if best_seen is None or current_key > best_seen:
            best_seen = current_key
            last_improvement = item
        elif current_key < best_seen:
            regression_count += 1
    result["later_regression_count"] = regression_count
    if last_improvement is not None:
        improvement_published = float(last_improvement["candidate_published_unix"])
        result["time_since_last_training_improvement_seconds"] = as_of - improvement_published
        result["last_training_improvement_elapsed_seconds"] = improvement_published - run_start
        result["last_training_improvement_published_unix"] = improvement_published
    return result


def extract_online_features(
    worker_root: Path,
    *,
    run_start_unix: float,
    as_of_unix: float,
    challenge_manifest_sha256: str,
    task_ids: Sequence[str],
) -> dict[str, Any]:
    """Return an immutable-input, label-safe online feature snapshot."""
    run_start = _finite_unix(run_start_unix, "run_start_unix")
    as_of = _finite_unix(as_of_unix, "as_of_unix")
    if as_of < run_start:
        raise FeatureInputError("as_of_unix must be at or after run_start_unix")
    panel_sha256 = _sha256(challenge_manifest_sha256, "challenge_manifest_sha256")
    fixed_tasks = _task_ids(task_ids)
    root = Path(worker_root).expanduser()
    try:
        root_resolved = root.resolve(strict=False)
    except OSError as exc:
        raise FeatureInputError(f"worker root cannot be resolved: {exc}") from exc

    tasks: dict[str, dict[str, Any]] = {}
    ignored: list[dict[str, str]] = []
    receipts_seen = 0
    eligible = 0
    if not root.is_dir() or root.is_symlink():
        status = "unavailable"
        top_errors = ["worker_root_missing_or_not_directory"]
        for task_id in fixed_tasks:
            tasks[task_id] = _empty_task()
    else:
        top_errors: list[str] = []
        for task_id in fixed_tasks:
            task_dir = root / "candidates" / task_id
            verified: list[Mapping[str, Any]] = []
            task_ignored = 0
            if task_dir.is_dir() and not task_dir.is_symlink():
                receipt_paths = sorted(task_dir.glob("*.receipt.json"))
            else:
                receipt_paths = []
            for receipt_path in receipt_paths:
                receipts_seen += 1
                try:
                    row = _verify_receipt(
                        receipt_path,
                        root=root_resolved,
                        task_id=task_id,
                        panel_sha256=panel_sha256,
                        run_start=run_start,
                        as_of=as_of,
                    )
                except FeatureInputError as exc:
                    task_ignored += 1
                    ignored.append({
                        "task_id": task_id,
                        "path": str(receipt_path),
                        "reason": str(exc),
                    })
                    continue
                verified.append(row)
                eligible += 1
            tasks[task_id] = _task_features(
                task_id,
                verified,
                run_start=run_start,
                as_of=as_of,
                ignored_count=task_ignored,
            )
        status = "partial" if ignored else "ok"

    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "generated_unix": time.time(),
        "run_start_unix": run_start,
        "as_of_unix": as_of,
        "challenge_manifest_sha256": panel_sha256,
        "task_ids": fixed_tasks,
        "worker_root": str(root_resolved),
        "selection_or_routing_feedback": False,
        "label_safe": True,
        "source_policy": {
            "solutions_read": False,
            "host_score_curve_read": False,
            "candidate_payloads_read": False,
            "query_grids_read": False,
            "training_metrics_only": True,
        },
        "timestamp_policy": {
            "eligibility": [
                "receipt.candidate_published_unix",
                "COMPLETE.published_unix",
                "optional receipt lifecycle timestamps",
            ],
            "first_source": (
                "receipt.source_observed_unix when present, otherwise "
                "receipt.execution_started_unix"
            ),
            "first_published_candidate": "receipt.candidate_published_unix",
            "training_improvement": "receipt.candidate_published_unix",
            "all_used_timestamps_must_be_inclusive_run_start_as_of_window": True,
        },
        "training_fit_policy": (
            "exact_pair_rate primary, cell_rate secondary; rates are copied "
            "from receipt.training_metrics only"
        ),
        "summary": {
            "tasks_total": len(fixed_tasks),
            "tasks_observed": sum(item["status"] == "observed" for item in tasks.values()),
            "receipts_seen": receipts_seen,
            "eligible_receipts": eligible,
            "ignored_receipts": len(ignored),
        },
        "tasks": tasks,
        "ignored_receipts": ignored,
        "errors": top_errors,
    }


def write_snapshot(path: Path, snapshot: Mapping[str, Any]) -> None:
    """Atomically persist a feature snapshot without touching worker state."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(snapshot, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-root", type=Path, required=True)
    parser.add_argument("--run-start-unix", type=float, required=True)
    parser.add_argument("--as-of-unix", type=float, required=True)
    parser.add_argument("--challenge-manifest-sha256", required=True)
    parser.add_argument("--task-ids", nargs="+", required=True)
    parser.add_argument("--output", type=Path, help="optional atomic JSON snapshot path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    snapshot = extract_online_features(
        args.worker_root,
        run_start_unix=args.run_start_unix,
        as_of_unix=args.as_of_unix,
        challenge_manifest_sha256=args.challenge_manifest_sha256,
        task_ids=args.task_ids,
    )
    if args.output is not None:
        write_snapshot(args.output, snapshot)
    print(json.dumps(snapshot, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
