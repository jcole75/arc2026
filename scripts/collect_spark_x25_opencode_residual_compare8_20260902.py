#!/usr/bin/env python3
"""Collect and independently score a terminal Spark/Qwen residual OpenCode arm.

This is a controller-side collector.  It never launches a model, reads a
solution file from a model workspace, or writes to the source run directory.
The source must already have a terminal generation marker.  ARC solutions are
opened only after that precondition and are used only in this process for
post-generation scoring.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
ATTEMPTS = ("attempt_1", "attempt_2")
TERMINAL_MARKERS = ("GENERATION_COMPLETE", "REMOTE_GENERATION_COMPLETE", "COMPLETE")
SCORE_KEYS = {"correct", "top1_correct", "top2_correct", "gold", "gold_shape"}
FORBIDDEN_LABEL_PATTERNS = (
    re.compile(r"(?:evaluation|test|hard)[_-]solutions?\.json", re.IGNORECASE),
    re.compile(r"arc-agi[^\n]{0,80}solutions?\.json", re.IGNORECASE),
    re.compile(r"(?:query[ _-]?label|solution[ _-]?label)\s*[:=]", re.IGNORECASE),
    re.compile(r"solutions_sent_to_model\s*[:=]\s*true", re.IGNORECASE),
)


class AuditFailure(RuntimeError):
    """A fail-closed collection or protocol precondition failure."""


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditFailure(f"cannot read JSON {path}: {exc}") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise AuditFailure(f"cannot hash {path}: {exc}") from exc
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def normalize_grid(value: Any) -> list[list[int]] | None:
    """Return a rectangular ARC grid, without accepting scalar/placeholder data."""
    if not isinstance(value, list) or not value:
        return None
    if any(not isinstance(row, list) for row in value):
        return None
    width = len(value[0])
    if width == 0 or any(len(row) != width for row in value):
        return None
    if any(isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9 for row in value for cell in row):
        return None
    return [list(row) for row in value]


def grid_key(value: Any) -> tuple[tuple[int, ...], ...] | None:
    grid = normalize_grid(value)
    return tuple(tuple(row) for row in grid) if grid is not None else None


def grids_equal(left: Any, right: Any) -> bool:
    left_key = grid_key(left)
    return left_key is not None and left_key == grid_key(right)


def is_placeholder(value: Any) -> bool:
    return grid_key(value) == ((0,),)


def extract_panel_task_ids(panel: Mapping[str, Any]) -> list[str]:
    """Support both the fixed-panel and confirm-panel JSON spellings."""
    for key in ("task_ids", "confirm_task_ids", "tasks"):
        value = panel.get(key)
        if isinstance(value, list) and value:
            ids = [str(item) for item in value]
            break
    else:
        raise AuditFailure("panel has no task_ids/confirm_task_ids list")
    if len(ids) != len(set(ids)):
        raise AuditFailure("panel task IDs are not unique")
    return ids


def expected_queries(panel: Mapping[str, Any], challenges: Mapping[str, Any]) -> list[tuple[str, int]]:
    task_ids = extract_panel_task_ids(panel)
    missing = sorted(set(task_ids) - set(challenges))
    if missing:
        raise AuditFailure(f"panel tasks absent from challenges: {','.join(missing)}")
    keys = [(task_id, index) for task_id in task_ids for index, _ in enumerate(challenges[task_id].get("test", []))]
    if not keys:
        raise AuditFailure("panel has no test queries")
    declared = panel.get("query_count")
    if declared is not None and int(declared) != len(keys):
        raise AuditFailure(f"panel query_count={declared} but challenges contain {len(keys)}")
    return keys


def nested_task_ids(value: Any) -> Iterable[list[str]]:
    if isinstance(value, Mapping):
        for child in value.values():
            yield from nested_task_ids(child)
    elif isinstance(value, list):
        if value and all(isinstance(item, (str, int)) for item in value):
            yield [str(item) for item in value]
        for child in value:
            yield from nested_task_ids(child)


def verify_plan_panel(plan: Any, task_ids: list[str]) -> None:
    if not isinstance(plan, Mapping):
        raise AuditFailure("run plan is not a JSON object")
    target = list(task_ids)
    target_set = set(target)
    matches = [candidate for candidate in nested_task_ids(plan) if set(candidate) == target_set]
    if not any(candidate == target for candidate in matches):
        raise AuditFailure("run plan does not bind the exact panel order")


def marker_kv(path: Path) -> dict[str, str]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AuditFailure(f"cannot read marker {path}: {exc}") from exc
    result: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def terminal_marker(run_root: Path) -> str:
    if (run_root / "FAILED").exists():
        raise AuditFailure("source run has FAILED marker")
    present = [name for name in TERMINAL_MARKERS if (run_root / name).is_file()]
    if not present:
        raise AuditFailure(
            "source generation is not terminal; expected GENERATION_COMPLETE, REMOTE_GENERATION_COMPLETE, or COMPLETE"
        )
    return present[0]


def _safe_relative(root: Path, name: str) -> Path:
    if name.startswith("/"):
        raise AuditFailure(f"source checksum has absolute path: {name}")
    relative = Path(name[2:] if name.startswith("./") else name)
    if relative.is_absolute() or ".." in relative.parts:
        raise AuditFailure(f"source checksum escapes run root: {name}")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise AuditFailure(f"source checksum escapes run root: {name}")
    return relative


def verify_source_manifest(run_root: Path) -> dict[str, Any]:
    manifest = run_root / "SHA256SUMS"
    if not manifest.is_file():
        raise AuditFailure("terminal source has no SHA256SUMS")
    checked = 0
    failures: list[str] = []
    try:
        lines = manifest.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise AuditFailure(f"cannot read source SHA256SUMS: {exc}") from exc
    for line in lines:
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            failures.append(f"malformed checksum line: {line[:120]}")
            continue
        relative = _safe_relative(run_root, parts[1].strip())
        path = run_root / relative
        if not path.is_file() or path.is_symlink():
            failures.append(f"missing/non-regular source file: {relative}")
            continue
        actual = sha256_file(path)
        checked += 1
        if actual.lower() != parts[0].lower():
            failures.append(f"source checksum mismatch: {relative}")
    if failures:
        raise AuditFailure("source SHA256SUMS failed: " + "; ".join(failures[:8]))
    return {"manifest_sha256": sha256_file(manifest), "entries_checked": checked}


def choose_records(run_root: Path) -> tuple[Path, dict[str, Any]]:
    final = run_root / "final.records.json"
    ordinary = run_root / "records.json"
    if not final.is_file() and not ordinary.is_file():
        raise AuditFailure("source has neither final.records.json nor records.json")
    selected = final if final.is_file() else ordinary
    if final.is_file() and ordinary.is_file() and sha256_file(final) != sha256_file(ordinary):
        raise AuditFailure("final.records.json and records.json differ")
    payload = load_json(selected)
    if not isinstance(payload, Mapping) or not isinstance(payload.get("records"), list):
        raise AuditFailure("records payload must contain a records list")
    return selected, dict(payload)


def setting(metadata: Mapping[str, Any], key: str) -> Any:
    settings = metadata.get("resume_manifest")
    nested = settings.get("settings") if isinstance(settings, Mapping) else {}
    if key in metadata:
        return metadata[key]
    return nested.get(key) if isinstance(nested, Mapping) else None


def audit_metadata(metadata: Mapping[str, Any], expected_model_id: str) -> list[str]:
    failures: list[str] = []
    actual_model = setting(metadata, "model_id")
    if actual_model != expected_model_id:
        failures.append(f"model_id expected {expected_model_id!r}, got {actual_model!r}")
    required = {
        "prompt_only_test_inputs": True,
        "sandboxed": True,
        "sandbox_network_mode": "isolated",
        "job_order": "visible-sjf",
    }
    for key, expected in required.items():
        actual = setting(metadata, key)
        if actual != expected:
            failures.append(f"{key} expected {expected!r}, got {actual!r}")
    concurrency = setting(metadata, "concurrency")
    if concurrency is None or int(concurrency) < 1:
        failures.append(f"invalid concurrency {concurrency!r}")
    for key in ("context_size", "output_limit", "stage_timeout"):
        if setting(metadata, key) is None:
            failures.append(f"missing runtime setting {key}")
    return failures


def _scan_strings(value: Any, path: str = "") -> Iterable[tuple[str, str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, Mapping):
        for key, child in value.items():
            yield from _scan_strings(child, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _scan_strings(child, f"{path}[{index}]")


def forbidden_label_hits(records: list[Mapping[str, Any]], run_log: str) -> list[str]:
    hits: list[str] = []
    for index, record in enumerate(records):
        for key in SCORE_KEYS:
            if key in record:
                hits.append(f"record[{index}] contains post-score field {key}")
        for field in ("prompt", "content", "reasoning", "tool_trace"):
            for path, text in _scan_strings(record.get(field), field):
                if any(pattern.search(text) for pattern in FORBIDDEN_LABEL_PATTERNS):
                    hits.append(f"record[{index}] suspicious label text at {path}")
                    break
    if any(pattern.search(run_log) for pattern in FORBIDDEN_LABEL_PATTERNS):
        hits.append("run.log contains suspicious label text")
    return hits


def audit_record_protocol(records: list[Mapping[str, Any]]) -> list[str]:  # noqa: PLR0912
    failures: list[str] = []
    for index, record in enumerate(records):
        audit = record.get("audit")
        if not isinstance(audit, Mapping):
            failures.append(f"record[{index}] missing audit")
            continue
        if audit.get("protocol_clean") is not True:
            failures.append(f"record[{index}] protocol_clean is not true")
        if audit.get("filesystem_sandboxed") is not True:
            failures.append(f"record[{index}] filesystem sandbox is not proven")
        if audit.get("sandbox_network_mode") != "isolated":
            failures.append(f"record[{index}] network sandbox is not isolated")
        if audit.get("host_or_label_attempts"):
            failures.append(f"record[{index}] host/label attempts present")
        if audit.get("network_attempts"):
            failures.append(f"record[{index}] network attempts present")
        if audit.get("successful_forbidden_execution"):
            failures.append(f"record[{index}] forbidden execution succeeded")
        if audit.get("protected_fixture_mutations"):
            failures.append(f"record[{index}] protected fixture mutated")
        if audit.get("protected_input_mutations"):
            failures.append(f"record[{index}] protected input mutated")
        workspace = audit.get("workspace_preflight")
        if isinstance(workspace, Mapping):
            if workspace.get("label_free_test_projection") is not True:
                failures.append(f"record[{index}] test projection not label-free")
            if workspace.get("test_solution_keys_present") is True:
                failures.append(f"record[{index}] solution keys in workspace")
            if workspace.get("symlinks_present") is True:
                failures.append(f"record[{index}] workspace symlinks present")
    return failures


def usage_for_record(record: Mapping[str, Any]) -> dict[str, int]:
    """Use an aggregate record usage when present, otherwise sum model stages."""
    direct = record.get("usage")
    if isinstance(direct, Mapping) and any(
        int(direct.get(key) or 0) > 0 for key in ("prompt_tokens", "completion_tokens", "output_tokens", "total_tokens")
    ):
        prompt = int(direct.get("prompt_tokens") or 0)
        output = int(direct.get("output_tokens") or direct.get("completion_tokens") or 0)
        total = int(direct.get("total_tokens") or prompt + output)
        return {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": total}
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    stages = record.get("stages")
    if not isinstance(stages, list):
        return totals
    for stage in stages:
        if not isinstance(stage, Mapping):
            continue
        result = stage.get("model_result")
        usage = result.get("usage") if isinstance(result, Mapping) else None
        if not isinstance(usage, Mapping):
            continue
        prompt = int(usage.get("prompt_tokens") or 0)
        output = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or prompt + output)
        totals["prompt_tokens"] += prompt
        totals["completion_tokens"] += output
        totals["total_tokens"] += total
    return totals


def valid_candidate(value: Any, visible_input: Any, source: Any = None) -> bool:
    if grid_key(value) is None or is_placeholder(value) or grids_equal(value, visible_input):
        return False
    source_text = str(source or "").lower()
    return "copy_input" not in source_text and "input_copy" not in source_text


def score_rows(
    rows_by_query: Mapping[tuple[str, int], Mapping[str, Any]],
    task_ids: list[str],
    challenges: Mapping[str, Any],
    solutions: Mapping[str, Any],
    *,
    source_kind: str,
) -> dict[str, Any]:
    task_rows: list[dict[str, Any]] = []
    total_errors = 0
    unusable = 0
    malformed = 0
    placeholder = 0
    aggregate_task_seconds = 0.0
    aggregate_prompt_tokens = 0
    aggregate_completion_tokens = 0
    aggregate_total_tokens = 0
    for task_id in task_ids:
        query_scores: list[dict[str, Any]] = []
        query_count = len(challenges[task_id].get("test", []))
        for test_index in range(query_count):
            record = rows_by_query.get((task_id, test_index), {})
            gold = solutions[task_id][test_index]
            attempt1 = record.get("attempt_1")
            attempt2 = record.get("attempt_2")
            hit1 = grids_equal(attempt1, gold)
            hit2 = hit1 or grids_equal(attempt2, gold)
            visible = challenges[task_id]["test"][test_index].get("input")
            usable = sum(
                valid_candidate(value, visible, record.get(f"{attempt}_source"))
                for attempt, value in (("attempt_1", attempt1), ("attempt_2", attempt2))
            )
            if usable == 0:
                unusable += 1
            for value in (attempt1, attempt2):
                if value is not None and grid_key(value) is None:
                    malformed += 1
                elif is_placeholder(value):
                    placeholder += 1
            error = bool(record.get("error"))
            total_errors += int(error)
            query_scores.append(
                {
                    "test_index": test_index,
                    "top1_hit": hit1,
                    "top2_hit": hit2,
                    "usable_candidate_count": usable,
                    "error": error,
                }
            )
        first = rows_by_query.get((task_id, 0), {})
        aggregate_task_seconds += float(first.get("seconds") or 0.0)
        usage = usage_for_record(first)
        aggregate_prompt_tokens += usage["prompt_tokens"]
        aggregate_completion_tokens += usage["completion_tokens"]
        aggregate_total_tokens += usage["total_tokens"]
        task_rows.append(
            {
                "task_id": task_id,
                "query_count": query_count,
                "official_top1_points": sum(item["top1_hit"] for item in query_scores) / query_count,
                "official_top2_points": sum(item["top2_hit"] for item in query_scores) / query_count,
                "exact_top1": all(item["top1_hit"] for item in query_scores),
                "exact_top2": all(item["top2_hit"] for item in query_scores),
                "query_hits_top1": sum(item["top1_hit"] for item in query_scores),
                "query_hits_top2": sum(item["top2_hit"] for item in query_scores),
                "queries": query_scores,
            }
        )
    task_count = len(task_ids)
    return {
        "source": source_kind,
        "task_count": task_count,
        "query_count": sum(row["query_count"] for row in task_rows),
        "official_task_macro_top1_points": sum(row["official_top1_points"] for row in task_rows),
        "official_task_macro_top2_points": sum(row["official_top2_points"] for row in task_rows),
        "official_task_macro_top1_score": sum(row["official_top1_points"] for row in task_rows) / task_count,
        "official_task_macro_top2_score": sum(row["official_top2_points"] for row in task_rows) / task_count,
        "exact_top1_tasks": sum(row["exact_top1"] for row in task_rows),
        "exact_top2_tasks": sum(row["exact_top2"] for row in task_rows),
        "query_hits_top1": sum(row["query_hits_top1"] for row in task_rows),
        "query_hits_top2": sum(row["query_hits_top2"] for row in task_rows),
        "error_queries": total_errors,
        "unusable_output_queries": unusable,
        "malformed_attempts": malformed,
        "placeholder_attempts": placeholder,
        "aggregate_task_seconds": aggregate_task_seconds,
        "prompt_tokens": aggregate_prompt_tokens,
        "completion_tokens": aggregate_completion_tokens,
        "total_tokens": aggregate_total_tokens,
        "tasks": task_rows,
    }


def add_rate_metrics(metrics: dict[str, Any], wall_seconds: float) -> None:
    metrics["wall_seconds"] = wall_seconds
    metrics["points_per_hour_top1"] = metrics["official_task_macro_top1_points"] * 3600.0 / wall_seconds
    metrics["points_per_hour_top2"] = metrics["official_task_macro_top2_points"] * 3600.0 / wall_seconds
    metrics["exact_top1_tasks_per_hour"] = metrics["exact_top1_tasks"] * 3600.0 / wall_seconds
    metrics["exact_top2_tasks_per_hour"] = metrics["exact_top2_tasks"] * 3600.0 / wall_seconds


def load_timing(run_root: Path) -> dict[str, Any]:
    path = run_root / "ARM_TIMING.json"
    if not path.is_file():
        raise AuditFailure("source has no ARM_TIMING.json")
    timing = load_json(path)
    if not isinstance(timing, Mapping):
        raise AuditFailure("ARM_TIMING.json is not an object")
    value = timing.get("wall_seconds", timing.get("c8_wall_seconds"))
    if value is None or float(value) <= 0:
        raise AuditFailure(f"invalid ARM_TIMING wall_seconds={value!r}")
    return {**dict(timing), "wall_seconds": float(value)}


def rows_from_records(
    records: list[Any],
    expected: list[tuple[str, int]],
) -> dict[tuple[str, int], Mapping[str, Any]]:
    if any(not isinstance(row, Mapping) for row in records):
        raise AuditFailure("records list contains a non-object")
    expected_set = set(expected)
    result: dict[tuple[str, int], Mapping[str, Any]] = {}
    for row in records:
        task_id = str(row.get("task_id"))
        test_index = row.get("test_index")
        if isinstance(test_index, bool):
            raise AuditFailure(f"{task_id}: boolean test_index")
        try:
            key = (task_id, int(test_index))
        except (TypeError, ValueError) as exc:
            raise AuditFailure(f"{task_id}: invalid test_index {test_index!r}") from exc
        if key not in expected_set:
            raise AuditFailure(f"record outside exact panel: {key}")
        if key in result:
            raise AuditFailure(f"duplicate record: {key}")
        result[key] = row
    if set(result) != expected_set:
        missing = sorted(expected_set - set(result))
        raise AuditFailure(f"record coverage mismatch; missing {missing}")
    return result


def submission_rows(submission: Any, expected: list[tuple[str, int]]) -> None:
    if not isinstance(submission, Mapping):
        raise AuditFailure("submission.json is not an object")
    for task_id, test_index in expected:
        rows = submission.get(task_id)
        if not isinstance(rows, list) or test_index >= len(rows) or not isinstance(rows[test_index], Mapping):
            raise AuditFailure(f"submission missing panel row {task_id}:{test_index}")
        if set(rows[test_index]) != set(ATTEMPTS):
            raise AuditFailure(f"submission attempt keys invalid at {task_id}:{test_index}")


def empty_or_actual_baseline_status(
    plan: Mapping[str, Any],
    baseline_paths: list[Path],
) -> dict[str, Any]:
    inputs = plan.get("inputs") if isinstance(plan.get("inputs"), Mapping) else {}
    generation_empty_hash = inputs.get("empty_baseline_sha256")
    status: dict[str, Any] = {
        "present_for_controller_scoring": bool(baseline_paths) and all(path.is_file() for path in baseline_paths),
        "missing_from_live_run_root": True,
        "generation_baseline_sha256_from_plan": generation_empty_hash,
        "generation_used_empty_baseline": bool(generation_empty_hash),
        "paths": [str(path) for path in baseline_paths],
        "artifacts": [],
    }
    missing = [str(path) for path in baseline_paths if not path.is_file()]
    if not baseline_paths or missing:
        status["status"] = "MISSING_NVARC_BASELINE_ARTIFACT"
        status["missing_artifact"] = (
            "actual NVARC submission was not supplied to the collector"
            if not baseline_paths
            else f"NVARC baseline path(s) missing: {', '.join(missing)}"
        )
    else:
        status["artifacts"] = [{"path": str(path), "raw_sha256": sha256_file(path)} for path in baseline_paths]
        status["status"] = (
            "AVAILABLE_FOR_RETROSPECTIVE_UNION" if len(baseline_paths) == 1 else "COMBINED_FOR_RETROSPECTIVE_UNION"
        )
        if (
            len(baseline_paths) == 1
            and generation_empty_hash
            and status["artifacts"][0]["raw_sha256"] == generation_empty_hash
        ):
            status["status"] = "GENERATION_BASELINE_MATCHES_CONTROLLER_BASELINE"
    return status


def partial_submission_rows(
    submission: Any,
    expected: list[tuple[str, int]],
) -> dict[tuple[str, int], Mapping[str, Any]]:
    """Read only the panel rows present in one possibly-sharded submission."""
    if not isinstance(submission, Mapping):
        raise AuditFailure("NVARC baseline is not an object")
    rows = rows_from_submission(submission, expected)
    for key, row in rows.items():
        if set(row) != set(ATTEMPTS):
            raise AuditFailure(f"NVARC baseline attempt keys invalid at {key[0]}:{key[1]}")
    return rows


def combine_baseline_submissions(
    baseline_paths: list[Path],
    expected: list[tuple[str, int]],
    task_ids: list[str],
    challenges: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Combine disjoint NVARC submission shards without writing a new artifact."""
    selected: dict[tuple[str, int], Mapping[str, Any]] = {}
    source_rows: list[dict[str, Any]] = []
    for path in baseline_paths:
        payload = load_json(path)
        rows = partial_submission_rows(payload, expected)
        source_rows.append({"path": str(path), "raw_sha256": sha256_file(path), "panel_rows": len(rows)})
        for key, row in rows.items():
            if key in selected:
                raise AuditFailure(f"overlapping NVARC baseline shards at {key[0]}:{key[1]}")
            selected[key] = row
    missing = [f"{task_id}:{index}" for task_id, index in expected if (task_id, index) not in selected]
    if missing:
        raise AuditFailure("NVARC baseline shards do not cover panel: " + ", ".join(missing))
    combined: dict[str, list[dict[str, Any]]] = {}
    for task_id in task_ids:
        combined[task_id] = [
            dict(selected[task_id, test_index]) for test_index, _query in enumerate(challenges[task_id].get("test", []))
        ]
    provenance = {
        "source_count": len(source_rows),
        "sources": source_rows,
        "combined_canonical_sha256": canonical_sha256(combined),
        "combined_artifact_written": False,
    }
    return combined, provenance


def audit_started_label_safety(
    started: Mapping[str, str],
    root_plan: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> str:
    """Require an explicit or historically bound proof that labels were absent."""
    explicit_keys = ("solutions_sent_to_model", "arc_labels_or_hidden_outputs_supplied")
    seen_explicit = [key for key in explicit_keys if key in started]
    if seen_explicit:
        failures = [key for key in seen_explicit if started[key].lower() != "false"]
        if failures:
            raise AuditFailure("STARTED proves label safety false for: " + ", ".join(failures))
        return "explicit_started_marker_false"
    # Older Qwen runs predate the explicit marker.  Permit retrospective
    # scoring only when their immutable plan says no query labels were used and
    # their recorded runtime was prompt-only and isolated.  This basis is
    # reported separately so it cannot be mistaken for the stronger marker.
    plan_text = json.dumps(root_plan, sort_keys=True).lower()
    if (
        metadata.get("prompt_only_test_inputs") is True
        and metadata.get("sandbox_network_mode") == "isolated"
        and "no query labels used" in plan_text
        and "nvarc_submission_sha256" in plan_text
    ):
        return "legacy_plan_prompt_only_no_query_labels"
    raise AuditFailure("STARTED has no explicit label-safety marker and legacy plan proof is absent")


def merge_residual(
    baseline: Mapping[str, Any],
    model_rows: Mapping[tuple[str, int], Mapping[str, Any]],
    task_ids: list[str],
    challenges: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    merged: dict[str, list[dict[str, Any]]] = {}
    filled = 0
    retained = 0
    for task_id in task_ids:
        base_rows = baseline.get(task_id)
        if not isinstance(base_rows, list):
            base_rows = []
        output_rows: list[dict[str, Any]] = []
        for test_index, query in enumerate(challenges[task_id].get("test", [])):
            source = (
                base_rows[test_index]
                if test_index < len(base_rows) and isinstance(base_rows[test_index], Mapping)
                else {}
            )
            row = {attempt: source.get(attempt) for attempt in ATTEMPTS}
            model = model_rows[task_id, test_index]
            for attempt in ATTEMPTS:
                if valid_candidate(row[attempt], query.get("input")):
                    retained += 1
                    continue
                candidate = model.get(attempt)
                if not valid_candidate(candidate, query.get("input"), model.get(f"{attempt}_source")):
                    continue
                other = "attempt_2" if attempt == "attempt_1" else "attempt_1"
                if grids_equal(candidate, row[other]):
                    continue
                row[attempt] = candidate
                filled += 1
            output_rows.append(row)
        merged[task_id] = output_rows
    return merged, {"retained_nvarc_slots": retained, "filled_model_slots": filled}


def rows_from_submission(
    submission: Mapping[str, Any],
    expected: list[tuple[str, int]],
) -> dict[tuple[str, int], Mapping[str, Any]]:
    result: dict[tuple[str, int], Mapping[str, Any]] = {}
    for task_id, index in expected:
        rows = submission.get(task_id)
        if isinstance(rows, list) and index < len(rows) and isinstance(rows[index], Mapping):
            result[task_id, index] = rows[index]
    return result


def build_report(args: argparse.Namespace) -> dict[str, Any]:  # noqa: PLR0912
    run_root = args.run_root.resolve()
    if not run_root.is_dir():
        raise AuditFailure(f"run root is not a directory: {run_root}")
    marker = terminal_marker(run_root)
    source_manifest = (
        verify_source_manifest(run_root)
        if args.verify_source_manifest
        else {
            "manifest_sha256": sha256_file(run_root / "SHA256SUMS") if (run_root / "SHA256SUMS").is_file() else None,
            "entries_checked": 0,
            "verification_skipped": True,
        }
    )
    records_path, payload = choose_records(run_root)
    records = payload["records"]
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), Mapping) else {}
    panel = load_json(args.panel)
    challenges = load_json(args.challenges)
    solutions = load_json(args.solutions)
    if not isinstance(panel, Mapping) or not isinstance(challenges, Mapping) or not isinstance(solutions, Mapping):
        raise AuditFailure("panel/challenges/solutions must be JSON objects")
    expected = expected_queries(panel, challenges)
    task_ids = extract_panel_task_ids(panel)
    if any(task_id not in solutions or not isinstance(solutions[task_id], list) for task_id in task_ids):
        raise AuditFailure("solutions do not cover the exact panel")
    for task_id, index in expected:
        if index >= len(solutions[task_id]):
            raise AuditFailure(f"solutions missing {task_id}:{index}")
    root_panel_path = run_root / "panel.json"
    if not root_panel_path.is_file():
        raise AuditFailure("source has no frozen panel.json")
    root_panel = load_json(root_panel_path)
    if extract_panel_task_ids(root_panel) != task_ids:
        raise AuditFailure("source panel order differs from controller panel")
    root_plan_path = run_root / "plan.json"
    if not root_plan_path.is_file():
        raise AuditFailure("source has no frozen plan.json")
    root_plan = load_json(root_plan_path)
    verify_plan_panel(root_plan, task_ids)
    submission_path = run_root / "submission.json"
    if not submission_path.is_file():
        raise AuditFailure("source has no submission.json")
    submission = load_json(submission_path)
    submission_rows(submission, expected)
    records_by_query = rows_from_records(records, expected)
    metadata_failures = audit_metadata(metadata, args.expected_model_id)
    started_path = run_root / "STARTED"
    if not started_path.is_file():
        raise AuditFailure("source has no STARTED marker")
    started = marker_kv(started_path)
    started_safety_basis = audit_started_label_safety(started, root_plan, metadata)
    log_path = run_root / "run.log"
    run_log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    protocol_failures = metadata_failures + audit_record_protocol(records)
    protocol_failures.extend(forbidden_label_hits(records, run_log))
    timing = load_timing(run_root)
    model_metrics = score_rows(records_by_query, task_ids, challenges, solutions, source_kind="model_records")
    add_rate_metrics(model_metrics, timing["wall_seconds"])
    baseline_paths = [path.resolve() for path in (args.nvarc_submission or [])]
    baseline_status = empty_or_actual_baseline_status(root_plan, baseline_paths)
    nvarc_metrics = None
    union_metrics = None
    union_stats: dict[str, Any] = {}
    baseline_provenance: dict[str, Any] = {}
    if baseline_paths:
        missing_baselines = [path for path in baseline_paths if not path.is_file()]
        if missing_baselines:
            protocol_failures.extend(f"NVARC baseline path missing: {path}" for path in missing_baselines)
        else:
            baseline_payload, baseline_provenance = combine_baseline_submissions(
                baseline_paths,
                expected,
                task_ids,
                challenges,
            )
            base_rows = rows_from_submission(baseline_payload, expected)
            nvarc_metrics = score_rows(base_rows, task_ids, challenges, solutions, source_kind="nvarc_baseline")
            add_rate_metrics(nvarc_metrics, timing["wall_seconds"])
            merged, union_stats = merge_residual(baseline_payload, records_by_query, task_ids, challenges)
            merged_rows = rows_from_submission(merged, expected)
            union_metrics = score_rows(
                merged_rows,
                task_ids,
                challenges,
                solutions,
                source_kind="nvarc_plus_model_residual",
            )
            add_rate_metrics(union_metrics, timing["wall_seconds"])
            union_metrics["official_top2_delta_vs_nvarc"] = (
                union_metrics["official_task_macro_top2_points"] - nvarc_metrics["official_task_macro_top2_points"]
            )
            union_metrics["exact_top2_delta_vs_nvarc"] = (
                union_metrics["exact_top2_tasks"] - nvarc_metrics["exact_top2_tasks"]
            )
            union_metrics["query_hits_top2_delta_vs_nvarc"] = (
                union_metrics["query_hits_top2"] - nvarc_metrics["query_hits_top2"]
            )
            union_metrics["lost_nvarc_top2_queries"] = max(
                0, nvarc_metrics["query_hits_top2"] - union_metrics["query_hits_top2"]
            )
            union_metrics["additive_gain_requires_no_loss"] = (
                union_metrics["official_task_macro_top2_points"] > nvarc_metrics["official_task_macro_top2_points"]
                and union_metrics["lost_nvarc_top2_queries"] == 0
            )
    report = {
        "format_version": 1,
        "protocol": "spark-x25-opencode-residual-controller-audit-v1",
        "status": "PASS" if not protocol_failures else "PROTOCOL_FAILED",
        "decision": (
            "MODEL_ONLY_AUDIT_COMPLETE_NO_NVARC_BASELINE"
            if nvarc_metrics is None
            else "RETROSPECTIVE_NVARC_UNION_AUDIT_COMPLETE"
        ),
        "run": {
            "root": str(run_root),
            "terminal_marker": marker,
            "expected_model_id": args.expected_model_id,
            "records_path": records_path.name,
            "records_sha256": sha256_file(records_path),
            "submission_sha256": sha256_file(submission_path),
            "root_plan_sha256": sha256_file(root_plan_path),
            "root_panel_sha256": sha256_file(root_panel_path),
        },
        "inputs": {
            "controller_panel_sha256": sha256_file(args.panel),
            "challenges_sha256": sha256_file(args.challenges),
            "solutions_sha256": sha256_file(args.solutions),
            "collector_sha256": sha256_file(Path(__file__).resolve()),
            "nvarc_submission_sha256": [item["raw_sha256"] for item in baseline_status["artifacts"]],
            "nvarc_submission_paths": baseline_status["paths"],
            "nvarc_combined_canonical_sha256": baseline_provenance.get("combined_canonical_sha256"),
        },
        "source_manifest": source_manifest,
        "label_safety": {
            "solutions_opened_only_after_terminal_generation": True,
            "solutions_sent_to_model": False,
            "solutions_used_by_generation_or_adaptation": False,
            "solutions_used_by_controller_post_generation_scorer": True,
            "host_execution_labels_returned_to_model": False,
            "started_marker_safety_basis": started_safety_basis,
            "model_generation_baseline": (
                "empty_baseline_from_run_plan"
                if baseline_status["generation_used_empty_baseline"]
                else "not_bound_in_run_plan"
            ),
            "nvarc_union_status": baseline_status,
        },
        "protocol_audit": {
            "clean": not protocol_failures,
            "failures": protocol_failures,
            "started_marker": started,
            "server_restored_marker_present": (run_root / "SERVER_RESTORED").is_file(),
            "source_generation_not_modified": True,
        },
        "timing": timing,
        "model_only": model_metrics,
        "nvarc_baseline": nvarc_metrics,
        "nvarc_residual_union": union_metrics,
        "nvarc_baseline_provenance": baseline_provenance,
        "union_merge": union_stats,
        "missing_nvarc_baseline_artifact": nvarc_metrics is None,
    }
    return report


def archive_files(run_root: Path) -> list[Path]:
    names = [
        "ARM_TIMING.json",
        "GPU_AFTER.csv",
        "GPU_AFTER.xml",
        "GPU_BEFORE.csv",
        "GPU_BEFORE.xml",
        "RUNNER_EXIT_CODE",
        "STAGE_SHA256SUMS",
        "STARTED",
        "run.log",
        "submission.json",
        "records.json",
        "final.records.json",
        "plan.json",
        "panel.json",
        "GENERATION_COMPLETE",
        "REMOTE_GENERATION_COMPLETE",
        "COMPLETE",
        "SERVER_RESTORED",
    ]
    return [run_root / name for name in names if (run_root / name).is_file()]


def write_archive(
    archive_dir: Path,
    run_root: Path,
    report: Mapping[str, Any],
    source_manifest: Path,
    collection_plan: Path | None,
) -> None:
    archive_dir = archive_dir.resolve()
    if archive_dir.exists():
        raise AuditFailure(f"archive already exists; refusing overwrite: {archive_dir}")
    if archive_dir == run_root or archive_dir.is_relative_to(run_root):
        raise AuditFailure("archive must be separate from source run root")
    archive_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{archive_dir.name}.collecting-", dir=archive_dir.parent))
    try:
        for source in archive_files(run_root):
            relative = source.name
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        shutil.copy2(source_manifest, temporary / "SOURCE_SHA256SUMS")
        provenance = temporary / "provenance"
        provenance.mkdir()
        shutil.copy2(Path(__file__).resolve(), provenance / Path(__file__).name)
        if collection_plan is not None:
            shutil.copy2(collection_plan, provenance / collection_plan.name)
        (temporary / "collection_summary.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (temporary / "AUDIT_COMPLETE").write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
        manifest = temporary / "SHA256SUMS"
        lines: list[str] = []
        for path in sorted(p for p in temporary.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
            lines.append(f"{sha256_file(path)}  ./{path.relative_to(temporary).as_posix()}")
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        for line in manifest.read_text(encoding="utf-8").splitlines():
            digest, relative = line.split(None, 1)
            if sha256_file(temporary / relative[2:]) != digest:
                raise AuditFailure(f"new archive checksum verification failed: {relative}")
        os.replace(temporary, archive_dir)
        for path in sorted(archive_dir.rglob("*"), reverse=True):
            os.chmod(path, 0o444 if path.is_file() else 0o555)
        os.chmod(archive_dir, 0o555)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--expected-model-id", required=True)
    parser.add_argument(
        "--nvarc-submission",
        type=Path,
        action="append",
        default=None,
        help="Controller-side NVARC submission JSON; repeat for disjoint shards.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path)
    parser.add_argument("--collection-plan", type=Path)
    parser.add_argument(
        "--verify-source-manifest",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify every entry in the terminal source SHA256SUMS (default: yes).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(args)
        args.output = args.output.resolve()
        if args.output.is_relative_to(args.run_root.resolve()):
            raise AuditFailure("output must be separate from source run root")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if args.archive_dir is not None:
            write_archive(
                args.archive_dir,
                args.run_root.resolve(),
                report,
                args.run_root.resolve() / "SHA256SUMS",
                args.collection_plan,
            )
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "decision": report["decision"],
                    "model_top2_points": report["model_only"]["official_task_macro_top2_points"],
                    "nvarc_union_available": report["nvarc_residual_union"] is not None,
                    "protocol_failures": len(report["protocol_audit"]["failures"]),
                },
                sort_keys=True,
            )
        )
        return 0 if report["status"] == "PASS" else 2
    except AuditFailure as exc:
        failure = {
            "format_version": 1,
            "protocol": "spark-x25-opencode-residual-controller-audit-v1",
            "status": "FAILED_PRECONDITION",
            "failure": str(exc),
            "collector_sha256": sha256_file(Path(__file__).resolve()),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(failure, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(failure, sort_keys=True), file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
