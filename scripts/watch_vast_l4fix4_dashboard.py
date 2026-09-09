#!/usr/bin/env python3
# ruff: noqa: E501, PLR0912
"""Render the local Vast ``vastl4fix4`` run in the grouped dashboard style.

The runtime/bootstrap owner writes a small JSON status/config file.  This
adapter reads that file and, at most, a few explicitly named files below its
``archive_root``.  It never walks the 8T volume and it never computes a score
from solution labels.  Pass/fail and top-1/top-2 values shown here must already
be present in the status or archive record written by the host-side observer.

The status/config contract is intentionally small and forward-compatible::

    {
      "schema_version": "vast-l4fix4-dashboard-v1",
      "run_id": "vastl4fix4",
      "title": "Vast L4 fix4",
      "archive_root": "/media/jcole75/8T/arc2026-runs/...",
      "records_path": "/media/.../records.json",
      "state": "running",
      "tasks": [{
        "task_id": "abc", "phase": "code", "status": "running",
        "prompt": "...", "boards": [{"label": "input", "grid": [[0]]}],
        "tokens": {"prompt": 10, "completion": 20, "total": 30}
      }]
    }

The archive may instead expose ``records``/``rollouts`` rows.  Query-level
rows are grouped by task and their already-published usage is summed.  When a
local ``host_solutions_path`` is configured, completed query rows are rescored
with ``independent_rescore_opencode_records.py``.  This opens labels only in
the dashboard process on the host; labels are never copied to the rented
machine or returned in the snapshot.  The adapter keeps prompts, visible model
output, stage usage, and boards in the detail page, while the overview table
stays compact.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime, timezone
from html import escape
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ID = "vastl4fix4"
DEFAULT_TITLE = "Vast L4 fix4"
DEFAULT_ARCHIVE_FILENAMES = (
    "records.json",
    "checkpoint.json",
    "progress.json",
    "status.json",
    "result.json",
    "final.records.json",
)
DEFAULT_SOLUTIONS_PATH = ROOT / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"
PHASE_RANK = {
    "queued": 0,
    "waiting": 0,
    "precommit": 1,
    "pseudocode": 1,
    "code": 2,
    "recovery": 3,
    "reconcile": 4,
    "finalizing": 5,
    "complete": 6,
    "completed": 6,
    "passed": 6,
    "failed": 6,
    "error": 6,
}
TERMINAL_STATES = {"complete", "completed", "success", "succeeded", "failed", "error", "terminal"}
ACTIVE_STATES = {
    "running",
    "active",
    "provider_running",
    "precommit",
    "pseudocode",
    "code",
    "recovery",
    "reconcile",
    "finalizing",
}


def atomic_write(path: Path, text: str) -> None:
    """Write a dashboard atomically so the browser never sees partial JSON/HTML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(text)
            temporary = Path(handle.name)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _first(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return None


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _task_id(value: dict[str, Any], fallback: str = "") -> str:
    raw = _first(value, "task_id", "task", "id", "name")
    if isinstance(raw, dict):
        raw = _first(raw, "task_id", "id", "name")
    return str(raw or fallback).strip()


def _expected_task_ids(config: dict[str, Any], status: dict[str, Any]) -> list[str]:
    """Return the explicit smoke-panel IDs without inferring hidden tasks."""
    raw = _first(status, "expected_task_ids", "task_ids")
    if raw is None:
        raw = _first(config, "expected_task_ids", "task_ids")
    if not isinstance(raw, list):
        return []
    return [str(value).strip() for value in raw if str(value).strip()]


def _placeholder_phase(
    config: dict[str, Any],
    status: dict[str, Any],
    archive_root: Path | None,
    *,
    has_records: bool,
) -> str:
    """Describe setup progress before per-task records become available."""
    # The fallback runner creates one scratch directory per selected task
    # before its first record is published.  That is useful live evidence that
    # model calls have started; keep the explicit phase label honest instead
    # of leaving every item at ``runtime setup`` while the GPUs are busy.
    if archive_root is not None:
        scratch = archive_root / "scratch"
        try:
            if scratch.is_dir() and any(child.is_dir() for child in scratch.iterdir()):
                return "generating"
        except OSError:
            pass
    if has_records:
        return "generating"
    marker_candidates = [
        _first(status, "timing_startup_path", "startup_timing_path"),
        _first(config, "timing_startup_path", "startup_timing_path"),
    ]
    if archive_root is not None:
        marker_candidates.extend(
            str(archive_root / name) for name in ("timing-startup.txt", "timing_startup.json")
        )
    if any(isinstance(path, str) and Path(path).is_file() for path in marker_candidates):
        return "models_loading"
    return "runtime_setup"


def _task_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Read task summaries or query rows without recursively scanning payloads."""
    result: list[dict[str, Any]] = []
    tasks = payload.get("tasks")
    if isinstance(tasks, dict):
        for key, item in tasks.items():
            if isinstance(item, dict):
                row = dict(item)
                row.setdefault("task_id", str(key))
                result.append(row)
    elif isinstance(tasks, list):
        result.extend(dict(item) for item in tasks if isinstance(item, dict))
    for field in ("records", "rollouts", "items", "task_records"):
        rows = payload.get(field)
        if isinstance(rows, list):
            result.extend(dict(item) for item in rows if isinstance(item, dict))
            break
    return result


def _state_name(value: Any) -> str:
    if isinstance(value, dict):
        value = _first(value, "status", "phase", "state", "name")
    if value is None:
        return "queued"
    return str(value).strip().lower().replace(" ", "_") or "queued"


def _token_usage(item: dict[str, Any]) -> dict[str, int]:
    usage = _mapping(_first(item, "tokens", "usage", "token_usage"))
    if not usage and isinstance(item.get("model_result"), dict):
        usage = _mapping(item["model_result"].get("usage"))
    if not usage and isinstance(item.get("stages"), list):
        stages = [_token_usage(s) for s in item["stages"] if isinstance(s, dict)]
        return {key: sum(s[key] for s in stages) for key in ("prompt", "completion", "total")}
    prompt = _first(usage, "prompt", "prompt_tokens", "input", "input_tokens")
    completion = _first(
        usage, "completion", "completion_tokens", "output", "output_tokens"
    )
    total = _first(usage, "total", "total_tokens")
    if prompt is None:
        prompt = _first(item, "prompt_tokens", "input_tokens")
    if completion is None:
        completion = _first(item, "completion_tokens", "output_tokens")
    if total is None:
        total = _first(item, "total_tokens")

    def integer(value: Any) -> int:
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0
    prompt_i, completion_i, total_i = integer(prompt), integer(completion), integer(total)
    if total_i == 0 and (prompt_i or completion_i):
        total_i = prompt_i + completion_i
    return {"prompt": prompt_i, "completion": completion_i, "total": total_i}


def _seconds(item: dict[str, Any]) -> float | None:
    value = _first(item, "seconds", "elapsed_seconds", "duration_seconds", "wall_seconds")
    try:
        return max(0.0, float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        return str(value)


def _grid(value: Any) -> list[list[Any]] | None:
    if not isinstance(value, list) or not value:
        return None
    if not all(isinstance(row, list) for row in value):
        return None
    return [list(row) for row in value]


def _extract_boards(item: dict[str, Any]) -> list[dict[str, Any]]:
    boards: list[dict[str, Any]] = []
    raw_boards = item.get("boards")
    if isinstance(raw_boards, dict):
        raw_boards = [dict(label=key, grid=value) for key, value in raw_boards.items()]
    if isinstance(raw_boards, list):
        for board in raw_boards:
            if isinstance(board, dict):
                grid = _grid(_first(board, "grid", "board", "value", "data"))
                if grid is not None:
                    boards.append(
                        {"label": str(_first(board, "label", "name", "kind") or "board"), "grid": grid}
                    )
    aliases = (
        ("input", "Input"),
        ("train_input", "Training input"),
        ("test_input", "Test input"),
        ("prediction", "Prediction"),
        ("pred", "Prediction"),
        ("attempt_1", "Attempt 1"),
        ("attempt_2", "Attempt 2"),
        ("output", "Output"),
        ("answer", "Answer"),
    )
    existing = {str(board["label"]).lower() for board in boards}
    for key, label in aliases:
        grid = _grid(item.get(key))
        if grid is not None and label.lower() not in existing:
            boards.append({"label": label, "grid": grid})
            existing.add(label.lower())
    train = item.get("train")
    if isinstance(train, list):
        for index, pair in enumerate(train, 1):
            pair_map = _mapping(pair)
            for key, label in (("input", f"Train {index} input"), ("output", f"Train {index} output")):
                grid = _grid(pair_map.get(key))
                if grid is not None:
                    boards.append({"label": label, "grid": grid})
    return boards


def _normalize_stages(item: dict[str, Any]) -> list[dict[str, Any]]:
    raw = item.get("stages")
    if not isinstance(raw, list):
        return []
    stages: list[dict[str, Any]] = []
    for stage in raw:
        if not isinstance(stage, dict):
            continue
        usage = _token_usage(stage)
        stages.append(
            {
                "name": str(_first(stage, "name", "stage", "phase") or "stage"),
                "phase": _state_name(_first(stage, "phase", "status", "state") or ("failed" if _mapping(stage.get("model_result")).get("error") else "complete" if stage.get("model_result") else None)),
                "status": str(_first(stage, "status", "result") or ""),
                "seconds": _seconds(stage),
                "tokens": usage,
                "prompt": _text(_first(stage, "prompt", "request")),
                "output": _text(_first(stage, "output", "content", "response", "completion")),
                "error": _text(_first(stage, "error", "error_message")),
            }
        )
    return stages


def _bool_field(item: dict[str, Any], *keys: str) -> bool | None:
    for key in keys:
        if key not in item:
            continue
        value = item[key]
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in {"true", "false", "yes", "no", "pass", "fail"}:
            return value.strip().lower() in {"true", "yes", "pass"}
    return None


def _query_view(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "test_index": _first(item, "test_index", "query_index", "index"),
        "phase": _state_name(_first(item, "phase", "stage", "status")),
        "pass": _bool_field(item, "pass", "passed", "success", "training_ok_final"),
        "top1": _bool_field(item, "top1_correct", "top1", "attempt_1_correct"),
        "top2": _bool_field(item, "top2_correct", "top2", "correct", "attempt_2_correct"),
        "tokens": _token_usage(item),
        "seconds": _seconds(item),
        "prompt": _text(_first(item, "prompt", "model_prompt", "request")),
        "output": _text(_first(item, "model_output", "output", "response", "completion", "content")),
        "boards": _extract_boards(item),
        "error": _text(_first(item, "error", "error_message")),
    }


def _aggregate_archive_rows(task_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate query rows while retaining the first useful prompt/boards."""
    ordered = sorted(rows, key=lambda row: int(row.get("test_index", row.get("query_index", 0)) or 0))
    queries = [_query_view(row) for row in ordered]
    shared_group = bool(ordered[0].get("task_group_id")) and len({r.get("task_group_id") for r in ordered}) == 1
    accounting_queries = queries[:1] if shared_group else queries
    usage = {key: sum(query["tokens"][key] for query in accounting_queries) for key in ("prompt", "completion", "total")}
    seconds_values = [query["seconds"] for query in accounting_queries if query["seconds"] is not None]
    phases = [_state_name(_first(row, "phase", "stage", "status")) for row in ordered]
    explicit_pass = [_bool_field(row, "pass", "passed", "success", "training_ok_final") for row in ordered]
    explicit_top1 = [_bool_field(row, "top1_correct", "top1", "attempt_1_correct") for row in ordered]
    explicit_top2 = [_bool_field(row, "top2_correct", "top2", "correct", "attempt_2_correct") for row in ordered]

    def all_known(values: list[bool | None]) -> bool | None:
        return all(values) if values and all(value is not None for value in values) else None
    top1 = all_known(explicit_top1)
    top2 = all_known(explicit_top2)
    passed = all_known(explicit_pass)
    first = next((row for row in ordered if _first(row, "prompt", "boards", "input") is not None), ordered[0])
    return {
        "task_id": task_id,
        "phase": "complete" if shared_group and passed is not None else max(phases, key=lambda phase: PHASE_RANK.get(phase, 0), default="queued"),
        "status": "complete" if shared_group and passed is not None else str(_first(ordered[-1], "status", "result") or ""),
        "pass": passed,
        "top1": top1,
        "top2": top2,
        "top1_hits": sum(value is True for value in explicit_top1),
        "top2_hits": sum(value is True for value in explicit_top2),
        "query_count": len(queries),
        "tokens": usage,
        "seconds": sum(seconds_values) if seconds_values else None,
        "prompt": _text(_first(first, "prompt", "model_prompt", "request")),
        "output": _text(_first(first, "model_output", "output", "response", "completion", "content")),
        "boards": _extract_boards(first),
        "stages": _normalize_stages(first),
        "error": _text(_first(ordered[-1], "error", "error_message")),
        "queries": queries,
    }


def _merge_task_summary(task_id: str, status_row: dict[str, Any], archive_row: dict[str, Any] | None) -> dict[str, Any]:
    row = dict(status_row)
    if archive_row:
        if archive_row.get("status") == "complete":
            row.update(phase="complete", status="complete")
        for key in ("prompt", "output", "boards", "stages", "queries", "error", "seconds", "query_count"):
            if archive_row.get(key) not in (None, "", [], {}):
                row[key] = archive_row[key]
        if not _token_usage(status_row)["total"]:
            row["tokens"] = archive_row.get("tokens")
        for key in ("pass", "top1", "top2", "top1_hits", "top2_hits"):
            if row.get(key) is None and archive_row.get(key) is not None:
                row[key] = archive_row[key]
        if _state_name(_first(status_row, "phase", "status")) == "queued":
            row["phase"] = archive_row.get("phase", row.get("phase"))
    row["task_id"] = task_id
    row["phase"] = _state_name(_first(row, "phase", "stage", "status"))
    row["phase_label"] = row["phase"].replace("_", " ")
    row["status"] = str(_first(row, "status", "result") or row["phase"])
    row["tokens"] = _token_usage(row)
    row["seconds"] = _seconds(row)
    row["prompt"] = _text(row.get("prompt"))
    row["output"] = _text(_first(row, "output", "model_output", "response", "completion", "content"))
    row["boards"] = row.get("boards") if isinstance(row.get("boards"), list) else _extract_boards(row)
    row["stages"] = row.get("stages") if isinstance(row.get("stages"), list) else _normalize_stages(row)
    row["pass"] = _bool_field(row, "pass", "passed", "success", "training_ok_final")
    row["top1"] = _bool_field(row, "top1", "top1_correct", "attempt_1_correct")
    row["top2"] = _bool_field(row, "top2", "top2_correct", "correct", "attempt_2_correct")
    return row


def _attach_official_scores(tasks: list[dict[str, Any]], official: dict[str, Any]) -> None:
    """Attach score metadata without exposing target grids in the UI payload."""
    task_scores = official.get("tasks") or {}
    query_scores = official.get("query_scores") or {}
    for task in tasks:
        task_id = str(task.get("task_id") or "")
        score = task_scores.get(task_id)
        if isinstance(score, dict):
            task["official_top1_points"] = float(score.get("top1_points") or 0.0)
            task["official_top2_points"] = float(score.get("top2_points") or 0.0)
            task["official_top1_hits"] = int(score.get("top1_hits") or 0)
            task["official_top2_hits"] = int(score.get("top2_hits") or 0)
            task["official_query_count"] = int(score.get("queries") or 0)
            task["official_score_status"] = "available"
        else:
            task["official_top1_points"] = None
            task["official_top2_points"] = None
            task["official_top1_hits"] = None
            task["official_top2_hits"] = None
            task["official_query_count"] = None
            task["official_score_status"] = "pending"
        for query in task.get("queries") or []:
            index = str(query.get("test_index") if query.get("test_index") is not None else "")
            query_score = (query_scores.get(task_id) or {}).get(index)
            if isinstance(query_score, dict):
                query["official_top1"] = bool(query_score.get("top1"))
                query["official_top2"] = bool(query_score.get("top2"))
            else:
                query["official_top1"] = None
                query["official_top2"] = None


def _archive_payload(config: dict[str, Any], archive_root: Path | None) -> tuple[dict[str, Any], Path | None]:
    explicit = _first(config, "records_path", "checkpoint_path", "archive_records_path")
    candidates: list[Path] = []
    if isinstance(explicit, str) and explicit.strip():
        candidates.append(Path(explicit))
    elif archive_root is not None:
        if archive_root.is_file():
            candidates.append(archive_root)
        else:
            candidates.extend(archive_root / name for name in DEFAULT_ARCHIVE_FILENAMES)
    for path in candidates:
        payload = _read_json(path)
        if isinstance(payload, dict):
            return payload, path
    inline = _mapping(_first(config, "archive_payload", "records_payload"))
    return inline, None


def _host_solutions_path(config: dict[str, Any], status: dict[str, Any]) -> Path | None:
    """Resolve the host-only solutions file explicitly named by the panel."""
    value = _first(
        status,
        "host_solutions_path",
        "solutions_path",
        "local_solutions_path",
    )
    if value is None:
        value = _first(
            config,
            "host_solutions_path",
            "solutions_path",
            "local_solutions_path",
        )
    if not isinstance(value, str) or not value.strip():
        return None
    return Path(value).expanduser()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_independent_rescorer():
    """Import the existing host-side scorer without importing dashboard code."""
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from independent_rescore_opencode_records import rescore

    return rescore


def _official_score(
    config: dict[str, Any],
    status: dict[str, Any],
    archive_payload: dict[str, Any],
    task_ids: list[str],
) -> dict[str, Any]:
    """Rescore complete local query records with the existing host scorer.

    The function deliberately scores only whole tasks whose complete query
    records are present.  This lets the dashboard publish a task immediately
    after its last query arrives while keeping incomplete tasks out of the
    numerator and denominator.  It returns no target grids.
    """
    solution_path = _host_solutions_path(config, status)
    base: dict[str, Any] = {
        "status": "not_configured",
        "source": {
            "host_only": True,
            "solutions_path": str(solution_path) if solution_path else None,
            "solutions_sha256": None,
            "scorer": "scripts/independent_rescore_opencode_records.py",
        },
        "expected_tasks": len(task_ids),
        "completed_tasks": 0,
        "completed_task_ids": [],
        "pending_task_ids": list(task_ids),
        "official_top1_points": 0.0,
        "official_top2_points": 0.0,
        "official_task_macro_top1": None,
        "official_task_macro_top2": None,
        "completed_task_macro_top1": None,
        "completed_task_macro_top2": None,
        "query_top1": 0,
        "query_top2": 0,
        "completed_queries": 0,
        "expected_queries": None,
        "tasks": {},
        "query_scores": {},
        "warning": None,
    }
    if solution_path is None:
        base["warning"] = "host_solutions_path is not configured"
        return base
    if not solution_path.is_file():
        base["status"] = "unavailable"
        base["warning"] = f"host solutions file is unavailable: {solution_path}"
        return base
    try:
        solutions = _read_json(solution_path)
        if not isinstance(solutions, dict):
            raise ValueError("solutions file is not a JSON object")
        base["source"]["solutions_sha256"] = _sha256_file(solution_path)
    except (OSError, ValueError) as exc:
        base["status"] = "unavailable"
        base["warning"] = f"host solutions could not be read: {type(exc).__name__}: {exc}"
        return base

    records = archive_payload.get("records")
    if not isinstance(records, list):
        base["status"] = "pending"
        base["warning"] = "query records are not available yet"
        return base

    configured = [task_id for task_id in task_ids if task_id in solutions]
    missing_solution_tasks = [task_id for task_id in task_ids if task_id not in solutions]
    if missing_solution_tasks:
        base["status"] = "unavailable"
        base["warning"] = "host solutions missing configured task IDs: " + ",".join(missing_solution_tasks)
        return base

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        if not isinstance(row, dict):
            continue
        task_id = _task_id(row)
        if task_id in configured:
            grouped.setdefault(task_id, []).append(row)

    complete_ids: list[str] = []
    complete_rows: list[dict[str, Any]] = []
    query_scores: dict[str, dict[str, dict[str, bool]]] = {}
    expected_queries = 0
    duplicate_tasks: list[str] = []
    for task_id in configured:
        targets = solutions[task_id]
        if not isinstance(targets, list) or not targets:
            base["status"] = "unavailable"
            base["warning"] = f"host solutions has no non-empty query list for {task_id}"
            return base
        expected_queries += len(targets)
        rows = grouped.get(task_id, [])
        by_index: dict[int, dict[str, Any]] = {}
        duplicate = False
        for row in rows:
            try:
                index = int(_first(row, "test_index", "query_index", "index"))
            except (TypeError, ValueError):
                continue
            if index in by_index:
                duplicate = True
            by_index[index] = row
        expected_indices = set(range(len(targets)))
        if duplicate:
            duplicate_tasks.append(task_id)
            continue
        if set(by_index) != expected_indices:
            continue
        complete_ids.append(task_id)
        complete_rows.extend(by_index[index] for index in range(len(targets)))
        query_scores[task_id] = {}
        for index, target in enumerate(targets):
            row = by_index[index]
            hit1 = row.get("attempt_1") == target
            hit2 = hit1 or row.get("attempt_2") == target
            query_scores[task_id][str(index)] = {"top1": hit1, "top2": hit2}

    base["expected_queries"] = expected_queries
    if not complete_rows:
        base["status"] = "pending"
        if duplicate_tasks:
            base["warning"] = "duplicate query records prevent scoring: " + ",".join(duplicate_tasks)
        else:
            base["warning"] = "no complete task query records are available yet"
        return base

    try:
        rescore = _load_independent_rescorer()
        scored = rescore(
            {"records": complete_rows, "metadata": archive_payload.get("metadata") or {}},
            {task_id: solutions[task_id] for task_id in complete_ids},
        )
    except (ImportError, TypeError, ValueError, KeyError) as exc:
        base["status"] = "unavailable"
        base["warning"] = f"host rescore unavailable: {type(exc).__name__}: {exc}"
        return base

    base.update(
        {
            "status": "available",
            "completed_tasks": len(complete_ids),
            "completed_task_ids": complete_ids,
            "pending_task_ids": [task_id for task_id in task_ids if task_id not in complete_ids],
            "official_top1_points": float(scored["official_top1_points"]),
            "official_top2_points": float(scored["official_top2_points"]),
            "official_task_macro_top1": float(scored["official_top1_points"]) / len(task_ids) if task_ids else None,
            "official_task_macro_top2": float(scored["official_top2_points"]) / len(task_ids) if task_ids else None,
            "completed_task_macro_top1": scored["official_task_macro_top1"],
            "completed_task_macro_top2": scored["official_task_macro_top2"],
            "query_top1": int(scored["query_top1"]),
            "query_top2": int(scored["query_top2"]),
            "completed_queries": int(scored["query_count"]),
            "tasks": {str(row["task_id"]): row for row in scored["tasks"]},
            "query_scores": query_scores,
            "warning": (
                "duplicate query records prevent scoring for: " + ",".join(duplicate_tasks)
                if duplicate_tasks
                else None
            ),
        }
    )
    return base


def load_vast_snapshot(config_path: Path) -> dict[str, Any]:
    """Load the explicit status/config and archive paths into a UI snapshot."""
    config = _read_json(config_path)
    warnings: list[str] = []
    if not isinstance(config, dict):
        return _empty_snapshot(config_path, [f"status/config unavailable: {config_path}"])
    status_path_value = _first(config, "status_path", "status_file")
    status_path = Path(status_path_value) if isinstance(status_path_value, str) and status_path_value else None
    status_payload = _mapping(_read_json(status_path)) if status_path else {}
    status = _mapping(status_payload.get("status")) or status_payload
    archive_value = _first(config, "archive_root", "archive_path", "archive")
    archive_root = Path(archive_value) if isinstance(archive_value, str) and archive_value else None
    if archive_root is not None and not str(archive_root).startswith("/media/jcole75/8T/"):
        warnings.append(f"archive is outside /media/jcole75/8T: {archive_root}")
    if archive_root is not None and not archive_root.exists():
        warnings.append(f"archive is not available yet: {archive_root}")
    # A retry must retain the prior setup failure as provenance.  Keep this
    # warning compact and metadata-only: the failed archive may contain
    # prompts/tool traces, but the overview should only say whether inference
    # began and where that archive was preserved.
    prior_attempts = _as_list(_first(config, "prior_attempts", "previous_attempts"))
    for prior in prior_attempts:
        if not isinstance(prior, dict):
            continue
        prior_id = str(_first(prior, "run_id", "id", "label") or "previous attempt")
        prior_status = str(_first(prior, "status", "state") or "failed setup")
        prior_archive = str(_first(prior, "archive_root", "archive_path") or "archive preserved")
        model_results = _bool_field(prior, "model_results", "inference_started")
        if model_results is False:
            warnings.append(
                f"Prior {prior_id} ended in {prior_status} before inference; no model results were produced. "
                f"Preserved archive: {prior_archive}"
            )
        else:
            warnings.append(f"Prior {prior_id}: {prior_status}. Preserved archive: {prior_archive}")
    archive_payload, archive_path = _archive_payload({**config, **status}, archive_root)

    run_id = str(_first(status, "run_id", "name") or _first(config, "run_id", "name") or DEFAULT_RUN_ID)
    title = str(_first(status, "title") or _first(config, "title") or DEFAULT_TITLE)
    status_tasks = _task_items(status)
    if not status_tasks and status.get("tasks") is None:
        status_tasks = _task_items(config)
    archive_tasks = _task_items(archive_payload)
    status_by_id: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for item in status_tasks:
        task_id = _task_id(item)
        if task_id:
            status_by_id[task_id] = dict(item)
    archive_by_id: dict[str, list[dict[str, Any]]] = {}
    for item in archive_tasks:
        task_id = _task_id(item)
        if task_id:
            archive_by_id.setdefault(task_id, []).append(item)

    task_ids = list(status_by_id)
    for task_id in archive_by_id:
        if task_id not in status_by_id:
            task_ids.append(task_id)
    expected_ids = _expected_task_ids(config, status)
    for task_id in expected_ids:
        if task_id not in task_ids:
            task_ids.append(task_id)
    placeholder_phase = _placeholder_phase(
        config,
        status,
        archive_root,
        has_records=bool(status_tasks or archive_tasks),
    )
    configured_expected = _first(status, "expected_tasks")
    if configured_expected is None:
        configured_expected = _first(config, "expected_tasks")
    try:
        configured_expected_count = max(0, int(configured_expected or 0))
    except (TypeError, ValueError):
        configured_expected_count = 0
    tasks: list[dict[str, Any]] = []
    for task_id in task_ids:
        archive_row = _aggregate_archive_rows(task_id, archive_by_id[task_id]) if task_id in archive_by_id else None
        status_row = status_by_id.get(task_id)
        if status_row is None and archive_row is None:
            status_row = {"phase": placeholder_phase, "status": placeholder_phase}
        task = _merge_task_summary(task_id, status_row or {}, archive_row)
        if archive_row and task.get("query_count") is None:
            task["query_count"] = archive_row.get("query_count")
        # A controller may publish fixed per-task placeholders before the
        # runner emits query records.  Upgrade only those placeholders from
        # explicit local runtime markers; do not invent a completed phase.
        if archive_row is None and task["phase"] == "runtime_setup" and placeholder_phase not in {"queued", "runtime_setup"}:
            task["phase"] = placeholder_phase
            task["phase_label"] = placeholder_phase.replace("_", " ")
            task["status"] = placeholder_phase
        tasks.append(task)

    scheduled_ids = expected_ids or task_ids
    official = _official_score(config, status, archive_payload, scheduled_ids)
    _attach_official_scores(tasks, official)
    if official.get("warning") and official.get("status") not in {"not_configured", "pending"}:
        warnings.append(str(official["warning"]))

    # Provider receipts currently carry both a generic ``state`` (for
    # example ``provider_running``) and a lifecycle ``actual_status`` (for
    # example ``running``). Prefer the lifecycle value so an active rental
    # is not rendered as queued merely because the provider namespace is
    # preserved in the generic field.
    state_value = _first(
        status,
        "actual_status",
        "cur_state",
        "state",
        "status",
        "phase",
    )
    if state_value is None:
        state_value = _first(config, "state", "status", "phase")
    state_name = _state_name(state_value)
    explicit_active = _bool_field(status, "active", "run_active")
    explicit_final = _bool_field(status, "final", "run_final")
    active = explicit_active if explicit_active is not None else state_name in ACTIVE_STATES
    final = explicit_final if explicit_final is not None else state_name in TERMINAL_STATES
    queued = state_name in {"queued", "waiting", "pending"} or (not active and not final and not tasks)
    completed = sum(task["phase"] in {"complete", "completed", "passed", "failed", "error"} for task in tasks)
    passed = sum(task.get("pass") is True for task in tasks)
    top1 = sum(task.get("top1") is True for task in tasks)
    top2 = sum(task.get("top2") is True for task in tasks)
    token_totals = {
        key: sum(int((task.get("tokens") or {}).get(key) or 0) for task in tasks)
        for key in ("prompt", "completion", "total")
    }
    if token_totals["total"] == 0:
        token_totals["total"] = token_totals["prompt"] + token_totals["completion"]
    phase_counts: dict[str, int] = {}
    for task in tasks:
        phase_counts[task["phase"]] = phase_counts.get(task["phase"], 0) + 1
    updated_at = str(
        _first(status, "updated_at", "last_updated", "timestamp")
        or _first(config, "updated_at", "last_updated", "timestamp")
        or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    )
    snapshot = {
        "schema_version": "vast-l4fix4-dashboard-v1",
        "run_id": run_id,
        "title": title,
        "attempt_number": _first(status, "attempt_number") or _first(config, "attempt_number"),
        "hard_limit_timer": _first(status, "hard_limit_timer") or _first(config, "hard_limit_timer"),
        "hard_deadline_utc": _first(status, "hard_deadline_utc") or _first(config, "hard_deadline_utc"),
        "prior_attempts": [
            {
                "run_id": str(_first(item, "run_id", "id", "label") or "previous attempt"),
                "status": str(_first(item, "status", "state") or "unknown"),
                "model_results": _bool_field(item, "model_results", "inference_started"),
                "archive_root": str(_first(item, "archive_root", "archive_path") or ""),
            }
            for item in prior_attempts if isinstance(item, dict)
        ],
        "display_source": str(
            _first(status, "display_source", "source_label")
            or _first(config, "display_source", "source_label")
            or "local Vast status/config + explicit archive"
        ),
        "updated_at": updated_at,
        "source": {
            "config_path": str(config_path),
            "status_path": str(status_path) if status_path else None,
            "archive_root": str(archive_root) if archive_root else None,
            "archive_path": str(archive_path) if archive_path else None,
            "archive_on_8t": bool(archive_root and str(archive_root).startswith("/media/jcole75/8T/")),
        },
        "state": {
            "name": state_name,
            "active": bool(active),
            "final": bool(final),
            "queued": bool(queued),
            "wall_seconds": _seconds(status) or _seconds(config),
            "error": _text(_first(status, "error", "error_message")),
        },
        "metrics": {
            "expected_tasks": max(len(tasks), len(expected_ids), configured_expected_count),
            "completed_tasks": completed,
            "passed_tasks": passed,
            # These legacy fields describe whatever boolean fields the runner
            # published (usually training verification).  Official public
            # scores are fractional task points below and never use these
            # counts as a proxy.
            "training_pass_tasks": passed,
            "training_top1_tasks": top1,
            "training_top2_tasks": top2,
            "official_score_status": official.get("status"),
            "official_completed_tasks": official.get("completed_tasks", 0),
            "official_completed_queries": official.get("completed_queries", 0),
            "official_expected_queries": official.get("expected_queries"),
            "official_query_top1": official.get("query_top1", 0),
            "official_query_top2": official.get("query_top2", 0),
            "official_top1_points": official.get("official_top1_points", 0.0),
            "official_top2_points": official.get("official_top2_points", 0.0),
            "official_task_macro_top1": official.get("official_task_macro_top1"),
            "official_task_macro_top2": official.get("official_task_macro_top2"),
            "official_completed_task_macro_top1": official.get("completed_task_macro_top1"),
            "official_completed_task_macro_top2": official.get("completed_task_macro_top2"),
            "tokens": token_totals,
            "phase_counts": phase_counts,
        },
        "official_score": official,
        "score_basis": (
            "official top-1/top-2 task points are rescored on the host from complete query records; "
            "solution labels remain local and are never sent to the model"
            if official.get("status") == "available"
            else "official host-side top-1/top-2 scoring is pending complete query records; solution labels remain local"
        ),
        "warnings": warnings,
        "tasks": tasks,
    }
    return snapshot


def _empty_snapshot(config_path: Path, warnings: list[str]) -> dict[str, Any]:
    return {
        "schema_version": "vast-l4fix4-dashboard-v1",
        "run_id": DEFAULT_RUN_ID,
        "title": DEFAULT_TITLE,
        "display_source": "local Vast status/config + explicit archive",
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "source": {"config_path": str(config_path), "archive_on_8t": False},
        "state": {"name": "queued", "active": False, "final": False, "queued": True, "wall_seconds": None, "error": ""},
        "metrics": {
            "expected_tasks": 0,
            "completed_tasks": 0,
            "passed_tasks": 0,
            "training_pass_tasks": 0,
            "training_top1_tasks": 0,
            "training_top2_tasks": 0,
            "official_score_status": "not_configured",
            "official_completed_tasks": 0,
            "official_completed_queries": 0,
            "official_expected_queries": None,
            "official_query_top1": 0,
            "official_query_top2": 0,
            "official_top1_points": 0.0,
            "official_top2_points": 0.0,
            "official_task_macro_top1": None,
            "official_task_macro_top2": None,
            "tokens": {"prompt": 0, "completion": 0, "total": 0},
            "phase_counts": {},
        },
        "score_basis": "official host-side top-1/top-2 scoring is pending; solution labels remain local",
        "official_score": {"status": "not_configured"},
        "warnings": warnings,
        "tasks": [],
    }


def _badge(value: bool | None, true_label: str = "PASS", false_label: str = "FAIL") -> str:
    if value is True:
        return f'<span class="badge pass">{true_label}</span>'
    if value is False:
        return f'<span class="badge fail">{false_label}</span>'
    return '<span class="badge pending">—</span>'


def _grid_html(grid: Any, label: str) -> str:
    rows = _grid(grid)
    if rows is None:
        return ""
    cells = "".join(
        "<tr>" + "".join(f'<td class="c{escape(str(cell))}">{escape(str(cell))}</td>' for cell in row) + "</tr>"
        for row in rows
    )
    return f'<div class="board"><h4>{escape(label)}</h4><table>{cells}</table></div>'


def render_html(snapshot: dict[str, Any], *, refresh_seconds: int = 30) -> str:
    embedded = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    embedded = embedded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="__REFRESH__"><title>__TITLE__</title>
<style>
:root{--bg:#0b1017;--panel:#121a24;--line:#29374a;--text:#e7eef8;--muted:#92a2b7;--accent:#67a2ff;--pass:#42d392;--fail:#ff6b7a;--warn:#f5bf5b}*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 20% 0,#142137 0,#0b1017 38%);color:var(--text);font:14px/1.45 ui-sans-serif,system-ui,sans-serif}.page{max-width:1600px;margin:auto;padding:18px 20px 60px}.nav{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}.nav a{color:var(--muted);text-decoration:none;border:1px solid var(--line);border-radius:999px;padding:7px 11px;background:#111923}.nav a.active{color:#dfeaff;border-color:var(--accent);background:#162842}header,.panel{border:1px solid var(--line);border-radius:14px;background:var(--panel);padding:16px}header{background:linear-gradient(135deg,#172230,#101721)}h1{margin:0;font-size:clamp(22px,3vw,34px)}h2{margin:0 0 10px}h3{margin:18px 0 8px}.muted,.sub,small{color:var(--muted)}.run-line{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;margin-top:11px;color:var(--muted)}.status{font-weight:700;color:var(--text)}.status i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px;background:var(--warn)}.status.running i{background:var(--pass);box-shadow:0 0 0 5px #42d39222}.status.complete i{background:var(--accent)}.status.failed i{background:var(--fail)}.progress{height:7px;background:#080d13;border-radius:999px;margin:14px 0;overflow:hidden}.progress span{display:block;height:100%;background:linear-gradient(90deg,var(--accent),var(--pass))}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:9px}.card{padding:11px;border:1px solid var(--line);border-radius:10px;background:#080d1377}.card small,.card em{display:block;color:var(--muted);font-style:normal}.card strong{display:block;font-size:21px;margin:2px 0}.panel{margin-top:16px;padding:0;overflow:hidden}.panel-head{display:flex;justify-content:space-between;gap:10px;align-items:center;padding:13px 16px;border-bottom:1px solid var(--line)}.table-wrap{overflow:auto}table.overview{width:100%;border-collapse:collapse;min-width:900px}.overview th,.overview td{text-align:left;padding:9px 10px;border-bottom:1px solid #202c3c;white-space:nowrap}.overview th{color:var(--muted);font-size:12px;text-transform:uppercase}.overview tbody tr{cursor:pointer}.overview tbody tr:hover,.overview tbody tr.selected{background:#1a293b}.badge{display:inline-block;padding:3px 8px;border-radius:999px;border:1px solid var(--line);font-size:12px}.badge.pass{color:var(--pass);border-color:#2e7e5b}.badge.fail{color:var(--fail);border-color:#8a3b45}.badge.pending{color:var(--muted)}.phase{color:#bd9cff}.detail{padding:16px}.detail-head{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}.trace{margin:10px 0;padding:10px;border:1px solid var(--line);border-radius:9px;background:#0d141d}.trace summary{cursor:pointer;font-weight:700}.trace pre{max-height:500px;overflow:auto;white-space:pre-wrap;word-break:break-word;background:#070c12;border-radius:8px;padding:10px;color:#cbd7e7}.stage-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:8px}.stage{padding:9px;border:1px solid var(--line);border-radius:8px}.boards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}.board{padding:8px;border:1px solid var(--line);border-radius:8px;background:#080d13;overflow:auto}.board h4{margin:0 0 6px;color:var(--muted);font-size:12px}.board table{border-collapse:collapse}.board td{width:18px;height:18px;min-width:18px;text-align:center;font-size:10px;border:1px solid #ffffff1a}.c0{background:#111820}.c1{background:#2785d9}.c2{background:#e5484d}.c3{background:#47b881}.c4{background:#f2cf45}.c5{background:#9aa4b2}.c6{background:#a855f7}.c7{background:#f59e42}.c8{background:#68d7ef}.c9{background:#7a2730}.empty{color:var(--muted);padding:28px;text-align:center}.warning{border-left:3px solid var(--warn);padding:10px;color:var(--muted);background:#211b0b}.error{border-left:3px solid var(--fail);padding:10px;color:#ffc3ca;background:#240f15}@media(max-width:700px){.page{padding:8px}.board td{width:13px;height:13px;min-width:13px}}
 </style></head><body><main class="page"><nav class="nav"><a href="runs.html">All experiment runs</a><a href="grouped.html">Current GH200 overview</a><a class="active" href="grouped-vastl4fix4.html">Vast L4 fix4</a></nav><header id="summary"></header><section class="panel"><div class="panel-head"><h2>Vast L4 task progress</h2><span id="count" class="muted"></span></div><div class="table-wrap"><table class="overview"><thead><tr><th>Task</th><th>Phase</th><th>Status</th><th>Official top-1 pts</th><th>Official top-2 pts</th><th>Prompt tok</th><th>Completion tok</th><th>Total tok</th><th>Sec</th></tr></thead><tbody id="rows"></tbody></table></div><div id="detail" class="detail"></div></section></main><script>const DATA=__DATA__;const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const duration=v=>v==null?'—':`${Math.floor(Number(v)/3600)}:${String(Math.floor(Number(v)%3600/60)).padStart(2,'0')}:${String(Math.floor(Number(v)%60)).padStart(2,'0')}`;const badge=(v,t='PASS',f='FAIL')=>v===true?`<span class="badge pass">${t}</span>`:v===false?`<span class="badge fail">${f}</span>`:'<span class="badge pending">—</span>';const token=v=>Number(v||0).toLocaleString();const score=v=>v==null?'—':Number(v).toFixed(2);function boardHTML(b){if(!Array.isArray(b.grid))return '';return `<div class="board"><h4>${esc(b.label||'board')}</h4><table>${b.grid.map(row=>`<tr>${(Array.isArray(row)?row:[]).map(cell=>`<td class="c${Number(cell)}">${esc(cell)}</td>`).join('')}</tr>`).join('')}</table></div>`}function renderSummary(){const s=DATA.state,m=DATA.metrics,cls=s.final?(s.name==='failed'||s.name==='error'?'failed':'complete'):s.active?'running':'queued';const pct=m.expected_tasks?100*m.completed_tasks/m.expected_tasks:0;const t=m.tokens||{};document.getElementById('summary').innerHTML=`<h1>${esc(DATA.title)}</h1><p class="sub">${esc(DATA.run_id)} · ${esc(DATA.display_source||'local status/config + explicit 8T archive')} · training fields plus official host score</p><div class="run-line"><span class="status ${cls}"><i></i>${esc(s.final?(cls==='failed'?'Failed':'Complete'):s.active?'Running':'Queued')}</span><span>Updated ${esc(DATA.updated_at)}</span><span>Wall ${duration(s.wall_seconds)}</span><span>Source archive ${esc(DATA.source.archive_path||DATA.source.archive_root||'not available')}</span></div><div class="progress"><span style="width:${pct.toFixed(1)}%"></span></div><div class="cards"><div class="card"><small>Tasks complete</small><strong>${m.completed_tasks}/${m.expected_tasks}</strong><em>${pct.toFixed(1)}% of planned tasks</em></div><div class="card"><small>Host pass</small><strong>${m.passed_tasks}/${m.expected_tasks}</strong><em>published task result</em></div><div class="card"><small>Official top-1 points</small><strong>${score(m.official_top1_points)} / ${m.expected_tasks}</strong><em>${m.official_score_status||'pending'} task-macro ${m.official_task_macro_top1==null?'—':(100*Number(m.official_task_macro_top1)).toFixed(1)+'%'}</em></div><div class="card"><small>Official top-2 points</small><strong>${score(m.official_top2_points)} / ${m.expected_tasks}</strong><em>${m.official_score_status||'pending'} task-macro ${m.official_task_macro_top2==null?'—':(100*Number(m.official_task_macro_top2)).toFixed(1)+'%'}</em></div><div class="card"><small>Total tokens</small><strong>${token(t.total)}</strong><em>${token(t.prompt)} prompt · ${token(t.completion)} completion</em></div><div class="card"><small>Observed phases</small><strong>${Object.keys(m.phase_counts||{}).length}</strong><em>${Object.entries(m.phase_counts||{}).map(([k,v])=>`${esc(k)} ${v}`).join(' · ')||'none'}</em></div></div>${DATA.score_basis?`<p class="sub">${esc(DATA.score_basis)}</p>`:''}${(DATA.warnings||[]).map(w=>`<div class="warning">${esc(w)}</div>`).join('')}${s.error?`<div class="error">${esc(s.error)}</div>`:''}`};let tasks=DATA.tasks||[],active=0;function renderRows(){const body=document.getElementById('rows');body.innerHTML=tasks.map((t,i)=>{const u=t.tokens||{};return `<tr data-i="${i}" class="${i===active?'selected':''}"><td><b>${esc(t.task_id)}</b></td><td class="phase">${esc(t.phase_label||t.phase)}</td><td>${badge(t.pass)}</td><td>${score(t.official_top1_points)}</td><td>${score(t.official_top2_points)}</td><td>${token(u.prompt)}</td><td>${token(u.completion)}</td><td>${token(u.total)}</td><td>${t.seconds==null?'—':Number(t.seconds).toFixed(1)}</td></tr>`}).join('');body.querySelectorAll('tr').forEach(row=>row.onclick=()=>{active=Number(row.dataset.i);renderRows();renderDetail()});document.getElementById('count').textContent=`${tasks.length} tasks`};function detailText(label,value){return value?`<details class="trace" open><summary>${esc(label)}</summary><pre>${esc(value)}</pre></details>`:''};function renderDetail(){const root=document.getElementById('detail');const t=tasks[active];if(!t){root.innerHTML='<div class="empty">No task records yet.</div>';return}const stages=(t.stages||[]).map(s=>`<div class="stage"><b>${esc(s.name)}</b><div class="muted">${esc(s.phase_label||s.phase||'')} · ${duration(s.seconds)} · ${token((s.tokens||{}).total)} tokens</div></div>`).join('');const boards=(t.boards||[]).map(boardHTML).join('');const queries=(t.queries||[]).map((q,i)=>`<details class="trace"><summary>Query ${esc(q.test_index??i)} · ${q.official_top1===true?'top-1 exact':q.official_top2===true?'top-2 exact':q.pass===false?'FAIL':'pending'} · ${token((q.tokens||{}).total)} tokens</summary><div>${detailText('Prompt',q.prompt)}${detailText('Model output',q.output)}<div class="boards">${(q.boards||[]).map(boardHTML).join('')}</div>${q.error?`<div class="error">${esc(q.error)}</div>`:''}</div></details>`).join('');root.innerHTML=`<div class="detail-head"><div><h2>${esc(t.task_id)}</h2><div class="sub">${esc(t.phase_label||t.phase)} · ${esc(t.status||'')} · ${duration(t.seconds)}</div></div><div>${badge(t.pass)} <span>Official top-1 ${score(t.official_top1_points)}</span> <span>Official top-2 ${score(t.official_top2_points)}</span></div></div>${detailText('Prompt',t.prompt)}${detailText('Model output',t.output)}<h3>Boards</h3><div class="boards">${boards||'<span class="muted">No boards published yet.</span>'}</div>${stages?`<h3>Stages</h3><div class="stage-grid">${stages}</div>`:''}${queries?`<h3>Query details</h3>${queries}`:''}${t.error?`<div class="error">${esc(t.error)}</div>`:''}`};renderSummary();renderRows();renderDetail();</script></body></html>'''
    return template.replace("__REFRESH__", str(max(0, int(refresh_seconds)))).replace("__TITLE__", escape(str(snapshot.get("title") or DEFAULT_TITLE))).replace("__DATA__", embedded)

def index_payload(snapshot: dict[str, Any]) -> dict[str, Any]:
    metrics = snapshot.get("metrics") or {}
    expected = int(metrics.get("expected_tasks") or 0)
    state = snapshot.get("state") or {}
    return {
        "index_title": snapshot.get("title") or DEFAULT_TITLE,
        "metrics": {
            "expected_tasks": expected,
            "completed_tasks": int(metrics.get("completed_tasks") or 0),
            "official_score_status": metrics.get("official_score_status"),
            "official_top1_points": metrics.get("official_top1_points"),
            "official_top2_points": metrics.get("official_top2_points"),
            "official_task_macro_top1": metrics.get("official_task_macro_top1"),
            "official_task_macro_top2": metrics.get("official_task_macro_top2"),
        },
        "state": {
            "active": bool(state.get("active")),
            "final": bool(state.get("final")),
            "queued": bool(state.get("queued")),
        },
        "phase_counts": metrics.get("phase_counts") or {},
        "updated_at": snapshot.get("updated_at"),
        "source": (snapshot.get("source") or {}).get("archive_path") or (snapshot.get("source") or {}).get("config_path"),
        "vast_snapshot_schema": snapshot.get("schema_version"),
    }


def write_panel(config_path: Path, output: Path, *, refresh_seconds: int = 30) -> dict[str, Any]:
    snapshot = load_vast_snapshot(config_path)
    atomic_write(output, render_html(snapshot, refresh_seconds=refresh_seconds))
    atomic_write(output.with_suffix(".json"), json.dumps(index_payload(snapshot), indent=2))
    try:
        from watch_arc_taskgroup_dashboard import update_run_index
        update_run_index(output.parent)
    except ImportError:
        pass
    return snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--vast-config", dest="config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refresh", type=int, default=30)
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    while True:
        try:
            snapshot = write_panel(args.config, args.output, refresh_seconds=args.refresh)
            print(json.dumps({"updated_at": snapshot["updated_at"], "metrics": snapshot["metrics"], "state": snapshot["state"]}, sort_keys=True), flush=True)
        except Exception as exc:
            print(f"vast dashboard update failed: {exc!r}", flush=True)
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(max(5, args.refresh))


if __name__ == "__main__":
    raise SystemExit(main())
