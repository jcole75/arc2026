#!/usr/bin/env python3
"""Run the frozen RLM pseudocode teacher over a label-safe ARC panel.

Each task is executed through ``run_teacher_task`` with bounded concurrency,
and its complete result is published as soon as it finishes.  A common
pseudocode handoff is published only after every task has a natural,
protocol-clean result.  Query labels are rejected at panel load and are never
accepted as a CLI input.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any


if __package__:
    from scripts import run_opencode_rlm_pseudocode_teacher as teacher
    from scripts.opencode_rlm_pseudocode_handoff import (
        HandoffError,
        _checked_panel,
        build_handoff,
        canonical_json,
        sha256_bytes,
        write_handoff,
    )
else:
    from opencode_rlm_pseudocode_handoff import (
        HandoffError,
        _checked_panel,
        build_handoff,
        canonical_json,
        sha256_bytes,
        write_handoff,
    )
    import run_opencode_rlm_pseudocode_teacher as teacher


SCHEMA = "opencode-rlm-pseudocode-teacher-panel-v1"
TASK_RECORD_SCHEMA = "opencode-rlm-pseudocode-teacher-panel-task-v1"
DEFAULT_CONCURRENCY = 15
_SAFE_TASK_ID = re.compile(r"^[A-Za-z0-9._-]+$")


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not (value == value and abs(value) != float("inf")):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    return value


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    """Replace one JSON receipt only after complete bytes are durable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(_json_safe(dict(value)), ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory = os.open(path.parent, os.O_RDONLY)
        except OSError:
            pass
        else:
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _safe_task_record_name(task_id: str) -> str:
    if not isinstance(task_id, str) or not task_id or not _SAFE_TASK_ID.fullmatch(task_id):
        raise HandoffError(f"unsafe task ID for a panel record: {task_id!r}")
    if task_id in {".", ".."}:
        raise HandoffError(f"unsafe task ID for a panel record: {task_id!r}")
    return f"{task_id}.json"


def _load_panel(panel_bytes: bytes) -> dict[str, dict[str, list[dict[str, Any]]]]:
    try:
        panel = json.loads(panel_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HandoffError(f"challenge panel is not valid JSON: {exc}") from exc
    checked = _checked_panel(panel)
    for task_id in checked:
        _safe_task_record_name(task_id)
    return checked


def _panel_bytes(panel: bytes | str | Path | Mapping[str, Any]) -> bytes:
    if isinstance(panel, bytes):
        return panel
    if isinstance(panel, Mapping):
        return canonical_json(dict(panel))
    if isinstance(panel, (str, Path)):
        path = Path(panel)
        if path.is_symlink() or not path.is_file():
            raise HandoffError(f"challenge panel is missing or symlinked: {path}")
        return path.read_bytes()
    raise TypeError(f"expected challenge panel bytes or path, got {type(panel).__name__}")


def _normalize_panel_args(args: argparse.Namespace) -> argparse.Namespace:
    normalized = teacher._normalize_args(args)
    normalized = copy.copy(normalized)
    if not hasattr(normalized, "concurrency"):
        normalized.concurrency = DEFAULT_CONCURRENCY
    family = getattr(normalized, "model_family", None)
    if not isinstance(family, str) or not family.strip():
        normalized.model_family = str(normalized.model_id)
    if int(normalized.concurrency) <= 0:
        raise ValueError("panel concurrency must be positive")
    return normalized


def _task_usage(result: Mapping[str, Any]) -> dict[str, Any]:
    stage = result.get("stage") if isinstance(result, Mapping) else None
    model_result = stage.get("model_result") if isinstance(stage, Mapping) else None
    usage = model_result.get("usage") if isinstance(model_result, Mapping) else None
    usage_accounting = model_result.get("usage_accounting") if isinstance(model_result, Mapping) else None
    root_usage = dict(usage) if isinstance(usage, Mapping) else {}
    return {
        "root_model_usage": root_usage,
        "root_completed_steps": root_usage,
        "root_usage_accounting": dict(usage_accounting) if isinstance(usage_accounting, Mapping) else {},
        "helper_usage_included": False,
        "helper_usage_source": "workspace/rlm_calls.jsonl",
        "stage_seconds": stage.get("seconds") if isinstance(stage, Mapping) else None,
        "task_seconds": result.get("seconds"),
    }


def _task_record(task_id: str, result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": TASK_RECORD_SCHEMA,
        "task_id": task_id,
        "status": result.get("status"),
        "started_unix": result.get("started_unix"),
        "finished_unix": result.get("finished_unix"),
        "seconds": result.get("seconds"),
        "token_record": _task_usage(result),
        "result": dict(result),
    }


def _failure_result(task_id: str, output: Path, started: float, exc: BaseException) -> dict[str, Any]:
    finished = time.time()
    return {
        "schema": "opencode-rlm-pseudocode-teacher-task-v1",
        "task_id": task_id,
        "started_unix": started,
        "finished_unix": finished,
        "seconds": finished - started,
        "status": "failed",
        "error": f"{type(exc).__name__}: {exc}",
        "teacher_artifact": None,
        "partial_teacher_artifact": None,
        "stage": None,
        "protocol_audit": None,
        "workspace": str(output / task_id / "workspace"),
        "workspace_preflight": None,
        "runtime_hashes": None,
        "host_fixture": None,
        "protected_fixture_mutations": None,
        "query_inputs_visible_to_teacher": True,
        "query_inputs_in_workspace": False,
        "query_execution_by_adapter": False,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "source_code_in_handoff": False,
    }


def _publish_task_record(output: Path, task_id: str, result: Mapping[str, Any]) -> dict[str, Any]:
    record = _task_record(task_id, result)
    _atomic_json(output / "records" / _safe_task_record_name(task_id), record)
    return record


def _state(
    *,
    panel_bytes: bytes,
    panel: Mapping[str, Any],
    started: float,
    finished: float | None,
    records: Mapping[str, Any],
    requested_concurrency: int,
    status: str,
    handoff: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    completed = sum(record.get("status") == "complete" for record in records.values())
    failed = sum(record.get("status") != "complete" for record in records.values())
    return {
        "schema": SCHEMA,
        "status": status,
        "panel_sha256": sha256_bytes(panel_bytes),
        "task_digest": sha256_bytes(canonical_json(panel)),
        "task_count": len(panel),
        "requested_concurrency": requested_concurrency,
        "effective_concurrency": min(requested_concurrency, max(1, len(panel))),
        "panel_started_unix": started,
        "panel_finished_unix": finished,
        "completed_count": completed,
        "failed_count": failed,
        "records": {task_id: record.get("status") for task_id, record in sorted(records.items())},
        "handoff": dict(handoff) if handoff is not None else None,
    }


def _write_records(
    output: Path,
    *,
    panel_bytes: bytes,
    panel: Mapping[str, Any],
    started: float,
    teacher_tasks_finished_unix: float | None,
    records: Mapping[str, Any],
    args: argparse.Namespace,
) -> Path:
    path = output / "records.json"
    payload = {
        "schema": SCHEMA,
        "panel_sha256": sha256_bytes(panel_bytes),
        "task_digest": sha256_bytes(canonical_json(panel)),
        "task_count": len(panel),
        "requested_concurrency": int(args.concurrency),
        "effective_concurrency": min(int(args.concurrency), max(1, len(panel))),
        "panel_started_unix": started,
        "teacher_tasks_finished_unix": teacher_tasks_finished_unix,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "tasks": {task_id: records[task_id] for task_id in sorted(records)},
    }
    _atomic_json(path, payload)
    return path


def _require_complete_teacher_results(  # noqa: PLR0912
    output: Path,
    panel: Mapping[str, Any],
    records: Mapping[str, Any],
) -> dict[str, str]:
    """Return pseudocode only when every result passes all promotion gates."""

    pseudocode: dict[str, str] = {}
    failures: list[str] = []
    for task_id in sorted(panel):
        result = records[task_id].get("result") or {}
        if result.get("status") != "complete":
            failures.append(f"{task_id}: status={result.get('status')!r}")
            continue
        if result.get("partial_teacher_artifact") is not None:
            failures.append(f"{task_id}: partial teacher artifact is present")
        stage = result.get("stage")
        stage_failure = teacher._stage_failure(stage)
        if stage_failure is not None:
            failures.append(f"{task_id}: {stage_failure}")
        audit = result.get("protocol_audit") or {}
        if audit.get("protocol_clean") is not True:
            failures.append(f"{task_id}: protocol audit not clean")
        if result.get("protected_fixture_mutations"):
            failures.append(f"{task_id}: protected fixture mutation")
        artifact = result.get("teacher_artifact") or {}
        if artifact.get("validated") is not True:
            failures.append(f"{task_id}: teacher artifact is not validated")
            continue
        artifact_path = Path(str(artifact.get("path") or ""))
        expected_path = (output / task_id / "workspace" / "pseudocode.txt").resolve()
        try:
            artifact_path_resolved = artifact_path.resolve()
        except OSError:
            artifact_path_resolved = Path("/")
        if artifact_path_resolved != expected_path or not artifact_path.is_file() or artifact_path.is_symlink():
            failures.append(f"{task_id}: pseudocode artifact path is not the task workspace")
            continue
        try:
            text = artifact_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            failures.append(f"{task_id}: pseudocode read failed: {type(exc).__name__}")
            continue
        try:
            teacher.validate_pseudocode_text(text)
        except HandoffError as exc:
            failures.append(f"{task_id}: pseudocode validation failed: {exc}")
            continue
        if sha256_bytes(text.encode("utf-8")) != artifact.get("sha256"):
            failures.append(f"{task_id}: pseudocode artifact hash differs")
            continue
        pseudocode[task_id] = text
    if failures:
        raise HandoffError("teacher panel cannot be promoted: " + "; ".join(failures))
    return pseudocode


def _provenance(output: Path, records: Mapping[str, Any], records_path: Path) -> dict[str, Any]:
    prompt_hashes: dict[str, str] = {}
    config_hashes: dict[str, str] = {}
    helper_hashes: list[str] = []
    for task_id in sorted(records):
        result = records[task_id]["result"]
        settings_path = output / task_id / "settings.json"
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        prompt_hashes[task_id] = settings["prompt_sha256"]
        config_hashes[task_id] = (result.get("runtime_hashes") or {}).get("rlm_config_sha256")
        journal = output / task_id / "workspace" / "rlm_calls.jsonl"
        if journal.is_file() and not journal.is_symlink():
            helper_hashes.append(sha256_bytes(journal.read_bytes()))
    if any(not isinstance(value, str) or len(value) != 64 for value in config_hashes.values()):
        raise HandoffError("one or more teacher RLM config hashes are missing")
    return {
        "prompt_sha256": sha256_bytes(canonical_json(prompt_hashes)),
        "rlm_config_sha256": sha256_bytes(canonical_json(config_hashes)),
        "helper_journal_sha256": sorted(helper_hashes),
        "teacher_records_sha256": sha256_bytes(records_path.read_bytes()),
    }


def run_teacher_panel(
    panel: bytes | str | Path | Mapping[str, Any],
    args: argparse.Namespace,
    *,
    protocol=None,
) -> dict[str, Any]:
    """Run all tasks and optionally publish one validated common handoff."""

    panel_bytes = _panel_bytes(panel)
    checked = _load_panel(panel_bytes)
    args = _normalize_panel_args(args)
    teacher._validate_runtime_policy(args)
    if protocol is None:
        protocol = teacher.load_protocol(args.runtime)
    output = Path(args.output)
    if output.exists() and output.is_symlink():
        raise HandoffError(f"panel output is symlinked: {output}")
    if output.exists():
        if not output.is_dir():
            raise HandoffError(f"panel output is not a directory: {output}")
        if any(output.iterdir()):
            raise HandoffError(f"panel output already contains artifacts: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "records").mkdir()
    task_ids = sorted(checked)
    started = time.time()
    records: dict[str, dict[str, Any]] = {}
    _atomic_json(
        output / "panel_state.json",
        _state(
            panel_bytes=panel_bytes,
            panel=checked,
            started=started,
            finished=None,
            records=records,
            requested_concurrency=int(args.concurrency),
            status="running",
        ),
    )
    _write_records(
        output,
        panel_bytes=panel_bytes,
        panel=checked,
        started=started,
        teacher_tasks_finished_unix=None,
        records=records,
        args=args,
    )

    def run_one(task_id: str) -> dict[str, Any]:
        task_started = time.time()
        try:
            return teacher.run_teacher_task(task_id, checked[task_id], args, protocol=protocol)
        except BaseException as exc:  # Preserve a per-task failure receipt.
            return _failure_result(task_id, output, task_started, exc)

    with ThreadPoolExecutor(max_workers=min(int(args.concurrency), max(1, len(task_ids)))) as executor:
        futures = {executor.submit(run_one, task_id): task_id for task_id in task_ids}
        for future in as_completed(futures):
            task_id = futures[future]
            result = future.result()
            records[task_id] = _publish_task_record(output, task_id, result)
            _write_records(
                output,
                panel_bytes=panel_bytes,
                panel=checked,
                started=started,
                teacher_tasks_finished_unix=None,
                records=records,
                args=args,
            )
            _atomic_json(
                output / "panel_state.json",
                _state(
                    panel_bytes=panel_bytes,
                    panel=checked,
                    started=started,
                    finished=None,
                    records=records,
                    requested_concurrency=int(args.concurrency),
                    status="running",
                ),
            )

    teacher_tasks_finished = time.time()
    records_path = _write_records(
        output,
        panel_bytes=panel_bytes,
        panel=checked,
        started=started,
        teacher_tasks_finished_unix=teacher_tasks_finished,
        records=records,
        args=args,
    )
    handoff_info: dict[str, Any] | None = None
    provenance_info: dict[str, Any] | None = None
    status = "failed"
    error: str | None = None
    try:
        pseudocode = _require_complete_teacher_results(output, checked, records)
        provenance = _provenance(output, records, records_path)
        provenance_info = provenance
        payload = build_handoff(
            panel_bytes,
            pseudocode,
            teacher_model_family=str(args.model_family),
            teacher_model_id=str(args.model_id),
            teacher_endpoint=str(args.base_url),
            seed=int(args.seed),
            prompt_sha256=provenance["prompt_sha256"],
            rlm_config_sha256=provenance["rlm_config_sha256"],
            helper_journal_sha256=provenance["helper_journal_sha256"],
            teacher_records_sha256=provenance["teacher_records_sha256"],
            query_inputs_visible_to_teacher=True,
        )
        handoff_path = output / "handoff.json"
        handoff_sha256 = write_handoff(handoff_path, payload)
        handoff_info = {
            "path": str(handoff_path),
            "sha256": handoff_sha256,
            "coverage": payload["coverage"],
            "teacher_records_sha256": provenance["teacher_records_sha256"],
            "prompt_sha256": provenance["prompt_sha256"],
            "rlm_config_sha256": provenance["rlm_config_sha256"],
            "helper_journal_sha256": provenance["helper_journal_sha256"],
        }
        status = "complete"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    handoff_frozen = time.time()
    panel_finished = time.time()

    final = {
        "schema": SCHEMA,
        "status": status,
        "error": error,
        "panel_sha256": sha256_bytes(panel_bytes),
        "task_digest": sha256_bytes(canonical_json(checked)),
        "task_count": len(checked),
        "requested_concurrency": int(args.concurrency),
        "effective_concurrency": min(int(args.concurrency), max(1, len(checked))),
        "panel_started_unix": started,
        "teacher_tasks_finished_unix": teacher_tasks_finished,
        "handoff_frozen_unix": handoff_frozen,
        "panel_finished_unix": panel_finished,
        "records_path": str(records_path),
        "handoff": handoff_info,
        "provenance": provenance_info,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "runtime_gates": {
            "all_tasks_natural_and_protocol_clean": status == "complete",
            "common_handoff_validated": status == "complete",
            "starts_model_server": False,
            "official_score_claimed": False,
        },
    }
    _atomic_json(output / "panel_result.json", final)
    _atomic_json(
        output / "panel_state.json",
        _state(
            panel_bytes=panel_bytes,
            panel=checked,
            started=started,
            finished=panel_finished,
            records=records,
            requested_concurrency=int(args.concurrency),
            status=status,
            handoff=handoff_info,
        ),
    )
    return final


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-family")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--opencode-bin", default="/opt/opencode")
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    parser.add_argument(
        "--sandbox-network-mode",
        choices=("isolated", "landlock", "proot", "host"),
        default="isolated",
    )
    parser.add_argument("--landlock-rlm-bridge", action="store_true")
    parser.add_argument("--no-opencode-sandbox", dest="opencode_sandbox", action="store_false")
    parser.set_defaults(opencode_sandbox=True)
    parser.add_argument("--proot-bin", default="/usr/bin/proot")
    parser.add_argument("--proot-lib-dir")
    parser.add_argument("--proot-allow-bash", action="store_true")
    parser.add_argument("--proot-native-tools-verified", action="store_true")
    parser.add_argument("--sandbox-python-bin")
    parser.add_argument("--sandbox-python-prefix")
    parser.add_argument("--board-encoding", default="digits")
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--variant", default="xhigh")
    parser.add_argument("--context-size", type=int, default=teacher.CONTEXT_SIZE)
    parser.add_argument("--output-limit", type=int, default=teacher.OUTPUT_LIMIT)
    return parser


def main() -> None:
    args = _parser().parse_args()
    result = run_teacher_panel(args.challenges, args)
    print(json.dumps(_json_safe(result), sort_keys=True))
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
