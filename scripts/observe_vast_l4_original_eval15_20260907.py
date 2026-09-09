#!/usr/bin/env python3
"""Archive and host-score the frozen Vast L4 original OpenCode eval run."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

from observe_opencode_eval15_pair import read
from watch_vast_l4fix4_dashboard import _token_usage


ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "eval_out/vast_l4_original_eval15_20260907"
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs/vast_l4_original_eval15_20260907")
REMOTE_ROOT = "/workspace/arc-l4-original-eval15-v5-20260907"
SSH = [
    "ssh", "-i", "/home/jcole75/.ssh/vast_ai_ed25519", "-p", "40124",
    "-oBatchMode=yes", "-oConnectTimeout=10",
]


def _score(record: dict, solutions: dict) -> tuple[float | None, float | None, bool | None, bool | None]:
    task_id = str(record.get("task_id"))
    index = int(record.get("test_index", -1))
    expected_rows = solutions.get(task_id) or []
    if index < 0 or index >= len(expected_rows):
        return None, None, None, None
    expected = expected_rows[index]
    first = record.get("attempt_1")
    second = record.get("attempt_2")
    first_ok = first == expected
    second_ok = second == expected
    return float(first_ok), float(first_ok or second_ok), first_ok, (first_ok or second_ok)


def _state(archive: Path) -> tuple[str, dict]:
    public_started = any(
        (archive / marker).exists()
        for marker in ("PUBLIC_STARTED_UNIX", "PUBLIC_SERVER_READY.json", "PUBLIC_CLOCK.json", "COMPLETED")
    )
    if (archive / "ERROR.json").exists():
        detail = read(archive / "ERROR.json") or {}
        if not public_started:
            detail.setdefault("phase", "runtime canary; no public evaluation attempted")
            return "preflight_failed", detail
        return "failed", detail
    if (archive / "COMPLETED").exists():
        return "complete", read(archive / "PUBLIC_CLOCK.json") or {}
    if (archive / "PUBLIC_SERVER_READY.json").exists():
        return "running", read(archive / "PUBLIC_SERVER_READY.json") or {}
    if (archive / "CANARY_PASSED").exists():
        detail = read(archive / "CANARY_GATE.json") or {}
        detail.setdefault("phase", "public server startup")
        return "public_starting", detail
    if (archive / "MATRIX_GATE_PASSED").exists():
        detail = read(archive / "MATRIX_GATE.json") or {}
        detail.setdefault("phase", "training-only runtime canary")
        return "starting", detail
    if (archive / "WAITING_FOR_MATRIX").exists():
        return "queued", {}
    if (archive / "TERMINAL").exists() and not public_started:
        return "preflight_failed", {"phase": "runtime canary; no public evaluation attempted"}
    return "queued", {}


def snapshot() -> bool:
    tasks = read(CONTROL / "bundle/challenges.json") or {}
    solutions = read(ROOT / "data/arc-agi-2_evaluation_solutions.json") or {}
    state, state_detail = _state(ARCHIVE)
    records_payload = read(ARCHIVE / "public/pilot/records.json") or {}
    records = records_payload.get("records", []) if isinstance(records_payload, dict) else []
    by_query = {
        (str(row.get("task_id")), int(row.get("test_index", -1))): row
        for row in records if isinstance(row, dict) and "task_id" in row
    }
    query_rows = []
    task_rows = []
    for task_id, task in tasks.items():
        expected_count = len(task.get("test", []))
        task_records = [
            row for (row_task, _index), row in by_query.items()
            if row_task == str(task_id)
        ]
        task_records.sort(key=lambda row: int(row.get("test_index", -1)))
        records_by_index = {
            int(row.get("test_index", -1)): row
            for row in task_records
            if isinstance(row.get("test_index"), int) or str(row.get("test_index", "")).isdigit()
        }
        query_details = []
        for index, _query in enumerate(task.get("test", [])):
            record = by_query.get((str(task_id), index))
            top1, top2, pass1, pass2 = _score(record or {}, solutions) if record else (None, None, None, None)
            tokens = _token_usage(record or {})
            query_detail = {
                "arm": "original_digits", "task_id": task_id, "test_index": index,
                "status": "complete" if record else state, "pass": pass2,
                "pass_top1": pass1, "pass_top2": pass2, "top1": top1, "top2": top2,
                "training_ok_final": (record or {}).get("training_ok_final"),
                "solver_source_final": bool((record or {}).get("solver_source_final")),
                "seconds": (record or {}).get("seconds"),
                "tokens": tokens,
                "error": (record or {}).get("error"),
                "prompt": (record or {}).get("prompt"),
                "reasoning": (record or {}).get("reasoning"),
                "stages": (record or {}).get("stages", []),
                "record": record,
            }
            query_rows.append(query_detail)
            query_details.append(query_detail)

        complete = expected_count > 0 and all(index in records_by_index for index in range(expected_count))
        complete_records = [records_by_index[index] for index in range(expected_count) if index in records_by_index]
        scored_queries = [
            query for query in query_details
            if query["top1"] is not None and query["top2"] is not None
        ]
        task_top1 = (
            sum(float(query["top1"] or 0) for query in scored_queries) / len(scored_queries)
            if complete and len(scored_queries) == expected_count and expected_count else None
        )
        task_top2 = (
            sum(float(query["top2"] or 0) for query in scored_queries) / len(scored_queries)
            if complete and len(scored_queries) == expected_count and expected_count else None
        )
        first = complete_records[0] if complete_records else (task_records[0] if task_records else {})
        training_values = [row.get("training_ok_final") for row in complete_records]
        training_ok = (
            all(training_values)
            if training_values and all(value is not None for value in training_values)
            else None
        )
        source_delivered = any(bool(row.get("solver_source_final")) for row in complete_records)
        task_seconds = sum(float(row.get("seconds") or 0) for row in complete_records) if complete_records else None
        task_row = {
            "arm": "original_digits", "task_id": task_id,
            "status": "complete" if complete else state,
            "phase": "complete" if complete else state,
            "pass": (bool(task_top2 == 1.0) if task_top2 is not None else None),
            "training_ok": training_ok,
            "training_ok_final": training_ok,
            "solver_source_final": source_delivered,
            "top1": task_top1, "top2": task_top2,
            "top1_points": task_top1, "top2_points": task_top2,
            "seconds": task_seconds,
            "tokens": _token_usage(first),
            "error": next((row.get("error") for row in complete_records if row.get("error")), None),
            "prompt": first.get("prompt"),
            "reasoning": first.get("reasoning"),
            "stages": first.get("stages", []),
            "record": first,
            "queries": query_details,
        }
        task_rows.append(task_row)

    completed = [row for row in task_rows if row["status"] == "complete"]
    public_started = any(
        (ARCHIVE / marker).exists()
        for marker in ("PUBLIC_STARTED_UNIX", "PUBLIC_SERVER_READY.json", "PUBLIC_CLOCK.json", "COMPLETED")
    )
    scored = [row for row in completed if public_started and row["top1"] is not None]
    top1_points = sum(float(row["top1"] or 0) for row in scored)
    top2_points = sum(float(row["top2"] or 0) for row in scored)
    # A task has one native generation record even when it contains multiple
    # test queries.  Count only completed task groups in the token cards.
    tokens = {key: sum(_token_usage(row.get("record") or {})[key] for row in completed)
              for key in ("prompt", "completion", "total")}
    public_clock = read(ARCHIVE / "PUBLIC_CLOCK.json") or {}
    if not public_clock and (ARCHIVE / "PUBLIC_STARTED_UNIX").exists():
        started = float((ARCHIVE / "PUBLIC_STARTED_UNIX").read_text())
        public_clock = {
            "started_unix": started,
            "finished_unix": time.time(),
            "startup_inclusive_seconds": time.time() - started,
            "budget_seconds": 1380,
        }
    startup = read(ARCHIVE / "PUBLIC_SERVER_READY.json") or {}
    stages = [stage for row in records if isinstance(row, dict) for stage in row.get("stages", [])]
    arm = {
        "name": "original_digits", "status": state, "complete": len(completed),
        "task_count": len(tasks), "query_count": sum(len(task.get("test", [])) for task in tasks.values()),
        # These are task-macro points (one fractional point per task), which
        # is the unit used by the L4 dashboard.  Keep numeric zero while the
        # training-only canary is active because the frontend formats top2.
        "top1": top1_points, "top2": top2_points,
        "official_top1": top1_points / len(tasks) if public_started and tasks else None,
        "official_top2": top2_points / len(tasks) if public_started and tasks else None,
        "clock": public_clock, "tokens": tokens,
        "tokens_per_completed_item": tokens["total"] / len(completed) if completed else None,
        "server_startup_seconds": startup.get("startup_inclusive_seconds"),
        "training_passes": sum(row.get("training_ok") is True for row in completed),
        "source_delivered": sum(bool(row.get("solver_source_final")) for row in completed),
        "length_limited_stages": sum((stage.get("model_result") or {}).get("finish_reason") == "length"
                                      for row in completed for stage in row.get("stages", [])),
        "token_usage_incomplete": sum(bool((stage.get("model_result") or {}).get("usage_incomplete"))
                                       for row in completed for stage in row.get("stages", [])),
        "points_per_startup_inclusive_hour": (
            top2_points * 3600 / public_clock["startup_inclusive_seconds"]
            if public_clock.get("startup_inclusive_seconds") else None
        ),
        "provenance": "Vast 4xL4 Qwen3.8-27B NVFP4 vLLM compiled TP4/MTP2; reserved-delivery original OpenCode; random public-eval15, 23 queries; host-only official scoring.",
    }
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(), "status": state,
        "phase": state_detail.get("phase") if isinstance(state_detail, dict) else None,
        "run": "l4original", "arms": [arm], "rows": task_rows, "concurrency": 15,
        "error": state_detail.get("error") if isinstance(state_detail, dict) else None,
        "provenance": arm["provenance"], "public_task_ids": list(tasks),
    }
    target = CONTROL / "LIVE_STATUS.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(target)
    return (ARCHIVE / "TERMINAL").exists()


def main() -> None:
    if not Path("/media/jcole75/8T").is_mount():
        raise RuntimeError("8T archive mount is unavailable")
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 10800
    while time.monotonic() < deadline:
        subprocess.run([
            "rsync", "-az", "--timeout=30", "-e", " ".join(SSH),
            "--exclude=bundle/", f"root@162.210.22.189:{REMOTE_ROOT}/",
            str(ARCHIVE) + "/",
        ], check=True, timeout=60)
        if snapshot():
            return
        time.sleep(30)
    raise TimeoutError("observer expired without terminal receipt")


if __name__ == "__main__":
    main()
