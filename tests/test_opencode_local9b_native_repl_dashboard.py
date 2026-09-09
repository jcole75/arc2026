from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "encoding_dashboard_local9b_native_repl",
    Path(__file__).parents[1] / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


NATIVE_ID = "opencode_local9b_native_repl_smoke_20260908"
CONTROL_ID = "opencode_local9b_native_repl_control_20260908"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _fixture(tmp_path: Path, *, started: bool = False, terminal: bool = False):
    archive = tmp_path / "native"
    control = tmp_path / "control"
    task_ids = ["task-a", "task-b"]
    common = {
        "source": "ARC-AGI-2 public training",
        "task_ids": task_ids,
        "challenge_sha256": "training-challenge-sha",
        "query_labels_provided": False,
        "concurrency": 2,
    }
    _write(archive / "PLAN.json", {**common, "run_id": NATIVE_ID})
    _write(control / "PLAN.json", {**common, "run_id": CONTROL_ID})
    _write(
        archive / "SERVER_PLAN.json",
        {"model_quantization": "Q4_K_M", "parallel_slots": 2},
    )
    if started:
        _write(archive / "STARTED.json", {"unix": 100.0, "controller_pid": 0})
        _write(archive / "SERVER_READY.json", {"unix": 101.0, "server_pid": 0})
    record = {
        "task_id": "task-a",
        "test_index": 0,
        "source_written": True,
        "training_verified": True,
        "training_ok_final": True,
        "seconds": 12.5,
        "audit": {"protocol_clean": True},
        "stages": [{"name": "solver", "model_result": {"usage": {
            "input_tokens": 10,
            "output_tokens": 4,
            "total_tokens": 14,
        }}}],
    }
    if started:
        _write(archive / "pilot/records.json", {"records": [record]})
    if terminal:
        _write(archive / "TERMINAL.json", {"unix": 130.0, "status": "complete", "exit_code": 0})
    return control, archive


def _patch_paths(monkeypatch, control: Path, archive: Path) -> None:
    monkeypatch.setattr(MODULE, "LOCAL9B_NATIVE_REPL_CONTROL", control)
    monkeypatch.setattr(MODULE, "LOCAL9B_NATIVE_REPL_CONTROL_ARCHIVE", control / "runtime-archive")
    monkeypatch.setattr(MODULE, "LOCAL9B_NATIVE_REPL_ARCHIVE", archive)
    monkeypatch.setattr(MODULE, "LOCAL9B_NATIVE_REPL_RUN_ID", NATIVE_ID)
    monkeypatch.setattr(MODULE, "LOCAL9B_NATIVE_REPL_CONTROL_RUN_ID", CONTROL_ID)
    monkeypatch.setattr(MODULE, "LOCAL9B_NATIVE_REPL_DIRECT_ARCHIVE", control / "direct")
    monkeypatch.setattr(MODULE, "LOCAL9B_NATIVE_REPL_DIRECT_QUEUE", control / "direct-queue")


def test_native_repl_pair_is_hidden_until_lifecycle_marker(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path)
    _patch_paths(monkeypatch, control, archive)

    snapshot = MODULE.local9b_native_repl_snapshot()

    assert snapshot["visible"] is False
    assert snapshot["status"] == "prepared"
    assert snapshot["activation_reason"] == "waiting for explicit native dispatch/start marker"
    assert snapshot["score_available"] is False
    assert snapshot["official_top2_points"] is None


def test_native_repl_pair_projects_training_progress_and_lower_bound_usage(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path, started=True)
    _patch_paths(monkeypatch, control, archive)

    snapshot = MODULE.local9b_native_repl_snapshot()

    assert snapshot["visible"] is True
    assert snapshot["status"] == "running"
    assert snapshot["expected_tasks"] == 2
    assert snapshot["completed_tasks"] == 1
    assert snapshot["training_passed_tasks"] == 1
    assert snapshot["concurrency"] == 2
    assert snapshot["usage"]["values"]["total_tokens"] == 14
    assert snapshot["usage"]["incomplete"] is True
    completed = next(row for row in snapshot["tasks"] if row["task_id"] == "task-a")
    assert completed["tokens"]["cache_accounting_incomplete"] is True
    assert "cached_prompt_tokens" not in completed["tokens"]["values"]
    assert snapshot["arms"][0]["status"] == "running"
    assert snapshot["arms"][1]["status"] == "not_started"
    assert snapshot["official_top1_points"] is None
    assert snapshot["source"]["query_labels_used"] is False


def test_native_repl_uses_live_raw_events_for_running_row_and_tokens(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path, started=True)
    raw_path = archive / "pilot/scratch/scratch_task-b/.sandbox/opencode.raw.stdout"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(
        json.dumps({"type": "step_finish", "timestamp": 121000,
                    "part": {"id": "part-b", "tokens": {
                        "input": 20, "output": 5, "total": 25,
                    }}}) + "\n",
        encoding="utf-8",
    )
    _patch_paths(monkeypatch, control, archive)
    monkeypatch.setattr(MODULE.time, "time", lambda: 130.0)

    snapshot = MODULE.local9b_native_repl_snapshot()

    # task-a has the completed record; task-b has only live raw evidence.
    assert snapshot["completed_tasks"] == 1
    assert snapshot["live_tasks"] == 1
    running = next(row for row in snapshot["tasks"] if row["task_id"] == "task-b")
    assert running["status"] == "running"
    assert running["record_observed"] is False
    assert running["live_evidence"]["finished_step_count"] == 1
    assert running["tokens"]["values"]["total_tokens"] == 25
    assert snapshot["usage"]["values"]["total_tokens"] == 39
    assert snapshot["usage"]["incomplete"] is True
    assert snapshot["time"]["wall_seconds"] == 30.0
    assert snapshot["time"]["wall_seconds_basis"].endswith("(startup-inclusive; live)")


def test_native_repl_cached_prompt_is_explicit_and_reasoning_is_not_added(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path, started=True)
    raw_path = archive / "pilot/scratch/scratch_task-b/.sandbox/opencode.raw.stdout"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(
        json.dumps({
            "type": "step_finish",
            "timestamp": 121000,
            "part": {"id": "part-cached", "tokens": {
                "total": 25820,
                "input": 877,
                "output": 858,
                "reasoning": 123,
                "cache": {"write": 0, "read": 24085},
            }},
        }) + "\n",
        encoding="utf-8",
    )
    _patch_paths(monkeypatch, control, archive)
    monkeypatch.setattr(MODULE.time, "time", lambda: 130.0)

    snapshot = MODULE.local9b_native_repl_snapshot()
    running = next(row for row in snapshot["tasks"] if row["task_id"] == "task-b")
    values = running["tokens"]["values"]

    assert values["prompt_tokens"] == 24962  # 877 uncached + 24085 cached read
    assert values["prompt_tokens_uncached"] == 877
    assert values["cached_prompt_tokens"] == 24085
    assert values["cache_write_tokens"] == 0
    assert values["completion_tokens"] == 858
    assert values["uncached_total_tokens"] == 1735
    assert values["total_tokens"] == 25820
    assert values["reasoning_tokens"] == 123
    assert values["total_tokens"] != values["uncached_total_tokens"] + values["reasoning_tokens"]
    assert running["tokens"]["cache_accounting_incomplete"] is False


def test_native_repl_matches_record_to_raw_cache_without_double_counting(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path, started=True)
    raw_path = archive / "pilot/scratch/scratch_task-a/.sandbox/opencode.raw.stdout"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(
        json.dumps({
            "type": "step_finish",
            "timestamp": 121000,
            "part": {"id": "part-record", "tokens": {
                "total": 20,
                "input": 10,
                "output": 4,
                "reasoning": 7,
                "cache": {"read": 6, "write": 0},
            }},
        }) + "\n",
        encoding="utf-8",
    )
    _patch_paths(monkeypatch, control, archive)

    snapshot = MODULE.local9b_native_repl_snapshot()
    completed = next(row for row in snapshot["tasks"] if row["task_id"] == "task-a")
    values = completed["tokens"]["values"]

    # The record says 10+4, while the matching raw provider step includes a
    # six-token cached read.  The row uses the cache-inclusive raw totals once;
    # it does not add record and raw totals together.
    assert values["prompt_tokens"] == 16
    assert values["prompt_tokens_uncached"] == 10
    assert values["cached_prompt_tokens"] == 6
    assert values["completion_tokens"] == 4
    assert values["total_tokens"] == 20
    assert values["total_tokens"] != 14 + 20
    assert completed["tokens"]["cache_accounting_incomplete"] is False
    assert snapshot["usage"]["values"]["total_tokens"] == 20
    assert snapshot["usage"]["values"]["prompt_tokens"] == 16
    assert snapshot["usage"]["cache_accounting_incomplete"] is False


def test_native_repl_keeps_partial_raw_cache_when_record_has_extra_steps(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path, started=True)
    raw_path = archive / "pilot/scratch/scratch_task-a/.sandbox/opencode.raw.stdout"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    # The final record contains a larger task execution (including an extra
    # compaction step).  The bounded raw stream covers only a subset but still
    # gives a task-bound cached-read lower bound.
    raw_path.write_text(
        json.dumps({
            "type": "step_finish",
            "timestamp": 121000,
            "part": {"id": "part-subset", "tokens": {
                "total": 13,
                "input": 6,
                "output": 2,
                "cache": {"read": 5, "write": 0},
            }},
        }) + "\n",
        encoding="utf-8",
    )
    _patch_paths(monkeypatch, control, archive)

    snapshot = MODULE.local9b_native_repl_snapshot()
    completed = next(row for row in snapshot["tasks"] if row["task_id"] == "task-a")
    values = completed["tokens"]["values"]

    assert values["prompt_tokens_uncached"] == 10
    assert values["completion_tokens"] == 4
    assert values["cached_prompt_tokens"] == 5
    assert values["prompt_tokens"] == 15
    assert values["total_tokens"] == 19
    assert completed["tokens"]["cache_accounting_incomplete"] is True
    assert "lower bound" in completed["tokens"]["basis"]


def test_native_repl_terminal_clock_and_invalid_setup_are_truthful(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path, started=True, terminal=True)
    _patch_paths(monkeypatch, control, archive)

    snapshot = MODULE.local9b_native_repl_snapshot()
    assert snapshot["status"] == "terminal_incomplete"
    assert snapshot["time"]["wall_seconds"] == 30.0
    assert snapshot["time"]["wall_seconds_basis"] == (
        "terminal unix minus STARTED unix (startup-inclusive)"
    )

    _write(archive / "KNOWN_INTEGRATION_INVALID.json", {
        "reason": "bwrap loopback setup failed",
        "status": "invalid_setup",
    })
    invalid = MODULE.local9b_native_repl_snapshot()
    assert invalid["visible"] is False
    assert invalid["status"] == "invalid_setup"
    assert "KNOWN_INTEGRATION_INVALID" in invalid["activation_reason"]


def test_direct_prompt_arm_requires_matching_dispatch_and_projects_queue(monkeypatch, tmp_path):
    control, archive = _fixture(tmp_path, started=True)
    direct = control / "direct"
    queue = control / "direct-queue"
    direct_id = MODULE.LOCAL9B_NATIVE_REPL_DIRECT_RUN_ID
    direct_plan = {
        "run_id": direct_id,
        "source": "ARC-AGI-2 public training",
        "task_ids": ["task-a", "task-b"],
        "challenge_sha256": "training-challenge-sha",
        "query_labels_provided": False,
    }
    _write(direct / "PLAN.json", direct_plan)
    _write(direct / "SERVER_PLAN.json", {"parallel_slots": 2})
    plan_sha = hashlib.sha256((direct / "PLAN.json").read_bytes()).hexdigest()
    pair_plan = {
        "schema": "local9b-native-repl-pair-v1",
        "arms": [{"root": str(direct), "plan_sha256": plan_sha}],
    }
    _write(queue / "PAIR_PLAN.json", pair_plan)
    pair_sha = hashlib.sha256((queue / "PAIR_PLAN.json").read_bytes()).hexdigest()
    _write(queue / "DISPATCH.json", {
        "pid": 1049606,
        "status": "queue_controller_dispatched",
        "predecessor": MODULE.LOCAL9B_NATIVE_REPL_PAIR_RUN_ID,
        "pair_plan_sha256": pair_sha,
    })
    _write(queue / "STATUS.json", {
        "status": "queued",
        "waiting_for": "native-pair-terminal",
        "unix": 123.0,
    })
    _patch_paths(monkeypatch, control, archive)

    snapshot = MODULE.local9b_native_repl_snapshot()
    direct_arm = snapshot["direct_arm"]

    assert snapshot["visible"] is True
    assert snapshot["status"] == "running"
    assert direct_arm["visible"] is True
    assert direct_arm["status"] == "queued"
    assert direct_arm["dispatch_valid"] is True
    assert direct_arm["completed_tasks"] == 0
    assert direct_arm["queue_waiting_for"] == "native-pair-terminal"
    assert direct_arm["source"]["prompt_factor"] == "--rlm-native-repl-prompt direct"
    assert snapshot["official_top2_points"] is None


def test_native_repl_card_and_route_are_present():
    root = Path(__file__).parents[1]
    html = (root / "dashboard/opencode-encodings.html").read_text(encoding="utf-8")
    server = (root / "scripts/serve_opencode_encoding_dashboard.py").read_text(
        encoding="utf-8"
    )
    assert 'id="local9b-native-repl-section" hidden' in html
    assert 'id="local9b-native-repl-nav"' in html
    assert "/api/local9b-native-repl" in html
    assert "/api/local9b-native-repl" in server
    assert "native persistent REPL" in html
    assert "direct-prompt" in html
    assert "no public-evaluation accuracy" in html.lower()
