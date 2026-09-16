from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "dashboard_local_research_status_test_module",
    Path(__file__).parents[1] / "scripts/dashboard_local_research_status.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def _setup(
    monkeypatch,
    tmp_path: Path,
    *,
    unit: dict[str, str],
    adapter_unit: dict[str, str] | None = None,
    grid_unit: dict[str, str] | None = None,
    plan: bool = True,
    status: dict | None = None,
    started: bool = False,
    failure: dict | None = None,
    result: dict | None = None,
    journal: str = "",
    adapter_queue: bool = False,
    adapter_status: dict | None = None,
    grid_prepared: bool = False,
    grid_queue: bool = False,
    grid_status: dict | None = None,
    grid_progress: tuple[str, dict] | None = None,
    grid_comparison: dict | None = None,
):
    archive = tmp_path / "archive"
    root = tmp_path / "root"
    canary_root = archive / "nvarc_uno_bf16_canary_20260909"
    adapter_root = archive / "nvarc_uno_adapter_smoke_20260909"
    grid_root = archive / "nvarc_uno_grid_benchmark_20260909"
    grid_prepared_root = archive / "nvarc_uno_grid_benchmark_20260909_prepared"
    if plan:
        _write(
            canary_root / "canary_plan.json",
            {
                "schema": "nvarc-uno-bf16-canary-plan-v1",
                "status": "prepared_not_launched",
                "optimization": {"optimizer_steps": 16},
            },
        )
    if status is not None:
        _write(canary_root / "STATUS.json", status)
    if started:
        _write(canary_root / "STARTED.json", {"status": "started", "pid": 1234})
    if failure is not None:
        _write(canary_root / "FAILED.json", failure)
    if result is not None:
        _write(canary_root / "canary_result.json", result)
    if adapter_queue:
        _write(archive / "nvarc_uno_adapter_smoke_20260909.QUEUED.json", {"status": "queued"})
    if adapter_status is not None:
        _write(adapter_root / "STATUS.json", adapter_status)
    if grid_prepared:
        _write(grid_prepared_root / "PLAN.json", {"status": "prepared_not_launched"})
    if grid_queue:
        _write(archive / "nvarc_uno_grid_benchmark_20260909.QUEUED.json", {"status": "queued"})
    if grid_status is not None:
        _write(grid_root / "PLAN.json", {"schema": "nvarc-uno-grid-benchmark-run-v1"})
        _write(grid_root / "STATUS.json", grid_status)
    if grid_progress is not None:
        case_name, progress = grid_progress
        _write(grid_root / case_name / "PROGRESS.json", progress)
    if grid_comparison is not None:
        _write(grid_root / "COMPARISON.json", grid_comparison)
    monkeypatch.setattr(MODULE, "ARCHIVE", archive)
    monkeypatch.setattr(MODULE, "ROOT", root)
    monkeypatch.setattr(MODULE, "UNO_BF16_ROOT", canary_root)
    monkeypatch.setattr(MODULE, "UNO_ADAPTER_ROOT", adapter_root)
    monkeypatch.setattr(
        MODULE,
        "UNO_ADAPTER_QUEUE",
        archive / "nvarc_uno_adapter_smoke_20260909.QUEUED.json",
    )
    monkeypatch.setattr(MODULE, "UNO_GRID_ROOT", grid_root)
    monkeypatch.setattr(MODULE, "UNO_GRID_PREPARED", grid_prepared_root)
    monkeypatch.setattr(
        MODULE,
        "UNO_GRID_QUEUE",
        archive / "nvarc_uno_grid_benchmark_20260909.QUEUED.json",
    )

    def fake_unit(name: str) -> dict[str, str]:
        if name == MODULE.UNO_BF16:
            return unit
        if name == MODULE.UNO_ADAPTER:
            return adapter_unit or {}
        if name == MODULE.UNO_GRID:
            return grid_unit or {}
        return {}

    def fake_command(args: list[str]) -> str:
        if args[:4] == ["journalctl", "--user", "-u", MODULE.UNO_BF16]:
            return journal
        return ""

    monkeypatch.setattr(MODULE, "_unit", fake_unit)
    monkeypatch.setattr(MODULE, "_command", fake_command)
    MODULE._cache = None
    MODULE._cached_at = 0


def _job(snapshot: dict) -> dict:
    return next(job for job in snapshot["jobs"] if job["id"] == "nvarc-uno-bf16-canary")


def _adapter_job(snapshot: dict) -> dict:
    return next(job for job in snapshot["jobs"] if job["id"] == "nvarc-uno-adapter-smoke")


def _grid_job(snapshot: dict) -> dict:
    return next(job for job in snapshot["jobs"] if job["id"] == "nvarc-uno-grid-benchmark")


def _full_snapshot() -> dict:
    """Project historical job assertions without depending on the async cache."""
    return MODULE._build_local_research_snapshot()


def _local9b_screen_fixture(monkeypatch, tmp_path, *, dispatch_hash_matches=True):
    import hashlib

    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
    )
    root = tmp_path / "opencode_local9b_judge27_screen_development15_20260909"
    config_path = root / "CONFIG.json"
    config = {
        "schema": "arc2-shadow-screen-v1",
        "model": "qwen35-9b-local-triage",
        "reference_model": "qwen38-nvfp4",
        "reference_hardware": "GH200",
        "concurrency": 4,
        "concurrency_reference": 15,
        "task_count": 3,
        "task_ids": ["a", "b", "c"],
        "runner_sha256": "runner-sha",
        "judge_role": "local_9b_judge_for_27b_solver_screen",
    }
    _write(config_path, config)
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    _write(root / "PILOT_DISPATCH.json", {
        "pid": 1234,
        "unit": MODULE.LOCAL9B_JUDGE27_UNIT,
        "config_sha256": config_sha if dispatch_hash_matches else "wrong",
        "runner_sha256": "runner-sha",
        "judge_model": "qwen35-9b-local-triage",
        "reference_model": "qwen38-nvfp4",
    })
    _write(root / "RUN_STATUS.json", {
        "status": "running",
        "task_count": 3,
        "concurrency": 4,
    })
    _write(root / "SERVER_LAUNCH.json", {
        "pid": 5678,
        "unit": MODULE.LOCAL9B_JUDGE27_SERVER_UNIT,
    })
    _write(root / "tasks/a/RECEIPT.json", {"task_id": "a", "status": "complete", "estimate": {"solve_probability": 0.4}})
    _write(root / "tasks/b/RECEIPT.json", {"task_id": "b", "status": "abstain"})
    monkeypatch.setattr(MODULE, "LOCAL9B_JUDGE27_ROOT", root)
    monkeypatch.setattr(MODULE, "LOCAL9B_JUDGE27_REASONING_ROOT", tmp_path / "no_reasoning_pilot")
    original_unit = MODULE._unit

    def fake_unit(name):
        if name == MODULE.LOCAL9B_JUDGE27_UNIT:
            return {"ActiveState": "active", "SubState": "running", "MainPID": "1234"}
        if name == MODULE.LOCAL9B_JUDGE27_SERVER_UNIT:
            return {"ActiveState": "active", "SubState": "running", "MainPID": "5678"}
        return original_unit(name)

    monkeypatch.setattr(MODULE, "_unit", fake_unit)
    monkeypatch.setattr(
        MODULE,
        "_proc_cmdline",
        lambda pid: (
            f"/usr/bin/python3 -u {root}/runner/run_arc_shadow_screen_20260909.py run "
            f"--config {config_path}"
            if pid == 1234 else ""
        ),
    )
    MODULE._cache = None
    MODULE._cached_at = 0


def _early_analysis_coder3_fixture(monkeypatch, tmp_path, *, active=True, terminal=None,
                                   summary=None, receipts=()):
    root = tmp_path / "opencode_local9b_early_analysis_coder3_20260909"
    inputs = {
        "query_labels_read": False,
        "query_grids_directly_copied": False,
        "tasks": [
            {"task_id": "a", "early_notes": "note"},
            {"task_id": "b", "early_notes": ""},
            {"task_id": "c", "early_notes": "note"},
        ],
    }
    _write(root / "INPUTS.json", inputs)
    _write(root / "SERVER_PLAN.json", {"concurrency": 2})
    _write(root / "STARTED.json", {"controller_pid": 1234})
    if active:
        _write(root / "READY.json", {"startup_seconds": 12.5})
        _write(root / "PILOT_DISPATCH.json", {
            "pid": 2345,
            "argv": ["/usr/bin/python3", str(root / "run_pilot.py"), "--run"],
        })
    if summary is not None:
        _write(root / "SUMMARY.json", summary)
    if terminal is not None:
        _write(root / "TERMINAL.json", terminal)
    for receipt in receipts:
        _write(root / "cases" / receipt["case_id"] / "RECEIPT.json", receipt)
    monkeypatch.setattr(MODULE, "LOCAL9B_EARLY_ANALYSIS_CODER3_ROOT", root)

    def fake_unit(name):
        if name == MODULE.LOCAL9B_EARLY_ANALYSIS_CODER3_UNIT:
            return {"ActiveState": "active" if active else "inactive",
                    "SubState": "running" if active else "dead",
                    "MainPID": "1234" if active else "0"}
        return {}

    monkeypatch.setattr(MODULE, "_unit", fake_unit)
    monkeypatch.setattr(
        MODULE,
        "_proc_cmdline",
        lambda pid: f"/usr/bin/python3 -u {root}/run_pilot.py --run" if pid == 2345 else "",
    )


def test_local9b_early_analysis_coder3_loading_and_running_receipts(monkeypatch, tmp_path):
    _early_analysis_coder3_fixture(monkeypatch, tmp_path, active=True, receipts=(
        {"case_id": "a_train_only", "task_id": "a", "arm": "train_only",
         "status": "completed", "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
        {"case_id": "a_train_plus_early_notes", "task_id": "a", "arm": "train_plus_early_notes",
         "status": "running"},
    ))

    job = MODULE._local9b_early_analysis_coder3_job()

    assert job["status"] == "running"
    assert job["phase"].startswith("Running five-case")
    assert job["expected_generation_cases"] == 5
    assert job["completed_generation_cases"] == 1
    assert job["pending_generation_cases"] == 4
    assert job["tokens"]["total"] == 15
    assert job["client_binding"] is True
    assert job["query_labels_read"] is False
    assert job["official_score_available"] is False
    assert job["arc_score"] is None
    assert "2/3 tasks providing early notes" in job["provenance"]

    (tmp_path / "opencode_local9b_early_analysis_coder3_20260909/READY.json").unlink()
    loading = MODULE._local9b_early_analysis_coder3_job()
    assert loading["status"] == "running"
    assert loading["phase"].startswith("Loading local Qwen3.5-9B")


def test_local9b_early_analysis_coder3_complete_is_training_only(monkeypatch, tmp_path):
    receipts = tuple(
        {
            "case_id": f"{task}_{arm}",
            "task_id": task,
            "arm": arm,
            "status": "completed" if arm == "train_only" else "budget_censored",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        for task, arm in (
            ("a", "train_only"), ("a", "train_plus_early_notes"),
            ("b", "train_only"), ("c", "train_only"), ("c", "train_plus_early_notes"),
        )
    )
    receipts = receipts + ({
        "case_id": "b_train_plus_early_notes", "task_id": "b",
        "arm": "train_plus_early_notes", "status": "notes_unavailable",
        "abstain": True, "request_made": False,
    },)
    _early_analysis_coder3_fixture(
        monkeypatch,
        tmp_path,
        active=False,
        summary={"status": "complete", "request_count": 5, "finished_unix": 1000},
        terminal={"status": "complete", "unix": 1001},
        receipts=receipts,
    )

    job = MODULE._local9b_early_analysis_coder3_job()

    assert job["status"] == "complete"
    assert job["completed_generation_cases"] == 5
    assert job["expected_generation_cases"] == 5
    assert job["notes_unavailable_count"] == 1
    assert job["tokens"]["total"] == 75
    assert job["finished_unix"] == 1000
    assert job["arc_score"] is None
    assert "no official ARC score" in job["detail"]

    # The real finite runner calls its summary incomplete when some responses
    # hit their token budget, even though all five calls and cleanup finished.
    root = tmp_path / "opencode_local9b_early_analysis_coder3_20260909"
    (root / "SUMMARY.json").write_text(json.dumps({
        "status": "incomplete", "request_count": 5, "finished_unix": 1000,
    }))
    censored_job = MODULE._local9b_early_analysis_coder3_job()
    assert censored_job["status"] == "complete"
    assert "2 budget-censored responses" in censored_job["phase"]


def _early_analysis_recheck_case(tmp_path, *, mismatch=False):
    root = tmp_path / "opencode_local9b_early_analysis_coder3_20260909"
    source = root / "cases/a_train_only/extracted_transform.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("def transform(grid):\n    return grid\n", encoding="utf-8")
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    receipt = {
        "case_id": "a_train_only",
        "task_id": "a",
        "arm": "train_only",
        "status": "completed",
        "training_only": True,
        "source_sha256": source_sha256,
        "training_check_status": "failed",
        "training_exact": False,
        "training_mean_cell_score": 0.0,
        "training_execution_error": "RuntimeError: bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted",
    }
    receipt_path = source.parent / "RECEIPT.json"
    _write(receipt_path, receipt)
    receipt_sha256 = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    inputs_path = root / "INPUTS.json"
    inputs_sha256 = hashlib.sha256(inputs_path.read_bytes()).hexdigest()
    checker = root / "runtime/run_arc_pseudocode_compiled.py"
    checker.parent.mkdir(parents=True, exist_ok=True)
    checker.write_text("# frozen checker fixture\n", encoding="utf-8")
    checker_sha256 = hashlib.sha256(checker.read_bytes()).hexdigest()
    _write(root / "PLAN.json", {"compiled_helper_sha256": checker_sha256})
    _write(
        source.parent / "HOST_TRAINING_RECHECK.json",
        {
            "schema": "arc-training-host-recheck-v1",
            "status": "checked",
            "source_sha256": source_sha256,
            "original_receipt_sha256": receipt_sha256,
            "inputs_sha256": "wrong" if mismatch else inputs_sha256,
            "checker_sha256": checker_sha256,
            "result": {
                "exact": False,
                "mean_cell_score": 0.75,
                "pairs": [],
                "execution_error": None,
            },
        },
    )
    return root


def test_local9b_training_recheck_overrides_checker_failure_only_when_frozen_hashes_match(
    monkeypatch, tmp_path
):
    _early_analysis_coder3_fixture(monkeypatch, tmp_path, active=False)
    _early_analysis_recheck_case(tmp_path)

    job = MODULE._local9b_early_analysis_coder3_job()
    case = job["cases"][0]

    assert job["completed_generation_cases"] == 1
    assert case["training_check_status"] == "checked"
    assert case["training_exact"] is False
    assert case["training_semantic_status"] == "not_exact"
    assert case["training_mean_cell_score"] == 0.75
    assert case["training_execution_error"] is None
    assert case["training_recheck_status"] == "checked"
    assert case["training_recheck_valid"] is True


def test_local9b_training_recheck_mismatch_keeps_execution_error_unknown_semantics(
    monkeypatch, tmp_path
):
    _early_analysis_coder3_fixture(monkeypatch, tmp_path, active=False)
    _early_analysis_recheck_case(tmp_path, mismatch=True)

    job = MODULE._local9b_early_analysis_coder3_job()
    case = job["cases"][0]

    assert job["completed_generation_cases"] == 1
    assert case["training_check_status"] == "execution_error"
    assert case["training_exact"] is None
    assert case["training_semantic_status"] == "unknown_due_to_execution_error"
    assert "RTM_NEWADDR" in case["training_execution_error"]
    assert case["training_recheck_status"] == "invalid"
    assert case["training_recheck_valid"] is False
    assert "inputs_sha256 mismatch" in case["training_recheck_reason"]
    assert "RTM_NEWADDR" in job["detail"]


def test_local9b_judge27_pilot_projects_receipts_and_binding_without_score(monkeypatch, tmp_path):
    _local9b_screen_fixture(monkeypatch, tmp_path)

    job = next(
        job for job in _full_snapshot()["jobs"]
        if job["id"] == "local9b-judge27-screen"
    )

    assert job["status"] == "running"
    assert job["receipt_count"] == 2
    assert job["complete_count"] == 1
    assert job["abstain_count"] == 1
    assert job["pending_count"] == 1
    assert job["client_pid_live"] is True
    assert job["client_dispatch_binding"] is True
    assert job["server_process_active"] is True
    assert job["confidence_is_score"] is False
    assert job["official_score_available"] is False
    assert job["predicted_score"] is None
    assert job["arc_score"] is None
    assert "confidence estimates only" in job["detail"]


def test_local9b_judge27_pilot_does_not_claim_running_on_bad_dispatch_hash(monkeypatch, tmp_path):
    _local9b_screen_fixture(monkeypatch, tmp_path, dispatch_hash_matches=False)

    job = next(
        job for job in _full_snapshot()["jobs"]
        if job["id"] == "local9b-judge27-screen"
    )

    assert job["status"] == "inactive_without_terminal_receipt"
    assert job["client_pid_live"] is True
    assert job["client_dispatch_binding"] is False


def test_local_research_snapshot_serves_fast_cards_then_refreshes_history(monkeypatch, tmp_path):
    _local9b_screen_fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(
        MODULE,
        "_vast_first_candidate_job",
        lambda: {"id": "vast-current", "status": "running"},
    )
    monkeypatch.setattr(
        MODULE,
        "_kaggle_first_candidate_job",
        lambda: {"id": "kaggle-current", "status": "queued"},
    )

    real_refresh = MODULE._refresh_local_research_snapshot
    # Keep the public fast-path assertion deterministic: the production API
    # starts this refresh in a daemon thread, so make that first thread a no-op
    # and invoke the real refresh explicitly below.
    monkeypatch.setattr(MODULE, "_refresh_local_research_snapshot", lambda: None)
    fast = MODULE.local_research_snapshot()

    assert fast["historical_refresh_pending"] is True
    assert all(job["id"] != "local9b-judge27-screen" for job in fast["jobs"])
    assert {job["id"] for job in fast["jobs"]} == {"vast-current", "kaggle-current"}

    MODULE._refreshing = False
    monkeypatch.setattr(MODULE, "_refresh_local_research_snapshot", real_refresh)
    real_refresh()
    refreshed = MODULE._cache

    assert refreshed is not None
    assert refreshed["historical_refresh_pending"] is False
    job = next(job for job in refreshed["jobs"] if job["id"] == "local9b-judge27-screen")
    assert job["receipt_count"] == 2
    assert job["client_dispatch_binding"] is True


def test_bf16_plan_is_prepared_without_calling_it_running(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
    )

    job = _job(_full_snapshot())

    assert job["status"] == "prepared"
    assert job["prepared"] is True
    assert job["process_active"] is False
    assert job["optimizer_step"] == 0
    assert job["optimizer_steps"] == 16
    assert "no ARC score or speedup claim" in job["detail"]
    assert job["arc_score"] is None
    assert job["speedup_claim"] is False


def test_bf16_active_unit_projects_real_step_progress(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "active", "SubState": "running", "MainPID": "1234"},
        journal="[uno-canary] step=7/16 loss=0.12 grad_norm=0.3\n",
    )

    job = _job(_full_snapshot())

    assert job["status"] == "running"
    assert job["process_active"] is True
    assert job["optimizer_step"] == 7
    assert job["optimizer_steps"] == 16
    assert job["phase"] == "Training step 7/16"
    assert "7/16 optimizer steps" in job["detail"]


def test_bf16_result_projects_pre_post_agreement_without_score_claim(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        result={
            "schema": "nvarc-uno-bf16-canary-result-v1",
            "status": "complete_training_runtime_load_pending",
            "losses": [0.4] * 16,
            "pre_validation": {"next_token_agreement": 0.125, "mean_kl": 1.0},
            "post_validation": {"next_token_agreement": 0.375, "mean_kl": 0.8},
            "teacher_clean_max_abs_pre_post": 0.0002,
        },
        adapter_status={"status": "complete", "adapter_engine_load_verified": True},
    )

    job = _job(_full_snapshot())

    assert job["status"] == "complete_runtime_verified"
    assert job["process_active"] is False
    assert job["optimizer_step"] == 16
    assert job["pre_validation_agreement"] == 0.125
    assert job["post_validation_agreement"] == 0.375
    assert job["validation_metrics_available"] is True
    assert "0.1250/0.3750" in job["detail"]
    assert job["phase"] == "Training complete; adapter runtime smoke verified"
    assert job["adapter_runtime_smoke_verified"] is True
    assert job["arc_score"] is None
    assert job["speedup_claim"] is False


def test_bf16_active_status_receipt_projects_step_and_pre_validation(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "active", "SubState": "running", "MainPID": "1234"},
        status={
            "schema": "nvarc-uno-bf16-canary-status-v1",
            "status": "prepared_not_launched",
            "stage": "training",
            "optimizer_steps": 16,
            "completed_steps": 7,
            "validation_pre": {"next_token_agreement": 0.25},
        },
    )

    job = _job(_full_snapshot())

    assert job["status"] == "running"
    assert job["optimizer_step"] == 7
    assert job["optimizer_steps"] == 16
    assert job["pre_validation_agreement"] == 0.25
    assert job["post_validation_agreement"] is None
    assert job["validation_metrics_available"] is True
    assert "pre next-token agreement 0.2500" in job["detail"]


def test_bf16_model_load_phase_is_active_but_not_training(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "active", "SubState": "running", "MainPID": "1234"},
        status={
            "schema": "nvarc-uno-bf16-canary-status-v1",
            "status": "prepared_not_launched",
            "stage": "model_load",
            "optimizer_steps": 16,
        },
    )

    job = _job(_full_snapshot())

    assert job["status"] == "running"
    assert job["phase"] == "Loading weights · step 0/16"


def test_bf16_dead_started_process_requires_terminal_receipt(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        started=True,
    )

    job = _job(_full_snapshot())

    assert job["status"] == "inactive_without_terminal_receipt"
    assert job["started"] is True
    assert "without a terminal canary receipt" in job["phase"]


def test_bf16_failure_receipt_wins_over_prepared_plan(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        failure={"schema": "nvarc-uno-bf16-canary-failure-v1", "status": "failed"},
    )

    job = _job(_full_snapshot())

    assert job["status"] == "failed"
    assert job["failure_status"] == "failed"
    assert "preserved failure receipt" in job["phase"]


def test_bf16_active_without_plan_is_not_projected_as_running(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        plan=False,
        unit={"ActiveState": "active", "SubState": "running", "MainPID": "1234"},
        journal="[uno-canary] step=2/16 loss=0.12 grad_norm=0.3\n",
    )

    job = _job(_full_snapshot())

    assert job["status"] == "active_without_plan"
    assert job["process_active"] is True
    assert "without bound canary plan" in job["phase"]


def test_adapter_queue_receipt_projects_queued_without_active_process(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        adapter_queue=True,
    )

    job = _adapter_job(_full_snapshot())

    assert job["status"] == "queued"
    assert job["queue_receipt_present"] is True
    assert job["process_active"] is False
    assert "waiting for local GPU" in job["phase"]
    assert job["arc_score"] is None
    assert job["speedup_claim"] is False


def test_adapter_active_without_status_waits_for_training_adapter(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        adapter_unit={"ActiveState": "active", "SubState": "running", "MainPID": "5678"},
    )

    job = _adapter_job(_full_snapshot())

    assert job["status"] == "queued"
    assert job["process_active"] is True
    assert "waiting for completed training adapter" in job["phase"]


def test_adapter_running_stage_and_terminal_result_are_bound_to_status(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        adapter_unit={"ActiveState": "active", "SubState": "running", "MainPID": "5678"},
        adapter_status={"status": "running", "stage": "uno"},
    )

    running = _adapter_job(_full_snapshot())

    assert running["status"] == "running"
    assert running["phase"] == "Adapter smoke · uno arm"

    MODULE._cache = None
    MODULE._cached_at = 0
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        adapter_status={
            "status": "complete",
            "exact_match": [True, False],
            "adapter_engine_load_verified": True,
        },
    )

    complete = _adapter_job(_full_snapshot())

    assert complete["status"] == "complete"
    assert complete["phase"] == "Adapter smoke complete"
    assert complete["adapter_engine_load_verified"] is True
    assert complete["exact_match"] == [True, False]
    assert "1/2 synthetic output matches" in complete["detail"]
    assert complete["arc_score"] is None
    assert complete["speedup_claim"] is False


def test_adapter_dead_running_status_is_not_reported_as_complete(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        adapter_status={"status": "running", "stage": "ar"},
    )

    job = _adapter_job(_full_snapshot())

    assert job["status"] == "inactive_without_terminal_receipt"
    assert "without a terminal adapter receipt" in job["phase"]


def test_local_html_keeps_active_jobs_visible_and_collapses_other_jobs():
    html = (Path(__file__).parents[1] / "dashboard/opencode-encodings.html").read_text(
        encoding="utf-8"
    )

    assert "active=jobs.filter(j=>['running','starting','queued'].includes(j.status))" in html
    assert "historical=jobs.filter(j=>!shown.has(j))" in html
    assert '<details class="trace" data-detail-key="local-history"' in html
    assert "historical.map(renderJob).join('')" in html


def test_grid_prepared_plan_is_not_running_without_queue_or_process(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        grid_prepared=True,
    )

    job = _grid_job(_full_snapshot())

    assert job["status"] == "prepared"
    assert job["prepared"] is True
    assert job["process_active"] is False
    assert job["cases_completed"] == 0
    assert "awaiting queue" in job["phase"]
    assert job["arc_score"] is None
    assert job["speedup_claim"] is False


def test_grid_queue_is_visible_before_process_starts(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        grid_queue=True,
    )

    job = _grid_job(_full_snapshot())

    assert job["status"] == "queued"
    assert job["queue_receipt_present"] is True
    assert job["process_active"] is False
    assert "waiting for local GPU" in job["phase"]


def test_grid_active_process_requires_output_plan_and_projects_progress(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        grid_unit={"ActiveState": "active", "SubState": "running", "MainPID": "7890"},
        grid_status={
            "status": "running",
            "cases_total": 4,
            "cases_completed": 1,
            "current_case": "uno_c1",
            "cases": [
                {"name": "ar_c1", "status": "complete"},
                {"name": "uno_c1", "status": "running"},
            ],
        },
        grid_progress=(
            "uno_c1",
            {
                "status": "generating",
                "completed_requests": 9,
                "total_requests": 15,
                "updated_unix": 123.0,
            },
        ),
    )

    job = _grid_job(_full_snapshot())

    assert job["status"] == "running"
    assert job["process_active"] is True
    assert job["current_case"] == "uno_c1"
    assert job["cases_completed"] == 1
    assert job["current_case_progress"]["completed_requests"] == 9
    assert job["phase"] == "uno_c1 · 9/15 synthetic prompts"
    assert "no ARC score or speedup claim" in job["detail"]


def test_grid_comparison_is_required_for_complete_status(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        grid_status={"status": "complete", "cases_total": 4, "cases_completed": 4},
    )

    incomplete = _grid_job(_full_snapshot())

    assert incomplete["status"] == "terminal_without_comparison"
    assert incomplete["comparison_present"] is False

    MODULE._cache = None
    MODULE._cached_at = 0
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        grid_status={"status": "complete", "cases_total": 4, "cases_completed": 4},
        grid_comparison={"status": "complete", "comparisons": [{"concurrency": 1}, {"concurrency": 15}]},
    )

    complete = _grid_job(_full_snapshot())

    assert complete["status"] == "complete"
    assert complete["comparison_status"] == "complete"
    assert complete["comparison_count"] == 2
    assert complete["phase"] == "Comparison complete · 4/4 cases complete"
    assert complete["arc_score"] is None
    assert complete["speedup_claim"] is False


def test_grid_terminal_status_without_comparison_wins_over_live_unit(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        grid_unit={"ActiveState": "active", "SubState": "running", "MainPID": "7890"},
        grid_status={"status": "complete", "cases_total": 4, "cases_completed": 4},
    )

    job = _grid_job(_full_snapshot())

    assert job["status"] == "terminal_without_comparison"
    assert job["process_active"] is True


def test_grid_live_unit_without_bound_plan_is_unbound(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        grid_unit={"ActiveState": "active", "SubState": "running", "MainPID": "7890"},
    )

    job = _grid_job(_full_snapshot())

    assert job["status"] == "active_without_plan"
    assert job["process_active"] is True
    assert "without bound grid plan" in job["phase"]


def test_grid_dead_active_status_is_not_reported_as_complete(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        grid_status={"status": "running", "current_case": "ar_c1"},
    )

    job = _grid_job(_full_snapshot())

    assert job["status"] == "inactive_without_terminal_receipt"
    assert "without a terminal grid receipt" in job["phase"]


def test_warm_repeat_status_requires_live_process_and_terminal_comparison(monkeypatch, tmp_path):
    monkeypatch.setattr(MODULE, 'ARCHIVE', tmp_path)
    live = {'ActiveState': 'inactive', 'MainPID': '0'}
    monkeypatch.setattr(MODULE, '_unit', lambda _: live)
    root = tmp_path / 'nvarc_uno_grid_benchmark_repeats_20260909'
    assert MODULE._uno_grid_repeats_job() is None
    _write(tmp_path / 'nvarc_uno_grid_benchmark_repeats_20260909_prepared' / 'PLAN.json', {})
    assert MODULE._uno_grid_repeats_job()['status'] == 'prepared'
    _write(root / 'PLAN.json', {})
    _write(root / 'STATUS.json', {'status': 'running', 'cases_total': 8, 'cases_completed': 2})
    assert MODULE._uno_grid_repeats_job()['status'] == 'inactive_without_terminal_receipt'
    live.update(ActiveState='active', MainPID='123')
    assert MODULE._uno_grid_repeats_job()['status'] == 'running'
    live.update(ActiveState='inactive', MainPID='0')
    _write(root / 'STATUS.json', {'status': 'complete', 'cases_total': 8, 'cases_completed': 8})
    assert MODULE._uno_grid_repeats_job()['status'] != 'complete'
    _write(root / 'COMPARISON.json', {'status': 'complete'})
    assert MODULE._uno_grid_repeats_job()['status'] == 'complete'


def test_early_hypothesis_v2_requires_launch_and_fresh_status(monkeypatch, tmp_path):
    import hashlib
    monkeypatch.setattr(MODULE, 'ARCHIVE', tmp_path)
    root = tmp_path / MODULE.EARLY_HYPOTHESIS_CAPTURE_DIR / 'treatment'
    capture = root / 'capture'
    config_path = root / 'CONFIG.executionv2.json'
    run_id = MODULE.EARLY_HYPOTHESIS_ARMS['treatment']
    _write(config_path, {'run_id': run_id, 'stage': 'text', 'execution_id': 'v2',
                         'output_root': str(capture)})
    _write(capture / 'executions/v1/LATEST.json',
           {'prediction_receipt': {'snapshot_id': 'obsolete', 'available_queries': 23}})
    assert MODULE.early_hypothesis_early_snapshot('treatment')['capture_status'] == 'invalid_config'
    _write(root / 'WATCH_LAUNCH.json', {'argv': ['python', 'capture.py', '--config', str(config_path)],
                                      'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest()})
    _write(capture / 'STATUS.json', {'run_id': run_id, 'execution_id': 'v1', 'state': 'complete'})
    snapshot = MODULE.early_hypothesis_early_snapshot('treatment')
    assert snapshot['capture_status'] == 'awaiting_capture_status'
    assert snapshot['prediction_available'] is False
    _write(capture / 'STATUS.json', {'run_id': run_id, 'execution_id': 'v2', 'state': 'running'})
    _write(capture / 'executions/v2/LATEST.json',
           {'prediction_receipt': {'snapshot_id': 'new', 'available_queries': 1}})
    _write(capture / 'executions/v2/HOST_SCORE_CURVE.json',
           {'curve': [{'snapshot_id': 'new', 'top1_points': 0.5, 'top2_points': 0.5}]})
    snapshot = MODULE.early_hypothesis_early_snapshot('treatment')
    assert snapshot['execution_id'] == 'v2'
    assert snapshot['snapshot_id'] == 'new'
    assert snapshot['top2_points'] == 0.5


def _early_hypothesis_v3_fixture(tmp_path):
    root = tmp_path / MODULE.EARLY_HYPOTHESIS_CAPTURE_DIR / 'treatment'
    capture = root / 'capture'
    run_id = MODULE.EARLY_HYPOTHESIS_ARMS['treatment']
    config_path = root / 'CONFIG.executionv3.json'
    _write(config_path, {
        'run_id': run_id,
        'stage': 'text',
        'execution_id': 'v3',
        'output_root': str(capture),
    })
    launch_path = root / 'WATCH_LAUNCH.executionv3.json'
    _write(launch_path, {
        'schema': 'opencode-capture-watch-launch-v1',
        'execution_id': 'v3',
        'argv': ['python3', '-u', 'capture.py', '--config', str(config_path)],
        'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
    })
    _write(capture / 'STATUS.json', {
        'run_id': run_id, 'execution_id': 'v3', 'state': 'running',
    })
    _write(capture / 'executions/v3/LATEST.json', {
        'prediction_receipt': {
            'snapshot_id': 'v3-snapshot', 'available_queries': 1,
            'expected_queries': 1, 'startup_inclusive_seconds': 12,
            'submission_durable_unix': 100,
        },
    })
    _write(capture / 'executions/v3/HOST_SCORE_CURVE.json', {
        'curve': [{'snapshot_id': 'v3-snapshot', 'top1_points': 0.6, 'top2_points': 0.8}],
    })
    return root, config_path, launch_path


def test_early_hypothesis_v3_is_preferred_when_launch_binding_matches(monkeypatch, tmp_path):
    monkeypatch.setattr(MODULE, 'ARCHIVE', tmp_path)
    _early_hypothesis_v3_fixture(tmp_path)

    snapshot = MODULE.early_hypothesis_early_snapshot('treatment')

    assert snapshot['execution_id'] == 'v3'
    assert snapshot['snapshot_id'] == 'v3-snapshot'
    assert snapshot['top2_points'] == 0.8


def test_malformed_early_hypothesis_v3_does_not_fall_back_to_v2(monkeypatch, tmp_path):
    monkeypatch.setattr(MODULE, 'ARCHIVE', tmp_path)
    root, _config_path, launch_path = _early_hypothesis_v3_fixture(tmp_path)
    _write(root / 'CONFIG.executionv2.json', {
        'run_id': MODULE.EARLY_HYPOTHESIS_ARMS['treatment'],
        'stage': 'text', 'execution_id': 'v2',
        'output_root': str(root / 'capture'),
    })
    _write(root / 'WATCH_LAUNCH.json', {
        'argv': ['python', 'capture.py', '--config', str(root / 'CONFIG.executionv2.json')],
        'config_sha256': hashlib.sha256((root / 'CONFIG.executionv2.json').read_bytes()).hexdigest(),
    })
    launch = json.loads(launch_path.read_text())
    launch['config_sha256'] = '0' * 64
    _write(launch_path, launch)

    snapshot = MODULE.early_hypothesis_early_snapshot('treatment')

    assert snapshot['capture_status'] == 'invalid_config'
    assert 'hash mismatch' in snapshot['capture_status_detail']
    assert snapshot['execution_id'] == 'v1'
    assert snapshot['snapshot_id'] is None
