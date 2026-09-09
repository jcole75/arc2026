from __future__ import annotations

import importlib.util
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


def test_local9b_judge27_pilot_projects_receipts_and_binding_without_score(monkeypatch, tmp_path):
    _local9b_screen_fixture(monkeypatch, tmp_path)

    job = next(
        job for job in MODULE.local_research_snapshot()["jobs"]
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
        job for job in MODULE.local_research_snapshot()["jobs"]
        if job["id"] == "local9b-judge27-screen"
    )

    assert job["status"] == "inactive_without_terminal_receipt"
    assert job["client_pid_live"] is True
    assert job["client_dispatch_binding"] is False


def test_bf16_plan_is_prepared_without_calling_it_running(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
    )

    job = _job(MODULE.local_research_snapshot())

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

    job = _job(MODULE.local_research_snapshot())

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

    job = _job(MODULE.local_research_snapshot())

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

    job = _job(MODULE.local_research_snapshot())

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

    job = _job(MODULE.local_research_snapshot())

    assert job["status"] == "running"
    assert job["phase"] == "Loading weights · step 0/16"


def test_bf16_dead_started_process_requires_terminal_receipt(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        started=True,
    )

    job = _job(MODULE.local_research_snapshot())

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

    job = _job(MODULE.local_research_snapshot())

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

    job = _job(MODULE.local_research_snapshot())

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

    job = _adapter_job(MODULE.local_research_snapshot())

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

    job = _adapter_job(MODULE.local_research_snapshot())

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

    running = _adapter_job(MODULE.local_research_snapshot())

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

    complete = _adapter_job(MODULE.local_research_snapshot())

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

    job = _adapter_job(MODULE.local_research_snapshot())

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

    job = _grid_job(MODULE.local_research_snapshot())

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

    job = _grid_job(MODULE.local_research_snapshot())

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

    job = _grid_job(MODULE.local_research_snapshot())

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

    incomplete = _grid_job(MODULE.local_research_snapshot())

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

    complete = _grid_job(MODULE.local_research_snapshot())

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

    job = _grid_job(MODULE.local_research_snapshot())

    assert job["status"] == "terminal_without_comparison"
    assert job["process_active"] is True


def test_grid_live_unit_without_bound_plan_is_unbound(monkeypatch, tmp_path):
    _setup(
        monkeypatch,
        tmp_path,
        unit={"ActiveState": "inactive", "SubState": "dead", "MainPID": "0"},
        grid_unit={"ActiveState": "active", "SubState": "running", "MainPID": "7890"},
    )

    job = _grid_job(MODULE.local_research_snapshot())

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

    job = _grid_job(MODULE.local_research_snapshot())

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
