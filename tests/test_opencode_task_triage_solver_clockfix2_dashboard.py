"""Receipt-gated dashboard coverage for the CLOCKFIX2 solver measurements."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "triage_solver_clockfix2_dashboard",
    ROOT / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


RUNS = (
    (20260909, "opencode_task_triage_solver_development15_seed20260909_20260909_clockfix2"),
    (20260910, "opencode_task_triage_solver_development15_seed20260910_20260909_clockfix2"),
)


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str):
        path.write_text(value)
    else:
        path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _fixture(tmp_path: Path, *, dispatch: bool = True):
    prepared = tmp_path / "prepared"
    control_root = tmp_path / "eval_out"
    archive_root = tmp_path / "archives"
    observer_root = tmp_path / "observers"
    for seed, run_id in RUNS:
        plan = {
            "run_id": run_id,
            "seed": seed,
            "panel": "development15",
            "dataset_split": "public_evaluation_reassigned_development",
            "public_eval_single_arm": True,
            "task_count": 15,
            "query_count": 20,
            "screen_results_ignored_for_solver": True,
            "query_solution_file_read": False,
            "query_outputs_on_remote": False,
            "unseen_claim": False,
            "prior_full120_reference_exposure": True,
            "known_training_or_collection_exposure_count": 6,
            "known_training_collection_overlap_ids": ["known"],
            "model": "Qwen3.8-27B NVFP4",
            "model_id": "qwen38-nvfp4",
            "concurrency": 15,
            "predecessor": "/lambda/runs/original-current-source",
        }
        prepared_seed = prepared / f"seed{seed}"
        _write(prepared_seed / "bundle/PLAN.json", plan)
        control = control_root / run_id
        archive = archive_root / run_id
        _write(control / "PLAN.json", plan)
        _write(control / "live_score/LIVE_SCORE.json", {
            "status": "queued",
            "official_top1_points": 0,
            "official_top2_points": 0,
        })
        _write(archive / "PLAN.json", plan)
        observer_control = observer_root / f"seed{seed}" / "control"
        _write(observer_control / "CONFIG.json", {
            "run_id": run_id,
            "plan_sha256": hashlib.sha256(
                (control / "PLAN.json").read_bytes()
            ).hexdigest(),
        })
        _write(observer_control / "WATCH_LAUNCH.json", {
            "pid": 123456,
            "role": "control",
            "observer_unit": f"clockfix2-{seed}.service",
        })
        if dispatch:
            plan_sha = hashlib.sha256((control / "PLAN.json").read_bytes()).hexdigest()
            _write(prepared_seed / "DISPATCH_RECEIPT.json", {
                "run_id": run_id,
                "pid": 800000 + seed % 100,
                "state": "controller_started_waiting_for_predecessor",
                "plan_sha256": plan_sha,
            })
            _write(archive / "ROOT_DISPATCH.json", {
                "run_id": run_id,
                "pid": 800000 + seed % 100,
                "state": "controller_started_waiting_for_predecessor",
            })
            _write(archive / "QUEUED", "queued\n")
    return prepared, control_root, archive_root, observer_root


def _patch_paths(monkeypatch, paths):
    prepared, control_root, archive_root, observer_root = paths
    monkeypatch.setattr(MODULE, "TRIAGE_SOLVER_CLOCKFIX2_PREPARED", prepared)
    monkeypatch.setattr(MODULE, "TRIAGE_SOLVER_CLOCKFIX2_CONTROL_ROOT", control_root)
    monkeypatch.setattr(MODULE, "TRIAGE_SOLVER_CLOCKFIX2_ARCHIVE_ROOT", archive_root)
    monkeypatch.setattr(MODULE, "TRIAGE_SOLVER_CLOCKFIX2_OBSERVER_ROOT", observer_root)
    monkeypatch.setattr(
        MODULE,
        "_triage_solver_clockfix2_observer_evidence",
        lambda launch: {
            "status": "running",
            "pid": launch.get("pid"),
            "evidence": "fixture_observer_bound",
            "stale": False,
            "observer_unit": launch.get("observer_unit"),
        },
    )


def _budget_fixture(tmp_path: Path, *, result_status: str = "budget_censored", queue: bool = True):
    prepared = tmp_path / "budget-prepared"
    control_root = tmp_path / "budget-eval_out"
    archive_root = tmp_path / "budget-archives"
    observer_root = tmp_path / "budget-observers"
    queue_dispatch = tmp_path / "QUEUE_DISPATCH.json"
    budget_runs = (
        (20260909, "opencode_task_triage_budgeted15_seed20260909_20260909"),
        (20260910, "opencode_task_triage_budgeted15_seed20260910_20260909"),
    )
    for seed, run_id in budget_runs:
        plan = {
            "run_id": run_id,
            "seed": seed,
            "panel": "development15",
            "dataset_split": "public_evaluation_reassigned_development",
            "public_eval_single_arm": True,
            "task_count": 15,
            "query_count": 20,
            "screen_results_ignored_for_solver": True,
            "query_solution_file_read": False,
            "query_outputs_on_remote": False,
            "unseen_claim": False,
            "prior_full120_reference_exposure": True,
            "known_training_or_collection_exposure_count": 6,
            "known_training_collection_overlap_ids": ["known"],
            "model": "Qwen3.8-27B NVFP4",
            "model_id": "qwen38-nvfp4",
            "concurrency": 15,
            "predecessor": "/lambda/runs/native-treatment",
            "solver_budget_seconds": MODULE.TRIAGE_SOLVER_BUDGET_SECONDS,
            "outer_budget_seconds": MODULE.TRIAGE_SOLVER_BUDGET_SECONDS,
            "outer_budget_admission_drain_seconds": MODULE.TRIAGE_SOLVER_BUDGET_DRAIN_SECONDS,
            "hard_startup_inclusive_guard_seconds": MODULE.TRIAGE_SOLVER_BUDGET_GUARD_SECONDS,
            "hard_guard_includes_model_startup": True,
            "budget_scope": "per-task active solver seconds after admission; outer budget begins at latest task admission plus a 20-second drain; startup-inclusive guard is supervisor-owned",
        }
        prepared_seed = prepared / f"seed{seed}"
        _write(prepared_seed / "bundle/PLAN.json", plan)
        control = control_root / run_id
        archive = archive_root / run_id
        _write(control / "PLAN.json", plan)
        _write(archive / "PLAN.json", plan)
        plan_sha = hashlib.sha256((control / "PLAN.json").read_bytes()).hexdigest()
        _write(observer_root / f"seed{seed}" / "control/CONFIG.json", {
            "run_id": run_id,
            "plan_sha256": plan_sha,
        })
        _write(observer_root / f"seed{seed}" / "control/WATCH_LAUNCH.json", {
            "pid": 123456,
            "role": "control",
            "observer_unit": f"budgeted-{seed}.service",
        })
        _write(archive / "DISPATCH_RECEIPT.json", {
            "run_id": run_id,
            "pid": 900000 + seed % 100,
            "state": "queued",
            "plan_sha256": plan_sha,
        })
        if queue:
            _write(archive / "QUEUED", "queued\n")
        if result_status is not None:
            _write(archive / "TERMINAL", "terminal\n")
            _write(archive / "BUDGET_RESULT.json", {
                "run_id": run_id,
                "plan_sha256": plan_sha,
                "status": result_status,
            })
    if queue:
        _write(queue_dispatch, {"schema": "opencode-budgeted-queue-dispatch-v1", "state": "queued"})
    return prepared, control_root, archive_root, observer_root, queue_dispatch


def _patch_budget_paths(monkeypatch, paths):
    prepared, control_root, archive_root, observer_root, queue_dispatch = paths
    monkeypatch.setattr(MODULE, "TRIAGE_SOLVER_BUDGETED_PREPARED", prepared)
    monkeypatch.setattr(MODULE, "TRIAGE_SOLVER_BUDGETED_CONTROL_ROOT", control_root)
    monkeypatch.setattr(MODULE, "TRIAGE_SOLVER_BUDGETED_ARCHIVE_ROOT", archive_root)
    monkeypatch.setattr(MODULE, "TRIAGE_SOLVER_BUDGETED_OBSERVER_ROOT", observer_root)
    monkeypatch.setattr(MODULE, "TRIAGE_SOLVER_BUDGETED_QUEUE_DISPATCH", queue_dispatch)
    monkeypatch.setattr(
        MODULE,
        "_triage_solver_clockfix2_observer_evidence",
        lambda launch: {
            "status": "running",
            "pid": launch.get("pid"),
            "evidence": "fixture_observer_bound",
            "stale": False,
            "observer_unit": launch.get("observer_unit"),
        },
    )


def test_clockfix2_queued_pair_is_scoreless_and_exposes_both_seeds(monkeypatch, tmp_path):
    paths = _fixture(tmp_path)
    _patch_paths(monkeypatch, paths)

    payload = MODULE.triage_solver_development_snapshot()

    assert payload["status"] == "queued"
    assert payload["lifecycle"] == "queued"
    assert payload["plan_valid"] is True
    assert payload["dispatch_receipt_valid"] is True
    assert payload["models_started"] is False
    assert payload["official_top1_points"] is None
    assert payload["official_top2_points"] is None
    assert payload["score_available"] is False
    assert payload["dataset_split"] == "public_evaluation_reassigned_development"
    assert payload["unseen_claim"] is False
    assert [arm["seed"] for arm in payload["arms"]] == [20260909, 20260910]
    for arm in payload["arms"]:
        assert arm["status"] == "queued"
        assert arm["remote_controller_pid_is_local_evidence"] is False
        assert arm["observer_process_evidence"]["status"] == "running"
        assert arm["official_top2_points"] is None
        assert arm["completed_tasks"] is None


def test_clockfix2_prepared_files_do_not_look_queued(monkeypatch, tmp_path):
    paths = _fixture(tmp_path, dispatch=False)
    _patch_paths(monkeypatch, paths)

    payload = MODULE.triage_solver_development_snapshot()

    assert payload["status"] == "prepared"
    assert payload["lifecycle"] == "prepared"
    assert payload["prepared"] is True
    assert payload["dispatch_receipt_valid"] is False
    assert all(arm["status"] == "prepared" for arm in payload["arms"])
    assert all(arm["models_started"] is False for arm in payload["arms"])


def test_clockfix2_actual_observer_prestart_zero_is_not_a_score(monkeypatch, tmp_path):
    paths = _fixture(tmp_path)
    _patch_paths(monkeypatch, paths)
    _, control_root, _, _ = paths
    run_id = RUNS[0][1]
    _write(control_root / run_id / "live_score/LIVE_SCORE.json", {
        "schema": "opencode-eval15-live-host-score-v1",
        "remote_run_root": f"/remote/{run_id}",
        "public_eval_single_arm": True,
        "arms": {
            "text": {
                "arm": "text",
                "status": "queued",
                "started": False,
                "complete_tasks": 0,
                "available_query_rows": 0,
                "official_top1_points": 0.0,
                "official_top2_points": 0.0,
                "query_labels_used_only_host_side": True,
            }
        },
    })

    payload = MODULE.triage_solver_development_snapshot()
    arm = payload["arms"][0]
    assert arm["status"] == "queued"
    assert arm["score_binding"]["bound"] is True
    assert arm["score_available"] is False
    assert arm["completed_tasks"] is None
    assert arm["official_top1_points"] is None
    assert arm["official_top2_points"] is None


def test_clockfix2_started_and_terminal_markers_never_promote_zero_score(monkeypatch, tmp_path):
    paths = _fixture(tmp_path)
    _patch_paths(monkeypatch, paths)
    _, control_root, archive_root, _ = paths
    first_archive = archive_root / RUNS[0][1]
    first_control = control_root / RUNS[0][1]
    (first_archive / "QUEUED").unlink()
    (first_archive / "STARTED").write_text("started\n")
    _write(first_control / "live_score/LIVE_SCORE.json", {
        "schema": "opencode-eval15-live-host-score-v1",
        "remote_run_root": f"/remote/{RUNS[0][1]}",
        "public_eval_single_arm": True,
        "arms": {
            "text": {
                "arm": "text",
                "status": "running",
                "started": True,
                "complete_tasks": 4,
                "available_query_rows": 6,
                "official_top1_points": 4.0,
                "official_top2_points": 4.0,
                "query_labels_used_only_host_side": True,
                "task_rows": [{"task_id": "a", "ready": True, "top2_points": 1.0}],
            }
        },
    })

    running = MODULE.triage_solver_development_snapshot()
    first = running["arms"][0]
    assert running["status"] == "running"
    assert first["status"] == "running"
    assert first["models_started"] is True
    assert first["completed_tasks"] == 4
    assert first["completed_queries"] == 6
    assert first["official_top1_points"] == 4.0
    assert first["official_top2_points"] == 4.0
    assert first["score_available"] is True
    assert first["score_status"] == "development_interim"
    assert first["rows"] == [{"task_id": "a", "ready": True, "top2_points": 1.0}]
    assert running["official_top2_points"] is None

    (first_archive / "STARTED").unlink()
    (first_archive / "COMPLETED").write_text("complete\n")
    finished = MODULE.triage_solver_development_snapshot()
    assert finished["arms"][0]["status"] == "complete"
    assert finished["arms"][0]["lifecycle"] == "terminal"
    assert finished["arms"][0]["official_top2_points"] == 4.0
    assert finished["arms"][0]["score_status"] == "development_final"
    assert finished["arms"][1]["status"] == "queued"
    assert finished["status"] == "queued"


def test_budgeted_queue_selects_pair_and_preserves_budget_censored_state(monkeypatch, tmp_path):
    paths = _budget_fixture(tmp_path)
    _patch_budget_paths(monkeypatch, paths)

    payload = MODULE.triage_solver_development_current_snapshot()

    assert payload["run_id"] == "opencode_task_triage_budgeted15_20260909"
    assert payload["title"] == "Budgeted ordinary RLM validation · 2 seeds"
    assert payload["status"] == "budget_censored"
    assert payload["lifecycle"] == "terminal"
    assert payload["budgeted"] is True
    assert payload["budget_result_valid"] is True
    assert payload["queue_dispatch_present"] is True
    assert payload["official_top2_points"] is None
    assert payload["budget_contract"] == {
        "scope": "per-task active solver seconds after admission",
        "solver_budget_seconds": MODULE.TRIAGE_SOLVER_BUDGET_SECONDS,
        "outer_budget_seconds": MODULE.TRIAGE_SOLVER_BUDGET_SECONDS,
        "outer_budget_anchor": "latest task admission plus 20-second drain",
        "drain_seconds": MODULE.TRIAGE_SOLVER_BUDGET_DRAIN_SECONDS,
        "startup_inclusive_guard_seconds": MODULE.TRIAGE_SOLVER_BUDGET_GUARD_SECONDS,
        "startup_inclusive_guard_owner": "supervisor",
        "comparison_note": "No half-time equivalence claim; this is a separately budgeted validation.",
    }
    assert all(arm["status"] == "budget_censored" for arm in payload["arms"])
    assert all(arm["lifecycle"] == "terminal" for arm in payload["arms"])
    assert all(arm["score_status"] == "budget_censored_no_score" for arm in payload["arms"])
    assert all(arm["budget_result_valid"] is True for arm in payload["arms"])
    assert all(arm["dispatch_receipt_reason"] == "budget_result_valid" for arm in payload["arms"])


def test_budgeted_result_identity_is_required_for_censored_status(monkeypatch, tmp_path):
    paths = _budget_fixture(tmp_path)
    _patch_budget_paths(monkeypatch, paths)
    _, _, archive_root, _, _ = paths
    first = archive_root / "opencode_task_triage_budgeted15_seed20260909_20260909"
    result = json.loads((first / "BUDGET_RESULT.json").read_text())
    result["plan_sha256"] = "stale-plan"
    _write(first / "BUDGET_RESULT.json", result)

    payload = MODULE.triage_solver_development_current_snapshot()

    assert payload["status"] == "unavailable"
    assert payload["arms"][0]["status"] == "terminal_incomplete"
    assert payload["arms"][0]["budget_result_valid"] is False
    assert payload["arms"][0]["status"] not in {"budget_censored", "failed", "complete"}


def test_budgeted_current_selector_keeps_historical_card_before_dispatch(monkeypatch, tmp_path):
    paths = _fixture(tmp_path)
    _patch_paths(monkeypatch, paths)
    monkeypatch.setattr(MODULE, "TRIAGE_SOLVER_BUDGETED_QUEUE_DISPATCH", tmp_path / "missing")

    payload = MODULE.triage_solver_development_current_snapshot()

    assert payload["run_id"] == "opencode_task_triage_solver_development15_20260909_clockfix2"
    assert payload["budgeted"] is False
    assert payload["status"] == "queued"


def test_clockfix2_route_is_registered():
    source = (ROOT / "scripts/serve_opencode_encoding_dashboard.py").read_text()
    html = (ROOT / "dashboard/opencode-encodings.html").read_text()
    assert "/api/triage-solver-development-current" in source
    assert "/api/triage-solver-development-current" in html
    assert "Development15 ordinary RLM measurement · 2 seeds" in html
