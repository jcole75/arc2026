"""Focused dashboard coverage for the pre-inference queue transition."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "schedule_revision_dashboard",
    ROOT / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


RUN_ID = "opencode_original_current_source_random15_20260909"
EARLY = "/lambda/runs/opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1"
SINGLE = "opencode_single_call_teacher_coders_random15_20260909_importfix2"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str):
        path.write_text(value, encoding="utf-8")
    else:
        path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _revision_fixture(tmp_path: Path):
    prepared = tmp_path / "prepared"
    revision = tmp_path / "revision"
    plan = {
        "run_id": RUN_ID,
        "public_eval_comparison": True,
        "public_eval_single_arm": True,
        "query_solutions_deployed": False,
        "query_outputs_on_remote": False,
        "score_claimed": False,
        "arms": [{"name": "original", "policy": "original", "vision": False}],
        "model": "Qwen3.8-27B NVFP4",
        "model_id": "qwen38-nvfp4",
        "panel": "random15",
        "seed": 20260910,
        "task_count": 15,
        "query_count": 23,
        "concurrency": 15,
        "challenge_sha256": "challenge",
        "source_manifest_sha256": "source",
        "predecessor": EARLY,
        "remote_bundle": "/lambda/bundles/original-schedule-revision",
        "scheduling_revision": {"pre_inference_only": True},
    }
    plan_path = revision / "bundle/PLAN.json"
    _write(plan_path, plan)
    manifest_path = revision / "bundle/SHA256SUMS"
    _write(manifest_path, f"{hashlib.sha256(plan_path.read_bytes()).hexdigest()}  PLAN.json\n")
    receipt = {
        "schema": "arc2-pre-inference-schedule-revision-v1",
        "status": "prepared_not_dispatched",
        "run_id": RUN_ID,
        "revision_plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "revision_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "new_predecessor": EARLY,
        "new_remote_bundle": plan["remote_bundle"],
        "pre_inference_only": True,
    }
    _write(revision / "SCHEDULING_REVISION_RECEIPT.json", receipt)
    _write(revision / "GATE_STATUS.json", {"state": "prepared_not_dispatched"})
    _write(prepared / "bundle/PLAN.json", {**plan, "predecessor": "/lambda/runs/old-single"})
    return prepared, revision


def test_original_snapshot_selects_hash_bound_revision(monkeypatch, tmp_path):
    prepared, revision = _revision_fixture(tmp_path)
    monkeypatch.setattr(MODULE, "ORIGINAL_CURRENT_SOURCE_DEFAULT_PREPARATION", prepared)
    monkeypatch.setattr(MODULE, "ORIGINAL_CURRENT_SOURCE_PREPARATION", prepared)
    monkeypatch.setattr(MODULE, "ORIGINAL_CURRENT_SOURCE_REVISION_ROOT", revision)
    monkeypatch.setattr(MODULE, "ORIGINAL_CURRENT_SOURCE_CONTROL", tmp_path / "control")
    monkeypatch.setattr(MODULE, "ORIGINAL_CURRENT_SOURCE_ARCHIVE", tmp_path / "archive")

    payload = MODULE.original_current_source_snapshot()

    assert payload["status"] == "prepared"
    assert payload["prepared"] is True
    assert payload["predecessor"] == EARLY
    assert payload["source"]["preparation_root"] == str(revision)
    assert payload["scheduling_revision"]["pre_inference_only"] is True
    assert payload["official_top2_points"] is None


def test_original_snapshot_uses_hash_bound_remote_dispatch_receipt(monkeypatch, tmp_path):
    prepared, revision = _revision_fixture(tmp_path)
    plan_path = revision / "bundle/PLAN.json"
    manifest_path = revision / "bundle/SHA256SUMS"
    plan = json.loads(plan_path.read_text())
    _write(revision / "REMOTE_DISPATCH.json", {
        "schema": "arc2-pre-inference-schedule-revision-dispatch-v1",
        "run_id": RUN_ID,
        "pid": 1234,
        "bundle": plan["remote_bundle"],
        "output": "/lambda/runs/" + RUN_ID,
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "state": "runner_dispatched_waiting_for_early_terminal",
    })
    monkeypatch.setattr(MODULE, "ORIGINAL_CURRENT_SOURCE_DEFAULT_PREPARATION", prepared)
    monkeypatch.setattr(MODULE, "ORIGINAL_CURRENT_SOURCE_PREPARATION", prepared)
    monkeypatch.setattr(MODULE, "ORIGINAL_CURRENT_SOURCE_REVISION_ROOT", revision)
    monkeypatch.setattr(MODULE, "ORIGINAL_CURRENT_SOURCE_CONTROL", tmp_path / "control")
    monkeypatch.setattr(MODULE, "ORIGINAL_CURRENT_SOURCE_ARCHIVE", tmp_path / "archive")

    payload = MODULE.original_current_source_snapshot()

    assert payload["status"] == "queued"
    assert payload["queue_receipt_present"] is True
    assert payload["queue_receipt_valid"] is True
    assert payload["queue_receipt_kind"] == "remote_dispatch"
    assert payload["queue_state"] == "runner_dispatched_waiting_for_early_terminal"
    assert payload["process_evidence"]["status"] == "remote_dispatched"
    assert payload["process_evidence"]["pid"] == 1234
    assert payload["source"]["remote_bundle"] == plan["remote_bundle"]
    assert payload["scheduling_revision_dispatch"]["pid"] == 1234


def test_external_budget_policy_is_scheduled_without_censoring(monkeypatch, tmp_path):
    run_id = "early-run"
    plan_sha = "a" * 64
    policy_root = tmp_path / "policy"
    _write(policy_root / "EXTERNAL_BUDGET_POLICY.json", {
        "schema": "arc-midrun-external-budget-v1",
        "run_id": run_id,
        "plan_sha256": plan_sha,
        "budget_seconds": 6000,
        "started_unix": 1000,
        "deadline_unix": 7000,
        "posthoc_policy": True,
        "query_scores_used_for_stopping": False,
    })
    budget = MODULE._early_hypothesis_external_budget_snapshot(
        control=tmp_path / "control", archive=policy_root,
        expected_run_id=run_id, plan_sha256=plan_sha,
        lifecycle_status="running",
    )

    assert budget["enabled"] is True
    assert budget["planned"] is True
    assert budget["active"] is True
    assert budget["cutoff_status"] == "scheduled"
    assert budget["terminal_observed"] is False
    assert "no completion or failure" in budget["note"]


def test_external_budget_result_promotes_only_explicit_censoring(tmp_path):
    run_id = "early-run"
    plan_sha = "b" * 64
    result_root = tmp_path / "result"
    _write(result_root / "EXTERNAL_BUDGET_RESULT.json", {
        "schema": "arc-midrun-external-budget-v1",
        "run_id": run_id,
        "plan_sha256": plan_sha,
        "budget_seconds": 6000,
        "started_unix": 1000,
        "deadline_unix": 7000,
        "status": "externally_budget_censored",
        "terminal_unix": 7005,
        "actual_elapsed_seconds": 6005,
        "natural_completion": False,
        "unfinished_tasks_are_not_proven_unsolvable": True,
    })
    budget = MODULE._early_hypothesis_external_budget_snapshot(
        control=result_root, archive=tmp_path / "archive",
        expected_run_id=run_id, plan_sha256=plan_sha,
        lifecycle_status="running",
    )

    assert budget["status"] == "budget_censored"
    assert budget["cutoff_status"] == "budget_censored"
    assert budget["terminal_observed"] is True
    assert budget["natural_completion"] is False


def test_single_call_deferred_sidecar_clears_stages(monkeypatch, tmp_path):
    control = tmp_path / "control"
    bundle = control / "bundle"
    tasks = {"task-a": {"train": [], "test": [{"input": [[0]]}]}}
    _write(bundle / "challenges.json", tasks)
    challenge_sha = hashlib.sha256((bundle / "challenges.json").read_bytes()).hexdigest()
    plan = {
        "run_id": SINGLE,
        "public_eval": True,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "query_solution_file_read": False,
        "teacher_mode": "single_call",
        "stage_order": ["teacher27", "coder27", "coder9"],
        "task_ids": ["task-a"],
        "task_count": 1,
        "query_count": 1,
        "panel": "random15",
        "challenge_sha256": challenge_sha,
        "remote_output": "/lambda/runs/" + SINGLE,
    }
    _write(bundle / "PLAN.json", plan)
    _write(control / "DEFERRED.json", {
        "run_id": SINGLE,
        "status": "deferred_before_inference",
        "deferred": True,
        "reason": "waiting for the revised original",
    })
    monkeypatch.setattr(MODULE, "SINGLE_CALL_TEACHER_CODERS_CONTROL", control)
    monkeypatch.setattr(MODULE, "SINGLE_CALL_TEACHER_CODERS_PREPARATION", tmp_path / "unused")
    monkeypatch.setattr(MODULE, "SINGLE_CALL_TEACHER_CODERS_ARCHIVE", tmp_path / "archive")

    payload = MODULE.single_call_teacher_coders_public_snapshot()

    assert payload["status"] == "deferred"
    assert payload["deferred_before_inference"] is True
    assert payload["official_top1_points"] is None
    assert all(stage["status"] == "deferred" for stage in payload["stages"])
    assert all(row["status"] == "deferred" for row in payload["rows"])
