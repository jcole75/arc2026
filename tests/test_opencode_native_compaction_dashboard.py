"""Receipt/marker-gated dashboard coverage for the native compaction pair."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import threading
import time
from urllib.request import urlopen
from pathlib import Path

import sys


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "native_compaction_dashboard",
    ROOT / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)
sys.path.insert(0, str(ROOT / "scripts"))
import dashboard_local_research_status as LOCAL_STATUS  # noqa: E402


PAIR_ID = "opencode_rlm_27b_native_continue_random15_20260909_importfix1"
CONTROL_ID = "opencode_rlm_27b_native_continue_control_random15_20260909_importfix1"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _plan(run_id: str, role: str, challenge_sha: str, predecessor: str) -> dict:
    return {
        "metadata_revision": "importfix1",
        "run_id": run_id,
        "matched_pair_id": PAIR_ID,
        "matched_pair_role": role,
        "public_eval_single_arm": True,
        "public_eval_comparison": False,
        "single_arm_command_reference": "matched_public_rlm_plus_compaction",
        "predecessor": predecessor,
        "predecessor_gate": None,
        "predecessor_success_marker": "COMPLETED",
        "predecessor_terminal_marker": "TERMINAL",
        "autonomous_artifact_contract": True,
        "compaction_policy": "qwen27_nonthinking_matched",
        "native_compaction_continue": role == "treatment",
        "arms": [{"name": "text", "vision": False}],
        "model": "Qwen3.8-27B NVFP4",
        "model_id": "qwen38-nvfp4",
        "panel": "random15",
        "task_ids": ["a1b2c3d4", "e5f6a7b8"],
        "task_count": 2,
        "query_count": 2,
        "concurrency": 15,
        "seed": 20260910,
        "challenge_sha256": challenge_sha,
        "known_training_collection_overlap_ids": [],
        "exposure_limitation": "prior overlap disclosed by frozen manifest",
        "remote_output": "/lambda/nfs/east-3/arc2026-drm/runs/" + run_id,
    }


def _fixture(tmp_path: Path):
    provenance = tmp_path / "metadata_importfix1"
    controls = tmp_path / "eval_out"
    archives = tmp_path / "archives"
    tasks = {
        "a1b2c3d4": {"train": [], "test": [{"input": [[0]]}]},
        "e5f6a7b8": {"train": [], "test": [{"input": [[1]]}]},
    }
    plans = {}
    for role, run_id, bundle_name, predecessor in (
        ("control", CONTROL_ID, "control_bundle", "/recovery"),
        ("treatment", PAIR_ID, "bundle", "/control"),
    ):
        provenance_bundle = provenance / bundle_name
        challenge_path = provenance_bundle / "challenges.json"
        _write(challenge_path, tasks)
        digest = hashlib.sha256(challenge_path.read_bytes()).hexdigest()
        plan = _plan(run_id, role, digest, predecessor)
        _write(provenance_bundle / "PLAN.json", plan)
        plans[role] = plan
        # The future dispatcher uses explicit eval_out controls with a bundle
        # directory.  Keep the fixture concrete without relying on symlinks.
        control = controls / run_id / "bundle"
        _write(control / "challenges.json", tasks)
        _write(control / "PLAN.json", plan)
        archives_run = archives / run_id
        archives_run.mkdir(parents=True, exist_ok=True)
    return provenance, controls, archives, plans


def _patch(monkeypatch, provenance, controls, archives):
    # Keep the host-side candidate projection hermetic; this pair fixture must
    # never inherit real sidecar files from the shared 8T archive.
    monkeypatch.setattr(LOCAL_STATUS, "ARCHIVE", provenance.parent)
    monkeypatch.setattr(MODULE, "RLM_NATIVE_COMPACTION_PROVENANCE", provenance)
    monkeypatch.setattr(MODULE, "RLM_NATIVE_COMPACTION_CONTROL", controls / CONTROL_ID)
    monkeypatch.setattr(MODULE, "RLM_NATIVE_COMPACTION_TREATMENT", controls / PAIR_ID)
    monkeypatch.setattr(MODULE, "RLM_NATIVE_COMPACTION_CONTROL_ARCHIVE", archives / CONTROL_ID)
    monkeypatch.setattr(MODULE, "RLM_NATIVE_COMPACTION_TREATMENT_ARCHIVE", archives / PAIR_ID)
    monkeypatch.setattr(
        MODULE, "RLM_NATIVE_COMPACTION_TREATMENT_EXECUTION_OBSERVATION",
        provenance.parent / "FINAL_EXECUTION_OBSERVATION.json",
    )
    gate_root = provenance.parent / "no_native_shadow_gate"
    monkeypatch.setattr(MODULE, "RLM_NATIVE_SHADOW_PRIORITY_GATE_ROOT", gate_root)
    monkeypatch.setattr(MODULE, "RLM_NATIVE_SHADOW_PRIORITY_GATE_CONFIG", gate_root / "CONFIG.json")
    monkeypatch.setattr(MODULE, "RLM_NATIVE_SHADOW_PRIORITY_GATE_STATUS", gate_root / "STATUS.json")


def _receipt(control: Path, plan: dict):
    plan_path = control / "bundle/PLAN.json"
    challenge_path = control / "bundle/challenges.json"
    _write(control / "DISPATCH_RECEIPT.json", {
        "run_id": plan["run_id"],
        "controller_pid": 1234,
        "pid": 1234,
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "challenge_sha256": hashlib.sha256(challenge_path.read_bytes()).hexdigest(),
        "status": "queued",
        "remote_output": plan["remote_output"],
    })


def _shadow_gate(monkeypatch, tmp_path: Path, plan_path: Path, *, state="waiting_shadow_screen",
                 bad_target_hash: bool = False, bad_status_hash: bool = False):
    gate_root = tmp_path / "native_gate"
    config_path = gate_root / "CONFIG.json"
    status_path = gate_root / "STATUS.json"
    monkeypatch.setattr(MODULE, "RLM_NATIVE_SHADOW_PRIORITY_GATE_ROOT", gate_root)
    monkeypatch.setattr(MODULE, "RLM_NATIVE_SHADOW_PRIORITY_GATE_CONFIG", config_path)
    monkeypatch.setattr(MODULE, "RLM_NATIVE_SHADOW_PRIORITY_GATE_STATUS", status_path)
    target_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    config = {
        "schema": MODULE.RLM_NATIVE_SHADOW_PRIORITY_GATE_SCHEMA,
        "target": {
            "run_id": PAIR_ID,
            "plan_path": str(plan_path),
            "plan_sha256": "0" * 64 if bad_target_hash else target_sha,
        },
        "shadow": {
            "run_id": MODULE.RLM_NATIVE_SHADOW_SCREEN_RUN_ID,
            "root": str(tmp_path / "shadow"),
            "plan_sha256": "a" * 64,
        },
    }
    _write(config_path, config)
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    _write(status_path, {
        "schema": MODULE.RLM_NATIVE_SHADOW_PRIORITY_GATE_SCHEMA,
        "config_sha256": "f" * 64 if bad_status_hash else config_sha,
        "state": state,
        "gate_pid": os.getpid(),
        "target_run_id": PAIR_ID,
        "target_plan_sha256": target_sha,
        "observed_unix": time.time(),
    })
    return config_path, status_path


def _execution_observation(provenance: Path, plan_path: Path) -> None:
    """Write a label-free two-task raw step observation for merge tests."""
    _write(provenance.parent / "FINAL_EXECUTION_OBSERVATION.json", {
        "schema": "arc-native-treatment-execution-observation-v1",
        "run_id": PAIR_ID,
        "observed_unix": 1788930012.0,
        "started_unix": 1788930000.0,
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "query_labels_read": False,
        "scope": "completed step token counters only",
        "tasks": [
            {"task_id": "a1b2c3d4", "steps": [{
                "part_id": "part-a1",
                "tokens": {"input": 10, "output": 3, "total": 13,
                            "cache": {"read": 0, "write": 0}},
            }]},
            {"task_id": "e5f6a7b8", "steps": [{
                "part_id": "part-e5",
                "tokens": {"input": 20, "output": 4, "total": 24,
                            "cache": {"read": 0, "write": 0}},
            }]},
        ],
    })


def test_native_pair_prepared_metadata_never_implies_queue(monkeypatch, tmp_path):
    provenance, controls, archives, _ = _fixture(tmp_path)
    _patch(monkeypatch, provenance, controls, archives)

    snapshot = MODULE.rlm_native_compaction_pair_snapshot()

    assert snapshot["status"] == "prepared"
    assert snapshot["plan_valid"] is True
    assert snapshot["dispatch_receipt_present"] is False
    assert snapshot["dispatch_receipt_valid"] is False
    assert [arm["pair_role"] for arm in snapshot["arms"]] == ["control", "treatment"]
    assert all(arm["status"] == "prepared" for arm in snapshot["arms"])
    assert set(snapshot["early_predictions"]) == {"control", "treatment"}
    assert all("early_predictions" in arm for arm in snapshot["arms"])
    assert all(arm["early_predictions"]["score_status"] == "unavailable"
               for arm in snapshot["arms"])
    assert snapshot["source"]["provenance_root"] == str(provenance)


def test_native_pair_receipts_without_remote_markers_wait(monkeypatch, tmp_path):
    provenance, controls, archives, plans = _fixture(tmp_path)
    _patch(monkeypatch, provenance, controls, archives)
    _receipt(controls / CONTROL_ID, plans["control"])
    _receipt(controls / PAIR_ID, plans["treatment"])

    snapshot = MODULE.rlm_native_compaction_pair_snapshot()

    assert snapshot["status"] == "awaiting_remote_marker"
    assert snapshot["dispatch_receipt_valid"] is True
    assert all(arm["status"] == "awaiting_remote_marker" for arm in snapshot["arms"])
    assert all(arm["official_top2_points"] is None for arm in snapshot["arms"])


def test_native_pair_remote_markers_project_queued_then_running(monkeypatch, tmp_path):
    provenance, controls, archives, plans = _fixture(tmp_path)
    _patch(monkeypatch, provenance, controls, archives)
    for role, run_id in (("control", CONTROL_ID), ("treatment", PAIR_ID)):
        _receipt(controls / run_id, plans[role])
        (archives / run_id / "QUEUED").write_text("1788930000\n")

    queued = MODULE.rlm_native_compaction_pair_snapshot()
    assert queued["status"] == "queued"
    assert all(arm["status"] == "queued" for arm in queued["arms"])

    for run_id in (CONTROL_ID, PAIR_ID):
        _write(archives / run_id / "LIVE_STATUS.json", {
            "run_id": run_id, "status": "running",
        })
    running = MODULE.rlm_native_compaction_pair_snapshot()
    assert running["status"] == "running"
    assert all(arm["status"] == "running" for arm in running["arms"])


def test_native_pair_keeps_live_control_running_while_treatment_waits(monkeypatch, tmp_path):
    provenance, controls, archives, plans = _fixture(tmp_path)
    _patch(monkeypatch, provenance, controls, archives)
    _receipt(controls / CONTROL_ID, plans["control"])
    (archives / CONTROL_ID / "QUEUED").write_text("1788930000\n")
    _write(archives / CONTROL_ID / "LIVE_STATUS.json", {
        "run_id": CONTROL_ID, "status": "running",
    })

    snapshot = MODULE.rlm_native_compaction_pair_snapshot()

    assert snapshot["status"] == "running"
    assert snapshot["arms"][0]["status"] == "running"
    assert snapshot["arms"][1]["status"] == "waiting_predecessor"


def test_native_pair_exposes_verified_shadow_scheduler_without_replacing_solver_predecessor(
    monkeypatch, tmp_path,
):
    provenance, controls, archives, plans = _fixture(tmp_path)
    _patch(monkeypatch, provenance, controls, archives)
    _receipt(controls / CONTROL_ID, plans["control"])
    _receipt(controls / PAIR_ID, plans["treatment"])
    (archives / CONTROL_ID / "QUEUED").write_text("1788930000\n")
    (archives / PAIR_ID / "QUEUED").write_text("1788930000\n")
    _write(archives / CONTROL_ID / "LIVE_STATUS.json", {
        "run_id": CONTROL_ID, "status": "running",
    })
    _shadow_gate(
        monkeypatch, tmp_path, controls / PAIR_ID / "bundle/PLAN.json",
    )

    snapshot = MODULE.rlm_native_compaction_pair_snapshot()
    treatment = snapshot["arms"][1]
    gate = treatment["scheduler_predecessor"]

    assert snapshot["status"] == "running"
    assert snapshot["arms"][0]["status"] == "running"
    assert treatment["status"] == "queued"
    assert treatment["predecessor"]["path"] == "/control"
    assert gate["present"] is True
    assert gate["valid"] is True
    assert gate["state"] == "waiting_shadow_screen"
    assert gate["target"]["run_id"] == PAIR_ID
    assert snapshot["scheduler_gate"]["valid"] is True
    assert snapshot["predecessor_chain"]["treatment"] == treatment["predecessor"]
    assert snapshot["predecessor_chain"]["treatment_scheduler"]["valid"] is True


def test_native_pair_rejects_shadow_scheduler_plan_binding_mismatch(monkeypatch, tmp_path):
    provenance, controls, archives, plans = _fixture(tmp_path)
    _patch(monkeypatch, provenance, controls, archives)
    _receipt(controls / CONTROL_ID, plans["control"])
    _receipt(controls / PAIR_ID, plans["treatment"])
    _shadow_gate(
        monkeypatch, tmp_path, controls / PAIR_ID / "bundle/PLAN.json",
        bad_target_hash=True,
    )

    snapshot = MODULE.rlm_native_compaction_pair_snapshot()
    treatment = snapshot["arms"][1]
    gate = treatment["scheduler_predecessor"]

    assert gate["present"] is True
    assert gate["valid"] is False
    assert gate["reason"] == "target_plan_binding_mismatch"
    assert treatment["predecessor"]["path"] == "/control"
    assert snapshot["arms"][0]["status"] == "awaiting_remote_marker"


def test_native_pair_rejects_shadow_scheduler_status_config_hash_mismatch(monkeypatch, tmp_path):
    provenance, controls, archives, plans = _fixture(tmp_path)
    _patch(monkeypatch, provenance, controls, archives)
    _receipt(controls / CONTROL_ID, plans["control"])
    _receipt(controls / PAIR_ID, plans["treatment"])
    _shadow_gate(
        monkeypatch, tmp_path, controls / PAIR_ID / "bundle/PLAN.json",
        bad_status_hash=True,
    )

    snapshot = MODULE.rlm_native_compaction_pair_snapshot()
    gate = snapshot["arms"][1]["scheduler_predecessor"]

    assert gate["valid"] is False
    assert gate["reason"] == "status_config_hash_mismatch"


def test_native_compaction_dashboard_renders_scheduler_and_frozen_predecessors():
    html = (ROOT / "dashboard/opencode-encodings.html").read_text(encoding="utf-8")
    assert "scheduler_predecessor" in html
    assert "Scheduler predecessor:" in html
    assert "Frozen solver predecessor remains" in html
    assert "EXTERNALLY STOPPED / CENSORED" in html
    assert "Native compaction task rows" in html
    assert "includes bound archived step counters" in html
    assert "externally censored" in html


def test_native_pair_terminal_projects_per_arm_score_time_tokens(monkeypatch, tmp_path):
    provenance, controls, archives, plans = _fixture(tmp_path)
    _patch(monkeypatch, provenance, controls, archives)
    for role, run_id in (("control", CONTROL_ID), ("treatment", PAIR_ID)):
        control = controls / run_id
        archive = archives / run_id
        _receipt(control, plans[role])
        _write(archive / "LIVE_STATUS.json", {"run_id": run_id, "status": "complete"})
        (archive / "TERMINAL").write_text("1788930010\n")
        (archive / "COMPLETED").write_text("1788930011\n")
        _write(archive / "text/GLOBAL_STARTED_UNIX", 1788930000)
        _write(control / "live_score/LIVE_SCORE.json", {
            "status": "complete",
            "panel_ids": plans[role]["task_ids"],
            "arms": {"text": {
                "status": "complete", "complete_tasks": 2,
                "official_top1_points": 1.0, "official_top2_points": 1.0,
                "task_rows": [
                    {"task_id": task_id, "ready": True,
                     "top1_points": 0.5, "top2_points": 0.5,
                     "seconds": 12.0, "tokens": 20}
                    for task_id in plans[role]["task_ids"]
                ],
                "clock": {"startup_inclusive_elapsed_seconds": 42.0},
                "tokens": {"prompt": 100, "completion": 30,
                           "total": 130, "available": True, "exact": False},
            }},
        })

    snapshot = MODULE.rlm_native_compaction_pair_snapshot()

    assert snapshot["status"] == "complete"
    assert all(arm["status"] == "complete" for arm in snapshot["arms"])
    assert all(arm["official_top2_points"] == 1.0 for arm in snapshot["arms"])
    assert all(arm["clock"]["startup_inclusive_elapsed_seconds"] == 42.0
               for arm in snapshot["arms"])
    assert snapshot["predecessor_chain"]["transport_canary_used_as_gate"] is False


def test_native_pair_merges_bound_censored_tail_tokens_without_double_counting(
    monkeypatch, tmp_path,
):
    provenance, controls, archives, plans = _fixture(tmp_path)
    _patch(monkeypatch, provenance, controls, archives)
    for role, run_id in (("control", CONTROL_ID), ("treatment", PAIR_ID)):
        control = controls / run_id
        archive = archives / run_id
        _receipt(control, plans[role])
        _write(archive / "LIVE_STATUS.json", {"run_id": run_id, "status": "complete"})
        (archive / "TERMINAL").write_text("1788930010\n")
        (archive / "COMPLETED").write_text("1788930011\n")
        if role == "control":
            task_rows = [
                {"task_id": task_id, "ready": True,
                 "top1_points": 0.5, "top2_points": 0.5,
                 "tokens": {"available": True, "prompt": 10,
                            "completion": 3, "total": 13,
                            "incomplete": True}}
                for task_id in plans[role]["task_ids"]
            ]
            complete_tasks = 2
            arm_tokens = {"prompt": 20, "completion": 6, "total": 26,
                          "available": True, "exact": False, "incomplete": True}
        else:
            task_rows = [
                {"task_id": "a1b2c3d4", "ready": True,
                 "top1_points": 0.5, "top2_points": 0.5,
                 "tokens": {"available": True, "prompt": 10,
                            "completion": 3, "total": 13,
                            "incomplete": True}},
                {"task_id": "e5f6a7b8", "ready": False,
                 "top1_points": 0.0, "top2_points": 0.0},
            ]
            complete_tasks = 1
            arm_tokens = {"prompt": 10, "completion": 3, "total": 13,
                          "available": True, "exact": False, "incomplete": True}
        _write(control / "live_score/LIVE_SCORE.json", {
            "status": "complete",
            "panel_ids": plans[role]["task_ids"],
            "arms": {"text": {
                "status": "complete", "complete_tasks": complete_tasks,
                "official_top1_points": complete_tasks * 0.5,
                "official_top2_points": complete_tasks * 0.5,
                "task_rows": task_rows,
                "tokens": arm_tokens,
            }},
        })

    _write(archives / PAIR_ID / "EXTERNAL_TAIL_STOP.json", {
        "schema": "opencode-external-tail-stop-v1",
        "run_id": PAIR_ID,
        "task_id": "e5f6a7b8",
        "observed_unix": 1788930012.0,
        "classification": "externally_censored_stagnant_tail",
        "reason": "Stopped stagnant solver tail after prolonged tool activity.",
        "query_labels_or_scores_used_for_stop": False,
        "natural_completion_time_claim_allowed": False,
        "signal": "SIGTERM",
    })
    _execution_observation(
        provenance, controls / PAIR_ID / "bundle/PLAN.json",
    )

    snapshot = MODULE.rlm_native_compaction_pair_snapshot()
    treatment = snapshot["arms"][1]
    assert treatment["tokens"]["prompt"] == 30
    assert treatment["tokens"]["completion"] == 7
    assert treatment["tokens"]["total"] == 37
    assert treatment["tokens"]["incomplete"] is True
    assert treatment["tokens"]["observed_task_count"] == 2
    assert treatment["tokens"]["observed_tasks_with_usage"] == 2
    assert treatment["tokens_per_observed_task"] == 18.5
    censored = next(row for row in treatment["rows"]
                    if row["task_id"] == "e5f6a7b8")
    assert censored["status"] == "externally_stopped_censored"
    assert censored["tokens"]["total"] == 24
    assert censored["observed_execution_usage"] is True
    assert snapshot["tokens_by_arm"]["treatment"]["total"] == 37
    assert treatment["naturally_completed_tasks"] == 1
    assert treatment["externally_censored_tasks"] == 1
    assert snapshot["per_arm_naturally_completed_tasks"] == {"control": 2, "treatment": 1}
    assert snapshot["per_arm_externally_censored_tasks"] == {"control": 0, "treatment": 1}

    # Dashboard polling is idempotent: the raw observation is bound once and
    # never accumulated again from the projected row.
    again = MODULE.rlm_native_compaction_pair_snapshot()
    assert again["arms"][1]["tokens"]["total"] == 37

    detail = MODULE.research_task_detail(
        "rlmnativecompactiontreatment", "text", "e5f6a7b8",
    )
    assert detail["tokens"]["total"] == 24
    assert detail["observed_execution_tokens"]["total"] == 24


def test_native_pair_marks_external_tail_stop_without_erasing_score(monkeypatch, tmp_path):
    provenance, controls, archives, plans = _fixture(tmp_path)
    _patch(monkeypatch, provenance, controls, archives)
    for role, run_id in (("control", CONTROL_ID), ("treatment", PAIR_ID)):
        control = controls / run_id
        archive = archives / run_id
        _receipt(control, plans[role])
        _write(archive / "LIVE_STATUS.json", {"run_id": run_id, "status": "complete"})
        (archive / "TERMINAL").write_text("1788930010\n")
        (archive / "COMPLETED").write_text("1788930011\n")
        task_rows = [
            {"task_id": task_id, "ready": role == "control" or task_id == "a1b2c3d4",
             "top1_points": 0.5 if role == "control" or task_id == "a1b2c3d4" else 0.0,
             "top2_points": 0.5 if role == "control" or task_id == "a1b2c3d4" else 0.0}
            for task_id in plans[role]["task_ids"]
        ]
        complete_tasks = sum(row["ready"] for row in task_rows)
        _write(control / "live_score/LIVE_SCORE.json", {
            "status": "complete",
            "panel_ids": plans[role]["task_ids"],
            "arms": {"text": {
                "status": "complete", "complete_tasks": complete_tasks,
                "official_top1_points": float(complete_tasks) * 0.5,
                "official_top2_points": float(complete_tasks) * 0.5,
                "task_rows": task_rows,
                "clock": {"startup_inclusive_elapsed_seconds": 42.0},
                "tokens": {"prompt": 100, "completion": 30,
                           "total": 130, "available": True, "exact": False},
            }},
        })

    _write(archives / PAIR_ID / "EXTERNAL_TAIL_STOP.json", {
        "schema": "opencode-external-tail-stop-v1",
        "run_id": PAIR_ID,
        "task_id": "e5f6a7b8",
        "observed_unix": 1788930012.0,
        "classification": "externally_censored_stagnant_tail",
        "reason": "Stopped stagnant solver tail after prolonged tool activity.",
        "query_labels_or_scores_used_for_stop": False,
        "natural_completion_time_claim_allowed": False,
        "signal": "SIGTERM",
    })

    snapshot = MODULE.rlm_native_compaction_pair_snapshot()

    assert snapshot["status"] == "externally_stopped_censored"
    assert snapshot["state"]["final"] is True
    assert snapshot["expected_tasks"] == 4
    assert snapshot["per_arm_expected_tasks"] == 2
    assert snapshot["pair_completed_tasks"] == 3
    assert snapshot["per_arm_completed_tasks"] == {"control": 2, "treatment": 1}
    assert snapshot["arms"][1]["status"] == "externally_stopped_censored"
    assert snapshot["arms"][1]["official_top2_points"] == 0.5
    stopped = next(row for row in snapshot["arms"][1]["rows"]
                   if row["task_id"] == "e5f6a7b8")
    assert stopped["status"] == "externally_stopped_censored"
    assert stopped["external_tail_stop"] is True
    assert stopped["top2_points"] is None
    assert snapshot["arms"][1]["final_duration_is_natural_completion"] is False
    assert "Externally stopped / censored task e5f6a7b8" in snapshot["warning"]


def test_native_pair_rejects_nonnull_canary_gate(monkeypatch, tmp_path):
    provenance, controls, archives, plans = _fixture(tmp_path)
    plans["treatment"]["predecessor_gate"] = {"schema": "transport-canary"}
    # The effective dashboard source is the explicit eval_out control bundle;
    # the immutable provenance copy is only the fallback when that control is
    # absent.  Mutate the effective plan so this exercises the same path that
    # production would validate.
    _write(controls / PAIR_ID / "bundle/PLAN.json", plans["treatment"])
    _patch(monkeypatch, provenance, controls, archives)

    snapshot = MODULE.rlm_native_compaction_pair_snapshot()

    assert snapshot["status"] == "prepared"
    assert snapshot["plan_valid"] is False
    assert "unexpected_operational_predecessor_gate" in snapshot["warning"]


def test_native_pair_api_exposes_receipt_gated_snapshot(monkeypatch, tmp_path):
    provenance, controls, archives, _ = _fixture(tmp_path)
    _patch(monkeypatch, provenance, controls, archives)
    server = MODULE.ThreadingHTTPServer(("127.0.0.1", 0), MODULE.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f"http://127.0.0.1:{server.server_port}/api/gh200-rlm-native-compaction-pair",
            timeout=5,
        ) as response:
            payload = json.loads(response.read())
        assert payload["schema_version"] == "opencode-rlm-native-compaction-pair-dashboard-v1"
        assert payload["status"] == "prepared"
        assert payload["dispatch_receipt_valid"] is False
        assert [arm["pair_role"] for arm in payload["arms"]] == ["control", "treatment"]
        assert set(payload["early_predictions"]) == {"control", "treatment"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_native_pair_task_detail_routes_each_role_to_its_archive(monkeypatch, tmp_path):
    provenance, controls, archives, plans = _fixture(tmp_path)
    _patch(monkeypatch, provenance, controls, archives)

    control_detail = MODULE.research_task_detail(
        "rlmnativecompactioncontrol", "text", "a1b2c3d4",
    )
    treatment_detail = MODULE.research_task_detail(
        "rlmnativecompactiontreatment", "text", "e5f6a7b8",
    )

    assert control_detail["schema_version"] == "opencode-rlm-native-compaction-task-detail-v1"
    assert control_detail["pair_role"] == "control"
    assert control_detail["native_compaction_continue"] is False
    assert control_detail["archive_root"] == str(archives / CONTROL_ID)
    assert control_detail["run_id"] == CONTROL_ID
    assert treatment_detail["pair_role"] == "treatment"
    assert treatment_detail["native_compaction_continue"] is True
    assert treatment_detail["archive_root"] == str(archives / PAIR_ID)
    assert treatment_detail["run_id"] == PAIR_ID

    try:
        MODULE.research_task_detail("rlmnativecompactioncontrol", "rlm", "a1b2c3d4")
    except ValueError as exc:
        assert str(exc) == "Unknown native compaction arm"
    else:
        raise AssertionError("non-text native compaction arm was accepted")
