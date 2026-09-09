import hashlib
import importlib.util
import json
from pathlib import Path
import time

import pytest


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "observe_local9b_pair",
    ROOT / "scripts/observe_opencode_local9b_early_source_pair_training15.py",
)
module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(module)


CHALLENGE_SOURCE = (
    ROOT / "eval_out/opencode_rlm_training15_20260907/bundle/challenges.json"
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def pair_plan():
    challenge_hash = hashlib.sha256(CHALLENGE_SOURCE.read_bytes()).hexdigest()
    challenges = json.loads(CHALLENGE_SOURCE.read_text(encoding="utf-8"))
    return {
        "run_id": module.RUN_ID,
        "challenge_sha256": challenge_hash,
        "task_ids": list(challenges),
        "task_count": len(challenges),
        "query_count": sum(len(value.get("test") or []) for value in challenges.values()),
        "concurrency": 4,
        "model_id": "qwen35-9b-q4-local-pair",
        "query_outputs_on_remote": False,
        "arms": [{"name": "control", "early_source_prompt": False},
                 {"name": "early_source", "early_source_prompt": True}],
        "server_clock_path": "/media/jcole75/8T/arc2026-runs/local/SERVER_CLOCK.json",
        "local_pair": {"shared_server": True},
    }


def test_metadata_template_is_disabled_and_uses_explicit_local_arm_paths(tmp_path):
    pair = tmp_path / "pair"
    scores = tmp_path / "host_scores"
    metadata = module.metadata_template(pair_plan(), pair, pair, host_score_root=scores)

    assert metadata["status"] == "prepared_not_dispatched"
    assert metadata["current_run"].endswith(":control")
    assert set(metadata["runs"]) == {f"{module.RUN_ID}:control",
                                      f"{module.RUN_ID}:early_source"}
    control = metadata["runs"][f"{module.RUN_ID}:control"]
    early = metadata["runs"][f"{module.RUN_ID}:early_source"]
    assert control["enabled"] is False
    assert control["run_id"].endswith("_control")
    assert early["run_id"].endswith("_early_source")
    assert Path(control["sync_config"]["archive_root"]) == pair / "control"
    assert Path(early["sync_config"]["plan_path"]) == pair / "bundles" / "early_source" / "PLAN.json"
    assert Path(control["host_score_root"]) == scores / "control"
    assert control["sync_config"]["transport"] == "local"
    assert control["sync_config"]["local_only"] is True
    assert control["runtime_provenance"]["shared_server_startup"] is True
    assert control["runtime_provenance"]["server_clock_path"].endswith("SERVER_CLOCK.json")


def test_metadata_template_rejects_score_root_inside_generation_tree(tmp_path):
    pair = tmp_path / "pair"
    with pytest.raises(ValueError, match="outside generation"):
        module.metadata_template(pair_plan(), pair, pair,
                                 host_score_root=pair / "host_scores")


def test_metadata_template_rejects_wrong_panel(tmp_path):
    plan = pair_plan()
    plan["challenge_sha256"] = "wrong"
    with pytest.raises(ValueError, match="frozen training15"):
        module.metadata_template(plan, tmp_path / "pair", tmp_path / "pair",
                                 host_score_root=tmp_path / "scores")


def test_local_sync_scores_only_explicit_arm_and_writes_health_outside_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "CONTROL", tmp_path / "observer_control")
    pair = tmp_path / "pair"
    scores = tmp_path / "scores"
    plan = pair_plan()
    metadata = module.metadata_template(plan, pair, pair, host_score_root=scores)
    challenges_bytes = CHALLENGE_SOURCE.read_bytes()
    for arm in module.ARM_NAMES:
        entry = metadata["runs"][f"{module.RUN_ID}:{arm}"]
        arm_plan = dict(plan)
        arm_plan.update({
            "run_id": f"{module.RUN_ID}_{arm}",
            "pair_run_id": module.RUN_ID,
            "arm": arm,
        })
        plan_path = Path(entry["sync_config"]["plan_path"])
        challenge_path = Path(entry["sync_config"]["challenges_path"])
        write_json(plan_path, arm_plan)
        challenge_path.parent.mkdir(parents=True, exist_ok=True)
        challenge_path.write_bytes(challenges_bytes)
        archive = Path(entry["sync_config"]["archive_root"])
        archive.mkdir(parents=True, exist_ok=True)
        write_json(archive / "DISPATCH.json", {
            "run_id": f"{module.RUN_ID}_{arm}",
            "status": "dispatched",
        })
        write_json(archive / "CONTROLLER_STATUS.json", {
            "status": "running", "observed_unix": time.time(),
            "pids": {"generation": 123}, "exit_codes": {},
        })
        health = module.sync_once_from_metadata(entry)
        assert health["sync_status"] == "synced"
        assert health["controller_status"]["status"] == "running"
        assert health["local_only"] is True
        assert health["run_id"] == f"{module.RUN_ID}_{arm}"
        assert health["checkpoint_count"] == 0
        assert Path(health["score_root"]).is_dir()
        health_path = Path(entry["sync_config"]["health_path"])
        assert json.loads(health_path.read_text())["solutions_uploaded"] is False
        assert not (archive / "host_scores").exists()


def test_dispatch_gate_is_inert_without_parent_dispatch(tmp_path, monkeypatch):
    pair = tmp_path / "pair"
    monkeypatch.setattr(module, "PAIR_ROOT", pair)
    state = module.sync_once()
    assert state["activated"] is False
    assert state["activation_reason"] == "dispatch_missing"
    assert not pair.exists()


def _local_pair_registry(pair, scores):
    metadata = module.metadata_template(pair_plan(), pair, pair,
                                        host_score_root=scores)
    control_key = f"{module.RUN_ID}:control"
    control = metadata["runs"][control_key]
    control["enabled"] = True
    control["status"] = "running"
    return {
        "schema_version": module.METADATA_SCHEMA,
        "current_run": control_key,
        "runs": {control_key: control},
    }


def _write_dispatched_early_arm(pair):
    plan = pair_plan()
    pair_value = pair_plan()
    pair_value["query_outputs_on_remote"] = False
    plan.update({
        "run_id": f"{module.RUN_ID}_early_source",
        "experiment": module.RUN_ID,
        "model_id": "qwen35-9b-q4-local-pair",
        "query_outputs_on_remote": False,
        "hardware": {"gpu": "NVIDIA RTX3090", "gpu_count": 1},
        "task_count": 15,
        "local_pair": {
            "arm": "early_source",
            "early_source_prompt": True,
            "shared_server": True,
        },
    })
    write_json(pair / "PAIR_PLAN.json", pair_value)
    write_json(pair / "bundles/early_source/PLAN.json", plan)
    challenges = CHALLENGE_SOURCE.read_bytes()
    challenge_path = pair / "bundles/early_source/challenges.json"
    challenge_path.parent.mkdir(parents=True, exist_ok=True)
    challenge_path.write_bytes(challenges)
    dispatch = pair / "early_source/DISPATCH.json"
    write_json(dispatch, {
        "run_id": f"{module.RUN_ID}_early_source",
        "generation_dispatched_unix": 123.0,
        "controller_pid": 321,
    })
    return dispatch


def test_treatment_is_not_promoted_from_plan_without_its_dispatch(tmp_path):
    pair = tmp_path / "pair"
    scores = tmp_path / "scores"
    registry = _local_pair_registry(pair, scores)
    pair_value = pair_plan()
    pair_value["query_outputs_on_remote"] = False
    write_json(pair / "PAIR_PLAN.json", pair_value)
    plan = pair_plan()
    plan.update({
        "run_id": f"{module.RUN_ID}_early_source",
        "experiment": module.RUN_ID,
        "model_id": "qwen35-9b-q4-local-pair",
        "query_outputs_on_remote": False,
        "hardware": {"gpu": "NVIDIA RTX3090", "gpu_count": 1},
        "task_count": 15,
        "local_pair": {"arm": "early_source", "early_source_prompt": True},
    })
    write_json(pair / "bundles/early_source/PLAN.json", plan)
    (pair / "bundles/early_source/challenges.json").parent.mkdir(parents=True, exist_ok=True)
    (pair / "bundles/early_source/challenges.json").write_bytes(CHALLENGE_SOURCE.read_bytes())

    updated, activation = module.promote_dispatched_arm(
        registry, pair_root=pair, host_score_root=scores,
    )

    assert activation == {"activated": False, "reason": "dispatch_missing"}
    assert updated == registry
    assert f"{module.RUN_ID}:early_source" not in updated["runs"]


def test_treatment_is_promoted_only_after_matching_dispatch_and_panel(tmp_path):
    pair = tmp_path / "pair"
    scores = tmp_path / "scores"
    registry = _local_pair_registry(pair, scores)
    dispatch = _write_dispatched_early_arm(pair)

    updated, activation = module.promote_dispatched_arm(
        registry, pair_root=pair, host_score_root=scores,
    )

    key = f"{module.RUN_ID}:early_source"
    assert activation["activated"] is True
    assert activation["changed"] is True
    assert activation["registry_key"] == key
    assert Path(activation["dispatch_receipt_path"]) == dispatch
    treatment = updated["runs"][key]
    assert treatment["enabled"] is True
    assert treatment["status"] == "dispatched"
    assert treatment["run_id"] == f"{module.RUN_ID}_early_source"
    assert treatment["sync_config"]["local_only"] is True
    assert Path(treatment["dispatch_receipt_path"]) == dispatch
    assert updated["current_run"] == f"{module.RUN_ID}:control"
    assert updated["runs"][f"{module.RUN_ID}:control"] == registry["runs"][f"{module.RUN_ID}:control"]


def test_auto_activation_writes_registry_atomically_and_rejects_wrong_panel(tmp_path):
    pair = tmp_path / "pair"
    scores = tmp_path / "scores"
    registry = _local_pair_registry(pair, scores)
    _write_dispatched_early_arm(pair)
    registry_path = tmp_path / "eval_out/early_submission_dashboard.json"
    write_json(registry_path, registry)

    result = module.auto_activate_dispatched_arm(
        registry_path, pair_root=pair, host_score_root=scores,
    )
    assert result["activated"] is True
    on_disk = json.loads(registry_path.read_text())
    assert on_disk["runs"][f"{module.RUN_ID}:early_source"]["enabled"] is True

    # Once the exact treatment plan is changed to another panel, promotion is
    # fail-closed and does not rewrite the existing, already-promoted entry.
    plan_path = pair / "bundles/early_source/PLAN.json"
    plan = json.loads(plan_path.read_text())
    plan["challenge_sha256"] = "wrong-panel"
    write_json(plan_path, plan)
    second = module.auto_activate_dispatched_arm(
        registry_path, pair_root=pair, host_score_root=scores,
    )
    assert second["activated"] is False
    assert second["reason"] == "arm_plan_challenge_mismatch"
    assert json.loads(registry_path.read_text()) == on_disk


def _finalization_fixture(
    tmp_path, *, terminal_status="complete", complete_records=True,
    incomplete_submission=False, stale_checkpoint=False,
):
    """Create a small terminal arm with one immutable checkpoint per test."""
    pair = tmp_path / "pair"
    archive = pair / "control"
    bundle = pair / "bundles" / "control"
    score_root = tmp_path / "host_scores" / "control"
    solutions_path = tmp_path / "solutions.json"
    challenges = json.loads(CHALLENGE_SOURCE.read_text(encoding="utf-8"))
    run_id = f"{module.RUN_ID}_control"
    plan = pair_plan()
    plan.update({"run_id": run_id, "pair_run_id": module.RUN_ID, "arm": "control"})
    write_json(bundle / "PLAN.json", plan)
    (bundle / "challenges.json").parent.mkdir(parents=True, exist_ok=True)
    (bundle / "challenges.json").write_bytes(CHALLENGE_SOURCE.read_bytes())
    write_json(archive / "DISPATCH.json", {"run_id": run_id, "status": "dispatched"})

    records = [
        {"task_id": task_id, "test_index": index}
        for task_id, task in challenges.items()
        for index, _ in enumerate(task["test"])
    ]
    if not complete_records:
        records.pop()
    write_json(archive / "pilot" / "records.json", {
        "format_version": 1, "records": records,
    })

    status_code = 0 if terminal_status == "complete" else 1
    write_json(archive / "FINAL_STATUS.json", {
        "run_id": run_id, "status": terminal_status,
        "generation_exit_code": status_code, "consumer_exit_code": status_code,
        "query_solutions_loaded": False, "scoring_performed": False,
    })
    write_json(archive / "ARM_RESULT.json", {
        "arm": "control", "status": terminal_status,
        "controller_exit_code": status_code, "failure": None if status_code == 0 else "failed",
    })
    write_json(archive / "ARM_CLOCK.json", {
        "arm": "control", "arm_finished_unix": 101.0,
    })
    (archive / "TERMINAL").parent.mkdir(parents=True, exist_ok=True)
    (archive / "TERMINAL").write_text("100\n", encoding="utf-8")
    (archive / "COMPLETED").write_text("101\n", encoding="utf-8")

    expected_ids = list(challenges)
    submission = {
        task_id: [{"attempt_1": [], "attempt_2": []}]
        for task_id in expected_ids
    }
    if incomplete_submission:
        submission.pop(expected_ids[-1])
    checkpoint = archive / "early_checkpoints" / "snapshots" / "snapshot-1"
    checkpoint.mkdir(parents=True, exist_ok=True)
    write_json(checkpoint / "submission.json", submission)
    submission_sha = hashlib.sha256((checkpoint / "submission.json").read_bytes()).hexdigest()
    manifest = {
        "schema_version": "opencode-early-submission-v1",
        "run_id": run_id,
        "challenge_sha256": plan["challenge_sha256"],
        "expected_tasks": len(challenges), "expected_queries": len(records),
        "selection_uses_query_labels": False,
        "submission_sha256": submission_sha,
        "selection": {
            task_id: {"expected_test_indices": [0]}
            for task_id in expected_ids
        },
    }
    write_json(checkpoint / "manifest.json", manifest)
    manifest_sha = hashlib.sha256((checkpoint / "manifest.json").read_bytes()).hexdigest()
    receipt = {
        "schema_version": "opencode-early-submission-receipt-v1",
        "run_id": run_id, "snapshot_id": "snapshot-1",
        "submission_durable_unix": 200.0 if stale_checkpoint else 99.0,
        "startup_inclusive_seconds": 10.0,
    }
    write_json(checkpoint / "receipt.json", receipt)
    receipt_sha = hashlib.sha256((checkpoint / "receipt.json").read_bytes()).hexdigest()
    write_json(checkpoint / "COMPLETE.json", {
        "schema_version": "opencode-early-submission-complete-v1",
        "status": "complete", "snapshot_id": "snapshot-1",
        "submission_sha256": submission_sha,
        "manifest_sha256": manifest_sha, "receipt_sha256": receipt_sha,
    })
    write_json(solutions_path, {task_id: [[]] for task_id in expected_ids})
    return {
        "pair": pair, "archive": archive, "bundle": bundle,
        "score_root": score_root, "solutions": solutions_path,
        "plan": bundle / "PLAN.json", "challenges": bundle / "challenges.json",
        "run_id": run_id,
    }


def _finalize_args(fixture):
    return {
        "archive_root": fixture["archive"],
        "plan_path": fixture["plan"],
        "challenges_path": fixture["challenges"],
        "solutions_path": fixture["solutions"],
        "score_root": fixture["score_root"],
        "expected_run_id": fixture["run_id"],
        "arm": "control",
        "now": 102.0,
    }


def _fake_interim_score(*, checkpoint_dir, solutions_path, output_root):
    marker = json.loads((checkpoint_dir / "COMPLETE.json").read_text())
    manifest = json.loads((checkpoint_dir / "manifest.json").read_text())
    return {
        "schema_version": module.FINAL_SCORE_SCHEMA,
        "run_id": manifest["run_id"],
        "score_status": "interim_prediction_checkpoint",
        "external_competition_score": False,
        "model_feedback_sent": False,
        "selection_changed_by_scoring": False,
        "binding": {"checkpoint_id": marker["snapshot_id"]},
        "top1_points": 0.0, "top2_points": 0.0,
    }


def test_finalization_promotes_latest_immutable_checkpoint_and_is_idempotent(tmp_path):
    fixture = _finalization_fixture(tmp_path)
    first = module.finalize_host_score(
        **_finalize_args(fixture), score_fn=_fake_interim_score,
    )
    assert first["score_status"] == "final"
    assert first["score_is_final"] is True
    assert first["final_submission_source"] == "latest_immutable_early_checkpoint"
    assert first["mutable_pilot_submission_used"] is False
    assert first["records_coverage"]["record_count"] == 15
    second = module.finalize_host_score(
        **_finalize_args(fixture), score_fn=_fake_interim_score,
    )
    assert second == first
    assert json.loads((fixture["score_root"] / module.FINAL_SCORE_FILENAME).read_text()) == first


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"terminal_status": "running"}, "FINAL_STATUS"),
        ({"terminal_status": "failed"}, "FINAL_STATUS"),
        ({"complete_records": False}, "final records"),
        ({"incomplete_submission": True}, "checkpoint submission"),
        ({"stale_checkpoint": True}, "published after"),
    ],
)
def test_finalization_rejects_nonterminal_or_incomplete_evidence(tmp_path, kwargs, message):
    fixture = _finalization_fixture(tmp_path, **kwargs)
    with pytest.raises(module.FinalizationError, match=message):
        module.finalize_host_score(
            **_finalize_args(fixture), score_fn=_fake_interim_score,
        )


def test_sync_promotes_final_score_only_after_complete_arm(tmp_path, monkeypatch):
    fixture = _finalization_fixture(tmp_path)
    monkeypatch.setattr(module, "CONTROL", tmp_path / "observer_control")
    metadata = {
        "run_id": fixture["run_id"], "arm": "control",
        "sync_config": {
            "transport": "local", "local_only": True,
            "run_id": fixture["run_id"], "arm": "control",
            "archive_root": str(fixture["archive"]),
            "plan_path": str(fixture["plan"]),
            "challenges_path": str(fixture["challenges"]),
            "solutions_path": str(fixture["solutions"]),
            "score_root": str(fixture["score_root"]),
            "health_path": str(tmp_path / "health.json"),
        },
    }
    health = module.sync_once_from_metadata(metadata)
    assert health["status"] == "complete"
    assert health["final_score"]["score_status"] == "final"
    final_path = fixture["score_root"] / module.FINAL_SCORE_FILENAME
    assert json.loads(final_path.read_text())["score_status"] == "final"
