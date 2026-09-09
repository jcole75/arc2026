import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "observe_rlm_summary_pair",
    ROOT / "scripts/observe_opencode_rlm_summary_pair_training15.py",
)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_queued_summary_pair_has_distinct_policy_arms_and_training_provenance(
    monkeypatch, tmp_path
):
    control = tmp_path / "eval_out" / "opencode_rlm_summary_pair_training15_20260908"
    tasks = {
        "abc12345": {"train": [{"input": [[0]], "output": [[1]]}],
                     "test": [{"input": [[2]]}]},
        "def67890": {"train": [{"input": [[3]], "output": [[4]]}],
                     "test": [{"input": [[5]]}, {"input": [[6]]}]},
    }
    write_json(control / "bundle/PLAN.json", {
        "task_ids": list(tasks), "task_count": 2, "concurrency": 15,
        "model": "Qwen3.8-27B NVFP4", "challenge_sha256": "challenge-sha",
        "source": "ARC-AGI-2 public training",
        "matched_settings": "same text interface and seed",
    })
    write_json(control / "bundle/challenges.json", tasks)
    write_json(tmp_path / "data/arc-agi-2_training_solutions.json", {
        "abc12345": [[[1]]], "def67890": [[[6]], [[7]]],
    })
    archive = tmp_path / "runs" / "opencode_rlm_summary_pair_training15_20260908"
    monkeypatch.setattr(summary, "ROOT", tmp_path)
    monkeypatch.setattr(summary, "CONTROL", control)
    monkeypatch.setattr(summary, "ARCHIVE", archive)

    snapshot = summary.snapshot()

    assert snapshot["status"] == "queued"
    assert snapshot["scope"] == "PUBLIC TRAINING"
    assert snapshot["training_only"] is True
    assert snapshot["expected_tasks"] == 2
    assert snapshot["expected_queries"] == 3
    assert set(snapshot["completed_tasks"]) == {
        "default_summary", "nonthinking_summary"
    }
    assert [arm["arm"] for arm in snapshot["arms"]] == [
        "default_summary", "nonthinking_summary"
    ]
    assert all(arm["vision"] is False for arm in snapshot["arms"])
    assert all(arm["status"] == "queued" for arm in snapshot["arms"])
    assert all(arm["prediction_checkpoints"]["count"] == 0
               for arm in snapshot["arms"])
    assert snapshot["source"]["query_outputs_on_remote"] is False
    assert snapshot["source"]["query_labels_used_only_host_side"] is True
    assert "PUBLIC EVALUATION" not in snapshot["provenance"]
    assert "compaction-policy" in snapshot["provenance"]
    assert snapshot["variant"] == "Matched compaction-policy pair; output limits inherited"
    assert set(snapshot["shared_slot_timing_summaries"]) == {
        "default_summary", "nonthinking_summary"
    }


def test_summary_pair_uses_no_vision_files(monkeypatch, tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    assert summary._text_manifest(archive) == {
        "available": False,
        "manifest_count": 0,
        "png_count": 0,
        "png_bytes": 0,
        "verified": False,
        "reason": "text-only arm",
    }


def test_summary_runtime_plan_follows_dispatch_receipt_shared_slot_bundle(
    monkeypatch, tmp_path,
):
    control = tmp_path / "eval_out" / "opencode_rlm_summary_pair_training15_20260908"
    write_json(control / "bundle/PLAN.json", {"model": "preserved"})
    write_json(control / "bundle_shared_slots/PLAN.json", {
        "model": "runtime",
        "shared_task_slots": 15,
        "shared_server_startup": True,
    })
    write_json(control / "DISPATCH_RECEIPT.json", {
        "runtime_bundle": "bundle_shared_slots",
    })
    monkeypatch.setattr(summary, "CONTROL", control)

    plan, path = summary._summary_runtime_plan()

    assert path == control / "bundle_shared_slots/PLAN.json"
    assert plan["shared_task_slots"] == 15
    assert plan["shared_server_startup"] is True


def test_summary_runtime_plan_rejects_receipt_path_outside_experiment(
    monkeypatch, tmp_path,
):
    control = tmp_path / "eval_out" / "opencode_rlm_summary_pair_training15_20260908"
    outside = tmp_path / "outside/PLAN.json"
    write_json(control / "bundle/PLAN.json", {"model": "preserved"})
    write_json(outside, {"model": "unrelated"})
    write_json(control / "DISPATCH_RECEIPT.json", {
        "runtime_bundle": str(outside.parent),
    })
    monkeypatch.setattr(summary, "CONTROL", control)

    plan, path = summary._summary_runtime_plan()

    assert path == control / "bundle/PLAN.json"
    assert plan["model"] == "preserved"


def test_summary_active_arm_token_total_is_a_lower_bound_until_terminal():
    live = {
        "status": "running",
        "tokens": {"available": True, "exact": True, "incomplete": False,
                    "total": 172714},
    }

    result = summary._mark_active_tokens_lower_bound(live)

    assert result["tokens"]["total"] == 172714
    assert result["tokens"]["exact"] is False
    assert result["tokens"]["incomplete"] is True
    assert result["token_usage_incomplete"] is True
    assert "active arm" in result["token_usage_basis"]


def test_shared_slot_timing_deduplicates_multiquery_records_and_keeps_wall_time_separate(
    tmp_path,
):
    archive = tmp_path / "archive"
    timing = {
        "queued_unix": 100.0,
        "admitted_unix": 103.0,
        "finished_unix": 113.0,
        "queue_wait_seconds": 3.0,
        "active_seconds": 10.0,
    }
    # The native runner repeats the same task timing for each test query.
    write_json(archive / "pilot/records.json", {"records": [
        {"task_id": "task-a", "test_index": 0, "shared_slot_timing": timing},
        {"task_id": "task-a", "test_index": 1, "shared_slot_timing": dict(timing)},
        {"task_id": "task-b", "test_index": 0, "shared_slot_timing": {
            "queued_unix": 100.0, "admitted_unix": 104.0, "finished_unix": 112.0,
            "queue_wait_seconds": 4.0, "active_seconds": 8.0,
        }},
    ]})

    per_task, summary_value = summary._shared_slot_timings(archive)

    assert sorted(per_task) == ["task-a", "task-b"]
    assert summary_value["completed_timed_tasks"] == 2
    assert summary_value["queue_wait_seconds"] == 7.0
    assert summary_value["admitted_active_seconds"] == 18.0
    assert summary_value["timing_conflict_count"] == 0
    assert "wall time remains separate" in summary_value["basis"]


def test_snapshot_arm_propagates_task_timing_into_rows(monkeypatch, tmp_path):
    control = tmp_path / "eval_out/opencode_rlm_summary_pair_training15_20260908"
    archive = tmp_path / "runs/opencode_rlm_summary_pair_training15_20260908"
    write_json(control / "bundle/PLAN.json", {
        "task_ids": ["task-a"], "model": "test", "shared_task_slots": 15,
    })
    write_json(control / "bundle/challenges.json", {
        "task-a": {"train": [], "test": [{"input": [[0]]}]},
    })
    timing = {
        "queued_unix": 100.0, "admitted_unix": 102.0, "finished_unix": 110.0,
        "queue_wait_seconds": 2.0, "active_seconds": 8.0,
    }
    write_json(archive / "default_summary/pilot/records.json", {
        "records": [{"task_id": "task-a", "test_index": 0,
                     "shared_slot_timing": timing}],
    })
    monkeypatch.setattr(summary, "CONTROL", control)
    monkeypatch.setattr(summary, "ARCHIVE", archive)
    monkeypatch.setattr(summary.training_observer, "snapshot", lambda: {
        "status": "running", "rows": [{"task_id": "task-a"}],
        "completed_tasks": 1, "completed_queries": 1,
    })

    arm = summary._snapshot_arm("default_summary")

    assert arm["rows"][0]["shared_slot_timing"]["active_seconds"] == 8.0
    assert arm["shared_slot_timing_summary"]["completed_timed_tasks"] == 1


def test_shared_slot_events_reports_overlap_and_release_counts_without_pid_assumptions(
    tmp_path,
):
    archive = tmp_path / "archive"
    events = archive / "shared_slots/events"
    events.mkdir(parents=True)
    (events / "owner-a.jsonl").write_text(
        "\n".join([
            json.dumps({"event": "acquired", "observed_unix": 10.0,
                        "owner_token": "a", "event_index": 1,
                        "pool_id": "pool", "slot_id": "slot-0", "owner_pid": 111}),
            json.dumps({"event": "released", "observed_unix": 20.0,
                        "owner_token": "a", "event_index": 2,
                        "pool_id": "pool", "slot_id": "slot-0", "owner_pid": 111}),
        ]) + "\n", encoding="utf-8")
    (events / "owner-b.jsonl").write_text(
        "\n".join([
            json.dumps({"event": "acquired", "observed_unix": 11.0,
                        "owner_token": "b", "event_index": 1,
                        "pool_id": "pool", "slot_id": "slot-1", "owner_pid": 222}),
            json.dumps({"event": "released", "observed_unix": 21.0,
                        "owner_token": "b", "event_index": 2,
                        "pool_id": "pool", "slot_id": "slot-1", "owner_pid": 222}),
        ]) + "\n", encoding="utf-8")

    result = summary._shared_slot_event_summary(archive)

    assert result["available"] is True
    assert result["event_count"] == 4
    assert result["acquired_event_count"] == 2
    assert result["released_event_count"] == 2
    assert result["unmatched_release_count"] == 0
    assert result["peak_active_leases"] == 2
    assert result["last_event_active_lease_count"] == 0
    assert result["last_event_type"] == "released"
    assert "not live GPU utilization" in result["basis"]


def test_shared_slot_events_deduplicates_repeated_event_id(tmp_path):
    archive = tmp_path / "archive"
    events = archive / "shared_slots/events"
    events.mkdir(parents=True)
    payload = json.dumps({"event": "acquired", "observed_unix": 10.0,
                          "owner_token": "a", "event_index": 1,
                          "pool_id": "pool", "slot_id": "slot-0"})
    (events / "owner-a.jsonl").write_text(payload + "\n" + payload + "\n", encoding="utf-8")

    result = summary._shared_slot_event_summary(archive)

    assert result["event_count"] == 1
    assert result["acquired_event_count"] == 1
    assert result["peak_active_leases"] == 1


def test_early_pilot_sync_requires_exact_enabled_registry(monkeypatch, tmp_path):
    monkeypatch.setattr(summary, "ROOT", tmp_path)
    calls = []
    monkeypatch.setitem(sys.modules, "sync_rlm_l4_early_dashboard",
                        SimpleNamespace(sync_once=lambda: calls.append(True) or {}))
    registry = tmp_path / "eval_out/early_submission_dashboard.json"
    for metadata in ({}, {"enabled": True, "run_id": "another-run"},
                     {"enabled": False, "run_id": "opencode_rlm_qwen35_9b_training15_l4_20260908"}):
        write_json(registry, metadata)
        summary.sync_opted_in_early_pilot()
    assert calls == []
    write_json(registry, {"enabled": True,
                         "run_id": "opencode_rlm_qwen35_9b_training15_l4_20260908"})
    summary.sync_opted_in_early_pilot()
    assert calls == [True]


def test_early_pilot_sync_failure_does_not_abort_gh_observer(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(summary, "ROOT", tmp_path)
    write_json(tmp_path / "eval_out/early_submission_dashboard.json", {
        "enabled": True, "run_id": "opencode_rlm_qwen35_9b_training15_l4_20260908"})

    def broken_sync():
        raise OSError("L4 transport unavailable")

    monkeypatch.setitem(sys.modules, "sync_rlm_l4_early_dashboard",
                        SimpleNamespace(sync_once=broken_sync))
    summary.sync_opted_in_early_pilot()
    assert "L4 transport unavailable" in capsys.readouterr().out


def test_early_pilot_sync_pauses_provider_stopped_history(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(summary, "ROOT", tmp_path)
    write_json(tmp_path / "eval_out/early_submission_dashboard.json", {
        "runs": {
            "stopped": {
                "enabled": True,
                "sync_paused": True,
                "run_id": "stopped-run",
                "sync_config": {"remote_host": "root@test"},
            },
        },
    })
    calls = []
    monkeypatch.setitem(sys.modules, "sync_rlm_l4_early_dashboard",
                        SimpleNamespace(sync_once=lambda **kwargs: calls.append(kwargs) or {}))

    summary.sync_opted_in_early_pilot()

    assert calls == []
    assert "provider stopped" in capsys.readouterr().out


def test_local_pair_observer_waits_for_treatment_dispatch_after_control_terminal(
    monkeypatch, tmp_path,
):
    monkeypatch.setattr(summary, "ROOT", tmp_path)
    pair = tmp_path / "runs" / "opencode_rlm_local9b_early_source_pair_training15_20260908" / "pair"
    archive = pair / "control"
    archive.mkdir(parents=True)
    (archive / "COMPLETED").write_text("control done\n", encoding="utf-8")
    pair.mkdir(parents=True, exist_ok=True)
    (pair / "PAIR_PLAN.json").write_text("{}\n", encoding="utf-8")
    registry = {
        "runs": {
            "opencode_rlm_local9b_early_source_pair_training15_20260908:control": {
                "enabled": True,
                "sync_config": {
                    "transport": "local",
                    "pair_run_id": "opencode_rlm_local9b_early_source_pair_training15_20260908",
                    "archive_root": str(archive),
                },
            },
        },
    }
    write_json(tmp_path / "eval_out/early_submission_dashboard.json", registry)
    monkeypatch.setitem(
        sys.modules,
        "observe_opencode_local9b_early_source_pair_training15",
        SimpleNamespace(PAIR_ROOT=pair),
    )

    # The control arm is terminal, but the pair has not yet emitted the
    # treatment dispatch or pair terminal marker.  The existing observer must
    # remain alive to discover that hand-off.
    assert summary._local9b_early_source_pair_should_keep_observing() is True
    (pair / "PAIR_TERMINAL").write_text("pair done\n", encoding="utf-8")
    assert summary._local9b_early_source_pair_should_keep_observing() is False


def test_early_registry_sync_passes_distinct_explicit_transport_for_second_run(
    monkeypatch, tmp_path, capsys,
):
    monkeypatch.setattr(summary, "ROOT", tmp_path)
    run_id = "opencode_original_random15_l4_uncapped_codeonly_20260908"
    sync_config = {
        "remote_host": "root@test",
        "remote_port": 40124,
        "ssh_key": "/tmp/test-key",
        "remote_run_root": "/workspace/" + run_id,
        "archive_root": str(tmp_path / "archive"),
        "plan_path": str(tmp_path / "PLAN.json"),
        "challenges_path": str(tmp_path / "challenges.json"),
        "solutions_path": str(tmp_path / "solutions.json"),
        "score_root": str(tmp_path / "scores"),
    }
    write_json(tmp_path / "eval_out/early_submission_dashboard.json", {
        "current_run": run_id,
        "runs": {
            "old": {"enabled": False, "run_id": "old"},
            run_id: {"enabled": True, "run_id": run_id,
                     "sync_config": sync_config},
        },
    })
    calls = []

    def fake_sync(**kwargs):
        calls.append(kwargs)
        return {"status": "running", "run_id": kwargs["run_id"]}

    monkeypatch.setitem(sys.modules, "sync_rlm_l4_early_dashboard",
                        SimpleNamespace(sync_once=fake_sync))
    summary.sync_opted_in_early_pilot()

    assert len(calls) == 1
    assert calls[0]["run_id"] == run_id
    assert calls[0]["remote_run_root"] == "/workspace/" + run_id
    assert "old" not in capsys.readouterr().out


def test_native_l4_sync_requires_dispatched_plan_registration(monkeypatch, tmp_path):
    monkeypatch.setattr(summary, "ROOT", tmp_path)
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "observe_vast_l4_original_native_random15_20260908",
        SimpleNamespace(sync_once=lambda: calls.append(True) or {"status": "running"}),
    )
    control = tmp_path / "eval_out" / summary.NATIVE_L4_CONTROL_NAME
    # A draft is intentionally insufficient to activate a remote sync.
    write_json(control / "PLAN_DRAFT.json", {"remote_root": "/workspace/v3"})
    summary.sync_opted_in_native_original_l4()
    assert calls == []
    # Only the registered plan activates the existing managed observer hook.
    write_json(control / "PLAN.json", {
        "run_id": summary.NATIVE_L4_CONTROL_NAME,
        "status": "running",
    })
    write_json(control / "DISPATCH_RECEIPT.json", {
        "remote": {"root": "/workspace/v3"},
    })
    summary.sync_opted_in_native_original_l4()
    assert calls == [True]


def test_native_l4_sync_pauses_after_authoritative_provider_stop(
    monkeypatch, tmp_path, capsys,
):
    monkeypatch.setattr(summary, "ROOT", tmp_path)
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "observe_vast_l4_original_native_random15_20260908",
        SimpleNamespace(sync_once=lambda: calls.append(True) or {"status": "running"}),
    )
    control = tmp_path / "eval_out" / summary.NATIVE_L4_CONTROL_NAME
    write_json(control / "PLAN.json", {
        "run_id": summary.NATIVE_L4_CONTROL_NAME,
        "instance_id": 50192591,
        "status": "running",
        "remote_root": "/workspace/v3",
    })
    write_json(tmp_path / "eval_out/vast_l4_joint_stop_20260908/API_STATUS.json", {
        "instances": [{"id": 50192591, "actual_status": "exited",
                       "intended_status": "stopped"}],
    })

    summary.sync_opted_in_native_original_l4()

    assert calls == []
    assert "provider stopped" in capsys.readouterr().out


def test_native_l4_sync_rejects_wrong_plan_run_id(monkeypatch, tmp_path):
    monkeypatch.setattr(summary, "ROOT", tmp_path)
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "observe_vast_l4_original_native_random15_20260908",
        SimpleNamespace(sync_once=lambda: calls.append(True) or {}),
    )
    control = tmp_path / "eval_out" / summary.NATIVE_L4_CONTROL_NAME
    write_json(control / "PLAN.json", {
        "run_id": "some-other-run",
        "status": "running",
        "remote_root": "/workspace/v3",
    })
    summary.sync_opted_in_native_original_l4()
    assert calls == []


def test_native_l4_sync_failure_is_contained(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(summary, "ROOT", tmp_path)
    control = tmp_path / "eval_out" / summary.NATIVE_L4_CONTROL_NAME
    write_json(control / "PLAN.json", {
        "run_id": summary.NATIVE_L4_CONTROL_NAME,
        "status": "running",
        "remote_root": "/workspace/v3",
    })

    def broken_sync():
        raise OSError("native L4 transport unavailable")

    monkeypatch.setitem(
        sys.modules,
        "observe_vast_l4_original_native_random15_20260908",
        SimpleNamespace(sync_once=broken_sync),
    )
    summary.sync_opted_in_native_original_l4()
    output = capsys.readouterr().out
    assert "native L4 transport unavailable" in output
    assert summary.NATIVE_L4_CONTROL_NAME in output


def test_crossmodel_queue_keeps_managed_observer_until_terminal_marker(
    monkeypatch, tmp_path,
):
    monkeypatch.setattr(summary, "ROOT", tmp_path)
    control = tmp_path / "eval_out/opencode_rlm_pseudocode_crossmodel_training15_20260908"
    archive = tmp_path / "archive" / "crossmodel"
    write_json(control / "DASHBOARD_SYNC.json", {
        "enabled": True,
        "archive_root": str(archive),
    })
    write_json(control / "DISPATCH_RECEIPT.json", {
        "status": "queue_process_dispatched",
    })
    assert summary._crossmodel_should_keep_observing() is True
    archive.mkdir(parents=True)
    (archive / "TERMINAL").write_text("terminal\n", encoding="utf-8")
    assert summary._crossmodel_should_keep_observing() is False


def test_completed_arm_with_unmetered_compaction_is_still_lower_bound():
    live={'status':'complete','tokens':{'available':True,'exact':True,'incomplete':False,'total':100}}
    result=summary._mark_active_tokens_lower_bound(live,unmetered_compaction=True)
    assert result['tokens']['total']==100
    assert result['tokens']['incomplete'] and not result['tokens']['exact']
    assert result['tokens']['native_compaction_usage_available'] is False


def test_retired_queue_does_not_keep_observer_alive_or_sync(monkeypatch,tmp_path):
    import json
    monkeypatch.setattr(summary,'ROOT',tmp_path)
    for name in ['opencode_rlm_pseudocode_crossmodel_training15_20260908','opencode_rlm_mixed_helper_gpu_smoke_20260908','opencode_rlm_all9b_training15_20260908']:
        control=tmp_path/'eval_out'/name;control.mkdir(parents=True)
        (control/'QUEUE_RETIREMENT.json').write_text(json.dumps({'run_id':name,'status':'retired_before_inference','started_marker_absent':True}))
    assert not summary._crossmodel_should_keep_observing()
    assert not summary._mixed_helper_gpu_smoke_should_keep_observing()
    assert not summary._all9b_training15_should_keep_observing()
    monkeypatch.setattr(summary.subprocess,'run',lambda *a,**k: (_ for _ in ()).throw(AssertionError('retired queue triggered subprocess')))
    summary.sync_opted_in_pseudocode_crossmodel()
    summary.sync_opted_in_mixed_helper_gpu_smoke()
    summary.sync_opted_in_all9b_training15()
