import json
from pathlib import Path

from scripts import watch_rlm_pseudocode_recovery_coders as watcher


def _checkpoint(capture_root: Path, stage: str, snapshot_id: str) -> Path:
    checkpoint = (
        capture_root / stage / "executions" / watcher.EXECUTION_ID
        / "predictions" / "snapshots" / snapshot_id
    )
    checkpoint.mkdir(parents=True)
    (checkpoint / "COMPLETE.json").write_text(
        json.dumps({"snapshot_id": snapshot_id, "status": "complete"}) + "\n",
        encoding="utf-8",
    )
    return checkpoint


def _fake_score(*, checkpoint_dir, solutions_path, output_root):
    marker = json.loads((checkpoint_dir / "COMPLETE.json").read_text(encoding="utf-8"))
    values = {
        "a": (2.0, 3.0, 1, 20.0),
        "b": (1.0, 1.5, 2, 30.0),
    }
    top1, top2, available, seconds = values[marker["snapshot_id"]]
    assert solutions_path.name == "solutions.json"
    assert output_root.name == "host_scores"
    return {
        "binding": {"checkpoint_id": marker["snapshot_id"]},
        "expected_tasks": watcher.ORIGINAL_DENOMINATOR_TASKS,
        "available_queries": available,
        "top1_points": top1,
        "top2_points": top2,
        "official_equivalent_top1": top1 / 15,
        "official_equivalent_top2": top2 / 15,
        "startup_inclusive_seconds": seconds,
        "submission_durable_unix": 100.0 + seconds,
    }


def test_stage_curve_scores_completed_snapshots_outside_prediction_tree(tmp_path):
    solutions = tmp_path / "solutions.json"
    solutions.write_text("{}\n", encoding="utf-8")
    _checkpoint(tmp_path, "coder27", "b")
    _checkpoint(tmp_path, "coder27", "a")

    curve = watcher.score_early_stage(
        "coder27", capture_root=tmp_path, solutions_path=solutions,
        score_fn=_fake_score, generated_unix=123.0,
    )

    assert curve["status"] == "ok"
    assert curve["generated_unix"] == 123.0
    assert curve["denominator_tasks"] == 15
    assert curve["selection_or_scheduling_feedback"] is False
    assert curve["teacher_charge_separate"] is True
    assert [row["snapshot_id"] for row in curve["curve"]] == ["a", "b"]
    assert curve["latest_scored_snapshot_id"] == "b"
    assert curve["curve"][0]["top2_points"] == 3.0
    assert curve["curve"][0]["official_equivalent_top2"] == 0.2
    score_root = tmp_path / "coder27" / "executions" / watcher.EXECUTION_ID / "host_scores"
    assert score_root.is_dir()
    assert not list(
        (tmp_path / "coder27" / "executions" / watcher.EXECUTION_ID / "predictions" / "snapshots")
        .glob("*/HOST_SCORE_CURVE.json")
    )
    published = json.loads(
        (tmp_path / "coder27" / "executions" / watcher.EXECUTION_ID / "HOST_SCORE_CURVE.json")
        .read_text(encoding="utf-8")
    )
    assert published == curve


def test_stage_curve_keeps_scoring_failures_unavailable_instead_of_zero(tmp_path):
    solutions = tmp_path / "solutions.json"
    solutions.write_text("{}\n", encoding="utf-8")
    _checkpoint(tmp_path, "coder9", "a")
    _checkpoint(tmp_path, "coder9", "bad")

    def score(*, checkpoint_dir, solutions_path, output_root):
        if checkpoint_dir.name == "bad":
            raise ValueError("checkpoint hash mismatch")
        return _fake_score(
            checkpoint_dir=checkpoint_dir, solutions_path=solutions_path, output_root=output_root,
        )

    curve = watcher.score_early_stage(
        "coder9", capture_root=tmp_path, solutions_path=solutions,
        score_fn=score, generated_unix=456.0,
    )

    assert curve["status"] == "partial"
    assert [row["snapshot_id"] for row in curve["curve"]] == ["a"]
    assert curve["latest_scored_snapshot_id"] == "a"
    assert curve["errors"] == [{
        "status": "unavailable", "snapshot_id": "bad",
        "error_type": "ValueError", "error": "checkpoint hash mismatch",
    }]
    assert all(row["snapshot_id"] != "bad" for row in curve["curve"])


def test_stage_curve_rejects_non_original_denominator_without_zero_score(tmp_path):
    solutions = tmp_path / "solutions.json"
    solutions.write_text("{}\n", encoding="utf-8")
    _checkpoint(tmp_path, "coder27", "a")

    def wrong_denominator(*, checkpoint_dir, solutions_path, output_root):
        return {"binding": {"checkpoint_id": "a"}, "expected_tasks": 14}

    curve = watcher.score_early_stage(
        "coder27", capture_root=tmp_path, solutions_path=solutions,
        score_fn=wrong_denominator, generated_unix=789.0,
    )

    assert curve["status"] == "unavailable"
    assert curve["curve"] == []
    assert curve["latest_scored_snapshot_id"] is None
    assert curve["errors"][0]["error_type"] == "ValueError"
    assert "original 15-task panel" in curve["errors"][0]["error"]


def _terminal_observer_fixture(tmp_path):
    archive = tmp_path / "archive"
    capture = tmp_path / "capture"
    archive.mkdir()
    (archive / "LIVE_STATUS.json").write_text(
        json.dumps({"status": "complete_recovery_cohort"}) + "\n", encoding="utf-8",
    )
    command = [
        "python3", "-u", watcher.CAPTURE_WATCH_SCRIPT,
        "--stage", watcher.CAPTURE_WATCH_STAGE,
        "--execution-id", watcher.EXECUTION_ID,
        "--interval", "45",
    ]
    launch = capture / watcher.CAPTURE_WATCH_LAUNCH
    launch.parent.mkdir(parents=True)
    launch.write_text(json.dumps({"pid": 1234, "command": command}) + "\n", encoding="utf-8")
    status = capture / watcher.CAPTURE_WATCH_STAGE / watcher.CAPTURE_WATCH_STATUS
    status.parent.mkdir(parents=True)
    return archive, capture, command, status


def test_terminal_parent_waits_for_registered_live_capture_final_scan(tmp_path, monkeypatch):
    archive, capture, command, status = _terminal_observer_fixture(tmp_path)
    status.write_text(json.dumps({"state": "captured", "execution_id": watcher.EXECUTION_ID}) + "\n")
    monkeypatch.setattr(watcher, "_read_proc_cmdline", lambda pid, proc_root: command)
    sync_calls = []
    monkeypatch.setattr(watcher.observer, "sync_once", lambda **kwargs: sync_calls.append(kwargs) or {"status": "ok"})
    monkeypatch.setattr(
        watcher, "score_early_predictions",
        lambda **kwargs: {stage: {"status": "ok"} for stage in watcher.STAGES},
    )
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        status.write_text(
            json.dumps({"state": "complete", "execution_id": watcher.EXECUTION_ID}) + "\n",
        )

    monkeypatch.setattr(watcher.time, "sleep", sleep)
    assert watcher.main([
        "--archive-root", str(archive), "--capture-root", str(capture),
        "--poll-seconds", "0.1",
    ]) == 0
    assert len(sync_calls) == 2
    assert sleeps == [0.1]


def test_terminal_parent_exits_when_capture_watcher_reports_complete(tmp_path, monkeypatch):
    archive, capture, command, status = _terminal_observer_fixture(tmp_path)
    status.write_text(json.dumps({"state": "complete", "execution_id": watcher.EXECUTION_ID}) + "\n")
    monkeypatch.setattr(watcher, "_read_proc_cmdline", lambda pid, proc_root: command)
    sync_calls = []
    monkeypatch.setattr(watcher.observer, "sync_once", lambda **kwargs: sync_calls.append(kwargs) or {"status": "ok"})
    monkeypatch.setattr(
        watcher, "score_early_predictions",
        lambda **kwargs: {stage: {"status": "ok"} for stage in watcher.STAGES},
    )
    sleeps = []
    monkeypatch.setattr(watcher.time, "sleep", lambda seconds: sleeps.append(seconds))
    assert watcher.main([
        "--archive-root", str(archive), "--capture-root", str(capture),
        "--poll-seconds", "0.1",
    ]) == 0
    assert len(sync_calls) == 1
    assert sleeps == []


def test_capture_completion_between_score_and_exit_gets_final_score_pass(tmp_path, monkeypatch):
    archive, capture, command, status = _terminal_observer_fixture(tmp_path)
    status.write_text(json.dumps({'state': 'captured', 'execution_id': watcher.EXECUTION_ID}))
    monkeypatch.setattr(watcher, '_read_proc_cmdline', lambda pid, proc_root: command)
    monkeypatch.setattr(watcher.observer, 'sync_once', lambda **kwargs: {'status': 'ok'})
    scored_states = []

    def score(**kwargs):
        scored_states.append(json.loads(status.read_text())['state'])
        # The final capture lands just after the first scoring scan.
        status.write_text(json.dumps({'state': 'complete', 'execution_id': watcher.EXECUTION_ID}))
        return {stage: {'status': 'ok'} for stage in watcher.STAGES}

    monkeypatch.setattr(watcher, 'score_early_predictions', score)
    assert watcher.main(['--archive-root', str(archive), '--capture-root', str(capture)]) == 0
    assert scored_states == ['captured', 'complete']
