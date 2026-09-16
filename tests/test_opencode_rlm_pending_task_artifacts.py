"""Focused tests for the direct-RLM pending task-detail artifact fallback."""

import importlib.util
import json
from pathlib import Path
import shutil

import pytest


ROOT = Path(__file__).parents[1]
TASK_ID = "a1b2c3d4"


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def dashboard_module():
    spec = importlib.util.spec_from_file_location(
        "pending_task_artifacts_dashboard_test_module",
        ROOT / "scripts/serve_opencode_encoding_dashboard.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def direct_fixture(tmp_path: Path):
    run_id = "opencode_rlm27_pending_test"
    control = tmp_path / "eval_out" / run_id
    preparation = tmp_path / "preparation"
    archive = tmp_path / "archive"
    challenges = {
        TASK_ID: {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}],
        },
    }
    write_json(preparation / "bundle" / "challenges.json", challenges)
    write_json(preparation / "bundle" / "PLAN.json", {
        "run_id": run_id,
        "task_count": 1,
        "query_count": 1,
        "concurrency": 1,
    })
    scratch = archive / "text" / "pilot" / "scratch" / f"scratch_{TASK_ID}"
    (scratch / ".sandbox").mkdir(parents=True)
    (scratch / "solver.py").write_text(
        "def transform(grid):\n    return grid\n", encoding="utf-8",
    )
    (scratch / "training_repl_journal.jsonl").write_text(
        '{"kind":"training","ok":true}\n', encoding="utf-8",
    )
    (scratch / ".sandbox" / "solver.events.jsonl").write_text(
        '{"type":"tool_call","name":"arc_training_repl"}\n', encoding="utf-8",
    )
    (scratch / ".sandbox" / "opencode.raw.stdout").write_text(
        "candidate source emitted\n", encoding="utf-8",
    )
    (scratch / ".sandbox" / "opencode.stderr").write_text(
        "still running\n", encoding="utf-8",
    )
    (archive / "TERMINAL").write_text("1789015513.9\n", encoding="utf-8")
    return run_id, control, preparation, archive


def test_pending_direct_task_detail_reads_bounded_artifacts_as_censored(monkeypatch, tmp_path):
    module = dashboard_module()
    run_id, control, preparation, archive = direct_fixture(tmp_path)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_RUN_ID", run_id)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_CONTROL", control)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_PREPARATION", preparation)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_ARCHIVE", archive)

    detail = module.research_task_detail(
        "rlm27earlycoderecovery", "text", TASK_ID,
    )

    assert detail["status"] == "censored"
    assert detail["provisional"] is True
    assert detail["scored"] is False
    assert detail["official_score_claim"] is False
    assert detail["score_status"] == "censored_unscored"
    assert "def transform" in detail["source"]
    assert detail["tool_trace"][0]["name"] == "arc_training_repl"
    assert detail["output"] == "candidate source emitted\n"
    assert detail["training_repl_journal"]["entries"] == [
        {"kind": "training", "ok": True},
    ]
    assert detail["error"] == "still running\n"
    assert detail["artifacts"]["available"] is True
    assert detail["artifacts"]["files"]["solver.py"]["truncated"] is False
    assert detail["gold"] is None


def test_pending_artifacts_reject_task_traversal_and_symlink(monkeypatch, tmp_path):
    module = dashboard_module()
    _run_id, _control, _preparation, archive = direct_fixture(tmp_path)
    record_dir = archive / "text" / "pilot"
    outside = tmp_path / "outside.txt"
    outside.write_text("must not be exposed\n", encoding="utf-8")
    symlink = record_dir / "scratch" / f"scratch_{TASK_ID}" / ".sandbox" / "evil.events.jsonl"
    symlink.symlink_to(outside)

    traversal = module._pending_task_artifacts(record_dir, "../outside")
    assert traversal["available"] is False
    assert traversal["files"] == {}

    artifacts = module._pending_task_artifacts(record_dir, TASK_ID)
    assert "evil.events.jsonl" not in artifacts["files"]
    assert "must not be exposed" not in json.dumps(artifacts)


def test_pending_detail_keeps_solution_labels_host_side_until_terminal(monkeypatch, tmp_path):
    module = dashboard_module()
    run_id, control, preparation, archive = direct_fixture(tmp_path)
    (archive / "TERMINAL").unlink()
    write_json(tmp_path / "data" / "arc-agi-2_evaluation_solutions.json", {
        TASK_ID: [[[9]]],
    })
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_RUN_ID", run_id)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_CONTROL", control)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_PREPARATION", preparation)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_ARCHIVE", archive)

    detail = module.research_task_detail(
        "rlm27earlycoderecovery", "text", TASK_ID,
    )

    assert detail["status"] == "pending"
    assert detail["query_labels_released"] is False
    assert detail["gold"] is None
    assert detail["source"]


@pytest.mark.parametrize(
    ("top2_points", "outcome"),
    [(1.0, "pass"), (0.0, "fail"), (0.5, "partial")],
)
def test_live_complete_record_uses_host_checkpoint_score_without_releasing_gold(
    monkeypatch, tmp_path, top2_points, outcome,
):
    module = dashboard_module()
    run_id, control, preparation, archive = direct_fixture(tmp_path)
    (archive / "TERMINAL").unlink()
    record_dir = archive / "text" / "pilot"
    write_json(record_dir / "records.json", {
        "records": [{
            "task_id": TASK_ID,
            "test_index": 0,
            "attempt_1": [[0]],
            "attempt_2": [[0]],
            "prompt": "label-free synthetic prompt",
        }],
    })
    checkpoint = archive / "host_observer" / "live_score" / "checkpoints" / "text"
    write_json(checkpoint / "checkpoint-1.receipt.json", {
        "checkpoint_id": "checkpoint-1",
        "checkpoint_sequence": 1,
        "observed_unix": 123.0,
        "score_status": "interim",
        "task_scores": [{
            "task_id": TASK_ID,
            "status": "complete",
            "complete": True,
            "query_count": 1,
            "completed_queries": 1,
            "top1_points": 0.0,
            "top2_points": top2_points,
        }],
    })
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_RUN_ID", run_id)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_CONTROL", control)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_PREPARATION", preparation)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_ARCHIVE", archive)

    detail = module.research_task_detail(
        "rlm27earlycoderecovery", "text", TASK_ID,
    )

    assert detail["status"] == "complete"
    assert detail["provisional"] is False
    assert detail["scored"] is True
    assert detail["score_status"] == "interim"
    assert detail["official_score_claim"] is False
    assert detail["official_equivalent_top1_points"] == 0.0
    assert detail["official_equivalent_top2_points"] == top2_points
    assert detail["score_outcome"] == outcome
    assert detail["query_labels_released"] is False
    assert detail["gold"] is None
    assert detail["host_score_checkpoint"]["checkpoint_id"] == "checkpoint-1"


def test_live_record_without_complete_host_checkpoint_stays_provisional(
    monkeypatch, tmp_path,
):
    module = dashboard_module()
    run_id, control, preparation, archive = direct_fixture(tmp_path)
    (archive / "TERMINAL").unlink()
    record_dir = archive / "text" / "pilot"
    write_json(record_dir / "records.json", {
        "records": [{"task_id": TASK_ID, "test_index": 0, "attempt_1": [[0]]}],
    })
    checkpoint = archive / "host_observer" / "live_score" / "checkpoints" / "text"
    write_json(checkpoint / "checkpoint-1.receipt.json", {
        "checkpoint_id": "checkpoint-1",
        "checkpoint_sequence": 1,
        "observed_unix": 123.0,
        "score_status": "interim",
        "task_scores": [{
            "task_id": TASK_ID,
            "status": "pending",
            "complete": False,
            "query_count": 1,
            "completed_queries": 0,
            "top1_points": None,
            "top2_points": None,
        }],
    })
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_RUN_ID", run_id)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_CONTROL", control)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_PREPARATION", preparation)
    monkeypatch.setattr(module, "RLM27_EARLYCODE_RECOVERY_ARCHIVE", archive)

    detail = module.research_task_detail(
        "rlm27earlycoderecovery", "text", TASK_ID,
    )

    assert detail["status"] == "pending"
    assert detail["provisional"] is True
    assert detail["scored"] is False
    assert detail["score_status"] == "pending_unscored"
    assert detail["official_equivalent_top2_points"] is None
    assert detail["score_outcome"] is None
    assert detail["gold"] is None


def test_pending_artifact_reads_are_bounded(monkeypatch, tmp_path):
    module = dashboard_module()
    _run_id, _control, _preparation, archive = direct_fixture(tmp_path)
    solver = (
        archive / "text" / "pilot" / "scratch" / f"scratch_{TASK_ID}" / "solver.py"
    )
    solver.write_text("x" * (module._PENDING_ARTIFACT_MAX_BYTES + 4096), encoding="utf-8")

    artifacts = module._pending_task_artifacts(archive / "text" / "pilot", TASK_ID)

    assert artifacts["files"]["solver.py"]["truncated"] is True
    assert len(artifacts["files"]["solver.py"]["text"].encode("utf-8")) <= (
        module._PENDING_ARTIFACT_MAX_BYTES
    )


def test_pending_outer_airv_task_detail_uses_latest_sample_root(monkeypatch, tmp_path):
    module = dashboard_module()
    _run_id, _control, _preparation, archive = direct_fixture(tmp_path)
    record_dir = archive / "text" / "pilot"
    shutil.rmtree(record_dir / "scratch" / f"scratch_{TASK_ID}")
    sample_root = (
        record_dir / "scratch" / "airv_views" / TASK_ID
        / "rot90-0001" / f"scratch_{TASK_ID}"
    )
    (sample_root / ".sandbox").mkdir(parents=True)
    (sample_root / "solver.py").write_text(
        "def transform(grid):\n    return [[7]]\n", encoding="utf-8",
    )
    (sample_root / "training_repl_journal.jsonl").write_text(
        '{"kind":"training","sample":"rot90-0001"}\n', encoding="utf-8",
    )
    (sample_root / ".sandbox" / "opencode.raw.stdout").write_text(
        "outer sample output\n", encoding="utf-8",
    )

    artifacts = module._pending_task_artifacts(record_dir, TASK_ID)

    assert artifacts["available"] is True
    assert artifacts["root"].endswith(
        f"airv_views/{TASK_ID}/rot90-0001/scratch_{TASK_ID}"
    )
    assert "return [[7]]" in artifacts["solver_source"]
    assert artifacts["raw_stdout"] == "outer sample output\n"
    assert artifacts["training_repl_journal"]["entries"] == [
        {"kind": "training", "sample": "rot90-0001"},
    ]
