from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from watch_vast_l4fix4_dashboard import (  # noqa: E402
    load_vast_snapshot,
    render_html,
    write_panel,
)


def _write(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_snapshot_merges_explicit_status_and_archive_without_labels(tmp_path: Path) -> None:
    status = _write(
        tmp_path / "LIVE_STATUS.json",
        {
            "state": "running",
            "updated_at": "2026-09-07T15:00:00Z",
            "tasks": [
                {
                    "task_id": "a",
                    "phase": "code",
                    "status": "running",
                    "prompt": "derive the transformation",
                    "tokens": {"prompt": 100, "completion": 200, "total": 300},
                },
                {"task_id": "b", "phase": "queued"},
            ],
        },
    )
    records = _write(
        tmp_path / "records.json",
        {
            "records": [
                {
                    "task_id": "a",
                    "test_index": 0,
                    "top1_correct": True,
                    "top2_correct": True,
                    "input": [[1, 0]],
                    "attempt_1": [[0, 1]],
                    "prompt": "derive the transformation",
                    "content": "def transform(grid): ...",
                    "usage": {"prompt_tokens": 11, "completion_tokens": 22},
                    "seconds": 4.5,
                    "gold": [[9, 9]],
                }
            ]
        },
    )
    config = _write(
        tmp_path / "config.json",
        {
            "schema_version": "vast-l4fix4-dashboard-v1",
            "run_id": "vastl4fix4",
            "title": "Vast L4 fix4",
            "display_source": "public-eval execution smoke",
            "status_path": str(status),
            "records_path": str(records),
            "archive_root": "/media/jcole75/8T/arc2026-runs/vastl4fix4",
        },
    )

    snapshot = load_vast_snapshot(config)

    assert snapshot["run_id"] == "vastl4fix4"
    assert snapshot["state"]["active"] is True
    assert snapshot["metrics"]["expected_tasks"] == 2
    assert snapshot["metrics"]["completed_tasks"] == 0
    assert snapshot["tasks"][0]["task_id"] == "a"
    assert snapshot["tasks"][0]["phase"] == "code"
    assert snapshot["tasks"][0]["top1"] is True
    assert snapshot["tasks"][0]["tokens"] == {"prompt": 100, "completion": 200, "total": 300}
    assert snapshot["tasks"][0]["queries"][0]["tokens"]["total"] == 33
    assert "gold" not in snapshot["tasks"][0]["queries"][0]
    assert snapshot["tasks"][0]["boards"]
    assert snapshot["tasks"][1]["phase"] == "queued"
    assert "public-eval execution smoke" in snapshot["display_source"]


def test_provider_actual_status_wins_over_provider_namespace_state(tmp_path: Path) -> None:
    status = _write(
        tmp_path / "LIVE_STATUS.json",
        {
            "actual_status": "running",
            "cur_state": "running",
            "state": "provider_running",
            "observed_unix": 1788790491.0,
            "tasks": [],
        },
    )
    config = _write(
        tmp_path / "config.json",
        {"status_path": str(status), "run_id": "vastl4fix4"},
    )

    snapshot = load_vast_snapshot(config)

    assert snapshot["state"]["name"] == "running"
    assert snapshot["state"]["active"] is True
    assert snapshot["state"]["queued"] is False


def test_expected_smoke_ids_render_as_runtime_setup_placeholders(tmp_path: Path) -> None:
    config = _write(
        tmp_path / "config.json",
        {
            "run_id": "vastl4fix4",
            "state": "running",
            "expected_tasks": 4,
            "expected_task_ids": ["a", "b", "c", "d"],
        },
    )

    snapshot = load_vast_snapshot(config)

    assert snapshot["metrics"]["expected_tasks"] == 4
    assert [task["task_id"] for task in snapshot["tasks"]] == ["a", "b", "c", "d"]
    assert {task["phase"] for task in snapshot["tasks"]} == {"runtime_setup"}


def test_scratch_directories_upgrade_live_placeholders_to_generating(tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    (archive / "scratch" / "scratch_a").mkdir(parents=True)
    config = _write(
        tmp_path / "config.json",
        {
            "run_id": "vastl4fix4",
            "state": "running",
            "archive_root": str(archive),
            "expected_tasks": 1,
            "expected_task_ids": ["a"],
            "tasks": [{"task_id": "a", "phase": "runtime_setup", "status": "pending"}],
        },
    )

    snapshot = load_vast_snapshot(config)

    assert snapshot["tasks"][0]["phase"] == "generating"
    assert snapshot["metrics"]["phase_counts"] == {"generating": 1}


def test_retry_panel_reports_prior_setup_failure_and_keeps_new_tasks_pending(tmp_path: Path) -> None:
    config = _write(
        tmp_path / "config.json",
        {
            "run_id": "vastl4fix4-retry2",
            "attempt_number": 2,
            "state": "queued",
            "expected_tasks": 2,
            "expected_task_ids": ["a", "b"],
            "prior_attempts": [{
                "run_id": "vastl4fix4-retry1",
                "status": "setup_failed",
                "model_results": False,
                "archive_root": "/media/jcole75/8T/arc2026-runs/old",
            }],
        },
    )

    snapshot = load_vast_snapshot(config)

    assert snapshot["attempt_number"] == 2
    assert snapshot["state"]["queued"] is True
    assert {task["phase"] for task in snapshot["tasks"]} == {"runtime_setup"}
    assert any("no model results were produced" in warning for warning in snapshot["warnings"])
    assert snapshot["prior_attempts"][0]["model_results"] is False


def test_archive_fallback_reads_only_named_root_files(tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    nested = archive / "nested"
    nested.mkdir(parents=True)
    _write(nested / "records.json", {"records": [{"task_id": "should-not-load", "phase": "complete"}]})
    config = _write(
        tmp_path / "config.json",
        {"archive_root": str(archive), "state": "queued", "tasks": [{"task_id": "a"}]},
    )

    snapshot = load_vast_snapshot(config)

    assert [task["task_id"] for task in snapshot["tasks"]] == ["a"]
    assert snapshot["warnings"]


def test_official_scores_are_fractional_and_host_only(tmp_path: Path) -> None:
    status = _write(
        tmp_path / "LIVE_STATUS.json",
        {"state": "running", "expected_task_ids": ["a", "b"]},
    )
    solutions = _write(
        tmp_path / "solutions.json",
        {"a": [[[1]], [[2]]], "b": [[[3]]]},
    )
    records = _write(
        tmp_path / "records.json",
        {
            "records": [
                {"task_id": "a", "test_index": 0, "attempt_1": [[1]], "attempt_2": [[0]], "seconds": 4.0},
                {"task_id": "a", "test_index": 1, "attempt_1": [[0]], "attempt_2": [[2]], "seconds": 4.0},
                {"task_id": "b", "test_index": 0, "attempt_1": [[3]], "attempt_2": [[0]], "seconds": 3.0},
            ]
        },
    )
    config = _write(
        tmp_path / "config.json",
        {
            "status_path": str(status),
            "records_path": str(records),
            "host_solutions_path": str(solutions),
            "expected_tasks": 2,
            "expected_task_ids": ["a", "b"],
        },
    )

    snapshot = load_vast_snapshot(config)

    metrics = snapshot["metrics"]
    assert metrics["official_score_status"] == "available"
    assert metrics["official_top1_points"] == 1.5
    assert metrics["official_top2_points"] == 2.0
    assert metrics["official_task_macro_top1"] == 0.75
    assert metrics["official_task_macro_top2"] == 1.0
    assert snapshot["tasks"][0]["official_top1_points"] == 0.5
    assert snapshot["tasks"][0]["official_top2_points"] == 1.0
    assert snapshot["tasks"][0]["queries"][1]["official_top2"] is True
    assert "solutions" not in snapshot["tasks"][0]["queries"][0]
    assert snapshot["official_score"]["source"]["host_only"] is True


def test_official_score_waits_for_a_complete_task(tmp_path: Path) -> None:
    solutions = _write(tmp_path / "solutions.json", {"a": [[[1]], [[2]]]})
    records = _write(
        tmp_path / "records.json",
        {"records": [{"task_id": "a", "test_index": 0, "attempt_1": [[1]], "seconds": 2.0}]},
    )
    config = _write(
        tmp_path / "config.json",
        {
            "records_path": str(records),
            "host_solutions_path": str(solutions),
            "expected_task_ids": ["a"],
        },
    )

    snapshot = load_vast_snapshot(config)

    assert snapshot["metrics"]["official_score_status"] == "pending"
    assert snapshot["metrics"]["official_top1_points"] == 0.0
    assert snapshot["tasks"][0]["official_top1_points"] is None


def test_render_includes_progress_tokens_prompt_boards_and_navigation(tmp_path: Path) -> None:
    config = _write(
        tmp_path / "config.json",
        {
            "title": "Vast L4 fix4",
            "state": "complete",
            "tasks": [
                {
                    "task_id": "a",
                    "phase": "complete",
                    "pass": True,
                    "top1": True,
                    "top2": True,
                    "prompt": "visible prompt",
                    "output": "visible output",
                    "boards": [{"label": "Input", "grid": [[1, 2]]}],
                    "tokens": {"prompt": 10, "completion": 20, "total": 30},
                }
            ],
        },
    )

    html = render_html(load_vast_snapshot(config), refresh_seconds=17)

    assert 'content="17"' in html
    assert "Current GH200 overview" in html
    assert "Official top-1 points" in html
    assert "Prompt tok" in html
    assert "visible prompt" in html
    assert "Input" in html
    assert "official host-side top-1/top-2" in html


def test_write_panel_emits_detail_and_index_without_remote_access(tmp_path: Path, monkeypatch) -> None:
    config = _write(
        tmp_path / "config.json",
        {"run_id": "vastl4fix4", "state": "queued", "tasks": [{"task_id": "a"}]},
    )
    output = tmp_path / "grouped-vastl4fix4.html"
    import watch_arc_taskgroup_dashboard as grouped

    monkeypatch.setattr(grouped, "update_run_index", lambda _path: None)

    snapshot = write_panel(config, output, refresh_seconds=30)

    assert snapshot["run_id"] == "vastl4fix4"
    assert output.is_file()
    index = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert index["index_title"] == "Vast L4 fix4"
    assert index["state"]["queued"] is True
    assert "grouped-vastl4fix4" in output.read_text(encoding="utf-8")
