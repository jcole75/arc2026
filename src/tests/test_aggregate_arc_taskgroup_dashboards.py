from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aggregate_arc_taskgroup_dashboards as aggregate  # noqa: E402


def _settings(**updates):
    result = {
        "model_id": "qwen38-nvfp4",
        "context_size": 65536,
        "output_limit": 32768,
        "stage_timeout": 1800.0,
        "solver_tool_first": False,
        "solver_use_precommit_reasoning": False,
        "reconcile_valid_code_discrepancy": False,
        "reconcile_after_failed_runtime_recovery": False,
    }
    result.update(updates)
    return result


def _task(task_id: str, *, complete=True, attempt_1=None, attempt_2=None, gold=None):
    if gold is None:
        gold = [[1]]
    return {
        "task_id": task_id,
        "phase": "complete" if complete else "code",
        "test_count": 1,
        "completed_queries": 1 if complete else 0,
        "protocol_clean": True if complete else None,
        "seconds": 10.0 if complete else None,
        "runtime_recovery_ran": False,
        "reconciliation_ran": False,
        "precommit_available": complete,
        "queries": [
            {
                "test_index": 0,
                "input": [[0]],
                "gold": gold,
                "attempt_1": attempt_1,
                "attempt_2": attempt_2,
                # Deliberately wrong: aggregate must recompute these.
                "top1_correct": False,
                "top2_correct": False,
                "top2_only": False,
            }
        ],
        "train": [{"input": [[0]], "output": [[1]]}],
        "stages": [{"name": "solver", "seconds": 5.0, "reasoning": "kept", "tool_trace": []}],
        "solver_source_final": "def transform(grid): return [[1]]",
        "audit": {
            "protocol_clean": True,
            "attempted_but_blocked": [],
            "workspace_preflight": {
                "passed": True,
                "runtime_tool": {"sha256": "abc", "symlink": False},
            },
        },
    }


def _write(path: Path, tasks, *, settings=None, active=False):
    path.write_text(
        json.dumps(
            {
                "updated_at": "2026-08-26 00:00:00Z",
                "source": "fixture",
                "state": {"active": active, "final": not active},
                "protocol": {"concurrency": 2, "settings": settings or _settings()},
                "tasks": tasks,
            }
        )
    )
    return path


def test_aggregate_recomputes_fractional_score_and_preserves_payload(tmp_path):
    first = _write(tmp_path / "a.json", [_task("a", attempt_1=[[1]])])
    second = _write(
        tmp_path / "b.json",
        [
            _task("b", attempt_1=[[0]], attempt_2=[[1]]),
            _task("c", complete=False),
        ],
        active=True,
    )

    result = aggregate.aggregate_dashboards([first, second], updated_at="fixed")

    assert result["metrics"]["completed_tasks"] == 2
    assert result["metrics"]["completed_protocol_clean_tasks"] == 2
    assert result["metrics"]["expected_tasks"] == 3
    assert result["metrics"]["query_top1"] == 1
    assert result["metrics"]["query_top2"] == 2
    assert result["metrics"]["query_top2_only_lift"] == 1
    assert result["metrics"]["official_top1_points"] == 1.0
    assert result["metrics"]["official_top2_points"] == 2.0
    assert result["metrics"]["official_task_macro_top1"] == pytest.approx(1 / 3)
    assert result["metrics"]["official_task_macro_top2"] == pytest.approx(2 / 3)
    assert result["metrics"]["strict_no_test_execution_top1_points"] == 1.0
    assert result["metrics"]["strict_no_test_execution_top2_points"] == 2.0
    assert result["metrics"]["fully_solved_tasks_top1"] == 1
    assert result["metrics"]["fully_solved_tasks_top2"] == 2
    assert result["metrics"]["pending_tasks"] == 1
    assert result["tasks"][0]["train"]
    assert result["tasks"][0]["stages"][0]["reasoning"] == "kept"
    assert "def transform" in result["tasks"][0]["solver_source_final"]
    assert result["tasks"][2]["phase"] == "code"
    assert result["aggregate_metrics"]["runtime_seconds"]["p50"] == 10.0
    assert result["state"]["wall_seconds"] is None
    assert result["state"]["aggregate_task_seconds"] == 20.0
    assert result["state"]["vllm_running"] is None
    assert result["state"]["vllm_waiting"] is None
    assert result["state"]["vllm_preemptions"] is None
    assert result["state"]["source_vllm_metrics_not_aggregated"] is True
    assert result["protocol"]["concurrency"] == "source-dependent across 2 runs"


def test_aggregate_strict_score_excludes_solver_output_inspection(tmp_path):
    clean = _task("a", attempt_1=[[1]])
    inspected = _task("b", attempt_1=[[1]])
    inspected["solver_output_inspection"] = True
    path = _write(tmp_path / "source.json", [clean, inspected])

    result = aggregate.aggregate_dashboards([path])

    assert result["metrics"]["official_top1_points"] == 2.0
    assert result["metrics"]["strict_no_test_execution_top1_points"] == 1.0
    assert result["metrics"]["solver_output_inspection_top1_points"] == 1.0


def test_duplicate_task_ids_are_rejected(tmp_path):
    first = _write(tmp_path / "a.json", [_task("same")])
    second = _write(tmp_path / "b.json", [_task("same")])
    with pytest.raises(ValueError, match="duplicate task_id same"):
        aggregate.aggregate_dashboards([first, second])


@pytest.mark.parametrize(
    ("update", "match"),
    [
        ({"output_limit": 16384}, "output_limit"),
        ({"solver_tool_first": True}, "solver_tool_first"),
        ({"solver_use_precommit_reasoning": True}, "solver_use_precommit_reasoning"),
        ({"reconcile_valid_code_discrepancy": True}, "reconcile_valid_code_discrepancy"),
    ],
)
def test_nonproduction_settings_are_rejected(tmp_path, update, match):
    path = _write(tmp_path / "bad.json", [_task("a")], settings=_settings(**update))
    with pytest.raises(ValueError, match=match):
        aggregate.aggregate_dashboards([path])


def test_explicit_mismatch_override_is_recorded(tmp_path):
    path = _write(
        tmp_path / "bad.json",
        [_task("a")],
        settings=_settings(output_limit=16384),
    )
    result = aggregate.aggregate_dashboards([path], allow_settings_mismatch=True)
    assert result["aggregate_policy"]["settings_mismatch_allowed"] is True


def test_explicit_expected_settings_validate_nondefault_candidate(tmp_path):
    candidate = _settings(context_size=16384, output_limit=12288, stage_timeout=3600)
    first = _write(tmp_path / "a.json", [_task("a")], settings=candidate)
    second = _write(tmp_path / "b.json", [_task("b")], settings=candidate)

    result = aggregate.aggregate_dashboards(
        [first, second],
        expected_settings={
            "model_id": "qwen38-nvfp4",
            "context_size": 16384,
            "output_limit": 12288,
            "stage_timeout": 3600,
            "solver_tool_first": False,
            "solver_use_precommit_reasoning": False,
            "reconcile_valid_code_discrepancy": False,
            "reconcile_after_failed_runtime_recovery": False,
        },
    )

    assert result["metrics"]["completed_tasks"] == 2
    assert result["aggregate_policy"]["settings_mismatch_allowed"] is False
    assert result["aggregate_policy"]["expected_settings"]["context_size"] == 16384


def test_explicit_expected_settings_reject_drift(tmp_path):
    path = _write(
        tmp_path / "bad.json",
        [_task("a")],
        settings=_settings(context_size=16384, output_limit=12288),
    )
    with pytest.raises(ValueError, match="context_size"):
        aggregate.aggregate_dashboards(
            [path], expected_settings={"context_size": 32768, "output_limit": 12288}
        )


def test_unclean_completed_task_is_rejected_by_default(tmp_path):
    task = _task("a")
    task["protocol_clean"] = False
    path = _write(tmp_path / "unclean.json", [task])
    with pytest.raises(ValueError, match="not protocol_clean"):
        aggregate.aggregate_dashboards([path])


def test_cli_writes_json_and_full_existing_html(tmp_path, monkeypatch):
    source = _write(tmp_path / "source.json", [_task("a", attempt_1=[[1]])])
    output = tmp_path / "aggregate.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["aggregate", str(source), "--output-json", str(output)],
    )
    assert aggregate.main() == 0
    payload = json.loads(output.read_text())
    html = output.with_suffix(".html").read_text()
    assert payload["tasks"][0]["stages"][0]["reasoning"] == "kept"
    assert "ARC-2 / grouped task solver" in html
    assert "Aggregate audit summary" in html
    assert "Aggregate task-seconds" in html
    assert "cross-shard wall time unavailable" in html
    assert "def transform" in html
