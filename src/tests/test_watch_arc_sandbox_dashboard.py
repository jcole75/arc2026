from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from watch_arc_sandbox_dashboard import (  # noqa: E402
    inject_live_summary,
    score_checkpoint,
    ssh_text,
    visible_agent_narrative,
)


def test_ssh_text_places_nonstandard_port_before_host(monkeypatch):
    import watch_arc_sandbox_dashboard as dashboard

    captured = {}

    class Completed:
        returncode = 0
        stdout = "ok"

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return Completed()

    monkeypatch.setattr(dashboard.subprocess, "run", fake_run)
    assert ssh_text("root@vast", "true", ssh_port=30186) == "ok"
    assert captured["argv"][-4:] == ["-p", "30186", "root@vast", "true"]


def test_score_checkpoint_uses_task_macro_and_top2():
    solutions = {"a": [[[1]], [[2]]], "b": [[[3]]]}
    payload = {
        "records": [
            {"task_id": "a", "test_index": 0, "attempt_1": [[1]], "attempt_2": [[9]]},
            {"task_id": "a", "test_index": 1, "attempt_1": [[9]], "attempt_2": [[2]]},
        ]
    }
    scored, metrics = score_checkpoint(payload, solutions)
    assert metrics["completed_queries"] == 2
    assert metrics["expected_queries"] == 3
    assert metrics["query_top1"] == 1
    assert metrics["query_top2"] == 2
    assert metrics["official_top1_points"] == 0.5
    assert metrics["official_top2_points"] == 1.0
    assert metrics["official_task_macro_top1"] == 0.25
    assert metrics["official_task_macro_top2"] == 0.5
    assert metrics["completed_tasks"] == 1
    assert scored["records"][1]["pred"] == [[2]]


def test_visible_agent_narrative_removes_event_bookkeeping():
    content = "step_start\ntool_use\ntext\nI inferred a symmetry rule.\nstep_finish"
    assert visible_agent_narrative(content) == "I inferred a symmetry rule."


def test_live_summary_injects_refresh_and_scoring_cards():
    html = (
        '<meta name="viewport" content="width=device-width, initial-scale=1" />'
        "<style>  </style>"
        '<header><div class="cards" id="cards"></div></header>'
        "<h3>Reasoning</h3><h3>Final text</h3></body>"
    )
    metrics = {
        "completed_queries": 2,
        "expected_queries": 3,
        "query_top1": 1,
        "query_top2": 2,
        "official_top1_points": 0.5,
        "official_top2_points": 1.0,
        "official_task_macro_top1": 0.25,
        "official_task_macro_top2": 0.5,
        "completed_task_macro_top2": 1.0,
        "completed_tasks": 1,
        "expected_tasks": 2,
    }
    rendered = inject_live_summary(
        html,
        metrics=metrics,
        state={"active": 1, "wall_seconds": 65, "vllm_running": 1, "vllm_waiting": 2},
        updated_at="now",
        refresh_seconds=30,
    )
    assert 'http-equiv="refresh" content="30"' in rendered
    assert "Kaggle top-2 lower bound" in rendered
    assert "diagnostic, not Kaggle score" in rendered
    assert "2 exact query rows currently contribute 1.00 task points" in rendered
    assert "50.00%" in rendered
    assert "0:01:05" in rendered
    assert "Visible agent narrative" in rendered
    assert "Hidden chain-of-thought was not emitted" in rendered
    assert "position: static !important" in rendered
    assert "sessionStorage.setItem" in rendered
    assert "window.scrollTo" in rendered
