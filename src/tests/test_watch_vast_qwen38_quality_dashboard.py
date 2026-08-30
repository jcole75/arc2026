from pathlib import Path
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import watch_vast_qwen38_quality_dashboard as watcher  # noqa: E402
from watch_vast_qwen38_quality_dashboard import (  # noqa: E402
    active_task_ids,
    checkpoint_records,
    score_records,
    ssh_prefix,
    workload_wall_seconds,
)


def test_checkpoint_records_scores_only_durable_rollouts() -> None:
    solutions = {
        "one": [[[1]]],
        "two": [[[2]], [[3]]],
    }
    checkpoint = {
        "rollouts": [
            {
                "task_id": "one",
                "test_index": 0,
                "canonical_att1": [[0]],
                "canonical_att2": [[1]],
                "seconds": 10,
                "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
            },
            {
                "task_id": "two",
                "test_index": 0,
                "canonical_att1": [[2]],
                "canonical_att2": [[2]],
                "seconds": 20,
                "usage": {"prompt_tokens": 6, "completion_tokens": 8, "total_tokens": 14},
            },
        ]
    }

    records = checkpoint_records(checkpoint, solutions)
    metrics = score_records(records, ["one", "two"], solutions)

    assert len(records) == 2
    assert records[0]["top1_correct"] is False
    assert records[0]["top2_correct"] is True
    assert records[1]["top1_correct"] is True
    assert metrics["completed_queries"] == 2
    assert metrics["expected_queries"] == 3
    assert metrics["completed_tasks"] == 1
    assert metrics["official_top1_points"] == 0.5
    assert metrics["official_top2_points"] == 1.5
    assert metrics["official_task_macro_top1"] == 0.25
    assert metrics["official_task_macro_top2"] == 0.75


def test_checkpoint_records_votes_after_inverse_view_projection() -> None:
    solutions = {"one": [[[7]]]}
    checkpoint = {
        "rollouts": [
            {
                "task_id": "one",
                "test_index": 0,
                "view": view,
                "canonical_att1": candidate,
                "canonical_att2": candidate,
            }
            for view, candidate in (
                ("identity", [[3]]),
                ("rot90", [[7]]),
                ("rot180", [[7]]),
                ("rot270", [[7]]),
            )
        ]
    }

    record = checkpoint_records(checkpoint, solutions)[0]

    assert record["attempt_1"] == [[7]]
    assert record["top1_correct"] is True
    assert record["voting_info"]["attempt_1_votes"] == 3


def test_checkpoint_records_waits_for_all_preregistered_views() -> None:
    solutions = {"one": [[[7]]]}
    partial = {
        "rollouts": [
            {
                "task_id": "one",
                "test_index": 0,
                "view": view,
                "canonical_att1": [[7]],
                "canonical_att2": [[7]],
            }
            for view in ("identity", "rot90", "rot180")
        ]
    }

    assert checkpoint_records(
        partial,
        solutions,
        expected_views={"identity", "rot90", "rot180", "rot270"},
    ) == []

    partial["rollouts"].append(
        {
            "task_id": "one",
            "test_index": 0,
            "view": "rot270",
            "canonical_att1": [[7]],
            "canonical_att2": [[7]],
        }
    )
    assert len(
        checkpoint_records(
            partial,
            solutions,
            expected_views={"identity", "rot90", "rot180", "rot270"},
        )
    ) == 1


def test_active_task_ids_excludes_committed_queries(tmp_path: Path) -> None:
    for name in (
        "scratch_abc12345_0_identity",
        "scratch_abc12345_1_identity",
        "scratch_def67890_0_identity",
        "scratch_not_selected_0_identity",
    ):
        (tmp_path / name).mkdir()

    assert active_task_ids(
        tmp_path,
        completed_queries={("abc12345", 0)},
        selected_task_ids={"abc12345", "def67890"},
    ) == {"abc12345", "def67890"}


def test_workload_wall_seconds_uses_youngest_matching_process() -> None:
    listing = """
      5450 /usr/sbin/runuser python eval_nested_airv.py --output result.json
       487 /usr/bin/python3 eval_nested_airv.py --output result.json
       300 unrelated.py
    """

    assert workload_wall_seconds(listing, "eval_nested_airv.py") == 487
    assert workload_wall_seconds(listing, "absent.py") is None


def test_ssh_prefix_supports_nondefault_port_and_key(tmp_path: Path) -> None:
    key = tmp_path / "vast-key"

    assert ssh_prefix(
        "root@example",
        ssh_port=17358,
        ssh_key=key,
    ) == [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-p",
        "17358",
        "-i",
        str(key),
        "root@example",
    ]


def test_render_once_propagates_remote_ssh_options(
    tmp_path: Path,
    monkeypatch,
) -> None:
    challenges = tmp_path / "challenges.json"
    solutions = tmp_path / "solutions.json"
    challenges.write_text('{"one": {"train": [], "test": [{"input": [[0]]}]}}')
    solutions.write_text('{"one": [[[1]]]}')
    key = tmp_path / "vast-key"
    captured = {}

    monkeypatch.setattr(
        watcher,
        "load_json_source",
        lambda path, host, **kwargs: None if path.name == "final.json" else {},
    )
    monkeypatch.setattr(
        watcher,
        "unit_state",
        lambda *args, **kwargs: {
            "active": True,
            "workload_active": True,
            "final": False,
            "wall_seconds": 10,
        },
    )

    def fake_remote_active(host, scratch_root, **kwargs):
        captured.update({"host": host, "scratch_root": scratch_root, **kwargs})
        return set()

    monkeypatch.setattr(watcher, "remote_active_task_ids", fake_remote_active)
    monkeypatch.setattr(watcher.session_report, "build_session", lambda *args, **kwargs: {})
    monkeypatch.setattr(watcher.session_report, "render_html", lambda session: "<html></html>")
    monkeypatch.setattr(
        watcher.live_report,
        "inject_live_summary",
        lambda html, **kwargs: html,
    )
    monkeypatch.setattr(watcher.grouped_dashboard, "update_run_index", lambda path: None)

    snapshot = watcher.render_once(
        SimpleNamespace(
            challenges=challenges,
            solutions=solutions,
            task_ids="one",
            expected_views=None,
            final=tmp_path / "final.json",
            checkpoint=tmp_path / "checkpoint.json",
            host="root@example",
            ssh_port=17358,
            ssh_key=key,
            unit="none",
            unit_scope="system",
            metrics_url="http://127.0.0.1:8000/metrics",
            workload_process_match="direct-airv.py",
            scratch_root=Path("/workspace/scratch"),
            model_label="model",
            split_label="split",
            parallel_workers=8,
            reasoning_effort="none",
            thinking_token_budget=0,
            max_tokens=4096,
            title="title",
            output=tmp_path / "dashboard.html",
            refresh=30,
        )
    )

    assert captured["host"] == "root@example"
    assert captured["ssh_port"] == 17358
    assert captured["ssh_key"] == key
    assert snapshot["state"]["active"] is True
    assert "queued" not in snapshot["state"]
