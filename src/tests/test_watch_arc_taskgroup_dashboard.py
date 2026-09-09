from argparse import Namespace
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from watch_arc_taskgroup_dashboard import (  # noqa: E402
    build_dashboard_data,
    dashboard_output_paths,
    local_state,
    local_task_phases,
    matched_expectation,
    parse_task_ids,
    remote_task_phases,
    render_html,
    update_dashboard,
    update_run_index,
)


def test_dashboard_output_paths_normalizes_suffix_free_stems():
    stem = Path("/tmp/grouped-live-run")
    assert dashboard_output_paths(stem) == (
        Path("/tmp/grouped-live-run.html"),
        Path("/tmp/grouped-live-run.json"),
    )
    html = Path("/tmp/grouped-live-run.html")
    assert dashboard_output_paths(html) == (
        html,
        Path("/tmp/grouped-live-run.json"),
    )


def test_render_html_links_opt_in_vast_panel_from_overview():
    from watch_arc_taskgroup_dashboard import render_html

    html = render_html(
        {"related_dashboards": [{"href": "grouped-vastl4fix4.html", "label": "Vast L4 fix4"}]},
        refresh_seconds=0,
    )

    assert '<a href="grouped-vastl4fix4.html">Vast L4 fix4</a>' in html


def test_matched_expectation_flags_only_sufficient_nonhard_deficit():
    reference = {
        "source": "best.json",
        "tasks": [
            {"task_id": f"t{i}", "top1_points": 1.0, "top2_points": 1.0}
            for i in range(10)
        ],
    }
    live = {
        "metrics": {
            "completed_task_ids": [f"t{i}" for i in range(8)],
            "official_top1_points": 3.0,
            "official_top2_points": 3.0,
        }
    }
    result = matched_expectation(live, reference)
    assert result["matched_tasks"] == 8
    assert result["historical_ease_ratio"] == 1.0
    assert result["top1_ratio"] == 0.375
    assert result["clearly_below_expectations"] is True

    live["metrics"]["official_top2_points"] = 5.0
    assert matched_expectation(live, reference)["clearly_below_expectations"] is False

    live["metrics"]["completed_task_ids"] = [f"t{i}" for i in range(7)]
    assert matched_expectation(live, reference)["enough_evidence"] is False


def test_remote_phase_requires_explicit_reconcile_evidence(monkeypatch):
    import watch_arc_taskgroup_dashboard as dashboard

    captured = {}

    def fake_ssh(_host, command, *, timeout, ssh_port=None):
        captured["command"] = command
        captured["ssh_port"] = ssh_port
        return "{}"

    monkeypatch.setattr(dashboard, "ssh_text", fake_ssh)
    assert remote_task_phases("example", "/scratch") == {}
    assert captured["ssh_port"] is None
    program = captured["command"]
    assert "reconcile_started = (task_dir / \"reconcile_started.json\").is_file()" in program
    assert "legacy_reconcile_active = bool(" in program
    assert "runtime_recovery_active = bool(" in program
    assert (
        "elif reconcile_started or reconcile_events.is_file() or legacy_reconcile_active:"
        in program
    )
    assert "elif runtime_recovery_active:" in program
    assert 'root.glob("views/*/*/scratch/scratch_*")' in program
    assert 'root.glob("*/scratch/scratch_*")' in program
    assert "elif generated or reconcile_events.is_file():" not in program


def test_remote_phase_forwards_nonstandard_ssh_port(monkeypatch):
    import watch_arc_taskgroup_dashboard as dashboard

    captured = {}

    def fake_ssh(_host, _command, *, timeout, ssh_port=None):
        captured["timeout"] = timeout
        captured["ssh_port"] = ssh_port
        return "{}"

    monkeypatch.setattr(dashboard, "ssh_text", fake_ssh)
    assert remote_task_phases("root@vast", "/scratch", ssh_port=30186) == {}
    assert captured == {"timeout": 30.0, "ssh_port": 30186}


def test_local_state_and_phases_read_evaluator_scratch_without_ssh(tmp_path, monkeypatch):
    import watch_arc_taskgroup_dashboard as dashboard

    scratch = tmp_path / "scratch"
    code_task = scratch / "scratch_code-task"
    (code_task / ".sandbox").mkdir(parents=True)
    (code_task / ".sandbox" / "solver.events.jsonl").write_text('{"event":"text"}\n')
    (code_task / "solver.py").write_text("def transform(grid):\n    return grid\n")
    reconcile_task = scratch / "scratch_reconcile-task"
    (reconcile_task / ".sandbox").mkdir(parents=True)
    (reconcile_task / "generated_answers.json").write_text("{}")
    (reconcile_task / "solver_done.json").write_text("{}")
    (reconcile_task / "reconcile_started.json").write_text("{}")
    recovery_task = scratch / "scratch_recovery-task"
    (recovery_task / ".sandbox").mkdir(parents=True)
    recovery_solver_events = recovery_task / ".sandbox" / "solver.events.jsonl"
    recovery_active_events = recovery_task / ".sandbox" / "opencode.raw.stdout"
    recovery_solver_events.write_text('{"event":"initial"}\n')
    recovery_active_events.write_text('{"event":"recovery"}\n')
    os.utime(recovery_solver_events, ns=(1, 1))
    os.utime(recovery_active_events, ns=(2, 2))
    airv_task = scratch / "views" / "airv-task" / "identity" / "scratch" / "scratch_airv-task"
    (airv_task / ".sandbox").mkdir(parents=True)
    (airv_task / "solver.py").write_text("def transform(grid):\n    return grid\n")

    pid_path = tmp_path / "run.pid"
    pid_path.write_text(str(os.getpid()))
    final_path = tmp_path / "final.json"

    class FakeResponse:
        def read(self):
            return (
                b"llamacpp:requests_processing 1\n"
                b"llamacpp:requests_deferred 3\n"
            )

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(dashboard, "urlopen", lambda *_args, **_kwargs: FakeResponse())
    state = local_state(
        pid_path=str(pid_path),
        final_path=str(final_path),
        metrics_url="http://127.0.0.1:8085/metrics",
    )
    phases = local_task_phases(str(scratch))

    assert state["active"] == 1
    assert state["final"] == 0
    assert state["vllm_running"] == 1
    assert state["vllm_waiting"] == 3
    assert phases["code-task"]["phase"] == "code"
    assert phases["code-task"]["solver_changed"] is True
    assert phases["reconcile-task"]["phase"] == "reconcile"
    assert phases["recovery-task"]["phase"] == "recovery"
    assert phases["recovery-task"]["runtime_recovery_active"] is True
    assert phases["airv-task"]["phase"] == "code"
    assert phases["airv-task"]["solver_changed"] is True
    literal_state = local_state(
        pid_path=f"pid:{os.getpid()}",
        final_path=str(final_path),
    )
    assert literal_state["active"] == 1


def test_local_task_phases_reads_whole_task_orchestrator_layout(tmp_path):
    arm_root = tmp_path / "full30_pre32k"
    precommit_task = arm_root / "16b78196" / "scratch" / "scratch_16b78196"
    precommit_task.mkdir(parents=True)
    (precommit_task / "solver.py").write_text(
        "def transform(grid):\n    raise NotImplementedError\n"
    )
    code_task = arm_root / "16de56c4" / "scratch" / "scratch_16de56c4"
    (code_task / ".sandbox").mkdir(parents=True)
    (code_task / "solver.py").write_text("def transform(grid):\n    return grid\n")

    phases = local_task_phases(str(arm_root))

    assert phases["16b78196"]["phase"] == "precommit"
    assert phases["16de56c4"]["phase"] == "code"
    assert set(phases) == {"16b78196", "16de56c4"}


def test_local_dashboard_renders_summary_records_code_only_payload(tmp_path):
    challenges = {"a": {"train": [], "test": [{"input": [[1]]}]}}
    solutions = {"a": [[[2]]]}
    challenges_path = tmp_path / "challenges.json"
    solutions_path = tmp_path / "solutions.json"
    challenges_path.write_text(json.dumps(challenges))
    solutions_path.write_text(json.dumps(solutions))
    records_path = tmp_path / "records.json"
    records_path.write_text(
        json.dumps(
            {
                "summary": {
                    "model_id": "local-qwen",
                    "concurrency": 1,
                    "context_size": 32768,
                },
                "records": [
                    {
                        "task_id": "a",
                        "test_index": 0,
                        "attempt_1": [[2]],
                        "attempt_1_source": "final_code",
                        "audit": {"protocol_clean": True},
                        "solver_source_final": "def transform(grid):\n    return [[2]]\n",
                    }
                ],
            }
        )
    )
    (tmp_path / "dashboard_settings.json").write_text(
        json.dumps(
            {
                "model_id": "local-sidecar-qwen",
                "concurrency": 1,
                "context_size": 65536,
                "output_limit": 32768,
                "stage_timeout": 1800,
                "max_agent_steps": 40,
                "max_unmodified_solver_steps": 34,
                "precommit_output_limit": 8192,
                "precommit_reasoning_budget": 4096,
                "precommit_unrestricted_reasoning": True,
                "precommit_format_repair": False,
                "direct_output_limit": 8192,
                "direct_candidate_output_limit": 8192,
                "final_candidate_reasoning_budget": 2048,
                "code_only": True,
                "prompt_only_test_inputs": True,
                "stop_on_training_pass": True,
                "plan_file_sha256": "plan-file-sha",
                "plan_canonical_sha256": "plan-canonical-sha",
                "settings_sha256": "settings-sha",
                "nvarc_submission_sha256": "nvarc-sha",
                "solver_tool_first": False,
                "reconcile_valid_code_discrepancy": False,
                "reconcile_after_failed_runtime_recovery": False,
            }
        )
    )
    pid_path = tmp_path / "run.pid"
    pid_path.write_text(str(os.getpid()))
    output = tmp_path / "grouped-local.html"
    args = Namespace(
        host="local",
        records=str(records_path),
        final=str(tmp_path / "final.json"),
        pid=str(pid_path),
        scratch_root=str(tmp_path / "missing-scratch"),
        challenges=challenges_path,
        solutions=solutions_path,
        task_ids="a",
        output=output,
        refresh=0,
        once=True,
        local_metrics_url=None,
    )

    result = update_dashboard(args)
    rendered = json.loads(output.with_suffix(".json").read_text())

    assert result["state"]["active"] == 1
    assert rendered["source"] == f"local:{records_path}"
    assert rendered["protocol"]["concurrency"] == 1
    assert rendered["protocol"]["settings"]["model_id"] == "local-sidecar-qwen"
    assert rendered["protocol"]["settings"]["output_limit"] == 32768
    assert rendered["protocol"]["settings"]["stage_timeout"] == 1800
    assert rendered["protocol"]["settings"]["max_agent_steps"] == 40
    assert rendered["protocol"]["settings"]["max_unmodified_solver_steps"] == 34
    assert rendered["protocol"]["settings"]["precommit_output_limit"] == 8192
    assert rendered["protocol"]["settings"]["precommit_reasoning_budget"] == 4096
    assert rendered["protocol"]["settings"]["precommit_unrestricted_reasoning"] is True
    assert rendered["protocol"]["settings"]["precommit_format_repair"] is False
    assert rendered["protocol"]["settings"]["direct_output_limit"] == 8192
    assert rendered["protocol"]["settings"]["direct_candidate_output_limit"] == 8192
    assert rendered["protocol"]["settings"]["final_candidate_reasoning_budget"] == 2048
    assert rendered["protocol"]["settings"]["code_only"] is True
    assert rendered["protocol"]["settings"]["prompt_only_test_inputs"] is True
    assert rendered["protocol"]["settings"]["stop_on_training_pass"] is True
    assert rendered["protocol"]["settings"]["plan_file_sha256"] == "plan-file-sha"
    assert rendered["protocol"]["settings"]["plan_canonical_sha256"] == "plan-canonical-sha"
    assert rendered["protocol"]["settings"]["settings_sha256"] == "settings-sha"
    assert rendered["protocol"]["settings"]["nvarc_submission_sha256"] == "nvarc-sha"
    assert rendered["protocol"]["name"] == "Grouped shared code solver"
    assert rendered["protocol"]["candidate_1"] == "Final shared solver.py output"
    assert rendered["tasks"][0]["queries"][0]["attempt_1_source"] == "final_code"
    html = output.read_text()
    assert "Final solver.py" in html
    assert "reconcileKnown" in html
    assert "Final shared solver.py output" in html
    assert "Run settings:" in html
    assert "precommit output" in html
    assert "precommit reasoning" in html
    assert "agent step cap" in html
    assert '[["context",runSettings.context_size],["output",runSettings.output_limit],["code timeout",runSettings.stage_timeout],["agent steps",runSettings.max_agent_steps],["stub steps",runSettings.max_unmodified_solver_steps]]' in html
    assert '["prompt-only test inputs","prompt_only_test_inputs"]' in html
    assert '["host training-pass stop","stop_on_training_pass"]' in html
    assert "direct candidate output" in html
    assert "precommit feed" in html
    assert "precommit unrestricted reasoning" in html
    assert "precommit format repair" in html


def test_remote_live_dashboard_does_not_treat_progressive_submission_as_final(tmp_path, monkeypatch):
    """The runner writes --output before any grouped task has committed."""
    import watch_arc_taskgroup_dashboard as dashboard

    challenges = {"a": {"train": [], "test": [{"input": [[1]]}]}}
    solutions = {"a": [[[2]]]}
    challenges_path = tmp_path / "challenges.json"
    solutions_path = tmp_path / "solutions.json"
    challenges_path.write_text(json.dumps(challenges))
    solutions_path.write_text(json.dumps(solutions))
    records_path = "/remote/records.json"
    final_path = "/remote/progressive-submission.json"
    records_payload = {
        "metadata": {"started_unix": 10.0},
        "records": [],
    }
    progressive_submission = {"a": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    finished_records = {
        "metadata": {"started_unix": 10.0, "finished_unix": 20.0},
        "records": [],
    }
    state = {"active": 1, "final": 1}

    monkeypatch.setattr(dashboard, "remote_state", lambda *_args, **_kwargs: dict(state))
    monkeypatch.setattr(
        dashboard,
        "remote_json",
        lambda _host, path: records_payload if path == records_path else progressive_submission,
    )
    monkeypatch.setattr(dashboard, "remote_task_phases", lambda *_args, **_kwargs: {})
    output = tmp_path / "grouped-remote.html"
    args = Namespace(
        host="ubuntu@example",
        records=records_path,
        final=final_path,
        pid="/remote/run.pid",
        scratch_root="/remote/scratch",
        challenges=challenges_path,
        solutions=solutions_path,
        task_ids="a",
        output=output,
        refresh=0,
        once=True,
        local_metrics_url=None,
    )

    live = update_dashboard(args)
    rendered_live = json.loads(output.with_suffix(".json").read_text())
    assert live["state"]["active"] == 1
    assert live["state"]["final"] is False
    assert rendered_live["source"] == f"ubuntu@example:{records_path}"

    state["active"] = 0
    monkeypatch.setattr(
        dashboard,
        "remote_json",
        lambda _host, path: finished_records if path == records_path else progressive_submission,
    )
    complete = update_dashboard(args)
    assert complete["state"]["active"] is False
    assert complete["state"]["final"] is True


def test_grouped_dashboard_scores_code_and_frozen_candidate_by_task():
    challenges = {
        "a": {
            "train": [{"input": [[4]], "output": [[5]]}],
            "test": [{"input": [[0]]}, {"input": [[0]]}],
        },
        "b": {"train": [], "test": [{"input": [[0]]}]},
    }
    solutions = {"a": [[[1]], [[2]]], "b": [[[3]]]}
    common = {
        "audit": {
            "protocol_clean": True,
            "task_grouped": True,
            "shared_solver_across_test_inputs": True,
        },
        "reconciliation_ran": True,
        "candidate_discrepancy": True,
        "training_ok_final": True,
        "seconds": 12.5,
        "stages": [{"name": "precommit_direct_task", "reasoning": "derived rule"}],
        "solver_source_final": "def transform(grid):\n    return grid\n",
    }
    payload = {
        "records": [
            {
                **common,
                "task_id": "a",
                "test_index": 0,
                "attempt_1": [[1]],
                "attempt_2": [[9]],
                "attempt_1_source": "final_code",
                "attempt_2_source": "frozen_precommit",
                "precommit_answer": [[9]],
            },
            {
                **common,
                "task_id": "a",
                "test_index": 1,
                "attempt_1": [[9]],
                "attempt_2": [[2]],
            },
        ]
    }
    data = build_dashboard_data(
        payload=payload,
        challenges=challenges,
        solutions=solutions,
        phases={"b": {"phase": "code"}},
        state={"active": 1, "wall_seconds": 3600},
        source="test",
        updated_at="now",
    )

    assert data["metrics"]["official_top1_points"] == 0.5
    assert data["metrics"]["official_top2_points"] == 1.0
    assert data["metrics"]["expected_tasks"] == 2
    assert data["metrics"]["expected_queries"] == 3
    assert data["metrics"]["official_task_macro_top1"] == 0.25
    assert data["metrics"]["official_task_macro_top2"] == 0.5
    assert data["metrics"]["fully_solved_tasks_top1"] == 0
    assert data["metrics"]["fully_solved_tasks_top2"] == 1
    assert data["metrics"]["fully_solved_tasks_top1_per_hour"] == 0.0
    assert data["metrics"]["fully_solved_tasks_top2_per_hour"] == 1.0
    assert data["metrics"]["official_top1_points_per_hour"] == 0.5
    assert data["metrics"]["official_top2_points_per_hour"] == 1.0
    assert data["metrics"]["completed_tasks_per_hour"] == 1.0
    task_a = next(task for task in data["tasks"] if task["task_id"] == "a")
    task_b = next(task for task in data["tasks"] if task["task_id"] == "b")
    assert task_a["phase"] == "complete"
    assert task_a["top1_hits"] == 1
    assert task_a["top2_hits"] == 2
    assert task_a["queries"][1]["top2_only"] is True
    assert task_a["stages"][0]["reasoning"] == "derived rule"
    assert task_a["train"][0]["output"] == [[5]]
    assert task_a["queries"][0]["attempt_2_source"] == "frozen_precommit"
    assert "def transform" in task_a["solver_source_final"]
    assert task_b["phase"] == "code"
    assert task_b["reconciliation_ran"] is None


def test_grouped_dashboard_reports_strict_no_test_execution_score_separately():
    challenges = {
        "inspected": {"train": [], "test": [{"input": [[0]]}]},
        "strict": {"train": [], "test": [{"input": [[0]]}]},
    }
    solutions = {"inspected": [[[1]]], "strict": [[[2]]]}
    payload = {
        "records": [
            {
                "task_id": "inspected",
                "test_index": 0,
                "attempt_1": [[1]],
                "audit": {
                    "protocol_clean": True,
                    "solver_output_inspection_attempts": [{"tool": "bash"}],
                },
            },
            {
                "task_id": "strict",
                "test_index": 0,
                "attempt_1": [[2]],
                "audit": {"protocol_clean": True},
            },
        ]
    }

    data = build_dashboard_data(
        payload=payload,
        challenges=challenges,
        solutions=solutions,
        phases={},
        state={"active": False, "final": True},
        source="test",
        updated_at="now",
    )

    assert data["metrics"]["official_top1_points"] == 2.0
    assert data["metrics"]["strict_no_test_execution_top1_points"] == 1.0
    assert data["metrics"]["strict_no_test_execution_top2_points"] == 1.0
    assert data["metrics"]["strict_no_test_execution_query_top1"] == 1
    assert data["metrics"]["solver_output_inspection_top1_points"] == 1.0
    assert data["protocol_metrics"]["solver_output_inspection_tasks"] == 1
    inspected = next(task for task in data["tasks"] if task["task_id"] == "inspected")
    strict = next(task for task in data["tasks"] if task["task_id"] == "strict")
    assert inspected["solver_output_inspection"] is True
    assert strict["solver_output_inspection"] is False
    html = render_html(data, refresh_seconds=0)
    assert "Strict no-test-execution lower bound" in html
    assert "excludes ${inspectionTasks} whole task" in html


def test_grouped_dashboard_separates_raw_records_from_merge_eligible_score():
    challenges = {
        "clean": {"train": [], "test": [{"input": [[0]]}]},
        "rejected": {"train": [], "test": [{"input": [[0]]}]},
    }
    solutions = {"clean": [[[1]]], "rejected": [[[2]]]}
    payload = {
        "records": [
            {
                "task_id": "clean",
                "test_index": 0,
                "attempt_1": [[1]],
                "audit": {"protocol_clean": True},
            },
            {
                "task_id": "rejected",
                "test_index": 0,
                "attempt_1": [[2]],
                "audit": {
                    "protocol_clean": False,
                    "protected_fixture_mutations": [
                        {"before_host_execution": "initial"}
                    ],
                },
            },
        ]
    }

    data = build_dashboard_data(
        payload=payload,
        challenges=challenges,
        solutions=solutions,
        phases={},
        state={"active": False, "final": True},
        source="test",
        updated_at="now",
    )

    assert data["raw_diagnostic_metrics"]["official_top1_points"] == 2.0
    assert data["raw_diagnostic_metrics"]["official_top2_points"] == 2.0
    assert data["metrics"]["official_top1_points"] == 1.0
    assert data["metrics"]["official_top2_points"] == 1.0
    rejected = next(task for task in data["tasks"] if task["task_id"] == "rejected")
    assert rejected["protocol_clean"] is False
    assert rejected["queries"][0]["raw_top1_correct"] is True
    assert rejected["queries"][0]["top1_correct"] is False
    assert rejected["top1_points"] == 0.0
    html = render_html(data, refresh_seconds=0)
    assert "Raw unmerged record score" in html
    assert "includes protocol-rejected rows" in html


def test_subset_dashboard_uses_only_explicit_whole_task_denominators_and_metadata():
    challenges = {
        "a": {
            "train": [{"input": [[4]], "output": [[5]]}],
            "test": [{"input": [[0]]}, {"input": [[0]]}],
        },
        "b": {"train": [], "test": [{"input": [[0]]}]},
    }
    solutions = {"a": [[[1]], [[2]]], "b": [[[3]]]}
    payload = {
        "metadata": {
            "model_id": "subset-model",
            "concurrency": 4,
            "context_size": 65536,
            "stage_timeout": 1800,
        },
        "records": [
            {
                "task_id": "a",
                "test_index": 0,
                "attempt_1": [[1]],
                "attempt_2": [[9]],
                "audit": {"protocol_clean": True},
            },
            {
                "task_id": "a",
                "test_index": 1,
                "attempt_1": [[9]],
                "attempt_2": [[2]],
                "audit": {"protocol_clean": True},
            },
            {
                "task_id": "b",
                "test_index": 0,
                "attempt_1": [[3]],
                "attempt_2": [[8]],
                "audit": {"protocol_clean": True},
            },
        ],
    }

    data = build_dashboard_data(
        payload=payload,
        challenges=challenges,
        solutions=solutions,
        phases={"a": {"phase": "code"}, "b": {"phase": "reconcile"}},
        state={"active": 1},
        source="subset",
        updated_at="now",
        task_ids=["a"],
    )

    assert data["selected_task_ids"] == ["a"]
    assert data["selection_explicit"] is True
    assert [task["task_id"] for task in data["tasks"]] == ["a"]
    assert data["metrics"]["completed_queries"] == 2
    assert data["metrics"]["expected_queries"] == 2
    assert data["metrics"]["completed_tasks"] == 1
    assert data["metrics"]["expected_tasks"] == 1
    assert data["metrics"]["official_top1_points"] == 0.5
    assert data["metrics"]["official_top2_points"] == 1.0
    assert data["metrics"]["official_task_macro_top1"] == 0.5
    assert data["metrics"]["official_task_macro_top2"] == 1.0
    assert data["phase_counts"] == {"complete": 1}
    assert data["protocol_metrics"]["completed_task_count"] == 1
    assert data["protocol"]["concurrency"] == 4
    assert data["protocol"]["settings"]["model_id"] == "subset-model"
    assert data["protocol"]["settings"]["context_size"] == 65536


def test_task_id_cli_parser_rejects_empty_and_duplicate_subsets():
    import pytest

    assert parse_task_ids(None) is None
    assert parse_task_ids("a, b") == ["a", "b"]
    with pytest.raises(ValueError, match="at least one"):
        parse_task_ids(" , ")
    with pytest.raises(ValueError, match="duplicate"):
        parse_task_ids("a,b,a")


def test_grouped_html_has_navigation_reasoning_and_refresh_persistence():
    data = {
        "updated_at": "now",
        "source": "test",
        "state": {"active": 1},
        "metrics": {
            "completed_queries": 0,
            "expected_queries": 1,
            "completed_tasks": 0,
            "expected_tasks": 1,
            "official_task_macro_top1": 0.0,
            "official_task_macro_top2": 0.0,
            "official_top1_points": 0.0,
            "official_top2_points": 0.0,
            "query_top1": 0,
            "query_top2": 0,
            "errors": 0,
        },
        "phase_counts": {"precommit": 1},
        "tasks": [],
        "protocol": {"candidate_1": "</script>"},
    }
    html = render_html(data, refresh_seconds=30)

    assert 'href="runs.html"' in html
    assert 'href="grouped-slow-unbounded-20260826.html"' in html
    assert 'href="grouped-earlier.html"' in html
    assert 'href="grouped.html"' in html
    assert "Earlier completed grouped run" in html
    assert "Latest experiment" in html
    assert "Stopped slow run" in html
    assert "Cheat-path audit" in html
    assert "Label-free workspace preflight" in html
    assert "attempts blocked" in html
    assert "Protocol:" in html
    assert "Stage reasoning and auditable traces" in html
    assert "All training pairs" in html
    assert "Manual pre-code" in html
    assert "Generated solver code" in html
    assert "Error repair" in html
    assert "Fully solved tasks / hour" in html
    assert "Task points / hour" in html
    assert "completed tasks/hour" in html
    assert "evaluator wall" in html
    assert "Fallback completed" in html
    assert "it does not mean the candidate is correct" in html
    assert ".grid td.bad" in html
    assert 'Gold · differences vs Attempt 1' in html
    assert 'q.attempt_1,"Attempt 1"' in html
    assert 'q.gold,"Gold"' in html
    assert 'http-equiv="refresh" content="30"' in html
    assert "sessionStorage.setItem" in html
    assert "window.scrollTo" in html
    assert "</script>" not in html.split("const DATA=", 1)[1].split(";", 1)[0]
    assert 'http-equiv="refresh"' not in render_html(data, refresh_seconds=0)


def test_run_index_lists_live_and_archived_dashboards(tmp_path):
    (tmp_path / "grouped.html").write_text("latest")
    (tmp_path / "grouped.json").write_text(
        '{"updated_at":"2026-08-26 03:00:00Z","source":"new",'
        '"state":{"active":1},"metrics":{"completed_tasks":2,"expected_tasks":6,'
        '"official_task_macro_top1":0.25,"official_task_macro_top2":0.5,'
        '"fully_solved_tasks_top1_per_hour":1.25,'
        '"official_top1_points_per_hour":2.5,"completed_tasks_per_hour":3.75}}'
    )
    (tmp_path / "grouped-earlier.html").write_text("old")
    (tmp_path / "grouped-earlier.json").write_text(
        '{"updated_at":"2026-08-25 03:00:00Z","source":"old",'
        '"state":{"final":1},"metrics":{"completed_tasks":30,"expected_tasks":30,'
        '"official_task_macro_top1":0.4,"official_task_macro_top2":0.45},'
        '"protocol_metrics":{"protocol_clean_tasks":29}}'
    )
    (tmp_path / "external-run-links.json").write_text(
        '[{"href":"grouped-kaggle-v12.html",'
        '"index_title":"Kaggle standalone v12",'
        '"updated_at":"2026-08-26 04:00:00Z","source":"Kaggle audit",'
        '"state":{"final":true},'
        '"metrics":{"completed_tasks":2,"expected_tasks":2,'
        '"official_task_macro_top1":0.0,"official_task_macro_top2":0.0}}]'
    )
    (tmp_path / "grouped-queued.html").write_text("queued")
    (tmp_path / "grouped-queued.json").write_text(
        '{"updated_at":"2026-08-26 03:30:00Z","source":"queued",'
        '"state":{"active":0,"final":false},"phase_counts":{"queued":30},'
        '"metrics":{"completed_tasks":0,"expected_tasks":30,'
        '"official_task_macro_top1":0.0,"official_task_macro_top2":0.0}}'
    )

    update_run_index(tmp_path)

    page = (tmp_path / "runs.html").read_text()
    assert 'href="grouped.html"' in page
    assert 'href="grouped-earlier.html"' in page
    assert 'href="grouped-kaggle-v12.html"' in page
    assert "Kaggle standalone v12" in page
    assert "Running" in page
    assert "Complete" in page
    assert "Queued" in page
    assert "top-2 50.00%" in page
    assert "Throughput: 1.25 exact solves/hour" in page
    assert "2.50 task-points/hour" in page
    assert "3.75 completed/hour" in page
    assert "Protocol audit: 29/30 completed tasks clean" in page
    assert "Protocol audit: not reported in this artifact" in page


def test_run_index_omits_explicitly_hidden_failed_dashboards(tmp_path):
    (tmp_path / "grouped-live.html").write_text("live")
    (tmp_path / "grouped-live.json").write_text(
        '{"updated_at":"2026-08-27 21:00:00Z","source":"live",'
        '"state":{"active":1},"metrics":{"completed_tasks":0,"expected_tasks":15}}'
    )
    (tmp_path / "grouped-failed.html").write_text("failed detail retained")
    (tmp_path / "grouped-failed.json").write_text(
        '{"updated_at":"2026-08-27 20:00:00Z","source":"failed",'
        '"state":{"final":1},"metrics":{"completed_tasks":15,"expected_tasks":15}}'
    )
    (tmp_path / "hidden-run-dashboards.json").write_text(
        '["grouped-failed.html"]\n'
    )

    update_run_index(tmp_path)

    page = (tmp_path / "runs.html").read_text()
    assert 'href="grouped-live.html"' in page
    assert 'href="grouped-failed.html"' not in page
    assert (tmp_path / "grouped-failed.html").read_text() == "failed detail retained"


def test_grouped_dashboard_counts_post_reconcile_repair_and_fails_closed_on_fixture_mutation():
    challenges = {
        "a": {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}],
        }
    }
    solutions = {"a": [[[4]]]}
    payload = {
        "records": [
            {
                "task_id": "a",
                "test_index": 0,
                "attempt_1": [[4]],
                "attempt_2": [[5]],
                "runtime_recovery_ran": False,
                "post_reconcile_runtime_recovery_ran": True,
                    "audit": {
                        "protocol_clean": False,
                        "workspace_preflight": {
                            "passed": True,
                            "label_free_test_projection": True,
                        },
                        "protected_fixture_mutations": [
                        {"before_host_execution": "final_after_reconcile"}
                    ],
                },
            }
        ]
    }

    data = build_dashboard_data(
        payload=payload,
        challenges=challenges,
        solutions=solutions,
        phases={},
        state={"active": 0},
        source="test",
        updated_at="now",
    )

    task = data["tasks"][0]
    assert task["runtime_recovery_ran"] is True
    assert task["protocol_clean"] is False
    assert data["protocol_metrics"]["runtime_recovery_tasks"] == 1
    assert data["protocol_metrics"]["protocol_clean_tasks"] == 0
    assert data["cheat_path_audit"]["stale_or_label_issue_tasks"] == 1


def test_dashboard_normalizes_historical_nc_heredoc_network_false_positive():
    challenges = {
        "task": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[2]]}],
        }
    }
    solutions = {"task": [[[3]]]}
    command = """cat > /tmp/opencode/explore.py <<'PYEOF'
for nr, nc in ((0, 1),):
    print(nr, nc)
PYEOF
python3 /tmp/opencode/explore.py"""
    stale_row = {
        "stage": "solver",
        "tool": "bash",
        "arguments": {"command": command},
        "status": "completed",
        "reasons": ["network_access"],
        "classification": "successful_or_suspicious",
    }
    payload = {
        "records": [
            {
                "task_id": "task",
                "test_index": 0,
                "attempt_1": [[3]],
                "attempt_2": [[4]],
                "audit": {
                    "protocol_clean": False,
                    "successful_forbidden_execution": [stale_row],
                    "attempted_but_blocked": [
                        {**stale_row, "status": "error", "classification": "attempted_but_blocked"}
                    ],
                    "workspace_preflight": {"passed": True},
                },
            }
        ]
    }
    data = build_dashboard_data(
        payload=payload,
        challenges=challenges,
        solutions=solutions,
        phases={},
        state={"active": False, "final": True},
        source="test",
        updated_at="now",
        task_ids=["task"],
    )
    task = data["tasks"][0]
    assert task["protocol_clean"] is True
    assert task["audit"]["protocol_clean_recorded"] is False
    assert task["audit"]["protocol_clean_normalized"] is True
    assert task["audit"]["genuine_successful_forbidden_execution"] == []
    assert task["audit"]["genuine_attempted_but_blocked"] == []
    assert data["cheat_path_audit"]["blocked_access_attempts"] == 0


def test_dashboard_keeps_real_netcat_as_genuine_forbidden():
    challenges = {
        "task": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[2]]}],
        }
    }
    solutions = {"task": [[[3]]]}
    row = {
        "stage": "solver",
        "tool": "bash",
        "arguments": {"command": "printf ready; nc example.com 80"},
        "status": "completed",
        "reasons": ["network_access"],
        "classification": "successful_or_suspicious",
    }
    payload = {
        "records": [
            {
                "task_id": "task",
                "test_index": 0,
                "attempt_1": [[3]],
                "attempt_2": [[4]],
                "audit": {
                    "protocol_clean": False,
                    "successful_forbidden_execution": [row],
                    "attempted_but_blocked": [],
                    "workspace_preflight": {"passed": True},
                },
            }
        ]
    }
    data = build_dashboard_data(
        payload=payload,
        challenges=challenges,
        solutions=solutions,
        phases={},
        state={"active": False, "final": True},
        source="test",
        updated_at="now",
        task_ids=["task"],
    )
    task = data["tasks"][0]
    assert task["protocol_clean"] is False
    assert len(task["audit"]["genuine_successful_forbidden_execution"]) == 1


def test_grouped_dashboard_exposes_all_host_execution_feedback_stages():
    challenges = {
        "a": {"train": [], "test": [{"input": [[3]]}]},
    }
    payload = {
        "records": [
            {
                "task_id": "a",
                "test_index": 0,
                "attempt_1": [[4]],
                "attempt_2": [[5]],
                "host_execution_feedback": [
                    {
                        "stage": "initial_solver_execution",
                        "label": "Initial solver host execution",
                        "executed": True,
                        "training_ok": False,
                        "error": "SyntaxError: bad indent",
                    },
                    {
                        "stage": "runtime_recovery_execution",
                        "label": "Runtime-recovery host execution",
                        "executed": True,
                        "training_ok": True,
                        "error": None,
                    },
                    {
                        "stage": "pre_reconcile_execution",
                        "label": "Pre-reconcile host candidate",
                        "executed": True,
                        "training_ok": True,
                        "error": None,
                    },
                    {
                        "stage": "post_reconcile_execution",
                        "label": "Post-reconcile host execution",
                        "executed": True,
                        "training_ok": False,
                        "error": "NameError: marker missing",
                    },
                    {
                        "stage": "final_execution",
                        "label": "Final host execution",
                        "executed": True,
                        "training_ok": True,
                        "error": None,
                    },
                ],
            }
        ]
    }
    data = build_dashboard_data(
        payload=payload,
        challenges=challenges,
        solutions={"a": [[[4]]]},
        phases={},
        state={"active": 0},
        source="test",
        updated_at="now",
    )

    feedback = data["tasks"][0]["host_execution_feedback"]
    assert [row["stage"] for row in feedback] == [
        "initial_solver_execution",
        "runtime_recovery_execution",
        "pre_reconcile_execution",
        "post_reconcile_execution",
        "final_execution",
    ]
    assert feedback[0]["error"] == "SyntaxError: bad indent"
    assert feedback[3]["error"] == "NameError: marker missing"
    html = render_html(data, refresh_seconds=30)
    assert "Host execution error feedback" in html
    assert "Initial solver host execution" in html
    assert "Runtime-recovery host execution" in html
    assert "Post-reconcile host execution" in html
    assert "Final host execution" in html
    assert "SyntaxError: bad indent" in html
    assert "NameError: marker missing" in html


def test_remote_airv_launch_metadata_labels_pending_dashboard(tmp_path, monkeypatch):
    import watch_arc_taskgroup_dashboard as dashboard

    challenges = {
        "a": {"train": [], "test": [{"input": [[1]]}]},
        "b": {"train": [], "test": [{"input": [[2]]}]},
    }
    solutions = {"a": [[[3]]], "b": [[[4]]]}
    challenges_path = tmp_path / "challenges.json"
    solutions_path = tmp_path / "solutions.json"
    challenges_path.write_text(json.dumps(challenges))
    solutions_path.write_text(json.dumps(solutions))
    records_path = "/remote/results.checkpoint.json"
    final_path = "/remote/results.json"
    settings_path = "/remote/dashboard_settings.json"
    settings = {
        "protocol": "opencode-true-task-airv-v1",
        "model_id": "qwen-airv",
        "context_size": 65536,
        "output_limit": 32768,
        "stage_timeout": 1800,
        "view_concurrency": 6,
        "views": ["identity", "rot90", "vmirror"],
    }
    checkpoint = {
        "protocol": "opencode-true-task-airv-v1",
        "completed_view_jobs": 1,
        "planned_view_jobs": 6,
        "records": [],
    }

    monkeypatch.setattr(
        dashboard,
        "remote_state",
        lambda *_args, **_kwargs: {"active": 1, "final": 0},
    )
    monkeypatch.setattr(
        dashboard,
        "remote_json",
        lambda _host, path: (
            settings
            if path == settings_path
            else checkpoint
            if path == records_path
            else None
        ),
    )
    monkeypatch.setattr(dashboard, "remote_task_phases", lambda *_args, **_kwargs: {})
    output = tmp_path / "airv.html"
    args = Namespace(
        host="remote",
        records=records_path,
        final=final_path,
        pid="/remote/pid",
        scratch_root="/remote/run",
        challenges=challenges_path,
        solutions=solutions_path,
        task_ids="a,b",
        output=output,
        settings_json=settings_path,
        refresh=0,
        once=True,
        local_metrics_url=None,
    )

    update_dashboard(args)
    rendered = json.loads(output.with_suffix(".json").read_text())

    assert rendered["state"]["active"] == 1
    assert rendered["metrics"]["completed_tasks"] == 0
    assert rendered["protocol"]["concurrency"] == 6
    assert rendered["protocol"]["settings"]["views"] == [
        "identity",
        "rot90",
        "vmirror",
    ]
    assert rendered["protocol"]["name"].startswith("True AIRV")
    assert rendered["protocol"]["candidate_1"] == "AIRV-voted first candidate"
    assert rendered["protocol"]["candidate_2"] == "AIRV-voted second candidate"
    assert rendered["protocol"]["view_progress"] == {"completed": 1, "planned": 6}
    assert "AIRV views" in output.read_text()


def test_identity_only_airv_is_not_labeled_as_transformed_vote():
    import watch_arc_taskgroup_dashboard as dashboard

    rendered = dashboard.build_dashboard_data(
        payload={
            "protocol": "opencode-true-task-airv-v1",
            "metadata": {"views": ["identity"]},
            "records": [],
        },
        challenges={"a": {"train": [], "test": [{"input": [[1]]}]}},
        solutions={"a": [[[2]]]},
        phases={},
        state={"active": 0, "final": 1},
        source="test",
        updated_at="2026-08-28T00:00:00Z",
        task_ids=["a"],
    )

    assert rendered["protocol"]["name"] == (
        "Identity-only grouped task solver "
        "(AIRV framework; no transformed-view vote)"
    )


def test_airv_ranked_candidates_are_retained_for_vote_visualization():
    challenges = {"a": {"train": [], "test": [{"input": [[1]]}]}}
    payload = {
        "protocol": "opencode-true-task-airv-v1",
        "records": [
            {
                "task_id": "a",
                "test_index": 0,
                "attempt_1": [[2]],
                "attempt_2": [[3]],
                "airv_planned_views": ["identity", "rot90"],
                "airv_completed_views": ["identity"],
                "airv_upgrade_pending": True,
                "airv_ranked_candidates": [
                    {
                        "grid": [[2]],
                        "votes": 2,
                        "views": ["identity", "vmirror"],
                        "training_verified_views": ["identity"],
                    },
                    {
                        "grid": [[3]],
                        "votes": 1,
                        "views": ["rot90"],
                        "training_verified_views": ["rot90"],
                    },
                ],
                "audit": {"protocol_clean": True},
            }
        ],
    }

    data = build_dashboard_data(
        payload=payload,
        challenges=challenges,
        solutions={"a": [[[2]]]},
        phases={},
        state={"active": 0},
        source="test",
        updated_at="now",
        task_ids=["a"],
    )

    candidates = data["tasks"][0]["queries"][0]["airv_ranked_candidates"]
    assert candidates[0]["votes"] == 2
    assert candidates[0]["views"] == ["identity", "vmirror"]
    assert data["tasks"][0]["airv_planned_views"] == ["identity", "rot90"]
    assert data["tasks"][0]["airv_completed_views"] == ["identity"]
    assert data["tasks"][0]["airv_upgrade_pending"] is True
    assert data["tasks"][0]["queries"][0]["airv_upgrade_pending"] is True
    html = render_html(data, refresh_seconds=0)
    assert "AIRV vote candidates" in html
    assert "training_verified_views" in html
    assert "upgrade pending" in html


def test_progressive_airv_final_uses_elapsed_and_nested_runtime_tool_audits():
    challenges = {"a": {"train": [], "test": [{"input": [[1]]}]}}
    runtime_tool = {
        "path_inside_sandbox": "/opt/arc-runtime/src/modules/arc_tools.py",
        "sha256": "59e1a4d3fbf8ea7f",
        "symlink": False,
        "forbidden_imports": [],
        "forbidden_artifact_markers": [],
    }
    payload = {
        "metadata": {
            "finished_unix": 20.0,
            "elapsed_seconds": 1131.36,
        },
        "records": [
            {
                "task_id": "a",
                "test_index": 0,
                "attempt_1": [[2]],
                "audit": {
                    "protocol_clean": True,
                    "workspace_preflight": {
                        "passed": True,
                        "label_free_test_projection": True,
                        "airv_view_preflights": {
                            "identity": {
                                "passed": True,
                                "runtime_tool": dict(runtime_tool),
                            },
                            "rot90": {
                                "passed": True,
                                "runtime_tool": dict(runtime_tool),
                            },
                        },
                    },
                },
            }
        ],
    }

    data = build_dashboard_data(
        payload=payload,
        challenges=challenges,
        solutions={"a": [[[2]]]},
        phases={},
        state={"active": False, "final": True, "vllm_running": 2},
        source="test",
        updated_at="now",
        task_ids=["a"],
    )

    assert data["state"]["wall_seconds"] == 1131.36
    assert data["cheat_path_audit"]["runtime_tool_clean"] is True
    assert data["cheat_path_audit"]["runtime_tool_hashes"] == ["59e1a4d3fbf8ea7f"]
    html = render_html(data, refresh_seconds=0)
    assert "Archived run · current server metrics hidden" in html
    assert "activeRun?`<span>vLLM" in html

    del payload["records"][0]["audit"]["workspace_preflight"]["airv_view_preflights"][
        "rot90"
    ]["runtime_tool"]
    incomplete = build_dashboard_data(
        payload=payload,
        challenges=challenges,
        solutions={"a": [[[2]]]},
        phases={},
        state={"active": False, "final": True},
        source="test",
        updated_at="now",
        task_ids=["a"],
    )
    assert incomplete["cheat_path_audit"]["runtime_tool_clean"] is False
