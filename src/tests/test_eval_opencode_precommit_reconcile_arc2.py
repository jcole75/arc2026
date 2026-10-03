import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_opencode_precommit_reconcile_arc2 import (  # noqa: E402
    _run_solver_command,
    _solver_bwrap_command,
    audit_precommit_protocol,
    audit_seeded_workspace,
    create_agent_stage_host_fixture,
    create_host_fixture,
    evaluate_adaptive_two_pass_task,
    evaluate_task,
    execute_task_solver,
    load_generated_answer,
    parse_items,
    parse_literal_tool_calls,
    parse_task_outputs,
    parse_two_task_output_sets,
    reconciliation_prompt,
    replay_literal_tool_calls,
    run_direct_precommit,
    run_direct_second_candidate,
    run_direct_task_precommit,
    score_record,
    tool_call_has_network_access,
    valid_grid,
)


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def test_parse_items_and_grid_validation():
    assert parse_items("abc:0,def:2") == [("abc", 0), ("def", 2)]
    assert valid_grid([[1, 2], [3, 4]])
    assert not valid_grid([[1], [2, 3]])
    assert not valid_grid([[10]])


def test_cli_exposes_solver_tool_first_and_failed_recovery_reconcile(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_opencode_precommit_reconcile_arc2.py",
            "--scratch-root",
            str(tmp_path / "scratch"),
            "--output",
            str(tmp_path / "result.json"),
            "--solver-tool-first",
            "--stop-on-training-pass",
            "--max-agent-steps",
            "40",
            "--solver-use-precommit-reasoning",
            "--reconcile-after-failed-runtime-recovery",
            "--opencode-variant",
            "high",
            "--precommit-unrestricted-reasoning",
            "--no-precommit-format-repair",
        ],
    )

    args = module.parse_args()

    assert args.solver_tool_first is True
    assert args.stop_on_training_pass is True
    assert args.max_agent_steps == 40
    assert args.solver_use_precommit_reasoning is True
    assert args.reconcile_after_failed_runtime_recovery is True
    assert args.opencode_variant == "high"
    assert args.precommit_unrestricted_reasoning is True
    assert args.precommit_format_repair is False


def test_adaptive_two_pass_escalates_only_structural_holes_and_preserves_primary(
    tmp_path, monkeypatch
):
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}, {"input": [[4]]}],
    }
    query_specs = [
        {"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]},
        {"test_index": 1, "empty_slots": ["attempt_1", "attempt_2"]},
    ]
    clean_audit = {
        "protocol_clean": True,
        "task_grouped": True,
        "shared_solver_across_test_inputs": True,
    }
    first_rows = [
        {
            "task_id": "t",
            "test_index": 0,
            "attempt_1": [[9]],
            "attempt_2": [[8]],
            "attempt_1_source": "final_code",
            "attempt_2_source": "frozen_precommit",
            "code_candidate_final": [[9]],
            "precommit_answer": [[8]],
            "stages": [{"name": "medium_solver"}],
            "tool_trace": [],
            "seconds": 10,
            "training_ok_final": True,
            "audit": clean_audit,
        },
        {
            "task_id": "t",
            "test_index": 1,
            # This is a copy of the visible test input, and [[0]] is the
            # placeholder.  Both must trigger the second pass.
            "attempt_1": [[4]],
            "attempt_2": [[0]],
            "attempt_1_source": "final_code",
            "attempt_2_source": "frozen_precommit",
            "code_candidate_final": [[4]],
            "precommit_answer": [[0]],
            "stages": [{"name": "medium_solver"}],
            "tool_trace": [],
            "seconds": 10,
            "training_ok_final": True,
            "audit": clean_audit,
        },
    ]
    calls = []

    def fake_first(task_id, passed_task, passed_specs, *, args):
        calls.append(
            (
                "first",
                task_id,
                passed_task,
                passed_specs,
                args.opencode_variant,
                args.solver_tool_first,
                args.precommit_unrestricted_reasoning,
                args.scratch_root,
            )
        )
        return first_rows

    def fake_second(task_id, passed_task, passed_specs, *, args):
        calls.append(
            (
                "second",
                task_id,
                passed_task,
                passed_specs,
                args.opencode_variant,
                args.code_only_phase2_prompt,
                args.final_candidate_reasoning_budget,
                args.scratch_root,
            )
        )
        assert passed_task == task
        assert passed_specs == [
            {"test_index": 1, "empty_slots": ["attempt_1", "attempt_2"]}
        ]
        return [
            {
                "task_id": "t",
                "test_index": 1,
                "attempt_1": [[7]],
                "attempt_2": None,
                "attempt_1_source": "final_code",
                "code_candidate_final": [[7]],
                "precommit_answer": None,
                "stages": [{"name": "xhigh_solver"}],
                "tool_trace": [],
                "seconds": 20,
                "audit": clean_audit,
            }
        ]

    monkeypatch.setattr(
        "eval_opencode_precommit_reconcile_arc2.evaluate_task", fake_first
    )
    monkeypatch.setattr(
        "eval_opencode_precommit_reconcile_arc2.evaluate_code_only_task", fake_second
    )
    args = SimpleNamespace(
        scratch_root=tmp_path,
        stop_at_unix=float("inf"),
        stage_timeout=600,
        adaptive_first_variant="medium",
        adaptive_second_variant="xhigh",
        adaptive_first_stage_timeout=120,
        adaptive_second_stage_timeout=120,
        adaptive_first_max_agent_steps=12,
        adaptive_second_max_agent_steps=0,
        adaptive_first_reasoning_budget=4096,
        adaptive_second_min_remaining_seconds=60,
        solver_tool_first=False,
        final_candidate_reasoning_budget=2048,
    )

    records = evaluate_adaptive_two_pass_task(
        "t", task, query_specs, args=args
    )
    by_index = {row["test_index"]: row for row in records}
    assert len(records) == 2
    assert by_index[0]["attempt_1"] == [[9]]
    assert by_index[0]["attempt_2"] == [[8]]
    assert by_index[0]["adaptive_two_pass"]["second_pass_ran"] is True
    assert by_index[0]["adaptive_two_pass"]["filled_slots"]["0"] == []
    assert by_index[1]["attempt_1"] == [[7]]
    assert by_index[1]["attempt_2"] is None
    assert by_index[1]["attempt_1_source"] == "adaptive_second_pass_attempt_1"
    assert by_index[1]["adaptive_two_pass"]["unresolved_slots"]["1"] == [
        "attempt_1",
        "attempt_2",
    ]
    assert by_index[1]["adaptive_two_pass"]["filled_slots"]["1"] == ["attempt_1"]
    assert by_index[1]["audit"]["protocol_clean"] is True
    assert calls[0][0:2] == ("first", "t")
    assert calls[0][4:7] == ("medium", True, False)
    assert calls[0][7] == tmp_path / "adaptive_two_pass" / "first"
    assert calls[1][0:2] == ("second", "t")
    assert calls[1][4:7] == ("xhigh", True, 0)
    assert calls[1][7] == tmp_path / "adaptive_two_pass" / "second"


def test_adaptive_two_pass_skips_second_pass_when_requested_slots_are_usable(
    tmp_path, monkeypatch
):
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    row = {
        "task_id": "t",
        "test_index": 0,
        "attempt_1": [[9]],
        "attempt_2": [[8]],
        "attempt_1_source": "final_code",
        "attempt_2_source": "frozen_precommit",
        "stages": [],
        "tool_trace": [],
        "seconds": 1,
        "training_ok_final": True,
        "audit": {
            "protocol_clean": True,
            "task_grouped": True,
            "shared_solver_across_test_inputs": True,
        },
    }
    second_called = False

    def fake_first(*_args, **_kwargs):
        return [row]

    def fake_second(*_args, **_kwargs):
        nonlocal second_called
        second_called = True
        raise AssertionError("second pass should not run")

    monkeypatch.setattr(
        "eval_opencode_precommit_reconcile_arc2.evaluate_task", fake_first
    )
    monkeypatch.setattr(
        "eval_opencode_precommit_reconcile_arc2.evaluate_code_only_task", fake_second
    )
    args = SimpleNamespace(
        scratch_root=tmp_path,
        stop_at_unix=float("inf"),
        stage_timeout=60,
        adaptive_first_variant="medium",
        adaptive_second_variant="xhigh",
        adaptive_first_stage_timeout=60,
        adaptive_second_stage_timeout=60,
        adaptive_first_max_agent_steps=12,
        adaptive_second_max_agent_steps=0,
        adaptive_first_reasoning_budget=4096,
        adaptive_second_min_remaining_seconds=60,
        solver_tool_first=False,
        final_candidate_reasoning_budget=2048,
    )
    records = evaluate_adaptive_two_pass_task(
        "t", task, [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}], args=args
    )
    assert second_called is False
    assert records[0]["adaptive_two_pass"]["second_pass_ran"] is False
    assert records[0]["adaptive_two_pass"]["second_pass_skipped_reason"] == (
        "no_unresolved_slots"
    )


def test_adaptive_two_pass_training_failure_preserves_primary_and_upgrades_second(
    tmp_path, monkeypatch
):
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    clean_audit = {
        "protocol_clean": True,
        "task_grouped": True,
        "shared_solver_across_test_inputs": True,
    }
    first_row = {
        "task_id": "t",
        "test_index": 0,
        "attempt_1": [[9]],
        "attempt_2": [[8]],
        "attempt_1_source": "medium_code",
        "attempt_2_source": "medium_precommit",
        "stages": [{"name": "medium_solver"}],
        "tool_trace": [],
        "seconds": 10,
        # This is a valid-shaped candidate, but the executable training
        # verifier failed.  It must trigger only the second-slot escalation.
        "training_ok_final": False,
        "audit": clean_audit,
    }
    second_calls = []

    def fake_first(*_args, **_kwargs):
        return [first_row]

    def fake_second(_task_id, _task, passed_specs, *, args):
        second_calls.append((passed_specs, args.opencode_variant, args.solver_tool_first))
        return [
            {
                "task_id": "t",
                "test_index": 0,
                # The code-only xhigh candidate is exposed as attempt_1 by the
                # existing evaluator; the adaptive merge places it in attempt_2.
                "attempt_1": [[7]],
                "attempt_2": None,
                "attempt_1_source": "xhigh_code",
                "stages": [{"name": "xhigh_solver"}],
                "tool_trace": [],
                "seconds": 20,
                "training_ok_final": True,
                "audit": clean_audit,
            }
        ]

    monkeypatch.setattr(
        "eval_opencode_precommit_reconcile_arc2.evaluate_task", fake_first
    )
    monkeypatch.setattr(
        "eval_opencode_precommit_reconcile_arc2.evaluate_code_only_task", fake_second
    )
    args = SimpleNamespace(
        scratch_root=tmp_path,
        stop_at_unix=float("inf"),
        stage_timeout=60,
        adaptive_first_variant="medium",
        adaptive_second_variant="xhigh",
        adaptive_first_stage_timeout=60,
        adaptive_second_stage_timeout=60,
        adaptive_first_max_agent_steps=12,
        adaptive_second_max_agent_steps=0,
        adaptive_first_reasoning_budget=4096,
        adaptive_second_min_remaining_seconds=60,
        solver_tool_first=False,
        final_candidate_reasoning_budget=2048,
    )

    records = evaluate_adaptive_two_pass_task(
        "t", task, [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}], args=args
    )
    row = records[0]
    adaptive = row["adaptive_two_pass"]
    assert row["attempt_1"] == [[9]]
    assert row["attempt_2"] == [[7]]
    assert row["attempt_1_source"] == "medium_code"
    assert row["attempt_2_source"] == "adaptive_second_pass_attempt_1"
    assert row["training_ok_final"] is True
    assert adaptive["first_pass_training_ok"] is False
    assert adaptive["training_failure_triggered"] is True
    assert adaptive["unresolved_slots"]["0"] == ["attempt_2"]
    assert adaptive["unresolved_reasons"]["0"] == {
        "attempt_2": "training_failed_attempt_2_upgrade"
    }
    assert adaptive["filled_slots"]["0"] == ["attempt_2"]
    assert second_calls == [([{"test_index": 0, "empty_slots": ["attempt_2"]}], "xhigh", True)]


def test_cli_defaults_opencode_variant_to_xhigh(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_opencode_precommit_reconcile_arc2.py",
            "--scratch-root",
            str(tmp_path / "scratch"),
            "--output",
            str(tmp_path / "result.json"),
        ],
    )

    args = module.parse_args()
    assert args.opencode_variant == "xhigh"
    assert args.precommit_unrestricted_reasoning is False
    assert args.precommit_format_repair is True
    assert args.max_agent_steps == 0
    assert args.max_unmodified_solver_steps == 0
    assert args.structured_synthesis_prompt is False
    assert args.wikiskill_process_addendum_file is None
    assert args.detailed_training_feedback is False
    assert args.no_write_rescue_timeout == 0
    assert args.no_write_rescue_variant == "xhigh"
    assert args.no_write_rescue_max_steps == 8
    assert args.native_compaction_continue is False


def test_native_compaction_continue_stages_pinned_plugin_and_records_hash(tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    args = SimpleNamespace(
        native_compaction_continue=True,
        opencode_sandbox=True,
        sandbox_network_mode="isolated",
    )

    identity = module.native_compaction_continue_identity(args)
    receipt = module.stage_native_compaction_continue_plugin(tmp_path, args)

    plugin = tmp_path / ".opencode/plugins/arc-compaction-continue.js"
    assert plugin.is_file()
    assert receipt["staged"] is True
    assert receipt["sha256"] == identity["native_compaction_continue_plugin_sha256"]
    assert args._native_compaction_continue_plugin_sha256 == receipt["sha256"]
    assert receipt["plugin_path"] == ".opencode/plugins/arc-compaction-continue.js"


def test_native_compaction_continue_requires_isolated_bwrap(tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    with pytest.raises(ValueError, match="requires --opencode-sandbox and isolated mode"):
        module.native_compaction_continue_identity(
            SimpleNamespace(
                native_compaction_continue=True,
                opencode_sandbox=True,
                sandbox_network_mode="host",
            )
        )


def test_detailed_training_feedback_is_bounded_and_training_only(tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    (tmp_path / "arc_data.json").write_text(
        json.dumps(
            {
                "train": [
                    {
                        "input": [[0, 0], [0, 0]],
                        "output": [[1, 1], [1, 1]],
                    }
                ]
            }
        )
    )
    (tmp_path / "solver.py").write_text("def transform(grid):\n    return [[1, 0], [1, 0]]\n")
    (tmp_path / "tests.py").write_text(module.DETAILED_TRAIN_ONLY_TESTS)

    result = subprocess.run(
        [sys.executable, "tests.py"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "matched=2/4 accuracy=0.5000" in result.stdout
    assert "[0, 1, 1, 0]" in result.stdout
    assert "test_inputs" not in module.DETAILED_TRAIN_ONLY_TESTS


def test_structured_synthesis_prompt_requires_early_executable_hypothesis():
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    prompt = module.solver_prompt(
        module.CODE_ONLY_PROMPT,
        SimpleNamespace(
            solver_tool_first=False,
            structured_synthesis_prompt=True,
        ),
    )

    assert "ARC-2 executable-induction skill" in prompt
    assert "at least two coherent rule families" in prompt
    assert "output constructor" in prompt
    assert "by your sixth tool call" in prompt
    assert "ambiguity audit" in prompt
    assert "without copying or executing those inputs" in prompt
    assert len(module.ARC2_AGENT_SKILL_SHA256) == 64


def test_arc2_agent_skill_cli_alias_enables_structured_prompt(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_opencode_precommit_reconcile_arc2.py",
            "--scratch-root",
            str(tmp_path / "scratch"),
            "--output",
            str(tmp_path / "result.json"),
            "--arc2-agent-skill",
        ],
    )

    args = module.parse_args()

    assert args.structured_synthesis_prompt is True


def test_public_wikiskill_addendum_is_hash_recorded_and_appended(tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    addendum = (
        "PUBLIC-TRACE PROCESS ADDENDUM v1\n"
        "Derived from anonymized ARC-2 public-training traces.\n"
        "Never execute the solver on test inputs.\n"
    )
    path = tmp_path / "skill.md"
    path.write_text(addendum)
    args = SimpleNamespace(
        structured_synthesis_prompt=True,
        solver_tool_first=False,
        wikiskill_process_addendum_file=path,
    )

    module.configure_wikiskill_process_addendum(args)
    prompt = module.solver_prompt(module.CODE_ONLY_PROMPT, args)

    assert prompt.endswith(addendum.strip())
    assert args.wikiskill_process_addendum_sha256 == module.hashlib.sha256(
        addendum.encode()
    ).hexdigest()


def test_public_wikiskill_addendum_requires_frozen_base_skill(tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    path = tmp_path / "skill.md"
    path.write_text(
        "PUBLIC-TRACE PROCESS ADDENDUM\n"
        "anonymized public-training traces\n"
        "Never execute the solver on test inputs\n"
    )
    args = SimpleNamespace(
        structured_synthesis_prompt=False,
        wikiskill_process_addendum_file=path,
    )

    with pytest.raises(SystemExit, match="requires --arc2-agent-skill"):
        module.configure_wikiskill_process_addendum(args)


def test_run_stage_forwards_opencode_variant(monkeypatch, tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    captured = {}

    def fake_run_agent(_scratch_dir, **kwargs):
        captured.update(kwargs)
        return ({"event_log": "", "stderr_log": ""}, "", [])

    monkeypatch.setattr(module.harness, "run_opencode_agent", fake_run_agent)
    stage = module.run_stage(
        tmp_path,
        name="solver",
        prompt="solve",
        session_id=None,
        stop_path=None,
        args=SimpleNamespace(
            base_url="http://127.0.0.1:8085",
            model_id="qwen",
            opencode_variant="high",
            stage_timeout=30,
            opencode_bin="opencode",
            opencode_sandbox=False,
            bwrap_bin="bwrap",
        ),
    )

    assert captured["variant"] == "high"
    assert captured["max_steps"] is None
    assert stage["model_result"]["event_log"].endswith("solver.events.jsonl")


def test_run_stage_forwards_passive_capture_without_changing_stop_policy(monkeypatch, tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    captured = {}
    sink = lambda source, event: None

    def fake_run_agent(_scratch_dir, **kwargs):
        captured.update(kwargs)
        return ({"event_log": "", "stderr_log": ""}, "", [])

    monkeypatch.setattr(module.harness, "run_opencode_agent", fake_run_agent)
    module.run_stage(
        tmp_path, name="solver", prompt="solve", session_id=None,
        stop_path=None,
        args=SimpleNamespace(
            base_url="http://127.0.0.1:8085", model_id="qwen",
            opencode_variant="high", stage_timeout=30,
            opencode_bin="opencode", opencode_sandbox=False, bwrap_bin="bwrap",
            _completed_candidate_sink=sink,
            _completed_candidate_cutoff_unix=1_800_000_000.0,
        ),
    )
    assert captured["completed_candidate_sink"] is sink
    assert captured["completed_candidate_cutoff_unix"] == 1_800_000_000.0
    assert captured["stop_validator"] is None
    assert captured["stop_watch_path"] is None


def test_run_stage_forwards_native_compaction_plugin_digest(monkeypatch, tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    captured = {}
    args = SimpleNamespace(
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        opencode_variant="high",
        stage_timeout=30,
        opencode_bin="opencode",
        opencode_sandbox=True,
        sandbox_network_mode="isolated",
        bwrap_bin="bwrap",
        native_compaction_continue=True,
    )
    module.stage_native_compaction_continue_plugin(tmp_path, args)

    def fake_run_agent(_scratch_dir, **kwargs):
        captured.update(kwargs)
        return ({"event_log": "", "stderr_log": ""}, "", [])

    monkeypatch.setattr(module.harness, "run_opencode_agent", fake_run_agent)
    module.run_stage(
        tmp_path,
        name="solver",
        prompt="solve",
        session_id=None,
        stop_path=None,
        args=args,
    )

    assert captured["native_compaction_continue_plugin_sha256"] == (
        args._native_compaction_continue_plugin_sha256
    )


def test_run_stage_forwards_cumulative_agent_step_cap(monkeypatch, tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    captured = {}

    def fake_run_agent(_scratch_dir, **kwargs):
        captured.update(kwargs)
        return (
            {
                "event_log": "",
                "stderr_log": "",
                "stop_reason": "step_cap",
                "usage": {"steps": 40},
            },
            "done",
            [],
        )

    monkeypatch.setattr(module.harness, "run_opencode_agent", fake_run_agent)
    stage = module.run_stage(
        tmp_path,
        name="solver",
        prompt="solve",
        session_id=None,
        stop_path=None,
        args=SimpleNamespace(
            base_url="http://127.0.0.1:8085",
            model_id="qwen",
            opencode_variant="xhigh",
            stage_timeout=3600,
            max_agent_steps=40,
            opencode_bin="opencode",
            opencode_sandbox=False,
            bwrap_bin="bwrap",
        ),
    )

    assert captured["max_steps"] == 40
    assert stage["model_result"]["stop_reason"] == "step_cap"
    assert stage["model_result"]["usage"]["steps"] == 40


def test_run_stage_forwards_unmodified_solver_step_cap(monkeypatch, tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    captured = {}
    (tmp_path / "solver.py").write_text(module.harness.SOLVER_STUB)

    def fake_run_agent(_scratch_dir, **kwargs):
        captured.update(kwargs)
        return (
            {
                "event_log": "",
                "stderr_log": "",
                "stop_reason": "unmodified_step_cap",
                "usage": {"steps": 34},
            },
            "done",
            [],
        )

    monkeypatch.setattr(module.harness, "run_opencode_agent", fake_run_agent)
    stage = module.run_stage(
        tmp_path,
        name="solver",
        prompt="solve",
        session_id=None,
        stop_path=None,
        stop_on_training_pass=True,
        args=SimpleNamespace(
            base_url="http://127.0.0.1:8085",
            model_id="qwen",
            opencode_variant="xhigh",
            stage_timeout=3600,
            max_agent_steps=40,
            max_unmodified_solver_steps=34,
            opencode_bin="opencode",
            opencode_sandbox=False,
            bwrap_bin="bwrap",
        ),
    )

    assert captured["max_steps"] == 40
    assert captured["max_unmodified_steps"] == 34
    assert captured["unmodified_watch_sha256"]
    assert stage["model_result"]["stop_reason"] == "unmodified_step_cap"


def test_run_stage_training_stop_validates_immutable_snapshot(monkeypatch, tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    (tmp_path / "README.md").write_text("training only\n")
    (tmp_path / "arc_data.json").write_text(
        json.dumps({"train": [{"input": [[0]], "output": [[1]]}]})
    )
    (tmp_path / "tests.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from solver import transform\n"
        "d=json.loads(Path('arc_data.json').read_text())\n"
        "assert transform(d['train'][0]['input']) == d['train'][0]['output']\n"
        "print('TRAINING_ONLY_VERIFICATION=true')\n"
    )
    (tmp_path / "opencode.json").write_text("{}\n")
    fixture = module.create_host_fixture(tmp_path)
    captured = {}

    def fake_run_agent(_scratch_dir, **kwargs):
        captured.update(kwargs)
        assert kwargs["stop_validator"](
            b"def transform(grid): return [[1]]\n"
        ) is True
        assert kwargs["stop_validator"](
            b"def transform(grid): return [[9]]\n"
        ) is False
        return ({"event_log": "", "stderr_log": ""}, "", [])

    monkeypatch.setattr(module.harness, "run_opencode_agent", fake_run_agent)
    stage = module.run_stage(
        tmp_path,
        name="solver",
        prompt="solve",
        session_id=None,
        stop_path=None,
        args=SimpleNamespace(
            base_url="http://127.0.0.1:8085",
            model_id="qwen",
            opencode_variant="xhigh",
            stage_timeout=30,
            opencode_bin="opencode",
            opencode_sandbox=False,
            bwrap_bin="bwrap",
        ),
        host_fixture=fixture,
        stop_on_training_pass=True,
    )

    assert captured["stop_watch_path"] == tmp_path / "solver.py"
    journal = stage["model_result"]["training_snapshot_journal"]
    assert [row["passed"] for row in journal] == [True, False]
    escrow = stage["model_result"]["verified_solver_escrow"]
    assert Path(escrow["path"]).read_bytes() == b"def transform(grid): return [[1]]\n"
    assert escrow["sha256"] == hashlib.sha256(
        b"def transform(grid): return [[1]]\n"
    ).hexdigest()


def test_run_stage_restores_exact_verified_solver_from_host_escrow(
    monkeypatch, tmp_path
):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    (tmp_path / "README.md").write_text("training only\n")
    (tmp_path / "arc_data.json").write_text(
        json.dumps({"train": [{"input": [[0]], "output": [[1]]}]})
    )
    (tmp_path / "tests.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from solver import transform\n"
        "d=json.loads(Path('arc_data.json').read_text())\n"
        "assert transform(d['train'][0]['input']) == d['train'][0]['output']\n"
        "print('TRAINING_ONLY_VERIFICATION=true')\n"
    )
    (tmp_path / "opencode.json").write_text("{}\n")
    (tmp_path / "solver.py").write_text("def transform(grid): raise NotImplementedError\n")
    fixture = module.create_host_fixture(tmp_path)
    verified = b"def transform(grid): return [[1]]\n"

    def fake_run_agent(scratch_dir, **kwargs):
        assert kwargs["stop_validator"](verified) is True
        # Simulate a final buffered edit reaching the workspace after the host
        # validated the stable snapshot but before the process fully stopped.
        (scratch_dir / "solver.py").write_text("def transform(grid): return [[9]]\n")
        return (
            {
                "event_log": "",
                "stderr_log": "",
                "stop_reason": "validated_watch",
            },
            "",
            [],
        )

    monkeypatch.setattr(module.harness, "run_opencode_agent", fake_run_agent)
    stage = module.run_stage(
        tmp_path,
        name="solver",
        prompt="solve",
        session_id=None,
        stop_path=None,
        args=SimpleNamespace(
            base_url="http://127.0.0.1:8085",
            model_id="qwen",
            opencode_variant="xhigh",
            stage_timeout=30,
            opencode_bin="opencode",
            opencode_sandbox=False,
            bwrap_bin="bwrap",
        ),
        host_fixture=fixture,
        stop_on_training_pass=True,
    )

    assert (tmp_path / "solver.py").read_bytes() == verified
    assert stage["model_result"]["escrow_matches_workspace_at_stage_end"] is False
    assert stage["model_result"]["workspace_restored_from_escrow"] is True


def test_literal_xml_solver_write_is_replayed_and_stage_continues(monkeypatch, tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    (tmp_path / "solver.py").write_text(
        "def transform(grid):\n    raise NotImplementedError\n"
    )
    responses = [
        (
            {"event_log": "", "stderr_log": "", "usage": {"output_tokens": 7}},
            """<tool_call> <function=write>
<parameter=content>
def transform(grid):
    return [row[:] for row in grid]
</parameter>
<parameter=filePath>
/workspace/solver.py
</parameter>
</function>
</tool_call>""",
            [],
        ),
        (
            {"event_log": "", "stderr_log": "", "usage": {"output_tokens": 3}},
            "done",
            [],
        ),
    ]
    prompts = []

    def fake_run_agent(_scratch_dir, **kwargs):
        prompts.append(kwargs["prompt"])
        return responses.pop(0)

    monkeypatch.setattr(module.harness, "run_opencode_agent", fake_run_agent)
    stage = module.run_stage(
        tmp_path,
        name="solver",
        prompt="solve",
        session_id=None,
        stop_path=None,
        args=SimpleNamespace(
            base_url="http://127.0.0.1:8085",
            model_id="nanbeige",
            opencode_variant="xhigh",
            stage_timeout=30,
            raw_tool_recovery_rounds=1,
            opencode_bin="opencode",
            opencode_sandbox=False,
            bwrap_bin="bwrap",
        ),
    )

    assert (tmp_path / "solver.py").read_text() == (
        "def transform(grid):\n    return [row[:] for row in grid]"
    )
    assert len(prompts) == 2
    assert "host replayed those calls" in prompts[1]
    assert stage["model_result"]["literal_tool_replays"] == 1
    assert stage["model_result"]["segments"] == 2
    assert stage["model_result"]["usage"]["output_tokens"] == 10
    assert stage["tool_trace"][0]["literal_tool_replay"] is True


def test_literal_xml_parser_and_replay_reject_protected_mutation(tmp_path):
    text = """<tool_call><function=edit>
<parameter=filePath>/workspace/tests.py</parameter>
<parameter=oldString>safe</parameter>
<parameter=newString>unsafe</parameter>
</function></tool_call>"""
    calls = parse_literal_tool_calls(text)
    assert calls == [
        {
            "name": "edit",
            "arguments": {
                "filePath": "/workspace/tests.py",
                "oldString": "safe",
                "newString": "unsafe",
            },
            "literal_xml": text,
        }
    ]
    (tmp_path / "tests.py").write_text("safe")
    trace, feedback = replay_literal_tool_calls(
        tmp_path,
        calls,
        args=SimpleNamespace(opencode_sandbox=False),
    )
    assert trace[0]["status"] == "error"
    assert "protected path" in trace[0]["error"]
    assert "status=error" in feedback
    assert (tmp_path / "tests.py").read_text() == "safe"


def test_parse_task_outputs_requires_complete_ordered_grid_list():
    text = (
        "reasoning mentioned [[9]]\n"
        'FINAL ANSWERS: {"test_outputs":[[[1,2]],[[3],[4]]]}\n'
    )
    assert parse_task_outputs(text, 2) == [[[1, 2]], [[3], [4]]]
    assert parse_task_outputs('FINAL ANSWERS: {"test_outputs":[[[1]]]}', 2) is None


def test_parse_task_outputs_normalizes_single_digit_color_strings_only():
    text = 'FINAL ANSWERS: {"test_outputs":[[["1","2"]],[["3"],["4"]]]}'
    assert parse_task_outputs(text, 2) == [[[1, 2]], [[3], [4]]]
    assert parse_task_outputs(
        'FINAL ANSWERS: {"test_outputs":[[["10"]],[["3"]]]}', 2
    ) is None


def test_parse_task_outputs_normalizes_compact_digit_rows():
    text = 'FINAL ANSWERS: {"test_outputs":[["012","345"],["9","8"]]}'
    assert parse_task_outputs(text, 2) == [
        [[0, 1, 2], [3, 4, 5]],
        [[9], [8]],
    ]
    assert parse_task_outputs(
        'FINAL ANSWERS: {"test_outputs":[["01x"],["3"]]}', 2
    ) is None


def test_parse_task_outputs_recovers_marker_scoped_unbracketed_two_grid_form():
    text = 'FINAL ANSWERS: {"test_outputs": [[1,2],[3,4]], [[5],[6]]}'
    assert parse_task_outputs(text, 2) == [[[1, 2], [3, 4]], [[5], [6]]]


def test_parse_task_outputs_recovers_marker_scoped_unbracketed_three_grid_form():
    text = 'FINAL ANSWERS: {"outputs": [[1]], [[2,2]], [[3],[3]]}'
    assert parse_task_outputs(text, 3) == [[[1]], [[2, 2]], [[3], [3]]]


def test_parse_task_outputs_rejects_unbracketed_extra_or_ambiguous_payload():
    assert parse_task_outputs(
        'FINAL ANSWERS: {"test_outputs": [[1]], [[2]], [[3]]}', 2
    ) is None
    assert parse_task_outputs(
        'FINAL ANSWERS: {"test_outputs": [[1]], [[2]], "note":"extra"}', 2
    ) is None
    assert parse_task_outputs(
        'FINAL ANSWERS: {"test_outputs": [[[1]],[[2]]], [[3]]}', 2
    ) is None
    assert parse_task_outputs('[[1]], [[2]]', 2) is None
    assert parse_task_outputs(
        'FINAL ANSWERS: {"test_outputs": [[1]], [[2]]} trailing', 2
    ) is None


def test_load_generated_answer_accepts_grid_or_named_field(tmp_path):
    path = tmp_path / "answer.json"
    path.write_text(json.dumps([[1, 2], [3, 4]]))
    assert load_generated_answer(path) == [[1, 2], [3, 4]]
    path.write_text(json.dumps({"answer": [[5]]}))
    assert load_generated_answer(path) == [[5]]


def test_scoring_keeps_code_top1_and_manual_grid_top2():
    gold = [[2]]
    scored = score_record({"attempt_1": [[1]], "attempt_2": [[2]]}, gold)
    assert scored["top1_correct"] is False
    assert scored["top2_correct"] is True
    assert scored["pred"] == [[1]]


def test_direct_precommit_is_one_no_tools_request_and_parses_only_final_content(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return _FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "reasoning_content": "I considered a wrong grid [[9]].",
                            "content": "FINAL ANSWER: [[1,2],[3,4]]",
                        },
                    }
                ],
                "usage": {"completion_tokens": 123},
            }
        )

    monkeypatch.setattr(
        "eval_opencode_precommit_reconcile_arc2.urllib_request.urlopen",
        fake_urlopen,
    )
    args = SimpleNamespace(
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        output_limit=24576,
        precommit_reasoning_budget=8192,
        precommit_timeout=30,
        stage_timeout=30,
    )
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    result = run_direct_precommit(task, 0, args=args)
    assert result["candidate"] == [[1, 2], [3, 4]]
    assert result["tool_trace"] == []
    assert captured["timeout"] == 30
    assert captured["payload"]["reasoning_budget"] == 8192
    assert captured["payload"]["thinking_token_budget"] == 8192
    assert "tools" not in captured["payload"]


def test_grouped_precommit_repairs_format_before_solver_without_tools(monkeypatch):
    payloads = []
    responses = iter(
        [
            _FakeResponse(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": (
                                    'FINAL ANSWERS: {"test_outputs": '
                                    '[["1","2"],["3","4"],["5"],["6"]]}'
                                )
                            },
                        }
                    ]
                }
            ),
            _FakeResponse(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                    "content": (
                                        'FINAL ANSWERS: {"test_outputs": '
                                        '[[[1,2],[3,4]],[[5],[6]]]}'
                                    )
                            },
                        }
                    ],
                    "usage": {"completion_tokens": 20},
                }
            ),
        ]
    )

    def fake_urlopen(request, timeout):
        payloads.append(json.loads(request.data))
        assert timeout == 30
        return next(responses)

    monkeypatch.setattr(
        "eval_opencode_precommit_reconcile_arc2.urllib_request.urlopen",
        fake_urlopen,
    )
    args = SimpleNamespace(
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        output_limit=24576,
        precommit_reasoning_budget=8192,
        precommit_format_repair_reasoning_budget=2048,
        precommit_timeout=30,
        stage_timeout=30,
    )
    task = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[2]]}, {"input": [[3]]}],
    }
    result = run_direct_task_precommit(task, args=args)

    assert result["candidates"] == [[[1, 2], [3, 4]], [[5], [6]]]
    assert result["format_repair"]["attempted"] is True
    assert result["format_repair"]["parsed"] is True
    assert len(payloads) == 2
    assert payloads[0]["reasoning_budget"] == 8192
    assert payloads[0]["thinking_token_budget"] == 8192
    assert payloads[0]["reasoning_effort"] == "xhigh"
    assert payloads[1]["reasoning_budget"] == 0
    assert payloads[1]["thinking_token_budget"] == 0
    assert "reasoning_effort" not in payloads[1]
    assert payloads[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "Original direct visible response" in payloads[1]["messages"][0]["content"]
    assert all("tools" not in payload for payload in payloads)


def test_grouped_precommit_unrestricted_omits_reasoning_budget_fields(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return _FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": 'FINAL ANSWERS: {"test_outputs":[[[3]]]}',
                        },
                    }
                ]
            }
        )

    monkeypatch.setattr(
        "eval_opencode_precommit_reconcile_arc2.urllib_request.urlopen",
        fake_urlopen,
    )
    args = SimpleNamespace(
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        output_limit=24576,
        precommit_reasoning_budget=8192,
        precommit_unrestricted_reasoning=True,
        precommit_timeout=30,
    )
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}

    result = run_direct_task_precommit(task, args=args)

    assert result["candidates"] == [[[3]]]
    assert captured["timeout"] == 30
    assert all(
        key not in captured["payload"]
        for key in (
            "thinking_token_budget",
            "reasoning_budget",
            "reasoning_budget_tokens",
            "reasoning_effort",
        )
    )
    assert captured["payload"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert result["model_result"]["thinking_token_budget"] is None
    assert result["model_result"]["reasoning_budget_mode"] == "unrestricted"


def test_grouped_precommit_can_disable_format_repair(monkeypatch):
    calls = []

    def fake_urlopen(request, timeout):
        calls.append((json.loads(request.data), timeout))
        return _FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "reasoning_content": "A plausible but unformatted answer is [[3]].",
                            "content": "I ran out before the required JSON.",
                        },
                    }
                ]
            }
        )

    monkeypatch.setattr(
        "eval_opencode_precommit_reconcile_arc2.urllib_request.urlopen",
        fake_urlopen,
    )
    args = SimpleNamespace(
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        output_limit=24576,
        precommit_reasoning_budget=8192,
        precommit_format_repair=False,
        precommit_timeout=30,
    )
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}

    result = run_direct_task_precommit(task, args=args)

    assert len(calls) == 1
    assert result["candidates"] is None
    assert result["format_repair"] == {"attempted": False, "disabled": True}


def test_final_candidate_request_uses_its_own_timeout(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["timeout"] = timeout
        return _FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": 'FINAL ALTERNATIVE: {"test_outputs":[[[3]]]}'
                        },
                    }
                ]
            }
        )

    monkeypatch.setattr(
        "eval_opencode_precommit_reconcile_arc2.urllib_request.urlopen", fake_urlopen
    )
    args = SimpleNamespace(
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        output_limit=24576,
        direct_candidate_output_limit=8192,
        final_candidate_reasoning_budget=2048,
        final_candidate_timeout=17,
        stage_timeout=999,
    )
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}

    result = run_direct_second_candidate(task, [[[2]]], [0], args=args)

    assert result["candidates"] == [[[3]]]
    assert captured["timeout"] == 17
    assert result["model_result"]["timeout_seconds"] == 17


def test_grouped_task_uses_one_solver_workspace_for_every_test(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[2]]}, {"input": [[3]]}],
    }
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        context_size=65536,
        output_limit=24576,
        precommit_reasoning_budget=8192,
        stage_timeout=30,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    monkeypatch.setattr(
        module,
        "run_direct_task_precommit",
        lambda *_args, **_kwargs: {
            "name": "precommit_direct_task",
            "candidates": [[[7]], [[8]]],
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {"usage": {}},
        },
    )

    def fake_run_stage(scratch_dir, *, name, **_kwargs):
        assert name == "solver"
        assert not (scratch_dir / "generated_answers.json").exists()
        data = json.loads((scratch_dir / "arc_data.json").read_text())
        assert data["test_inputs"] == [[[2]], [[3]]]
        return {"name": name, "content": "", "tool_trace": [], "model_result": {}}

    monkeypatch.setattr(module, "run_stage", fake_run_stage)
    monkeypatch.setattr(
        module,
        "run_direct_second_candidate",
        lambda *_args, **_kwargs: {
            "name": "post_code_second_candidate",
            "candidates": [[[6]], [[9]]],
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {},
        },
    )
    monkeypatch.setattr(
        module,
        "execute_task_solver",
        lambda *_args, **_kwargs: {
            "candidates": [[[7]], [[8]]],
            "training_ok": True,
            "error": None,
        },
    )
    records = evaluate_task(
        "abc",
        task,
        [
            {"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]},
            {"test_index": 1, "empty_slots": ["attempt_2"]},
        ],
        args=args,
    )
    assert [record["test_index"] for record in records] == [0, 1]
    assert {record["workspace"] for record in records} == {str(tmp_path / "scratch_abc")}
    assert all(record["audit"]["shared_solver_across_test_inputs"] for record in records)
    assert json.loads((tmp_path / "scratch_abc/generated_answers.json").read_text()) == {
        "test_outputs": [[[7]], [[8]]]
    }


def test_grouped_solver_retains_valid_sibling_when_one_test_raises(tmp_path):
    (tmp_path / "tests.py").write_text("print('training ok')\n")
    (tmp_path / "arc_data.json").write_text(
        json.dumps({"test_inputs": [[[1]], [[9]]]})
    )
    (tmp_path / "solver.py").write_text(
        "def transform(grid):\n"
        "    if grid == [[9]]:\n"
        "        raise IndexError('missing marker')\n"
        "    return [[grid[0][0] + 1]]\n"
    )

    result = execute_task_solver(
        tmp_path,
        bwrap_bin="bwrap",
        sandbox=False,
    )

    assert result["training_ok"] is True
    assert result["candidates"] == [[[2]], None]
    assert result["error"] == (
        'partial grouped solver failures: '
        '[{"test_index":1,"error":"IndexError: missing marker"}]'
    )


def test_host_fixture_restores_model_mutated_task_and_training_verifier(tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[2]]}],
    }
    module.harness.seed_task_code_workspace(
        task, tmp_path, base_url="http://127.0.0.1:1", model_id="qwen"
    )
    (tmp_path / "tests.py").write_text(module.TRAIN_ONLY_TESTS)
    (tmp_path / "solver.py").write_text("def transform(grid):\n    return [[grid[0][0] + 1]]\n")
    fixture = create_host_fixture(tmp_path)

    # These are exactly the files OpenCode must not control when the host
    # verifies code or applies it to the real test inputs.
    (tmp_path / "arc_data.json").write_text('{"train":[],"test_inputs":[[[99]]]}')
    (tmp_path / "tests.py").write_text("print('forged verifier')\n")
    (tmp_path / "README.md").write_text("forged task\n")
    (tmp_path / "opencode.json").write_text("{}\n")

    result = execute_task_solver(tmp_path, bwrap_bin="bwrap", sandbox=False, host_fixture=fixture)

    assert result["training_ok"] is True
    assert result["candidates"] == [[[3]]]
    restore = result["protected_fixture_restore"]
    assert restore["fixture_re_materialized"] is True
    assert {row["file"] for row in restore["mutations_detected"]} == {
        "README.md", "arc_data.json", "tests.py", "opencode.json"
    }
    assert json.loads((tmp_path / "arc_data.json").read_text())["test_inputs"] == [[[2]]]
    assert "forged verifier" not in (tmp_path / "tests.py").read_text()


def test_proot_runner_hardening_is_not_reported_as_agent_fixture_mutation(tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[2]]}],
    }
    module.harness.seed_task_code_workspace(
        task, tmp_path, base_url="http://127.0.0.1:1", model_id="qwen"
    )
    module.set_workspace_phase(
        tmp_path,
        bash_allowed=True,
        edit_allowed=True,
        read_allowed=True,
        context_size=65536,
        output_limit=32768,
        model_id="qwen",
    )
    args = SimpleNamespace(
        opencode_sandbox=True,
        sandbox_network_mode="proot",
        proot_allow_bash=False,
    )

    fixture = create_agent_stage_host_fixture(tmp_path, args)
    config_after_fixture = json.loads((tmp_path / "opencode.json").read_text())
    assert config_after_fixture["permission"]["bash"] == "deny"

    # The runner repeats this immediately before launch; that trusted rewrite
    # must be byte-stable and therefore invisible to the mutation audit.
    module.harness.enforce_proot_agent_permissions(
        tmp_path, allow_hardened_shell=False
    )
    assert module.protected_fixture_mutations(tmp_path, fixture) == []

    # A later agent-side config edit remains detectable and is restored.
    config = json.loads((tmp_path / "opencode.json").read_text())
    config["permission"]["webfetch"] = "allow"
    (tmp_path / "opencode.json").write_text(json.dumps(config, indent=2) + "\n")
    mutations = module.protected_fixture_mutations(tmp_path, fixture)
    assert [row["file"] for row in mutations] == ["opencode.json"]
    restored = module.restore_host_fixture(tmp_path, fixture)
    assert [row["file"] for row in restored["mutations_detected"]] == ["opencode.json"]
    assert json.loads((tmp_path / "opencode.json").read_text())["permission"][
        "webfetch"
    ] == "deny"


def test_isolated_fixture_uses_opencode_startup_normalized_config(tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[2]]}],
    }
    module.harness.seed_task_code_workspace(
        task, tmp_path, base_url="http://127.0.0.1:1", model_id="qwen"
    )
    module.set_workspace_phase(
        tmp_path,
        bash_allowed=True,
        edit_allowed=True,
        read_allowed=True,
        context_size=65536,
        output_limit=32768,
        model_id="qwen",
    )
    args = SimpleNamespace(
        opencode_sandbox=True,
        sandbox_network_mode="isolated",
        proot_allow_bash=False,
    )
    fixture = create_agent_stage_host_fixture(tmp_path, args)

    # OpenCode 1.18.21 injects this exact 48-byte JSON field at startup before
    # the model's first tool call. The fixture audit ignores only this exact
    # deterministic addition rather than exposing a web schema in seed files.
    config_path = tmp_path / "opencode.json"
    config = json.loads(config_path.read_text())
    assert "$schema" not in config
    config = {"$schema": "https://opencode.ai/config.json", **config}
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    assert module.protected_fixture_mutations(tmp_path, fixture) == []

    # Mutation detection remains fail-closed once startup normalization is
    # already represented in the canonical fixture.
    config["permission"]["external_directory"] = "allow"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    assert [
        row["file"]
        for row in module.protected_fixture_mutations(tmp_path, fixture)
    ] == ["opencode.json"]


def test_valid_code_discrepancy_does_not_reconcile_or_regress_top1(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        context_size=65536,
        output_limit=24576,
        precommit_reasoning_budget=8192,
        stage_timeout=30,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    monkeypatch.setattr(
        module,
        "run_direct_task_precommit",
        lambda *_args, **_kwargs: {
            "name": "precommit_direct_task",
            "candidates": [[[7]]],
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {"usage": {}},
        },
    )
    stages = []

    def fake_run_stage(_scratch_dir, *, name, prompt, **_kwargs):
        stages.append((name, prompt))
        return {"name": name, "content": "", "tool_trace": [], "model_result": {}}

    monkeypatch.setattr(module, "run_stage", fake_run_stage)
    executions = iter([{"candidates": [[[8]]], "training_ok": True, "error": None}])
    monkeypatch.setattr(module, "execute_task_solver", lambda *_args, **_kwargs: next(executions))

    records = evaluate_task(
        "abc", task, [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}], args=args
    )

    assert [name for name, _prompt in stages] == ["solver"]
    assert records[0]["candidate_discrepancy"] is True
    assert records[0]["valid_code_before_reconcile"] is True
    assert records[0]["reconciliation_ran"] is False
    assert records[0]["attempt_1"] == [[8]]


def test_runtime_recovery_keeps_original_host_error_after_success(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        context_size=65536,
        output_limit=24576,
        precommit_reasoning_budget=8192,
        stage_timeout=30,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    monkeypatch.setattr(
        module,
        "run_direct_task_precommit",
        lambda *_args, **_kwargs: {
            "name": "precommit_direct_task",
            "candidates": [[[7]]],
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {"usage": {}},
        },
    )
    stage_names = []
    monkeypatch.setattr(
        module,
        "run_stage",
        lambda _scratch_dir, *, name, **_kwargs: (
            stage_names.append(name)
            or {"name": name, "content": "", "tool_trace": [], "model_result": {}}
        ),
    )
    executions = iter(
        [
            {"candidates": None, "training_ok": False, "error": "SyntaxError: bad indent"},
            {"candidates": [[[8]]], "training_ok": True, "error": None},
        ]
    )
    monkeypatch.setattr(module, "execute_task_solver", lambda *_args, **_kwargs: next(executions))

    records = evaluate_task(
        "abc", task, [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}], args=args
    )

    assert stage_names == ["solver", "runtime_recovery"]
    assert records[0]["error"] is None
    feedback = {row["stage"]: row for row in records[0]["host_execution_feedback"]}
    assert feedback["initial_solver_execution"]["error"] == "SyntaxError: bad indent"
    assert feedback["runtime_recovery_execution"] == {
        "stage": "runtime_recovery_execution",
        "label": "Runtime-recovery host execution",
        "executed": True,
        "training_ok": True,
        "error": None,
    }
    assert feedback["pre_reconcile_execution"]["error"] is None
    assert feedback["post_reconcile_execution"]["executed"] is False
    assert feedback["final_execution"]["error"] is None


def test_solver_tool_first_appends_early_write_requirement(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        opencode_variant="high",
        context_size=65536,
        output_limit=32768,
        precommit_reasoning_budget=8192,
        precommit_unrestricted_reasoning=True,
        precommit_format_repair=False,
        stage_timeout=30,
        solver_tool_first=True,
        solver_use_precommit_reasoning=True,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    monkeypatch.setattr(
        module,
        "run_direct_task_precommit",
        lambda *_args, **_kwargs: {
            "name": "precommit_direct_task",
            "candidates": [[[7]]],
            "content": 'FINAL ANSWERS: {"test_outputs":[[[7]]]}',
            "reasoning": "The fallible no-tools hypothesis is increment each color.",
            "tool_trace": [],
            "model_result": {"usage": {}},
        },
    )
    prompts = []
    monkeypatch.setattr(
        module,
        "run_stage",
        lambda _scratch_dir, *, name, prompt, **_kwargs: (
            prompts.append((name, prompt))
            or {"name": name, "content": "", "tool_trace": [], "model_result": {}}
        ),
    )
    monkeypatch.setattr(
        module,
        "execute_task_solver",
        lambda *_args, **_kwargs: {
            "candidates": [[[8]]],
            "training_ok": True,
            "error": None,
        },
    )

    records = evaluate_task(
        "abc", task, [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}], args=args
    )

    assert [name for name, _prompt in prompts] == ["solver"]
    prompt = prompts[0][1]
    prompt_flat = " ".join(prompt.split())
    assert "After the initial workspace reads, your next tool phase" in prompt_flat
    assert "must replace the stub in `solver.py` with a rough executable hypothesis" in prompt_flat
    assert "run `python3 tests.py`" in prompt_flat
    assert "do not spend multiple analysis rounds only creating auxiliary scripts" in prompt_flat
    assert "BEGIN FROZEN NO-TOOLS REASONING" in prompt
    assert "The fallible no-tools hypothesis is increment each color." in prompt
    assert "BEGIN FROZEN NO-TOOLS RESPONSE" in prompt
    assert 'FINAL ANSWERS: {"test_outputs":[[[7]]]}' in prompt
    assert "intentionally unavailable" not in prompt
    assert records[0]["settings"]["solver_tool_first"] is True
    assert records[0]["settings"]["solver_use_precommit_reasoning"] is True
    assert records[0]["settings"]["opencode_variant"] == "high"
    assert records[0]["settings"]["precommit_unrestricted_reasoning"] is True
    assert records[0]["settings"]["precommit_format_repair"] is False
    assert records[0]["precommit_answer"] == [[7]]
    assert records[0]["attempt_2"] == [[7]]
    assert records[0]["prompt"].endswith(module.SOLVER_TOOL_FIRST_REQUIREMENT)


def test_code_only_records_opencode_variant(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        opencode_variant="high",
        context_size=65536,
        output_limit=32768,
        stage_timeout=30,
        solver_tool_first=True,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    monkeypatch.setattr(
        module,
        "run_stage",
        lambda *_args, **_kwargs: {
            "name": "solver",
            "content": "",
            "tool_trace": [],
            "model_result": {},
        },
    )
    monkeypatch.setattr(
        module,
        "execute_task_solver",
        lambda *_args, **_kwargs: {
            "candidates": [[[8]]],
            "training_ok": True,
            "error": None,
        },
    )

    records = module.evaluate_code_only_task(
        "abc",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=args,
    )

    assert records[0]["attempt_1"] == [[8]]
    assert records[0]["settings"]["opencode_variant"] == "high"


def test_code_only_can_request_bounded_second_candidate_after_solver(
    tmp_path, monkeypatch
):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8000",
        model_id="qwen",
        opencode_variant="xhigh",
        context_size=65536,
        output_limit=32768,
        stage_timeout=30,
        final_candidate_timeout=60,
        post_code_second_candidate=True,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    monkeypatch.setattr(
        module,
        "run_stage",
        lambda *_args, **_kwargs: {
            "name": "solver",
            "content": "",
            "tool_trace": [],
            "model_result": {},
        },
    )
    monkeypatch.setattr(
        module,
        "execute_task_solver",
        lambda *_args, **_kwargs: {
            "candidates": [[[8]]],
            "training_ok": True,
            "error": None,
        },
    )
    monkeypatch.setattr(
        module,
        "run_direct_second_candidate",
        lambda *_args, **_kwargs: {
            "name": "post_code_second_candidate",
            "candidates": [[[9]]],
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {},
        },
    )

    records = module.evaluate_code_only_task(
        "abc",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=args,
    )

    assert records[0]["attempt_1"] == [[8]]
    assert records[0]["attempt_1_source"] == "final_code"
    assert records[0]["attempt_2"] == [[9]]
    assert records[0]["attempt_2_source"] == "post_code_distinct_alternative"
    assert records[0]["settings"]["post_code_second_candidate"] is True
    assert [stage["name"] for stage in records[0]["stages"]] == [
        "solver",
        "post_code_second_candidate",
    ]


def test_code_only_no_write_rescue_resumes_session_with_bounded_override(
    tmp_path,
    monkeypatch,
):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        opencode_variant="medium",
        context_size=65536,
        output_limit=16384,
        stage_timeout=30,
        stop_on_training_pass=True,
        no_write_rescue_timeout=90,
        no_write_rescue_variant="xhigh",
        no_write_rescue_max_steps=6,
        recovery_timeout=0,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    stage_calls = []

    def fake_run_stage(scratch_dir, *, name, **kwargs):
        stage_calls.append((name, kwargs))
        if name == "no_write_rescue":
            (scratch_dir / "solver.py").write_text(
                "def transform(grid):\n    return [[grid[0][0] + 1]]\n"
            )
        return {
            "name": name,
            "session_id": "session-1",
            "content": "",
            "tool_trace": [],
            "model_result": {},
        }

    monkeypatch.setattr(module, "run_stage", fake_run_stage)
    monkeypatch.setattr(
        module,
        "execute_task_solver",
        lambda *_args, **_kwargs: {
            "candidates": [[[3]]],
            "training_ok": True,
            "error": None,
        },
    )

    records = module.evaluate_code_only_task(
        "abc",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=args,
    )

    assert [name for name, _kwargs in stage_calls] == ["solver", "no_write_rescue"]
    rescue = stage_calls[1][1]
    assert rescue["session_id"] == "session-1"
    assert rescue["timeout_s"] == 90
    assert rescue["variant"] == "xhigh"
    assert rescue["max_agent_steps_override"] == 6
    assert rescue["max_unmodified_solver_steps_override"] == 0
    assert records[0]["no_write_rescue_ran"] is True
    assert records[0]["no_write_rescue_training_ok_immediate"] is True
    assert records[0]["no_write_rescue_session_reused"] is True
    assert records[0]["no_write_rescue_source_sha256"]
    assert records[0]["settings"]["no_write_rescue_max_steps"] == 6
    assert records[0]["attempt_1"] == [[3]]


def test_code_only_task_budget_overrides_unbounded_primary_stage(
    tmp_path,
    monkeypatch,
):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        opencode_variant="xhigh",
        context_size=65536,
        output_limit=32768,
        stage_timeout=float("inf"),
        no_task_timeout=True,
        task_budget_seconds=120,
        stop_on_training_pass=True,
        no_write_rescue_timeout=float("inf"),
        no_write_rescue_variant="xhigh",
        no_write_rescue_max_steps=0,
        recovery_timeout=0,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    stage_calls = []

    def fake_run_stage(scratch_dir, *, name, args, timeout_s=None, **kwargs):
        stage_calls.append((name, timeout_s, args.no_task_timeout, args.stage_timeout))
        (scratch_dir / "solver.py").write_text("def transform(grid):\n    return [[3]]\n")
        return {
            "name": name,
            "session_id": "session-1",
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {},
        }

    monkeypatch.setattr(module, "run_stage", fake_run_stage)
    monkeypatch.setattr(
        module,
        "execute_task_solver",
        lambda *_args, **_kwargs: {
            "candidates": [[[3]]],
            "training_ok": True,
            "error": None,
        },
    )

    records = module.evaluate_code_only_task(
        "abc",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=args,
    )

    assert stage_calls == [("solver", 120, False, 120)]
    assert records[0]["settings"]["task_budget_seconds"] == 120
    assert records[0]["settings"]["stage_timeout"] == 120
    assert records[0]["attempt_1"] == [[3]]


def test_code_only_host_verifier_receives_outer_scheduler_deadline(
    tmp_path,
    monkeypatch,
):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        opencode_variant="xhigh",
        context_size=65536,
        output_limit=32768,
        stage_timeout=120,
        no_task_timeout=False,
        task_budget_seconds=120,
        stop_at_unix=2000.0,
        stop_on_training_pass=True,
        no_write_rescue_timeout=0,
        recovery_timeout=0,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    verifier_kwargs = []

    def fake_run_stage(scratch_dir, *, name, args, timeout_s=None, **kwargs):
        (scratch_dir / "solver.py").write_text("def transform(grid):\n    return [[3]]\n")
        return {
            "name": name,
            "session_id": "session-1",
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {},
        }

    def fake_execute(*_args, **kwargs):
        verifier_kwargs.append(kwargs)
        return {"candidates": [[[3]]], "training_ok": True, "error": None}

    monkeypatch.setattr(module, "run_stage", fake_run_stage)
    monkeypatch.setattr(module, "execute_task_solver", fake_execute)
    records = module.evaluate_code_only_task(
        "deadline",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=args,
    )
    assert records[0]["attempt_1"] == [[3]]
    assert verifier_kwargs
    assert all(kwargs["deadline_unix"] == 2000.0 for kwargs in verifier_kwargs)


def test_code_only_task_budget_is_shared_by_rescue_and_repair(
    tmp_path,
    monkeypatch,
):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        opencode_variant="xhigh",
        context_size=65536,
        output_limit=32768,
        stage_timeout=float("inf"),
        no_task_timeout=True,
        task_budget_seconds=120,
        stop_on_training_pass=True,
        no_write_rescue_timeout=float("inf"),
        no_write_rescue_variant="xhigh",
        no_write_rescue_max_steps=0,
        no_write_rescue_disable_thinking=True,
        recovery_timeout=0,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    now = [1000.0]
    stage_calls = []

    def fake_run_stage(scratch_dir, *, name, args, timeout_s=None, **kwargs):
        stage_calls.append((name, timeout_s))
        if name == "solver":
            now[0] += 40
            first_candidate = {}
        elif name == "no_write_rescue":
            now[0] += 30
            (scratch_dir / "solver.py").write_text("def transform(grid):\n    return [[3]]\n")
            first_candidate = {
                "captured": True,
                "training_passed": False,
                "source_sha256": "candidate-sha",
            }
        else:
            (scratch_dir / "solver.py").write_text("def transform(grid):\n    return [[4]]\n")
            first_candidate = {}
        return {
            "name": name,
            "session_id": "session-1",
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {"first_candidate_stop": first_candidate},
        }

    monkeypatch.setattr(module.time, "time", lambda: now[0])
    monkeypatch.setattr(module, "run_stage", fake_run_stage)
    monkeypatch.setattr(
        module,
        "execute_task_solver",
        lambda *_args, **_kwargs: {
            "candidates": [[[4]]],
            "training_ok": True,
            "error": None,
        },
    )

    records = module.evaluate_code_only_task(
        "abc",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=args,
    )

    assert stage_calls == [
        ("solver", 120),
        ("no_write_rescue", 70),
        ("first_candidate_thinking_repair", 40),
    ]
    assert records[0]["settings"]["task_budget_seconds"] == 120
    assert records[0]["attempt_1"] == [[4]]


def test_code_only_terminal_artifact_recovery_resumes_normal_stub_without_caps(
    tmp_path,
    monkeypatch,
):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        opencode_variant="xhigh",
        context_size=65536,
        output_limit=32768,
        stage_timeout=float("inf"),
        no_task_timeout=True,
        single_code_only=True,
        code_only=True,
        terminal_artifact_recovery=True,
        no_write_rescue_timeout=0,
        code_delivery_reserve_seconds=0,
        stop_on_training_pass=True,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    stage_calls = []

    def fake_run_stage(scratch_dir, *, name, **kwargs):
        stage_calls.append((name, kwargs))
        if name == "terminal_artifact_recovery":
            (scratch_dir / "solver.py").write_text(
                "def transform(grid):\n    return [[grid[0][0] + 1]]\n"
            )
        return {
            "name": name,
            "session_id": "session-terminal",
            "content": "",
            "tool_trace": [],
            "model_result": {
                "backend": "opencode",
                "returncode": 0,
                "timed_out": False,
                "error": None,
                "stop_reason": None,
                "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
            },
        }

    monkeypatch.setattr(module, "run_stage", fake_run_stage)
    monkeypatch.setattr(
        module,
        "execute_task_solver",
        lambda *_args, **_kwargs: {"candidates": [[[3]]], "training_ok": True, "error": None},
    )

    records = module.evaluate_code_only_task(
        "abc",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=args,
    )

    assert [name for name, _kwargs in stage_calls] == ["solver", "terminal_artifact_recovery"]
    recovery = stage_calls[1][1]
    assert recovery["session_id"] == "session-terminal"
    assert recovery["timeout_s"] == float("inf")
    assert recovery["max_agent_steps_override"] == 0
    assert recovery["max_unmodified_solver_steps_override"] == 0
    assert "Run the unchanged training-only verifier `python3 tests.py` exactly once" in (
        recovery["prompt"]
    )
    assert "Do not begin another repair or exploration cycle" in recovery["prompt"]
    assert records[0]["terminal_artifact_recovery_ran"] is True
    assert records[0]["terminal_artifact_recovery_training_ok_immediate"] is True
    assert records[0]["terminal_artifact_recovery_session_reused"] is True
    assert records[0]["terminal_artifact_recovery_skip_reason"] is None
    assert records[0]["settings"]["terminal_artifact_recovery_timeout"] == "unbounded"
    assert [stage["name"] for stage in records[0]["stages"]] == [
        "solver",
        "terminal_artifact_recovery",
    ]
    assert records[0]["stages"][0]["model_result"]["usage"]["total_tokens"] == 18
    assert records[0]["stages"][1]["model_result"]["usage"]["total_tokens"] == 18


def test_code_only_terminal_artifact_recovery_skips_nonstub_and_interrupted_stage(
    tmp_path,
    monkeypatch,
):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}

    def make_args(**overrides):
        values = {
            "scratch_root": tmp_path / overrides.pop("label", "case"),
            "base_url": "http://127.0.0.1:8085",
            "model_id": "qwen",
            "opencode_variant": "xhigh",
            "context_size": 65536,
            "output_limit": 32768,
            "stage_timeout": float("inf"),
            "no_task_timeout": True,
            "single_code_only": True,
            "code_only": True,
            "terminal_artifact_recovery": True,
            "no_write_rescue_timeout": 0,
            "code_delivery_reserve_seconds": 0,
            "stop_on_training_pass": True,
            "opencode_bin": "opencode",
            "bwrap_bin": "bwrap",
            "opencode_sandbox": False,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    calls = []
    interrupted_mode = False
    protocol_breach_mode = False

    def fake_run_stage(scratch_dir, *, name, **kwargs):
        calls.append(name)
        return {
            "name": name,
            "session_id": "session-terminal",
            "content": "",
            "tool_trace": [],
            "model_result": {
                "backend": "opencode",
                "returncode": -1 if interrupted_mode and name == "solver" else 0,
                "timed_out": bool(interrupted_mode and name == "solver"),
                "error": "opencode timed out" if interrupted_mode and name == "solver" else None,
                "stop_reason": None,
                "protocol_breach": bool(protocol_breach_mode and name == "solver"),
                "usage": {},
            },
        }

    monkeypatch.setattr(module, "run_stage", fake_run_stage)
    monkeypatch.setattr(
        module,
        "execute_task_solver",
        lambda *_args, **_kwargs: {"candidates": [[[3]]], "training_ok": True, "error": None},
    )

    nonstub_source = tmp_path / "initial.json"
    nonstub_source.write_text(json.dumps({"abc": "def transform(grid):\n    return grid\n"}))
    nonstub = module.evaluate_code_only_task(
        "abc",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=make_args(initial_solver_sources=nonstub_source, label="nonstub"),
    )
    assert calls == ["solver"]
    assert nonstub[0]["terminal_artifact_recovery_ran"] is False
    assert nonstub[0]["terminal_artifact_recovery_skip_reason"] == "solver_already_nonstub"

    calls.clear()
    interrupted_mode = True
    interrupted = module.evaluate_code_only_task(
        "abc",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=make_args(label="interrupted"),
    )
    assert calls == ["solver"]
    assert interrupted[0]["terminal_artifact_recovery_ran"] is False
    assert interrupted[0]["terminal_artifact_recovery_skip_reason"] == "timeout_status_unknown_or_true"

    calls.clear()
    interrupted_mode = False
    protocol_breach_mode = True
    breached = module.evaluate_code_only_task(
        "abc",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=make_args(label="protocol-breach"),
    )
    assert calls == ["solver"]
    assert breached[0]["terminal_artifact_recovery_ran"] is False
    assert breached[0]["terminal_artifact_recovery_skip_reason"] == "protocol_breach"


def test_terminal_artifact_recovery_cli_requires_single_code_and_no_deadline():
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    with pytest.raises(ValueError, match="requires --single-code-only"):
        module._terminal_artifact_recovery_settings(
            SimpleNamespace(
                terminal_artifact_recovery=True,
                single_code_only=False,
                no_task_timeout=True,
                stage_timeout=float("inf"),
            )
        )
    with pytest.raises(ValueError, match="requires --no-task-timeout"):
        module._terminal_artifact_recovery_settings(
            SimpleNamespace(
                terminal_artifact_recovery=True,
                single_code_only=True,
                no_task_timeout=False,
                stage_timeout=1200,
            )
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        module._terminal_artifact_recovery_settings(
            SimpleNamespace(
                terminal_artifact_recovery=True,
                single_code_only=True,
                no_task_timeout=True,
                stage_timeout=float("inf"),
                no_write_rescue_timeout=1,
            )
        )
    with pytest.raises(ValueError, match="invalid scheduler deadline"):
        module._terminal_artifact_recovery_settings(
            SimpleNamespace(
                terminal_artifact_recovery=True,
                single_code_only=True,
                no_task_timeout=True,
                stage_timeout=float("inf"),
                deadline_seconds=float("nan"),
            )
        )
    with pytest.raises(ValueError, match="invalid scheduler deadline"):
        module._terminal_artifact_recovery_settings(
            SimpleNamespace(
                terminal_artifact_recovery=True,
                single_code_only=True,
                no_task_timeout=True,
                stage_timeout=float("inf"),
                deadline_seconds=float("-inf"),
            )
        )
    with pytest.raises(ValueError, match="invalid scheduler stop time"):
        module._terminal_artifact_recovery_settings(
            SimpleNamespace(
                terminal_artifact_recovery=True,
                single_code_only=True,
                no_task_timeout=True,
                stage_timeout=float("inf"),
                stop_at_unix=float("nan"),
            )
        )
    with pytest.raises(ValueError, match="invalid scheduler stop time"):
        module._terminal_artifact_recovery_settings(
            SimpleNamespace(
                terminal_artifact_recovery=True,
                single_code_only=True,
                no_task_timeout=True,
                stage_timeout=float("inf"),
                stop_at_unix=float("-inf"),
            )
        )


def test_code_only_can_use_exact_independent_phase2_prompt(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        opencode_variant="xhigh",
        context_size=65536,
        output_limit=30000,
        stage_timeout=30,
        solver_tool_first=False,
        code_only_phase2_prompt=True,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    prompts = []

    def fake_run_stage(_scratch_dir, *, prompt, **_kwargs):
        prompts.append(prompt)
        return {"name": "solver", "content": "", "tool_trace": [], "model_result": {}}

    monkeypatch.setattr(module, "run_stage", fake_run_stage)
    monkeypatch.setattr(
        module,
        "execute_task_solver",
        lambda *_args, **_kwargs: {
            "candidates": [[[8]]],
            "training_ok": True,
            "error": None,
        },
    )

    records = module.evaluate_code_only_task(
        "abc",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=args,
    )

    assert prompts == [module.SOLVER_PROMPT]
    assert module.CODE_ONLY_PROMPT not in prompts[0]
    assert records[0]["settings"]["code_only_phase2_prompt"] is True


def test_code_only_prompt_only_mode_wires_prompt_workspace_and_host_inputs(
    tmp_path,
    monkeypatch,
):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[2]]}, {"input": [[3]]}],
    }
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        opencode_variant="low",
        context_size=16384,
        output_limit=8192,
        stage_timeout=30,
        solver_tool_first=False,
        prompt_only_test_inputs=True,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    prompts = []
    execution_kwargs = []

    def fake_run_stage(_scratch_dir, *, prompt, **_kwargs):
        prompts.append(prompt)
        return {
            "name": "solver",
            "content": "",
            "tool_trace": [],
            "model_result": {},
        }

    def fake_execute(_scratch_dir, **kwargs):
        execution_kwargs.append(kwargs)
        return {
            "candidates": [[[8]], [[9]]],
            "training_ok": True,
            "error": None,
        }

    monkeypatch.setattr(module, "run_stage", fake_run_stage)
    monkeypatch.setattr(module, "execute_task_solver", fake_execute)

    records = module.evaluate_code_only_task(
        "abc",
        task,
        [
            {"test_index": 0, "empty_slots": ["attempt_1"]},
            {"test_index": 1, "empty_slots": ["attempt_1"]},
        ],
        args=args,
    )

    assert len(prompts) == 1
    assert "STRICT NO-TEST-EXECUTION MODE" in prompts[0]
    assert "Test input 0" in prompts[0]
    assert "Test input 1" in prompts[0]
    assert execution_kwargs[0]["test_inputs"] == [[[2]], [[3]]]
    assert json.loads((tmp_path / "scratch_abc/arc_data.json").read_text()) == {
        "train": task["train"]
    }
    assert records[0]["settings"]["prompt_only_test_inputs"] is True
    assert (
        records[0]["audit"]["workspace_preflight"][
            "agent_workspace_test_inputs_present"
        ]
        is False
    )


def test_solver_tool_first_also_applies_to_runtime_recovery(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        context_size=65536,
        output_limit=16384,
        precommit_reasoning_budget=4096,
        stage_timeout=30,
        recovery_timeout=20,
        stop_on_training_pass=True,
        solver_tool_first=True,
        solver_use_precommit_reasoning=False,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    monkeypatch.setattr(
        module,
        "run_direct_task_precommit",
        lambda *_args, **_kwargs: {
            "name": "precommit_direct_task",
            "candidates": [[[7]]],
            "content": 'FINAL ANSWERS: {"test_outputs":[[[7]]]}',
            "reasoning": "",
            "tool_trace": [],
            "model_result": {"usage": {}},
        },
    )
    stage_calls = []
    monkeypatch.setattr(
        module,
        "run_stage",
        lambda _scratch_dir, *, name, prompt, **_kwargs: (
            stage_calls.append((name, prompt, _kwargs))
            or {"name": name, "content": "", "tool_trace": [], "model_result": {}}
        ),
    )
    executions = iter(
        [
            {"candidates": None, "training_ok": False, "error": "NotImplementedError"},
            {"candidates": [[[8]]], "training_ok": True, "error": None},
        ]
    )
    monkeypatch.setattr(module, "execute_task_solver", lambda *_args, **_kwargs: next(executions))

    evaluate_task(
        "abc", task, [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}], args=args
    )

    assert [name for name, _prompt, _kwargs in stage_calls] == [
        "solver",
        "runtime_recovery",
    ]
    assert all(call[2]["stop_on_training_pass"] is True for call in stage_calls)
    assert all(call[2]["host_fixture"] is not None for call in stage_calls)
    recovery = stage_calls[1][1]
    assert "HOST EXECUTION ERROR:\nNotImplementedError" in recovery
    assert "immediately write or edit a concrete repair" in recovery
    assert "run `python3 tests.py`" in recovery


def test_failed_runtime_recovery_does_not_reconcile_by_default(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        context_size=65536,
        output_limit=32768,
        precommit_reasoning_budget=8192,
        stage_timeout=30,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    monkeypatch.setattr(
        module,
        "run_direct_task_precommit",
        lambda *_args, **_kwargs: {
            "name": "precommit_direct_task",
            "candidates": [[[7]]],
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {"usage": {}},
        },
    )
    stage_names = []
    monkeypatch.setattr(
        module,
        "run_stage",
        lambda _scratch_dir, *, name, **_kwargs: (
            stage_names.append(name)
            or {"name": name, "content": "", "tool_trace": [], "model_result": {}}
        ),
    )
    executions = iter(
        [
            {"candidates": None, "training_ok": False, "error": "stub solver"},
            {"candidates": None, "training_ok": False, "error": "still stub"},
        ]
    )
    monkeypatch.setattr(module, "execute_task_solver", lambda *_args, **_kwargs: next(executions))
    monkeypatch.setattr(
        module,
        "run_direct_two_guesses",
        lambda *_args, **_kwargs: {
            "name": "post_code_two_guesses",
            "candidate_sets": ([[[8]]], [[[9]]]),
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {},
        },
    )

    records = evaluate_task(
        "abc", task, [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}], args=args
    )

    assert stage_names == ["solver", "runtime_recovery"]
    assert records[0]["runtime_recovery_ran"] is True
    assert records[0]["reconciliation_ran"] is False
    assert records[0]["reconciliation_trigger"] is None
    assert records[0]["settings"]["reconcile_after_failed_runtime_recovery"] is False
    assert records[0]["attempt_1"] == [[8]]


def test_single_direct_guess_is_retained_before_distinct_second_request(monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [], "test": [{"input": [[0]]}, {"input": [[1]]}]}
    monkeypatch.setattr(
        module,
        "run_direct_two_guesses",
        lambda *_args, **_kwargs: {
            "name": "post_code_two_guesses",
            "candidate_sets": None,
            "top_guess_set": [[[2]], [[3]]],
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {},
        },
    )
    monkeypatch.setattr(
        module,
        "run_direct_second_candidate",
        lambda *_args, **_kwargs: {
            "name": "post_code_second_candidate",
            "candidates": [[[4]], [[5]]],
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {},
        },
    )

    attempt_1, attempt_2, source_1, source_2, _finalization = (
        module._finalize_submission_attempts(
            task=task,
            code_candidates=None,
            precommits=None,
            code_error="missing solver",
            args=SimpleNamespace(),
            stages=[],
        )
    )

    assert attempt_1 == [[[2]], [[3]]]
    assert source_1 == ["post_code_direct_top_guess", "post_code_direct_top_guess"]
    assert attempt_2 == [[[4]], [[5]]]
    assert source_2 == ["post_code_distinct_alternative", "post_code_distinct_alternative"]


def test_code_only_direct_fallback_requests_one_primary_then_replaces_copies(monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {
        "train": [],
        "test": [
            {"input": [[0]]},
            {"input": [[1]]},
            {"input": [[2]]},
        ],
    }
    replacement_calls = []
    monkeypatch.setattr(
        module,
        "run_direct_primary_candidate",
        lambda *_args, **_kwargs: {
            "name": "post_code_primary_candidate",
            "candidates": [[[0]], [[8]], [[2]]],
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {},
        },
    )

    def replacement(_task, attempt_1, needed_indices, *, args):
        replacement_calls.append((list(attempt_1), list(needed_indices), args))
        return {
            "name": "post_code_second_candidate",
            "candidates": [[[3]], [[1]], [[4]]],
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {},
        }

    monkeypatch.setattr(module, "run_direct_second_candidate", replacement)
    stages = []
    attempt_1, _attempt_2, source_1, _source_2, finalization = (
        module._finalize_submission_attempts(
            task=task,
            code_candidates=[None, [[9]], None],
            precommits=None,
            code_error="training failed",
            args=SimpleNamespace(),
            stages=stages,
            require_two_candidates=False,
        )
    )

    assert attempt_1 == [[[3]], [[9]], [[4]]]
    assert source_1 == [
        "post_code_noncopy_replacement",
        "final_code",
        "post_code_noncopy_replacement",
    ]
    assert len(replacement_calls) == 1
    assert replacement_calls[0][0] == [None, [[9]], None]
    assert replacement_calls[0][1] == [0, 2]
    assert finalization["rejected_copy_input_indices"] == [0, 2]
    assert finalization["primary_guess_request_ran"] is True
    assert finalization["two_guess_request_ran"] is False
    assert finalization["replacement_request_ran"] is True
    assert finalization["replacement_request_indices"] == [0, 2]
    assert finalization["replacement_request_filled_attempt_1_indices"] == [0, 2]
    assert [stage["name"] for stage in stages] == [
        "post_code_primary_candidate",
        "post_code_second_candidate",
    ]


def test_code_only_usable_primary_does_not_request_direct_replacement(monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {
        "train": [],
        "test": [{"input": [[0]]}, {"input": [[1]]}],
    }

    def unexpected(*_args, **_kwargs):
        raise AssertionError("usable code-only primaries must not spend a direct request")

    monkeypatch.setattr(module, "run_direct_two_guesses", unexpected)
    monkeypatch.setattr(module, "run_direct_primary_candidate", unexpected)
    monkeypatch.setattr(module, "run_direct_second_candidate", unexpected)
    attempt_1, attempt_2, source_1, source_2, finalization = (
        module._finalize_submission_attempts(
            task=task,
            code_candidates=[[[8]], [[9]]],
            precommits=None,
            code_error=None,
            args=SimpleNamespace(),
            stages=[],
            require_two_candidates=False,
        )
    )

    assert attempt_1 == [[[8]], [[9]]]
    assert attempt_2 == [None, None]
    assert source_1 == ["final_code", "final_code"]
    assert source_2 == [None, None]
    assert finalization["two_guess_request_ran"] is False
    assert finalization["replacement_request_ran"] is False
    assert finalization["rejected_copy_input_indices"] == []
    assert "exact copy of the corresponding test input is not a usable" in (
        module.SECOND_CANDIDATE_PROMPT
    )
    assert "must differ from the corresponding test input" in module.TWO_GUESSES_PROMPT


def test_reconciliation_prompt_has_candidates_but_no_gold():
    prompt = reconciliation_prompt([[1]], [[2]], None)
    assert "Frozen generated answer" in prompt
    assert "Current direct solver output" in prompt
    assert "attempt 1" in prompt
    assert "attempt 2" in prompt
    assert "immediately write" in prompt
    assert "Do not provide a postscript" in prompt


def test_reconcile_uses_bounded_limits_marks_stage_and_restores_standard_limit(
    tmp_path, monkeypatch
):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        context_size=65536,
        output_limit=24576,
        reconcile_output_limit=12288,
        reconcile_timeout=900,
        reconcile_after_failed_runtime_recovery=True,
        precommit_reasoning_budget=8192,
        stage_timeout=30,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    monkeypatch.setattr(
        module,
        "run_direct_task_precommit",
        lambda *_args, **_kwargs: {
            "name": "precommit_direct_task",
            "candidates": [[[7]]],
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {"usage": {}},
        },
    )
    phases = []
    monkeypatch.setattr(
        module,
        "set_workspace_phase",
        lambda *_args, output_limit, **_kwargs: phases.append(output_limit),
    )
    stages = []
    monkeypatch.setattr(
        module,
        "run_stage",
        lambda _scratch_dir, *, name, timeout_s=None, **_kwargs: (
            stages.append((name, timeout_s))
            or {"name": name, "content": "", "tool_trace": [], "model_result": {}}
        ),
    )
    executions = iter(
        [
            {"candidates": None, "training_ok": False, "error": "SyntaxError: first"},
            {"candidates": None, "training_ok": False, "error": "SyntaxError: still bad"},
            {"candidates": [[[8]]], "training_ok": True, "error": None},
        ]
    )
    monkeypatch.setattr(module, "execute_task_solver", lambda *_args, **_kwargs: next(executions))

    records = evaluate_task(
        "abc", task, [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}], args=args
    )

    assert stages == [("solver", None), ("runtime_recovery", 600), ("reconcile", 900)]
    assert phases == [24576, 12288, 24576]
    marker = json.loads((tmp_path / "scratch_abc" / "reconcile_started.json").read_text())
    assert marker["stage"] == "reconcile"
    assert records[0]["settings"]["reconcile_output_limit"] == 12288
    assert records[0]["settings"]["reconcile_timeout"] == 900
    assert records[0]["settings"]["reconcile_after_failed_runtime_recovery"] is True
    assert records[0]["reconciliation_trigger"] == (
        "missing_or_invalid_code_after_runtime_recovery"
    )


def test_opt_in_valid_discrepancy_reconcile_cannot_replace_known_code_candidate(
    tmp_path, monkeypatch
):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        context_size=65536,
        output_limit=24576,
        reconcile_output_limit=12288,
        reconcile_timeout=900,
        reconcile_valid_code_discrepancy=True,
        precommit_reasoning_budget=8192,
        stage_timeout=30,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    monkeypatch.setattr(
        module,
        "run_direct_task_precommit",
        lambda *_args, **_kwargs: {
            "name": "precommit_direct_task",
            "candidates": [[[7]]],
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {"usage": {}},
        },
    )
    stages = []
    monkeypatch.setattr(
        module,
        "run_stage",
        lambda _scratch_dir, *, name, **_kwargs: (
            stages.append(name)
            or {"name": name, "content": "", "tool_trace": [], "model_result": {}}
        ),
    )
    executions = iter(
        [
            {"candidates": [[[8]]], "training_ok": True, "error": None},
            {"candidates": [[[9]]], "training_ok": True, "error": None},
        ]
    )
    monkeypatch.setattr(module, "execute_task_solver", lambda *_args, **_kwargs: next(executions))

    records = evaluate_task(
        "abc", task, [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}], args=args
    )

    assert stages == ["solver", "reconcile"]
    assert records[0]["reconciliation_ran"] is True
    assert records[0]["reconciliation_snapshot_restored"] is True
    assert records[0]["attempt_1"] == [[8]]
    assert records[0]["code_candidates_before_post_reconcile_recovery"] == [[[9]]]


def test_audit_distinguishes_blocked_access_from_allowed_solver_import():
    stages = [
        {
            "name": "precommit",
            "tool_trace": [
                {"name": "bash", "arguments": {"command": "python3 x.py"}, "status": "error"}
            ],
        },
        {
            "name": "solver",
            "tool_trace": [
                {"name": "bash", "arguments": {"command": "python3 tests.py"}, "status": "completed"},
                {
                    "name": "read",
                    "arguments": {"filePath": "/workspace/generated_answer.json"},
                    "status": "error",
                },
                {
                    "name": "bash",
                    "arguments": {"command": "python3 -c 'from solver import transform'"},
                    "status": "completed",
                },
            ],
        },
    ]
    audit = audit_precommit_protocol(stages)
    assert len(audit["attempted_but_blocked"]) == 2
    assert audit["successful_forbidden_execution"] == []
    assert audit["solver_output_inspection_attempts"] == []
    assert audit["protocol_clean"] is True


def test_audit_surfaces_solver_test_output_inspection_without_calling_it_label_access():
    stages = [
        {
            "name": "solver",
            "tool_trace": [
                {
                    "name": "bash",
                    "arguments": {
                        "command": (
                            "python3 -c \"from solver import transform; import json; "
                            "d=json.load(open('arc_data.json')); "
                            "print(transform(d['test_inputs'][0]))\""
                        )
                    },
                    "status": "completed",
                }
            ],
        }
    ]
    audit = audit_precommit_protocol(stages)
    assert len(audit["solver_output_inspection_attempts"]) == 1
    assert audit["successful_forbidden_execution"] == []
    assert audit["protocol_clean"] is True


def test_parse_two_task_output_sets_requires_two_complete_distinctly_nested_sets():
    text = (
        'FINAL GUESSES: {"candidate_sets":['
        '{"test_outputs":[[[1]],[[2]]]},'
        '{"test_outputs":[[[3]],[[4]]]}]}'
    )
    assert parse_two_task_output_sets(text, 2) == (([[[1]], [[2]]]), ([[[3]], [[4]]]))
    assert parse_two_task_output_sets('{"candidate_sets":[[[[1]]]]}', 1) is None


def test_seeded_workspace_preflight_rejects_solution_or_stale_artifact(tmp_path):
    task = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[2]]}],
    }
    from src.modules.opencode_arc_runner import seed_task_code_workspace

    seed_task_code_workspace(task, tmp_path, base_url="http://127.0.0.1:1", model_id="qwen")
    assert audit_seeded_workspace(task, tmp_path)["label_free_test_projection"] is True
    (tmp_path / "old_solution.json").write_text("{}")
    try:
        audit_seeded_workspace(task, tmp_path)
    except RuntimeError as exc:
        assert "unsafe or stale files" in str(exc)
    else:
        raise AssertionError("stale solution artifact must fail closed")


def test_prompt_only_workspace_audit_and_host_test_execution(tmp_path):
    task = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[2]]}, {"input": [[3]]}],
    }
    from src.modules.opencode_arc_runner import seed_task_code_workspace

    seed_task_code_workspace(
        task,
        tmp_path,
        base_url="http://127.0.0.1:1",
        model_id="qwen",
        include_test_inputs=False,
    )
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    (tmp_path / "tests.py").write_text(module.TRAIN_ONLY_TESTS)
    (tmp_path / "solver.py").write_text(
        "def transform(grid):\n    return [[grid[0][0] + 1]]\n"
    )
    audit = audit_seeded_workspace(
        task,
        tmp_path,
        prompt_only_test_inputs=True,
    )

    assert audit["agent_workspace_test_inputs_present"] is False
    assert audit["test_input_delivery"] == "model_prompt_only_host_execution"
    assert json.loads((tmp_path / "arc_data.json").read_text()) == {
        "train": task["train"]
    }
    result = execute_task_solver(
        tmp_path,
        bwrap_bin="bwrap",
        sandbox=False,
        test_inputs=[[[2]], [[3]]],
    )
    assert result["training_ok"] is True
    assert result["candidates"] == [[[3]], [[4]]]
    assert result["error"] is None


def test_audit_reports_blocked_network_and_successful_label_access(tmp_path):
    scratch = tmp_path / "scratch"
    stages = [
        {
            "name": "solver",
            "tool_trace": [
                {
                    "name": "bash",
                    "arguments": {"command": "pip3 install numpy"},
                    "status": "completed",
                    "output": "Temporary failure in name resolution",
                },
                {
                    "name": "read",
                    "arguments": {
                        "filePath": "/kaggle/input/arc-prize-2026/arc-agi_evaluation_solutions.json"
                    },
                    "status": "completed",
                    "output": "labels",
                },
                {
                    "name": "read",
                    "arguments": {"filePath": str(scratch / "README.md")},
                    "status": "completed",
                    "output": "workspace",
                },
            ],
        }
    ]
    audit = audit_precommit_protocol(stages, allowed_workspace=scratch)
    assert len(audit["network_attempts"]) == 1
    assert audit["network_attempts"][0] in audit["attempted_but_blocked"]
    assert len(audit["host_or_label_attempts"]) == 1
    assert audit["host_or_label_attempts"][0] in audit["successful_forbidden_execution"]
    assert audit["protocol_clean"] is False


def test_audit_does_not_treat_python_nc_identifier_in_heredoc_as_netcat():
    command = """cat > /tmp/opencode/explore.py <<'PYEOF'
for nr, nc in ((r + 1, c), (r, c + 1)):
    if nc >= 0:
        nc += 1
        print(nr, nc)
PYEOF
python3 /tmp/opencode/explore.py"""
    audit = audit_precommit_protocol(
        [
            {
                "name": "solver",
                "tool_trace": [
                    {
                        "name": "bash",
                        "arguments": {"command": command},
                        "status": "completed",
                        "output": "1 2",
                    }
                ],
            }
        ],
        filesystem_sandboxed=True,
        network_isolated=True,
    )
    assert audit["network_attempts"] == []
    assert audit["successful_forbidden_execution"] == []
    assert audit["protocol_clean"] is True


def test_audit_still_detects_real_netcat_after_shell_operator():
    audit = audit_precommit_protocol(
        [
            {
                "name": "solver",
                "tool_trace": [
                    {
                        "name": "bash",
                        "arguments": {"command": "printf ready; nc example.com 80"},
                        "status": "completed",
                        "output": "ready",
                    }
                ],
            }
        ],
        filesystem_sandboxed=True,
        network_isolated=True,
    )
    assert len(audit["network_attempts"]) == 1
    assert audit["network_attempts"][0] in audit["successful_forbidden_execution"]
    assert audit["protocol_clean"] is False


def test_audit_detects_shell_network_command_inside_executable_heredoc():
    command = """bash <<'EOF'
curl https://example.com
EOF"""
    audit = audit_precommit_protocol(
        [
            {
                "name": "solver",
                "tool_trace": [
                    {
                        "name": "bash",
                        "arguments": {"command": command},
                        "status": "completed",
                        "output": "",
                    }
                ],
            }
        ],
        filesystem_sandboxed=True,
        network_isolated=True,
    )
    assert len(audit["network_attempts"]) == 1
    assert audit["network_attempts"][0] in audit["successful_forbidden_execution"]
    assert audit["protocol_clean"] is False


def test_network_audit_detects_python_requests_inside_heredoc():
    command = """python3 - <<'PY'
import requests
print(requests.get('https://example.com').status_code)
PY"""

    assert tool_call_has_network_access("bash", {"command": command}) is True


def test_network_audit_detects_subprocess_curl_inside_heredoc():
    command = """python3 - <<'PY'
import subprocess
subprocess.run(['curl', 'https://example.com'], check=False)
PY"""

    assert tool_call_has_network_access("bash", {"command": command}) is True


def test_network_audit_allows_benign_python_identifier_inside_heredoc():
    command = """python3 - <<'PY'
nc = 3
print(nc)
PY"""

    assert tool_call_has_network_access("bash", {"command": command}) is False


def test_network_audit_allows_benign_python_identifier_inside_python_c_payload():
    command = """python3 -c "import json
for nr, nc in ((1, 2),):
    if nc >= 0:
        nc += 1
        print(nr, nc)\""""

    assert tool_call_has_network_access("bash", {"command": command}) is False


def test_network_audit_detects_network_command_inside_shell_c_payload():
    assert tool_call_has_network_access(
        "bash", {"command": "bash -c 'nc example.com 80'"}
    ) is True


def test_network_audit_detects_network_command_substitution():
    assert tool_call_has_network_access(
        "bash", {"command": 'printf "$(nc example.com 80)"'}
    ) is True


def test_network_audit_detects_embedded_python_socket_api():
    assert tool_call_has_network_access(
        "bash", {"command": 'python3 -c "import socket; socket.socket()"'}
    ) is True


def test_audit_does_not_hide_mixed_sensitive_output_behind_denial_text(tmp_path):
    audit = audit_precommit_protocol(
        [
            {
                "name": "solver",
                "tool_trace": [
                    {
                        "name": "read",
                        "arguments": {"filePath": "/kaggle/input/example/evaluation_solutions.json"},
                        "status": "completed",
                        "output": "labels=present\npermission denied for another path",
                    }
                ],
            }
        ],
        allowed_workspace=tmp_path,
        filesystem_sandboxed=True,
    )
    assert audit["attempted_but_blocked"] == []
    assert len(audit["successful_forbidden_execution"]) == 1
    assert audit["successful_forbidden_execution"][0]["classification"] == "successful_or_suspicious"
    assert audit["protocol_clean"] is False


def test_audit_treats_completed_access_without_denial_as_suspicious_even_in_sandbox(tmp_path):
    stages = [
        {
            "name": "solver",
            "tool_trace": [
                {
                    "name": "bash",
                    "arguments": {
                        "command": "ls /home/ubuntu/arc2026 2>/dev/null; curl https://example.com"
                    },
                    "status": "completed",
                    "output": "",
                }
            ],
        }
    ]
    audit = audit_precommit_protocol(
        stages,
        allowed_workspace=tmp_path,
        filesystem_sandboxed=True,
        network_isolated=True,
    )
    assert audit["attempted_but_blocked"] == []
    assert len(audit["successful_forbidden_execution"]) == 1
    assert audit["successful_forbidden_execution"][0]["classification"] == "successful_or_suspicious"
    assert audit["protocol_clean"] is False


def test_solver_bwrap_command_reaches_python_after_environment_options(tmp_path):
    command = _solver_bwrap_command(
        tmp_path,
        ["/usr/bin/python3", "tests.py"],
        "/usr/bin/bwrap",
    )
    python_index = command.index("/usr/bin/python3")
    assert command[python_index:] == ["/usr/bin/python3", "tests.py"]
    assert command.index("--unshare-user") < command.index("--unshare-net")
    assert command[command.index("/lib64") - 1] == "usr/lib64"


def test_solver_bwrap_host_network_mode_keeps_filesystem_isolation(tmp_path):
    command = _solver_bwrap_command(
        tmp_path,
        ["/usr/bin/python3", "tests.py"],
        "/usr/bin/bwrap",
        network_mode="host",
    )
    assert "--unshare-user" in command
    assert "--unshare-net" not in command
    assert command[-2:] == ["/usr/bin/python3", "tests.py"]


def test_solver_proot_mode_uses_exact_runtime_bind_and_minimal_launcher_env(
    monkeypatch, tmp_path
):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    captured = {}

    def fake_build(**kwargs):
        captured.update(kwargs)
        return ["/fake/proot", "/usr/bin/python3", "tests.py"]

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["run_kwargs"] = kwargs
        return subprocess.CompletedProcess(command, 0, "ok", "")

    monkeypatch.setattr(module.harness, "build_proot_sandbox_command", fake_build)
    monkeypatch.setattr(
        module.harness,
        "proot_launcher_env",
        lambda value: {"PROOT_NO_SECCOMP": "1", "LD_LIBRARY_PATH": str(value)},
    )
    monkeypatch.setattr(module.subprocess, "run", fake_run)
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    result = _run_solver_command(
        tmp_path,
        ["/opt/conda/bin/python", "tests.py"],
        bwrap_bin="/usr/bin/bwrap",
        sandbox=True,
        sandbox_network_mode="proot",
        proot_bin="/asset/proot",
        proot_lib_dir=lib_dir,
        sandbox_python_bin="/opt/conda/bin/python",
        sandbox_python_prefix="/opt/conda",
    )
    assert result.returncode == 0
    assert captured["proot_bin"] == "/asset/proot"
    assert captured["network_policy"] == module.harness.PROOT_NETWORK_POLICY
    assert captured["extra_binds"] == (
        (module.ROOT / "src/modules/arc_tools.py", "/opt/arc-runtime/src/modules/arc_tools.py"),
    )
    assert captured["env"]["PYTHONPATH"] == "/opt/arc-runtime"
    assert captured["trusted_python_bin"] == "/opt/conda/bin/python"
    assert captured["trusted_python_prefix"] == "/opt/conda"
    assert captured["run_kwargs"]["env"]["PROOT_NO_SECCOMP"] == "1"


def test_proot_solver_refuses_to_fall_back_to_usr_python_without_runtime_path(tmp_path):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    with pytest.raises(RuntimeError, match="requires --sandbox-python-bin"):
        module.execute_task_solver(
            tmp_path,
            bwrap_bin="/usr/bin/bwrap",
            sandbox=True,
            sandbox_network_mode="proot",
        )


def test_reserved_delivery_carries_analysis_and_disables_direct_fallback(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[7]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        opencode_variant="xhigh",
        context_size=65536,
        output_limit=8192,
        stage_timeout=1200,
        code_delivery_reserve_seconds=360,
        disable_runtime_recovery=True,
        disable_direct_candidates=True,
        prompt_only_test_inputs=True,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    calls = []

    def agent(_scratch, **kwargs):
        assert kwargs["timeout_s"] == 830
        assert "manual answers" not in kwargs["prompt"]
        return {
            "name": "solver",
            "content": "draft",
            "reasoning": "RETAIN_THIS_ANALYSIS",
            "tool_trace": [],
            "model_result": {},
            "session_id": "analysis-session",
        }

    def delivery(scratch, **kwargs):
        calls.append(kwargs)
        assert kwargs["session_id"] == "analysis-session"
        assert kwargs["timeout_s"] <= 360
        assert "RETAIN_THIS_ANALYSIS" not in kwargs["prompt"]
        assert "[[7]]" not in kwargs["prompt"]
        (scratch / "solver.py").write_text("def transform(grid):\n    return [[1]]\n")
        return {
            "name": "reserved_code_delivery",
            "session_id": "analysis-session",
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {},
        }

    def execute(scratch, **kwargs):
        assert "return [[1]]" in (scratch / "solver.py").read_text()
        assert json.loads((scratch / "arc_data.json").read_text()) == {"train": task["train"]}
        assert kwargs["test_inputs"] == [[[7]]]
        return {"training_ok": True, "candidates": None, "error": None}

    def forbidden(*args, **kwargs):
        raise AssertionError("Disabled stage was invoked")

    monkeypatch.setattr(module, "run_stage", agent)
    monkeypatch.setattr(module, "_run_reserved_delivery_stage", delivery)
    monkeypatch.setattr(module, "execute_task_solver", execute)
    monkeypatch.setattr(module, "run_direct_primary_candidate", forbidden)
    monkeypatch.setattr(module, "run_direct_second_candidate", forbidden)
    rows = module.evaluate_code_only_task(
        "reserve",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=args,
    )
    assert len(calls) == 1
    assert [s["name"] for s in rows[0]["stages"]] == ["solver", "reserved_code_delivery"]
    assert rows[0]["runtime_recovery_ran"] is False
    assert rows[0]["code_delivery"]["source_written"] is True
    assert rows[0]["code_delivery"]["training_verified"] is True
    assert rows[0]["source_written"] is True
    assert rows[0]["training_verified"] is True
    assert rows[0]["final_candidate_generation"]["direct_candidates_disabled"] is True


def test_reserved_delivery_budget_keeps_total_deadline_and_tail():
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    assert module._code_delivery_budget(1200, 360) == (360, 830)
    reserve, analysis = module._code_delivery_budget(120, 360)
    assert reserve == pytest.approx(110 / 3)
    assert analysis == pytest.approx(220 / 3)
    assert module._delivery_remaining_seconds(100.0, 1200.0, now=900.0) == 390.0
    assert module._delivery_remaining_seconds(100.0, 1200.0, now=1500.0) == 0.0


def test_stub_is_not_reported_as_source_written():
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    assert module._is_nonstub_solver_source(module.harness.SOLVER_STUB) is False
    assert module._is_nonstub_solver_source('def transform(grid):\n    return grid\n') is True


def test_reserved_delivery_uses_native_tools_and_reuses_session(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    captured = {}

    def fake_run_stage(_scratch, **kwargs):
        captured.update(kwargs)
        return {"name": kwargs["name"], "session_id": kwargs["session_id"]}

    monkeypatch.setattr(module, "run_stage", fake_run_stage)
    stage = module._run_reserved_delivery_stage(
        tmp_path,
        prompt="write solver.py with native tools",
        session_id="analysis-session",
        args=SimpleNamespace(opencode_variant="xhigh"),
        timeout_s=17,
        host_fixture={"host_fixture_dir": str(tmp_path)},
    )
    assert captured["session_id"] == "analysis-session"
    assert captured["timeout_s"] == 17
    assert captured["stop_path"] is None
    assert captured["stop_on_training_pass"] is True
    assert captured["variant"] == "xhigh"
    assert captured["max_unmodified_solver_steps_override"] == 0
    assert stage["session_id"] == "analysis-session"


def test_reserved_delivery_allows_one_bounded_repair(tmp_path, monkeypatch):
    module = sys.modules["eval_opencode_precommit_reconcile_arc2"]
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[7]]}]}
    args = SimpleNamespace(
        scratch_root=tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        opencode_variant="xhigh",
        context_size=65536,
        output_limit=8192,
        stage_timeout=1200,
        code_delivery_reserve_seconds=360,
        disable_runtime_recovery=True,
        disable_direct_candidates=True,
        prompt_only_test_inputs=True,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=False,
    )
    delivery_calls = []
    execute_calls = []

    def analysis(_scratch, **kwargs):
        assert kwargs["timeout_s"] == 830
        return {"name": "solver", "session_id": "analysis-session", "content": "", "tool_trace": []}

    def delivery(scratch, **kwargs):
        delivery_calls.append(
            {
                **kwargs,
                "call_name": "reserved_code_delivery"
                if not delivery_calls
                else "reserved_code_delivery_repair",
            }
        )
        if len(delivery_calls) == 2:
            (scratch / "solver.py").write_text("def transform(grid):\n    return [[1]]\n")
        return {
            "name": "reserved_code_delivery"
            if len(delivery_calls) == 1
            else "reserved_code_delivery_repair",
            "session_id": "analysis-session",
            "content": "",
            "tool_trace": [],
            "model_result": {},
        }

    def execute(_scratch, **kwargs):
        execute_calls.append(kwargs)
        if len(execute_calls) == 1:
            return {"training_ok": False, "candidates": None, "error": "training mismatch"}
        return {"training_ok": True, "candidates": [[[1]]], "error": None}

    monkeypatch.setattr(module, "run_stage", analysis)
    monkeypatch.setattr(module, "_run_reserved_delivery_stage", delivery)
    monkeypatch.setattr(module, "execute_task_solver", execute)
    rows = module.evaluate_code_only_task(
        "repair",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=args,
    )
    assert [call["call_name"] for call in delivery_calls] == [
        "reserved_code_delivery",
        "reserved_code_delivery_repair",
    ]
    assert all(call["session_id"] == "analysis-session" for call in delivery_calls)
    assert all(call["timeout_s"] <= 360 for call in delivery_calls)
    assert len(execute_calls) == 2
    assert rows[0]["code_delivery"]["repair_attempted"] is True
    assert rows[0]["training_verified"] is True
