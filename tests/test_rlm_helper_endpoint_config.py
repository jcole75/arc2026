import json
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def _evaluator():
    import sys

    sys.path.insert(0, "scripts")
    import eval_opencode_precommit_reconcile_arc2 as evaluator

    return evaluator


def _integration_module():
    path = Path(__file__).with_name("test_arc_rlm_integration.py")
    spec = importlib.util.spec_from_file_location("rlm_integration_fixture_module", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "base_url, expected",
    [
        ("http://127.0.0.1:9001/", "http://127.0.0.1:9001"),
        ("http://localhost:9001", "http://localhost:9001"),
        ("http://[::1]:9001", "http://[::1]:9001"),
        ("http://127.0.0.1:9001/v1", "http://127.0.0.1:9001"),
    ],
)
def test_rlm_helper_identity_accepts_paired_loopback_endpoint(base_url, expected):
    evaluator = _evaluator()
    args = SimpleNamespace(
        rlm_training_context=True,
        rlm_helper_base_url=base_url,
        rlm_helper_model_id="qwen3.5-9b",
    )

    assert evaluator.rlm_helper_identity(args) == {
        "rlm_helper_base_url": expected,
        "rlm_helper_model_id": "qwen3.5-9b",
    }


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"rlm_helper_base_url": "http://127.0.0.1:9001"}, "supplied together"),
        ({"rlm_helper_model_id": "qwen3.5-9b"}, "supplied together"),
        (
            {"rlm_helper_base_url": "http://10.0.0.1:9001", "rlm_helper_model_id": "qwen3.5-9b"},
            "loopback",
        ),
        (
            {"rlm_helper_base_url": "https://127.0.0.1:9001", "rlm_helper_model_id": "qwen3.5-9b"},
            "loopback",
        ),
        (
            {"rlm_helper_base_url": "http://127.0.0.1:9001/arbitrary", "rlm_helper_model_id": "qwen3.5-9b"},
            "loopback",
        ),
        (
            {"rlm_helper_base_url": "http://127.0.0.1:0", "rlm_helper_model_id": "qwen3.5-9b"},
            "loopback",
        ),
        (
            {"rlm_helper_base_url": "http://127.0.0.1:9001", "rlm_helper_model_id": "qwen3.5-9b"},
            "RLM",
        ),
    ],
)
def test_rlm_helper_identity_fails_closed(overrides, message):
    evaluator = _evaluator()
    values = {
        "rlm_training_context": True,
        "rlm_helper_base_url": None,
        "rlm_helper_model_id": None,
    }
    values.update(overrides)
    if "RLM" in message:
        values["rlm_training_context"] = False

    with pytest.raises(ValueError, match=message):
        evaluator.rlm_helper_identity(SimpleNamespace(**values))


@pytest.mark.parametrize(
    "raw, expected",
    [("90", 90.0), ("180.5", 180.5), ("none", None), ("uncapped", None)],
)
def test_rlm_helper_wall_seconds_parser(raw, expected):
    evaluator = _evaluator()
    assert evaluator.parse_rlm_helper_wall_seconds(raw) == expected


@pytest.mark.parametrize("raw", ["0", "-1", "nan", "+inf", "garbage"])
def test_rlm_helper_wall_seconds_parser_rejects_invalid(raw):
    evaluator = _evaluator()
    with pytest.raises(Exception, match="positive number or none"):
        evaluator.parse_rlm_helper_wall_seconds(raw)


@pytest.mark.parametrize(
    "raw, expected",
    [("8192", 8192), (32768, 32768), (None, 8192)],
)
def test_rlm_helper_max_tokens_parser(raw, expected):
    evaluator = _evaluator()
    assert evaluator.parse_rlm_helper_max_tokens(raw) == expected


@pytest.mark.parametrize("raw", ["0", "-1", "32769", "1.5", "garbage", True])
def test_rlm_helper_max_tokens_parser_rejects_invalid(raw):
    evaluator = _evaluator()
    with pytest.raises(Exception, match="integer from 1 through 32768"):
        evaluator.parse_rlm_helper_max_tokens(raw)


def test_helper_identity_is_part_of_fallback_resume_manifest():
    import sys

    sys.path.insert(0, "scripts")
    import eval_opencode_precommit_reconcile_arc2 as evaluator
    import run_nvarc_opencode_fallback as fallback

    class Args(SimpleNamespace):
        def __getattr__(self, name):
            return None

    args = Args(
        rlm_training_context=True,
        rlm_helper_base_url="http://127.0.0.1:9001/",
        rlm_helper_model_id="qwen3.5-9b",
        rlm_helper_wall_seconds=180.0,
        rlm_helper_max_tokens=32768,
        model_id="qwen3.8-27b",
        opencode_variant="xhigh",
        airv_mode="single",
        context_size=65536,
        output_limit=32768,
        stage_timeout=1200,
        recovery_timeout=600,
        final_candidate_timeout=600,
        direct_output_limit=16384,
        direct_candidate_output_limit=24576,
        final_candidate_reasoning_budget=8192,
        precommit_unrestricted_reasoning=False,
        precommit_format_repair=True,
        solver_tool_first=False,
        solver_use_precommit_reasoning=False,
        opencode_sandbox=True,
        sandbox_network_mode="isolated",
        proot_allow_bash=False,
        adaptive_first_variant="medium",
        adaptive_second_variant="xhigh",
        adaptive_first_stage_timeout=900,
        adaptive_second_stage_timeout=900,
        adaptive_first_max_agent_steps=12,
        adaptive_second_max_agent_steps=0,
        adaptive_first_reasoning_budget=4096,
        adaptive_second_min_remaining_seconds=60,
        no_task_timeout=False,
        max_agent_steps=0,
        max_unmodified_solver_steps=0,
        no_write_rescue_timeout=0,
        no_write_rescue_variant="xhigh",
        no_write_rescue_max_steps=8,
        stop_on_training_pass=False,
        atomic_commit_tool=False,
        atomic_tool_runtime_node_modules=None,
        single_code_only=True,
        code_only_phase2_prompt=False,
        post_code_second_candidate=False,
        prompt_only_test_inputs=True,
        structured_synthesis_prompt=False,
        detailed_training_feedback=False,
        context_compaction_threshold_chars=0,
        context_compaction_tail_chars=0,
        proot_native_tools_verified=False,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        proot_bin="proot",
        proot_lib_dir=None,
        sandbox_python_bin=None,
        sandbox_python_prefix=None,
        task_panel_metadata=None,
        pseudocode_handoff=None,
        pseudocode_handoff_sha256=None,
    )
    manifest = fallback._resume_manifest(
        args,
        challenges={"task": {"train": [], "test": []}},
        nvarc_submission={},
        slot_report={},
        selected_jobs=[],
    )
    assert manifest["settings"]["rlm_helper_base_url"] == "http://127.0.0.1:9001"
    assert manifest["settings"]["rlm_helper_model_id"] == "qwen3.5-9b"
    assert manifest["settings"]["rlm_helper_wall_seconds"] == 180.0
    assert manifest["settings"]["rlm_helper_max_tokens"] == 32768
    assert "early_source_prompt" not in manifest["settings"]
    assert "early_source_prompt_sha256" not in manifest["settings"]

    args.rlm_helper_wall_seconds = None
    uncapped = fallback._resume_manifest(
        args,
        challenges={"task": {"train": [], "test": []}},
        nvarc_submission={},
        slot_report={},
        selected_jobs=[],
    )
    assert uncapped["settings"]["rlm_helper_wall_seconds"] is None
    assert uncapped != manifest

    args.early_source_prompt = True
    args.early_source_queue = Path("/tmp/early-source-prompt-test")
    enabled = fallback._resume_manifest(
        args,
        challenges={"task": {"train": [], "test": []}},
        nvarc_submission={},
        slot_report={},
        selected_jobs=[],
    )
    assert enabled["settings"]["early_source_prompt"] is True
    assert enabled["settings"]["early_source_prompt_sha256"] == evaluator.EARLY_SOURCE_PROMPT_SHA256
    assert enabled != manifest

    # A changed helper identity must change the checkpoint manifest.
    args.rlm_helper_model_id = "qwen3.5-9b-v2"
    changed = fallback._resume_manifest(
        args,
        challenges={"task": {"train": [], "test": []}},
        nvarc_submission={},
        slot_report={},
        selected_jobs=[],
    )
    assert changed != manifest
    json.dumps(changed, allow_nan=False)


def test_early_source_prompt_is_opt_in_and_exact(tmp_path):
    import hashlib
    import sys

    sys.path.insert(0, "scripts")
    import eval_opencode_precommit_reconcile_arc2 as evaluator

    base = SimpleNamespace(
        solver_use_precommit_reasoning=False,
        solver_tool_first=False,
        structured_synthesis_prompt=False,
        wikiskill_process_addendum_text=None,
    )
    assert evaluator.solver_prompt("BASE", base) == "BASE"
    assert evaluator.early_source_prompt_identity(base) == {}

    base.single_code_only = True
    base.early_source_queue = tmp_path / "queue"
    base.early_source_prompt = True
    prompt = evaluator.solver_prompt("BASE", base)
    expected = "BASE\n\n" + evaluator.EARLY_SOURCE_PROMPT_ADDENDUM
    assert prompt == expected
    assert evaluator.early_source_prompt_identity(base) == {
        "early_source_prompt": True,
        "early_source_prompt_sha256": hashlib.sha256(
            evaluator.EARLY_SOURCE_PROMPT_ADDENDUM.encode("utf-8")
        ).hexdigest(),
    }


def test_early_source_prompt_parser_defaults_off_and_accepts_opt_in(monkeypatch):
    import sys

    sys.path.insert(0, "scripts")
    import run_nvarc_opencode_fallback as fallback

    argv = [
        "run_nvarc_opencode_fallback.py",
        "--challenges", "challenges.json",
        "--nvarc-submission", "submission.json",
        "--output", "output.json",
        "--scratch-root", "scratch",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert fallback.parse_args().early_source_prompt is False

    monkeypatch.setattr(sys, "argv", argv + ["--early-source-prompt", "--early-source-queue", "queue"])
    assert fallback.parse_args().early_source_prompt is True


def test_helper_wall_parser_default_and_explicit_uncapped(monkeypatch):
    import sys

    sys.path.insert(0, "scripts")
    import run_nvarc_opencode_fallback as fallback

    argv = [
        "run_nvarc_opencode_fallback.py",
        "--challenges", "challenges.json",
        "--nvarc-submission", "submission.json",
        "--output", "output.json",
        "--scratch-root", "scratch",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert fallback.parse_args().rlm_helper_wall_seconds == 90.0

    monkeypatch.setattr(sys, "argv", argv + ["--rlm-helper-wall-seconds", "none"])
    assert fallback.parse_args().rlm_helper_wall_seconds is None

    monkeypatch.setattr(sys, "argv", argv)
    assert fallback.parse_args().rlm_helper_max_tokens == 8192
    monkeypatch.setattr(sys, "argv", argv + ["--rlm-helper-max-tokens", "32768"])
    assert fallback.parse_args().rlm_helper_max_tokens == 32768


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"single_code_only": False, "early_source_queue": Path("/tmp/q")}, "single-code-only"),
        ({"single_code_only": True, "early_source_queue": None}, "early-source-queue"),
    ],
)
def test_early_source_prompt_requires_single_code_and_queue(overrides, message):
    evaluator = _evaluator()
    args = SimpleNamespace(early_source_prompt=True, **overrides)
    with pytest.raises(ValueError, match=message):
        evaluator.early_source_prompt_identity(args)


def test_early_source_prompt_is_bound_in_queue_provenance(monkeypatch, tmp_path):
    evaluator = _evaluator()
    import opencode_early_snapshot_queue as queue

    challenge_path = tmp_path / "challenges.json"
    challenge_path.write_text(json.dumps({"abcdef12": {"train": [], "test": []}}))
    captured = {}

    def fake_create_task_sink(**kwargs):
        captured.update(kwargs)
        return "sink"

    monkeypatch.setattr(queue, "create_task_sink", fake_create_task_sink)
    args = SimpleNamespace(
        early_source_queue=tmp_path / "queue",
        early_source_prompt=True,
        early_source_run_id="run",
        early_source_provenance=None,
        challenges=challenge_path,
        prompt_only_test_inputs=True,
        opencode_sandbox=True,
        single_code_only=True,
    )
    result = evaluator.prepare_task_snapshot_sink(
        "abcdef12", {"train": [], "test": []}, tmp_path / "scratch", args
    )
    assert result == "sink"
    assert captured["provenance"] == {
        "producer": "evaluate_code_only_task",
        "stage_capture": "all_code_stages",
        "early_source_prompt": True,
        "early_source_prompt_sha256": evaluator.EARLY_SOURCE_PROMPT_SHA256,
    }


def test_helper_identity_is_frozen_in_rlm_fixture_preflight_and_row_settings(monkeypatch, tmp_path):
    integration = _integration_module()
    evaluator = integration.evaluator
    args = integration.rlm_args(tmp_path)
    args.rlm_helper_base_url = "http://127.0.0.1:9001"
    args.rlm_helper_model_id = "qwen3.5-9b"
    task = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[7]]}],
    }
    args.early_source_prompt = True
    args.single_code_only = True
    args.early_source_queue = tmp_path / "early-source-queue"
    args.early_source_run_id = "helper-test"
    args.challenges = tmp_path / "challenges.json"
    args.challenges.write_text(json.dumps({"abcdef12": task}))

    def fake_run_stage(scratch, **kwargs):
        (scratch / "solver.py").write_text("def transform(grid):\n    return [[1]]\n")
        return {
            "name": kwargs["name"],
            "session_id": "helper-test-session",
            "content": "",
            "reasoning": "",
            "tool_trace": [],
            "model_result": {"usage": {}},
        }

    def fake_execute(scratch, **kwargs):
        return {"candidates": [[[1]]], "training_ok": True, "error": None}

    monkeypatch.setattr(evaluator, "run_stage", fake_run_stage)
    monkeypatch.setattr(evaluator, "execute_task_solver", fake_execute)
    rows = evaluator.evaluate_code_only_task(
        "abcdef12",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=args,
    )

    scratch = args.scratch_root / "scratch_abcdef12"
    config = json.loads((scratch / "rlm_config.json").read_text())
    assert config["helper_base_url"] == "http://127.0.0.1:9001"
    assert config["helper_model_id"] == "qwen3.5-9b"
    preflight = rows[0]["audit"]["workspace_preflight"]
    assert preflight["rlm_helper_base_url"] == "http://127.0.0.1:9001"
    assert preflight["rlm_helper_model_id"] == "qwen3.5-9b"
    assert rows[0]["settings"]["rlm_helper_base_url"] == "http://127.0.0.1:9001"
    assert rows[0]["settings"]["rlm_helper_model_id"] == "qwen3.5-9b"
    assert rows[0]["settings"]["early_source_prompt"] is True
    assert rows[0]["settings"]["early_source_prompt_sha256"] == evaluator.EARLY_SOURCE_PROMPT_SHA256
