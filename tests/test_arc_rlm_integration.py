import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace


import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_opencode_precommit_reconcile_arc2 as evaluator
from arc_rlm_support import RLM_PROMPT, RLM_STATE_PROMPT


def rlm_args(tmp_path):
    return SimpleNamespace(
        scratch_root=tmp_path / "scratch",
        base_url="http://127.0.0.1:8085",
        model_id="qwen-helper",
        opencode_variant="xhigh",
        context_size=16384,
        output_limit=8192,
        stage_timeout=120,
        opencode_bin="opencode",
        bwrap_bin="bwrap",
        opencode_sandbox=True,
        sandbox_network_mode="isolated",
        prompt_only_test_inputs=True,
        rlm_training_context=True,
        disable_runtime_recovery=True,
        disable_direct_candidates=True,
        code_delivery_reserve_seconds=0,
        solver_tool_first=False,
        code_only_phase2_prompt=False,
        post_code_second_candidate=False,
        solver_use_precommit_reasoning=False,
    )


@pytest.mark.parametrize('policy', ['qwen27_nonthinking', 'qwen27_nonthinking_matched'])
@pytest.mark.parametrize('served_id', ['qwen38-nvfp4', 'qwen38-local-test'])
def test_compaction_binds_to_the_configured_served_model(monkeypatch, tmp_path, policy, served_id):
    args = rlm_args(tmp_path)
    args.model_id = served_id
    args.rlm_compaction_policy = policy
    args.context_size = 65536
    args.output_limit = 32768
    seen = []

    def stage(scratch, **kwargs):
        config = json.loads((scratch / 'opencode.json').read_text())
        models = config['provider']['llama.cpp']['models']
        root = models[served_id]
        compact = models[config['agent']['compaction']['model'].split('/', 1)[1]]
        assert root.get('id', served_id) == compact['id'] == served_id
        assert root['limit'] == {'context': 65536, 'output': 32768}
        assert config['agent']['compaction']['options']['chat_template_kwargs']['enable_thinking'] is False
        assert set(json.loads((scratch / 'arc_data.json').read_text())) == {'train'}
        seen.append(True)
        return {'name': 'solver', 'content': '', 'reasoning': '', 'tool_trace': [],
                'model_result': {'usage': {'output_tokens': 1}}}

    monkeypatch.setattr(evaluator, 'run_stage', stage)
    monkeypatch.setattr(evaluator, 'execute_task_solver', lambda *a, **k:
                        {'candidates': [[[1]]], 'training_ok': True, 'error': None})
    evaluator.evaluate_code_only_task('abcdef12',
        {'train': [{'input': [[0]], 'output': [[1]]}], 'test': [{'input': [[7]]}]},
        [{'test_index': 0, 'empty_slots': ['attempt_1', 'attempt_2']}], args=args)
    assert seen == [True]


def test_passive_capture_and_control_send_identical_solver_prompt(monkeypatch, tmp_path):
    task = {'train': [{'input': [[0]], 'output': [[1]]}],
            'test': [{'input': [[7]]}]}
    args = rlm_args(tmp_path)
    args.passive_candidate_prompt = True
    prompts = []

    def stage(scratch, *, name, prompt, **kwargs):
        prompts.append(prompt)
        (scratch / 'solver.py').write_text('def transform(grid): return [[1]]\n')
        return {'name': name, 'content': '', 'reasoning': '', 'tool_trace': [],
                'model_result': {'usage': {'output_tokens': 1}}}

    monkeypatch.setattr(evaluator, 'run_stage', stage)
    monkeypatch.setattr(evaluator, 'execute_task_solver', lambda *a, **k:
                        {'candidates': [[[1]]], 'training_ok': True, 'error': None})
    specs = [{'test_index': 0, 'empty_slots': ['attempt_1', 'attempt_2']}]
    evaluator.evaluate_code_only_task('abcdef12', task, specs, args=args)
    args._completed_candidate_sink = lambda source, event: None
    args._completed_candidate_cutoff_unix = time.time() + 10
    evaluator.evaluate_code_only_task('abcdef12', task, specs, args=args)
    assert len(prompts) == 2 and prompts[0] == prompts[1]
    assert 'host may independently apply saved candidates' in prompts[0]


@pytest.mark.parametrize("capture_sources", [False, True])
@pytest.mark.parametrize("landlock_bridge", [False, True])
@pytest.mark.parametrize("uncapped", [False, True])
@pytest.mark.parametrize("vision", [False, True])
@pytest.mark.parametrize("compaction", [None, "qwen27_nonthinking", "qwen27_nonthinking_matched"])
def test_rlm_code_only_stage_externalizes_training_and_preserves_helper_receipts(
    monkeypatch, tmp_path, uncapped, vision, compaction, capture_sources, landlock_bridge
):
    task = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[7]]}],
    }
    args = rlm_args(tmp_path)
    if landlock_bridge:
        args.sandbox_network_mode = 'landlock'
        args.landlock_rlm_bridge = True
    if capture_sources:
        args.early_source_queue = tmp_path / 'host-source-queue'
        args.early_source_run_id = 'integration-test'
        args.challenges = tmp_path / 'challenges.json'
        args.challenges.write_text(json.dumps({'abcdef12': task}))
    if compaction:
        args.rlm_compaction_policy = compaction
        args.model_id = 'qwen38-nvfp4'
        args.context_size = 65536
        args.output_limit = 32768
    args.rlm_vision = vision
    args.rlm_state_ledger = uncapped and compaction == 'qwen27_nonthinking_matched'
    args.no_task_timeout = uncapped
    if uncapped:
        args.stage_timeout = float("inf")
    args.rlm_helper_thinking_budget = 2048
    args.rlm_helper_reasoning_effort = 'medium'
    stage_calls = []

    def fake_run_stage(scratch, *, name, prompt, **kwargs):
        stage_calls.append((scratch, name, prompt, kwargs))
        assert name == "solver"
        assert (scratch / "arc_training_repl.py").is_file()
        assert (scratch / "arc_rlm_support.py").is_file()
        assert (scratch / "rlm_config.json").is_file()
        helper_config = json.loads((scratch / "rlm_config.json").read_text())
        native_config = json.loads((scratch / 'opencode.json').read_text())
        if landlock_bridge:
            assert native_config['$schema'] == 'https://opencode.ai/config.json'
        if compaction:
            assert native_config['provider']['llama.cpp']['models']['qwen38-nvfp4']['limit'] == {
                'context': 65536, 'output': 32768}
            assert native_config['agent']['compaction']['model'].endswith('-compact')
            if compaction == 'qwen27_nonthinking':
                assert native_config['agent']['compaction']['variant'] == 'none'
            else:
                assert 'variant' not in native_config['agent']['compaction']
                assert native_config['agent']['compaction']['options'] == {
                    'chat_template_kwargs': {'enable_thinking': False}}
                assert native_config['provider']['llama.cpp']['models']['qwen38-nvfp4-compact']['limit'] == {
                    'context': 65536, 'output': 32768}
            assert native_config['agent']['compaction']['options']['chat_template_kwargs'] == {
                'enable_thinking': False}
        else:
            assert 'compaction' not in native_config.get('agent', {})
        assert helper_config['helper_thinking_budget'] == 2048
        assert helper_config['helper_reasoning_effort'] == 'medium'
        assert helper_config['helper_max_tokens'] == 8192
        assert helper_config['helper_wall_seconds'] == 90.0
        expected_prompt = RLM_PROMPT.replace(", within your existing task deadline", "") if uncapped else RLM_PROMPT
        if args.rlm_state_ledger:
            expected_prompt += '\n\n' + RLM_STATE_PROMPT
        assert helper_config['repl_state_ledger'] == args.rlm_state_ledger
        assert ('python3 arc_training_repl.py --state' in prompt) == args.rlm_state_ledger
        assert (scratch / "README.md").read_text().count(expected_prompt) == 1
        assert (helper_config["deadline_unix"] is None) == uncapped
        assert (kwargs["timeout_s"] == float("inf")) == uncapped
        # The model sees the query input in its prompt, but the training grid is
        # available only through the task-local REPL.
        assert "Test input 0" in prompt
        assert '"input":[[0]]' not in prompt.replace(" ", "")
        if vision:
            from arc_rlm_visual_context import IMAGE_MARKER, load_visual_context
            assert IMAGE_MARKER in prompt
            receipt = kwargs['host_fixture']['root_board_images']
            assert not Path(receipt['manifest_path']).is_relative_to(scratch)
            assert not list(scratch.rglob('*.png'))
            assert len(load_visual_context(receipt)['sha256']) == 3
        (scratch / "solver.py").write_text(
            "def transform(grid):\n    return [[1]]\n"
        )
        if capture_sources:
            assert 'host may independently apply saved candidates' in prompt
            assert 'host will apply it after this agent stops' not in prompt
            assert kwargs['args'] is not args
            sink = kwargs['args']._source_snapshot_sink
            source = (scratch / 'solver.py').read_bytes()
            import hashlib
            receipt = sink(source, {'stage': name, 'snapshot_index': 0,
                'source_sha256': hashlib.sha256(source).hexdigest(), 'source_bytes': len(source),
                'observed_unix': 123.0, 'stage_returned_at_observation': False,
                'lifecycle_evidence': 'in_process_stage_callback'})
            assert receipt['worker_invoked'] is False
            assert not str(args.early_source_queue) in prompt
        else:
            assert 'host will apply it after this agent stops' in prompt
        helper_events = [
            {
                "event": "started",
                "name": "rlm_helper_1",
                "depth": 1,
                "prompt": "selected training context",
                "content": "",
                "reasoning": "",
                "usage": {},
                "usage_incomplete": True,
                "finish_reason": None,
                "error": None,
                "max_tokens": 8192,
            },
            {
                "event": "finished",
                "name": "rlm_helper_1",
                "depth": 1,
                "prompt": "selected training context",
                "content": "Use connected objects.",
                "reasoning": "The selected examples support this.",
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 12,
                    "total_tokens": 52,
                },
                "usage_incomplete": False,
                "finish_reason": "stop",
                "error": None,
                "max_tokens": 8192,
            },
        ]
        (scratch / "rlm_calls.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in helper_events)
        )
        return {
            "name": name,
            "session_id": "rlm-session",
            "content": "solver stage",
            "reasoning": "solver reasoning",
            "tool_trace": [],
            "model_result": {"usage": {"input_tokens": 100, "output_tokens": 30}},
        }

    def fake_execute(scratch, **kwargs):
        assert json.loads((scratch / "arc_data.json").read_text()) == {
            "train": task["train"]
        }
        assert "test_inputs" not in json.loads((scratch / "arc_data.json").read_text())
        assert (scratch / "arc_training_repl.py").is_file()
        assert (scratch / "arc_rlm_support.py").is_file()
        assert kwargs["test_inputs"] == [[[7]]]
        return {"candidates": [[[1]]], "training_ok": True, "error": None}

    monkeypatch.setattr(evaluator, "run_stage", fake_run_stage)
    monkeypatch.setattr(evaluator, "execute_task_solver", fake_execute)

    rows = evaluator.evaluate_code_only_task(
        "abcdef12",
        task,
        [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        args=args,
    )

    assert not hasattr(args, '_source_snapshot_sink')
    if capture_sources:
        assert len(list(args.early_source_queue.glob('requests/*/*.COMPLETE.json'))) == 1
    assert len(stage_calls) == 1
    row = rows[0]
    json.dumps(row, allow_nan=False)
    assert row["attempt_1"] == [[1]]
    assert row["attempt_2"] is None
    assert row["rlm"] == {
        "enabled": True,
        "max_depth": 1,
        "helper_calls": 1,
        "helper_usage_incomplete": 0,
    }
    assert [stage["name"] for stage in row["stages"]] == [
        "solver",
        "rlm_helper_1",
    ]
    helper_stage = row["stages"][1]
    assert helper_stage["usage"]["total_tokens"] == 52
    assert helper_stage["usage_incomplete"] is False
    assert "Use connected objects." in row["content"]
    assert "The selected examples support this." in row["reasoning"]
    preflight = row["audit"]["workspace_preflight"]
    assert preflight["training_context_externalized"] is True
    assert preflight['rlm_state_ledger'] == args.rlm_state_ledger
    assert bool(preflight.get('landlock_rlm_bridge')) is landlock_bridge
    assert preflight["rlm_max_depth"] == 1
    assert preflight["rlm_max_calls"] == 2
    assert preflight["agent_workspace_test_inputs_present"] is False
    assert set((row["audit"]["host_fixture"]["protected_files"])) >= {
        "rlm_config.json",
        "arc_rlm_support.py",
        "arc_training_repl.py",
    }
    assert row["settings"]["prompt_only_test_inputs"] is True


def test_rlm_integration_fails_closed_without_prompt_only_isolated_sandbox(tmp_path):
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[7]]}]}
    args = rlm_args(tmp_path)
    args.prompt_only_test_inputs = False

    with pytest.raises(ValueError, match="isolated sandbox and prompt-only queries"):
        evaluator.evaluate_code_only_task(
            "unsafe-rlm",
            task,
            [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
            args=args,
        )


def test_unlimited_analysis_and_delivery_preserve_finite_default():
    assert evaluator._code_delivery_budget(1200, 360) == (360, 830)
    assert evaluator._code_delivery_budget(float("inf"), 360) == (float("inf"), float("inf"))
    assert evaluator._delivery_remaining_seconds(0, float("inf"), now=10**12) == float("inf")


@pytest.mark.parametrize('mode,bridge,enabled,sandbox', [
    ('landlock', False, True, True),
    ('host', True, True, True),
    ('isolated', True, True, True),
    ('landlock', True, False, True),
    ('landlock', True, True, False),
])
def test_landlock_rlm_requires_explicit_valid_optin(tmp_path, mode, bridge, enabled, sandbox):
    args = rlm_args(tmp_path)
    args.sandbox_network_mode = mode
    args.landlock_rlm_bridge = bridge
    args.rlm_training_context = enabled
    args.opencode_sandbox = sandbox
    task = {'train': [{'input': [[0]], 'output': [[1]]}], 'test': [{'input': [[7]]}]}
    with pytest.raises(ValueError, match='[Rr][Ll][Mm]'):
        evaluator.evaluate_code_only_task('abcdef12', task,
            [{'test_index': 0, 'empty_slots': ['attempt_1', 'attempt_2']}], args=args)


def test_phase_changes_preserve_hidden_compaction_alias(tmp_path):
    compact = {'id': 'qwen38-nvfp4', 'limit': {'context': 65536, 'output': 8192}}
    config = {'model': 'llama.cpp/qwen38-nvfp4', 'permission': {},
              'provider': {'llama.cpp': {'options': {'baseURL': 'http://localhost/v1'},
                  'models': {'qwen38-nvfp4-compact': compact,
                             'qwen38-nvfp4': {'limit': {'context': 65536, 'output': 32768}}}}}}
    (tmp_path / 'opencode.json').write_text(json.dumps(config))
    evaluator.set_workspace_phase(tmp_path, bash_allowed=True, edit_allowed=True,
                                  read_allowed=True, context_size=65536,
                                  output_limit=32768, model_id='qwen38-nvfp4')
    models = json.loads((tmp_path / 'opencode.json').read_text())['provider']['llama.cpp']['models']
    assert models['qwen38-nvfp4-compact'] == compact
    assert models['qwen38-nvfp4']['limit']['output'] == 32768
