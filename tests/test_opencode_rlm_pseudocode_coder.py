"""CPU adapter tests; native HTTP/model routing still needs a runtime smoke."""
import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import eval_opencode_precommit_reconcile_arc2 as evaluator
import run_nvarc_opencode_fallback as runner
from opencode_rlm_pseudocode_handoff import build_handoff, write_handoff


TASK = {'train': [{'input': [[1, 2]], 'output': [[2, 1]]}],
        'test': [{'input': [[3, 4]]}]}
TEXT = 'Reverse every row while preserving its colors and the grid dimensions.'


def inputs(tmp_path):
    panel = tmp_path / 'challenges.json'
    panel.write_text(json.dumps({'abcdef12': TASK}))
    payload = build_handoff(panel, {'abcdef12': TEXT},
        teacher_model_family='Qwen3.8-27B', teacher_model_id='teacher',
        teacher_endpoint='http://127.0.0.1:8000', seed=20260909,
        prompt_sha256='a' * 64, rlm_config_sha256='b' * 64,
        helper_journal_sha256=[], teacher_records_sha256='c' * 64,
        query_inputs_visible_to_teacher=True)
    handoff = tmp_path / 'handoff.json'
    write_handoff(handoff, payload)
    return panel, handoff


def coder_args(tmp_path, panel, handoff, model, endpoint):
    return SimpleNamespace(
        challenges=panel, pseudocode_handoff=handoff, airv_mode='single',
        single_code_only=True, scratch_root=tmp_path / model,
        base_url=endpoint, model_id=model, opencode_variant='xhigh',
        context_size=65536, output_limit=32768, no_task_timeout=True,
        stage_timeout=float('inf'), opencode_bin='opencode', bwrap_bin='bwrap',
        opencode_sandbox=True, sandbox_network_mode='isolated',
        prompt_only_test_inputs=True, disable_runtime_recovery=True,
        disable_direct_candidates=True, detailed_training_feedback=True,
        code_delivery_reserve_seconds=0, solver_tool_first=False,
        code_only_phase2_prompt=False, post_code_second_candidate=False,
        solver_use_precommit_reasoning=False)


def test_both_coders_receive_same_frozen_text_and_training_only_workspace(tmp_path, monkeypatch):
    panel, handoff = inputs(tmp_path)
    stages = []

    def stage(scratch, *, name, prompt, args, **kwargs):
        stages.append({'prompt': prompt, 'model': args.model_id, 'endpoint': args.base_url})
        assert kwargs['timeout_s'] == float('inf')
        assert args.output_limit == 32768
        assert prompt.count(TEXT) == 1
        assert 'teacher_records_sha256' not in prompt
        assert json.loads((scratch / 'arc_data.json').read_text()) == {'train': TASK['train']}
        (scratch / 'solver.py').write_text(
            'def transform(grid):\n    return [list(reversed(row)) for row in grid]\n')
        return {'name': name, 'content': 'implemented', 'tool_trace': [],
                'model_result': {'usage': {}}}

    def host_execute(scratch, **kwargs):
        # Exercise the actual immutable training verifier on controlled source.
        verified = subprocess.run([sys.executable, 'tests.py'], cwd=scratch,
                                  capture_output=True, text=True, timeout=10)
        assert verified.returncode == 0, verified.stdout + verified.stderr
        assert 'TRAINING_ONLY_VERIFICATION=true' in verified.stdout
        assert kwargs['test_inputs'] == [TASK['test'][0]['input']]
        return {'candidates': [[[4, 3]]], 'training_ok': True, 'error': None}

    monkeypatch.setattr(evaluator, 'run_stage', stage)
    monkeypatch.setattr(evaluator, 'execute_task_solver', host_execute)
    hashes = []
    for model, endpoint in [('qwen27', 'http://127.0.0.1:8001'),
                            ('qwen9', 'http://127.0.0.1:8002')]:
        args = coder_args(tmp_path, panel, handoff, model, endpoint)
        runner.bind_pseudocode_handoff(args, {'abcdef12': TASK})
        rows = evaluator.evaluate_code_only_task('abcdef12', TASK,
            [{'test_index': 0, 'empty_slots': ['attempt_1', 'attempt_2']}], args=args)
        hashes.append(rows[0]['settings']['pseudocode_handoff_sha256'])
        assert rows[0]['audit']['workspace_preflight']['pseudocode_handoff']['handoff_sha256'] == hashes[-1]
    assert hashes[0] == hashes[1]
    assert stages[0]['prompt'] == stages[1]['prompt']
    assert [s['model'] for s in stages] == ['qwen27', 'qwen9']
    assert len({s['endpoint'] for s in stages}) == 2


def test_changed_task_is_rejected_before_workspace_or_model(tmp_path):
    panel, handoff = inputs(tmp_path)
    args = coder_args(tmp_path, panel, handoff, 'coder', 'http://127.0.0.1:8001')
    runner.bind_pseudocode_handoff(args, {'abcdef12': TASK})
    task = copy.deepcopy(TASK)
    task['train'][0]['output'] = [[9, 9]]
    with pytest.raises(ValueError, match='differs'):
        evaluator.evaluate_code_only_task('abcdef12', task, [], args=args)
    assert not args.scratch_root.exists()


def test_binding_freezes_text_in_memory_and_rejects_mixed_source_mode(tmp_path):
    panel, handoff = inputs(tmp_path)
    args = coder_args(tmp_path, panel, handoff, 'coder', 'http://127.0.0.1:8001')
    runner.bind_pseudocode_handoff(args, {'abcdef12': TASK})
    handoff.write_text('malformed later edit')
    assert args._pseudocode_entries['abcdef12']['pseudocode'] == TEXT
    args.initial_solver_sources = tmp_path / 'teacher-source.json'
    with pytest.raises(ValueError, match='no initial solver'):
        runner.bind_pseudocode_handoff(args, {'abcdef12': TASK})
