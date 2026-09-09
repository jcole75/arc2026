import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import eval_opencode_precommit_reconcile_arc2 as evaluator


@pytest.mark.parametrize('stop_on_pass', [False, True])
@pytest.mark.parametrize('sink_fails', [False, True])
@pytest.mark.parametrize('rlm_bridge', [False, True])
def test_snapshot_capture_does_not_gate_on_training_or_feed_back_results(
    tmp_path, monkeypatch, stop_on_pass, sink_fails, rlm_bridge
):
    scratch = tmp_path / 'workspace'
    scratch.mkdir()
    for name, text in {'README.md': 'training only', 'opencode.json': '{}',
                       'tests.py': 'immutable verifier',
                       'arc_data.json': json.dumps({'train': [{'input': [[0]], 'output': [[1]]}]}),
                       'solver.py': 'def transform(grid):\n    raise NotImplementedError\n'}.items():
        (scratch / name).write_text(text)
    if rlm_bridge:
        (scratch / 'rlm_config.json').write_text(json.dumps({'deadline_unix': None}))
        for name in ('arc_rlm_support.py', 'arc_training_repl.py'):
            (scratch / name).write_text('# protected runtime fixture\n')
    fixture = evaluator.create_host_fixture(scratch)
    captured = []
    partial = b'def transform(grid):\n    return [[0]]\n'
    passing = b'def transform(grid):\n    return [[1]]\n'

    def sink(source, event):
        captured.append((source, dict(event)))
        if sink_fails:
            raise OSError('deliberately unavailable publication storage')
        return {'query_correct': True, 'prediction': [[9]]}  # Must be ignored.

    def verify(path, *args, **kwargs):
        passed = (path / 'solver.py').read_bytes() == passing
        return SimpleNamespace(returncode=0 if passed else 1,
                               stdout='TRAINING_ONLY_VERIFICATION=true' if passed else 'failed', stderr='')

    def fake_agent(path, **kwargs):
        assert bool(kwargs.get('landlock_rlm_bridge')) is rlm_bridge
        if rlm_bridge:
            assert kwargs['rlm_deadline_unix'] == float('inf')
            assert kwargs['rlm_budget_path'] == Path(fixture['host_fixture_dir']) / 'rlm_call_budget'
        assert kwargs['prompt'] == 'solve from supplied training'
        assert kwargs['stop_watch_path'] == scratch / 'solver.py'
        assert kwargs['stop_validator'](partial) is False
        assert kwargs['stop_validator'](passing) is stop_on_pass
        (scratch / 'solver.py').write_bytes(passing)
        sandbox = scratch / '.sandbox'; sandbox.mkdir(exist_ok=True)
        events = sandbox / 'fake.events.jsonl'; events.write_text('{}\n')
        stderr = sandbox / 'fake.stderr.log'; stderr.write_text('')
        return {'event_log': str(events), 'stderr_log': str(stderr),
                'usage': {'steps': 1}, 'stop_reason': 'validated_watch' if stop_on_pass else None}, '', []

    monkeypatch.setattr(evaluator, '_run_solver_command', verify)
    monkeypatch.setattr(evaluator.harness, 'run_opencode_agent', fake_agent)
    args = SimpleNamespace(stage_timeout=30, atomic_commit_tool=False,
        raw_tool_recovery_rounds=0, max_agent_steps=0, max_unmodified_solver_steps=0,
        base_url='http://127.0.0.1:8000', model_id='test-model', opencode_bin='/nonexistent',
        opencode_sandbox=False, sandbox_network_mode='isolated', bwrap_bin='/usr/bin/bwrap',
        opencode_variant='xhigh', context_compaction_threshold_chars=0, context_compaction_tail_chars=0)
    if rlm_bridge:
        args.rlm_training_context = True
        args.landlock_rlm_bridge = True
        args.opencode_sandbox = True
        args.sandbox_network_mode = 'landlock'
    result = evaluator.run_stage(scratch, name='solver', prompt='solve from supplied training',
        session_id=None, stop_path=None, args=args, host_fixture=fixture,
        stop_on_training_pass=stop_on_pass, source_snapshot_sink=sink)
    assert [s for s, e in captured] == [partial, passing]
    assert all(e['stage_returned_at_observation'] is False for s, e in captured)
    assert all(e['test_inputs_executed_in_callback'] is False for s, e in captured)
    assert not any('query_correct' in e or 'prediction' in e for s, e in captured)
    journal = result['model_result']['source_snapshot_journal']
    assert [e['enqueue_status'] for e in journal] == ['failed' if sink_fails else 'accepted'] * 2
    assert result['content'] == ''
    assert result['tool_trace'] == []
    assert bool(result['model_result']['verified_solver_escrow']) is stop_on_pass
