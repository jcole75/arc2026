import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src.modules import opencode_arc_efficiency as efficiency
from src.modules import opencode_arc_runner as harness
import eval_opencode_precommit_reconcile_arc2 as evaluator


def event(index, output='same', command='print(train)', **extra):
    return {'part': {'type': 'tool', 'tool': 'bash', 'callID': str(index),
                     'state': {'status': 'completed', 'input': {'command': command},
                               'output': output, **extra}}}


def test_profile_replaces_prompt_preserves_limits_and_query_isolation(tmp_path):
    task = {'train': [{'input': [[1]], 'output': [[2]]}],
            'test': [{'input': [[9]], 'output': 'SECRET_QUERY_ANSWER'}]}
    harness.seed_task_code_workspace(task, tmp_path, base_url='http://localhost:1',
                                     model_id='test', include_test_inputs=False)
    (tmp_path / 'rlm_config.json').write_text('{}')
    config_path = tmp_path / 'opencode.json'
    config = json.loads(config_path.read_text())
    config['agent'] = {'build': {'prompt': 'GENERIC_SWE_PROMPT',
                               'options': {'chat_template_kwargs': {'enable_thinking': True}}}}
    config_path.write_text(json.dumps(config))
    args = SimpleNamespace(opencode_sandbox=True)
    receipt = efficiency.install(tmp_path, args)
    changed = json.loads(config_path.read_text())
    assert changed['provider'] == config['provider']
    assert changed['permission'] == config['permission']
    assert changed['agent']['build']['options'] == config['agent']['build']['options']
    assert changed['agent']['build']['permission']['task'] == 'deny'
    assert 'GENERIC_SWE_PROMPT' not in config_path.read_text()
    prompt = efficiency.task_prompt(task, tmp_path, args, harness.format_grid_compact)
    assert '/workspace/solver.py' in prompt and 'Test input 0' in prompt
    assert 'Test output' not in prompt and 'Training examples:' not in prompt
    assert 'SECRET_QUERY_ANSWER' not in prompt + config_path.read_text()
    assert set(json.loads((tmp_path / 'arc_data.json').read_text())) == {'train'}
    assert receipt['profile'] == 'arc_v1'


def test_guard_ignores_delivery_duplicates_changes_and_useful_state(tmp_path):
    solver = tmp_path / 'solver.py'
    solver.write_text('stub')
    guard = efficiency.RepeatedObservationGuard(tmp_path)
    for _ in range(20):
        assert guard.observe(event(0)) is None
    for i in range(1, 6):
        assert guard.observe(event(i, output=str(i))) is None
    for i in range(6, 10):
        assert guard.observe(event(i)) is None
    solver.write_text('new program')
    assert guard.observe(event(11)) is None
    for i in range(12, 30):
        assert guard.observe(event(i, output=json.dumps({'stdout': str(i), 'error': None}))) is None


def test_guard_detects_repeated_cells_despite_changing_bookkeeping(tmp_path):
    guard = efficiency.RepeatedObservationGuard(tmp_path)
    for i in range(6):
        result = guard.observe(event(i, output=json.dumps({'stdout': 'same', 'error': None,
                                                          'state': {'completed_cells': i}})))
    assert result['repeats'] == 6


def test_guard_does_not_call_repl_state_growth_a_loop(tmp_path):
    guard = efficiency.RepeatedObservationGuard(tmp_path)
    for i in range(10):
        payload = {'stdout': '', 'error': None, 'completed_cells': i,
                   'observed_unix': 1000 + i,
                   'variables': [{'name': 'components', 'type': 'list', 'length': i}]}
        assert guard.observe(event(i, output=json.dumps(payload),
                                   command='python3 arc_training_repl.py --cell')) is None


def test_recovery_identifies_only_the_stalled_call_without_forcing_a_write(tmp_path):
    guard = efficiency.RepeatedObservationGuard(tmp_path)
    for i in range(6):
        receipt = guard.observe(event(i, command='python3 arc_training_repl.py --state'))
    assert receipt['tool_input'] == '{"command": "python3 arc_training_repl.py --state"}'
    prompt = efficiency.recovery_prompt(receipt)
    assert receipt['tool_input'] in prompt
    assert 'Do not repeat that unchanged call' in prompt
    assert 'different training-only probe or a candidate' in prompt
    assert 'must write' not in prompt


def test_recovery_bounds_large_call_arguments(tmp_path):
    guard = efficiency.RepeatedObservationGuard(tmp_path)
    for i in range(6):
        receipt = guard.observe(event(i, command='print(' + 'x' * 10000 + ')'))
    assert len(receipt['tool_input']) == 603
    assert receipt['tool_input_truncated'] is True
    assert len(receipt['tool_input_sha256']) == 64
    assert 'Repeated call arguments (truncated)' in efficiency.recovery_prompt(receipt)
    assert len(efficiency.recovery_prompt(receipt)) < 1000


def test_guard_partial_event_stream(tmp_path):
    guard = efficiency.RepeatedObservationGuard(tmp_path, repeats=2)
    path = tmp_path / 'events'
    data = json.dumps(event(0)).encode()
    path.write_bytes(b'not-json\n' + data[:20])
    assert guard.poll(path) is None
    with path.open('ab') as out:
        out.write(data[20:] + b'\n' + json.dumps(event(1)).encode() + b'\n')
    assert guard.poll(path)['repeats'] == 2


def test_runner_stops_loop_without_timeout_or_losing_solver(tmp_path):
    binary = tmp_path / 'fake-opencode'
    binary.write_text('#!/usr/bin/env python3\nimport json,time\n' +
                      'for i in range(100):\n' +
                      " print(json.dumps({'type':'tool_use','part':{'type':'tool','tool':'bash','callID':str(i),'state':{'status':'completed','input':{'command':'ls'},'output':'same'}}}),flush=True)\n time.sleep(.1)\n")
    binary.chmod(0o755)
    (tmp_path / 'solver.py').write_text('candidate')
    result, _, _ = harness.run_opencode_agent(tmp_path, base_url='http://localhost:1',
        model='llama.cpp/test', timeout_s=10, opencode_bin=str(binary), sandbox=False,
        bwrap_bin='bwrap', prompt='solve', repeated_observation_guard=True)
    assert result['stop_reason'] == 'repeated_observation'
    assert result['error'] is None and result['timed_out'] is False
    assert (tmp_path / 'solver.py').read_text() == 'candidate'


def test_legacy_prompt_can_enable_observation_guard_independently(tmp_path, monkeypatch):
    args = SimpleNamespace(base_url='http://localhost:1', model_id='test', opencode_variant='xhigh',
                           stage_timeout=30, opencode_bin='opencode', opencode_sandbox=False,
                           bwrap_bin='bwrap', arc_efficiency_profile='legacy',
                           repeated_observation_guard=True)
    calls = []
    def run(_workspace, **kw):
        calls.append(kw)
        return ({'stop_reason': None, 'event_log': '', 'stderr_log': ''}, '', [])
    monkeypatch.setattr(harness, 'run_opencode_agent', run)
    evaluator.run_stage(tmp_path, name='solver', prompt='unchanged prompt',
                        session_id=None, stop_path=None, args=args)
    assert len(calls) == 1
    assert calls[0]['prompt'] == 'unchanged prompt'
    assert calls[0]['repeated_observation_guard'] is True


@pytest.mark.parametrize('second_stalls', [False, True])
def test_stage_resumes_same_session_with_reasoning_once_and_restores_config(tmp_path, monkeypatch, second_stalls):
    args = SimpleNamespace(base_url='http://localhost:1', model_id='test', opencode_variant='xhigh',
                           stage_timeout=30, opencode_bin='opencode', opencode_sandbox=False,
                           bwrap_bin='bwrap', arc_efficiency_profile='arc_v1')
    path = tmp_path / 'opencode.json'
    path.write_text(json.dumps({'agent': {'build': {'options': {'chat_template_kwargs': {'enable_thinking': False}}}}}))
    original = path.read_bytes()
    calls = []
    def run(_workspace, **kw):
        calls.append(kw)
        thinking = json.loads(path.read_text())['agent']['build']['options']['chat_template_kwargs']['enable_thinking']
        assert thinking is (len(calls) == 2)
        assert kw['session_id'] == 'retained-session' and kw['repeated_observation_guard'] is True
        stopped = len(calls) == 1 or second_stalls
        return ({'stop_reason': 'repeated_observation' if stopped else None,
                 'repeated_observation': {'tool': 'bash', 'repeats': 6} if stopped else None,
                 'event_log': '', 'stderr_log': ''}, '', [])
    monkeypatch.setattr(harness, 'run_opencode_agent', run)
    result = evaluator.run_stage(tmp_path, name='no_write_rescue', prompt='solve',
                                 session_id='retained-session', stop_path=None, args=args)
    assert len(calls) == 2 and path.read_bytes() == original
    assert len(result['model_result']['observation_recoveries']) == 1


def test_recovery_restores_config_on_failure(tmp_path):
    path = tmp_path / 'opencode.json'
    path.write_text('{}\n')
    with pytest.raises(RuntimeError):
        with efficiency.thinking_recovery(tmp_path, True):
            raise RuntimeError('synthetic failure')
    assert path.read_text() == '{}\n'


@pytest.mark.parametrize('argv,source', [(['1+1'], ''), ([], ''), (['--unknown'], '')])
def test_repl_rejects_ignored_code_without_starting_server(tmp_path, argv, source):
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/arc_training_repl.py'), *argv],
                            cwd=tmp_path, input=source, capture_output=True, text=True)
    assert result.returncode != 0 and 'stdin' in result.stderr
    assert not (tmp_path / '.training-repl.pid').exists()
