"""Behavioral regression tests for the notebook actually deployed to Kaggle."""
from __future__ import annotations
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest

ROOT = Path(__file__).resolve().parents[1]

def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

@pytest.fixture(scope='module')
def built():
    return load_script('create_opencode_kaggle_repair_20260918').build()

def functions(source, names, env):
    nodes = {n.name:n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    text = 'from __future__ import annotations\n' + '\n\n'.join(ast.unparse(nodes[n]) for n in names)
    exec(compile(text, '<extracted-runtime>', 'exec'), env)

def stage_env(source, tmp_path, stop, requested, name='solver', replay=False):
    deadline = load_script('opencode_kaggle_deadline_20260918')
    clock = [100.0]
    def agent(*a, **kw):
        if replay:
            clock[0] = stop
        return {'usage':{}, 'stop_reason':'eos'}, '', []
    run = Mock(side_effect=agent)
    env = dict(Path=Path, hashlib=hashlib, time=NS(time=lambda:clock[0]),
        stage_remaining_seconds=deadline.stage_remaining_seconds,
        harness=NS(run_opencode_agent=run), configure_autonomous_artifact=lambda *a:None,
        _sum_stage_usage=lambda *a:{}, native_bash_timeout_identity=lambda *a:{},
        native_compaction_continue_identity=lambda *a:{}, session_id_from_event_log=lambda *a:None,
        parse_literal_tool_calls=lambda *a:([{}] if replay else []),
        replay_literal_tool_calls=Mock(return_value=([], '')))
    functions(source, ['run_stage'], env)
    args = NS(stop_at_unix=stop, stage_timeout=None, base_url='http://localhost',
        model_id='test', opencode_bin='not-executed', opencode_sandbox=False, bwrap_bin='unused')
    result = env['run_stage'](tmp_path, name=name, prompt='test', session_id='session',
        stop_path=None, args=args, timeout_s=requested)
    return run, result, env

@pytest.mark.parametrize('name', ['solver','no_write_rescue','first_candidate_thinking_repair'])
def test_all_stages_clip_infinite_timeout(built, tmp_path, name):
    src = built[1]['scripts/eval_opencode_precommit_reconcile_arc2.py'].decode()
    run, result, _ = stage_env(src, tmp_path, 105, float('inf'), name)
    assert run.call_count == 1
    assert run.call_args.kwargs['timeout_s'] == 5

@pytest.mark.parametrize('requested', [0, 1, 30, float('inf')])
def test_expired_stage_never_starts_model(built, tmp_path, requested):
    src = built[1]['scripts/eval_opencode_precommit_reconcile_arc2.py'].decode()
    run, result, _ = stage_env(src, tmp_path, 99, requested)
    run.assert_not_called()
    assert result['model_result']['stop_reason'] == 'global_or_stage_deadline'

def test_no_tool_replay_after_expiry(built, tmp_path):
    src = built[1]['scripts/eval_opencode_precommit_reconcile_arc2.py'].decode()
    run, _, env = stage_env(src, tmp_path, 105, float('inf'), replay=True)
    run.assert_called_once()
    env['replay_literal_tool_calls'].assert_not_called()

def test_no_task_timeout_handles_finite_scheduler(built):
    env = dict(copy=copy, math=math, time=NS(time=lambda:100))
    functions(built[1]['scripts/run_nvarc_opencode_fallback.py'].decode(), ['_bounded_worker_args'], env)
    args = NS(no_task_timeout=True, stage_timeout=None, stop_at_unix=120)
    worker = env['_bounded_worker_args'](args, 'local')
    assert worker is not args and worker.stop_at_unix == 120
    assert worker.scheduler_remaining_seconds_at_dispatch == 20

def test_absolute_deadline_and_reserve():
    d = load_script('opencode_kaggle_deadline_20260918')
    args = NS(global_stop_unix=150, deadline_seconds=0, final_buffer_seconds=0)
    assert d.scheduler_stop_unix(args, 100) == 150
    assert d.publication_deadline(0, 1000, 100, 100, 700) == 680
    with pytest.raises(RuntimeError):
        d.publication_deadline(0, 1000, 100, 800, 100)

@pytest.fixture
def publisher(built, tmp_path):
    work = tmp_path / 'work'; work.mkdir()
    phase = work / 'competition'; phase.mkdir()
    env = dict(json=json, os=os, hashlib=hashlib, Path=Path, STATE={},
        WORK=work, ROOT_SUBMISSION=tmp_path/'submission.json', now=lambda:100,
        _observe_submission=Mock())
    functions(built[0], ['_valid_grid','_valid_submission','_atomic_submission',
        '_read_bound_records','_mirror_submission'], env)
    challenges = {'a':{'test':[{},{}]}, 'b':{'test':[{}]}}
    env['fixture_challenges'] = challenges
    def publish(sequence, records, payload=None, corrupt_hash=False):
        if payload is None:
            payload = {k:[{'attempt_1':[[0]], 'attempt_2':[[0]]} for _ in v['test']]
                       for k,v in challenges.items()}
            for row in records:
                for attempt in ('attempt_1','attempt_2'):
                    if row.get(attempt) is not None:
                        payload[row['task_id']][row['test_index']][attempt] = row[attempt]
        raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
        (phase/'submission.json').write_bytes(raw)
        metadata = {'checkpoint_sequence':sequence,
            'last_checkpoint_submission_sha256':('bad' if corrupt_hash else hashlib.sha256(raw).hexdigest())}
        (phase/'records.json').write_text(json.dumps({'metadata':metadata,'records':records}))
        return env['_mirror_submission'](phase/'submission.json', challenges)
    return env, publish

def row(task, index, color):
    return {'task_id':task,'test_index':index,'attempt_1':[[color]],'attempt_2':None}

def test_out_of_order_and_multiple_queries_accumulate(publisher):
    env, publish = publisher
    assert publish(1, [])
    assert publish(2, [row('b',0,7)])
    assert publish(3, [row('a',0,3), row('a',1,4), row('b',0,7)])
    result = json.loads(env['ROOT_SUBMISSION'].read_text())
    assert [r['attempt_1'] for r in result['a']] == [[[3]],[[4]]]
    assert result['b'][0]['attempt_1'] == [[7]]

@pytest.mark.parametrize('failure', ['erase','replace','stale','torn','zero','malformed'])
def test_bad_checkpoint_cannot_erase_completed_outputs(publisher, failure):
    env, publish = publisher
    initial = row('b',0,0 if failure == 'zero' else 7)
    assert publish(2, [initial])
    before = env['ROOT_SUBMISSION'].read_bytes()
    if failure in ('replace','zero'):
        assert not publish(3, [row('b',0,8)])
    elif failure == 'stale':
        assert not publish(1, [initial])
    elif failure == 'torn':
        assert not publish(3, [initial], corrupt_hash=True)
    elif failure == 'malformed':
        bad = row('b',0,7); bad['attempt_1'] = [[1,2],[3]]
        assert not publish(3, [bad])
    else:
        assert not publish(3, [row('a',0,3)])
    assert env['ROOT_SUBMISSION'].read_bytes() == before

def test_observer_failure_does_not_undo_publication(publisher):
    env, publish = publisher
    env['_observe_submission'].side_effect = RuntimeError('scorer unavailable')
    assert publish(2, [row('b',0,7)])
    assert json.loads(env['ROOT_SUBMISSION'].read_text())['b'][0]['attempt_1'] == [[7]]


def test_unchanged_checkpoint_skips_reparse_rewrite_and_observation(publisher):
    env, publish = publisher
    assert publish(2, [row('b', 0, 7)])
    destination = env['ROOT_SUBMISSION']
    before = destination.stat()
    env['_read_bound_records'] = Mock(side_effect=AssertionError('unchanged files reread'))
    source = env['WORK'] / 'competition' / 'submission.json'
    assert env['_mirror_submission'](source, env['fixture_challenges'])
    assert destination.stat().st_ino == before.st_ino
    assert destination.stat().st_mtime_ns == before.st_mtime_ns
    env['_observe_submission'].assert_called_once()


def test_deleted_destination_is_republished(publisher):
    env, publish = publisher
    assert publish(2, [row('b', 0, 7)])
    env['ROOT_SUBMISSION'].unlink()
    assert env['_mirror_submission'](env['WORK'] / 'competition' / 'submission.json',
                                     env['fixture_challenges'])
    assert json.loads(env['ROOT_SUBMISSION'].read_text())['b'][0]['attempt_1'] == [[7]]


def test_changed_challenge_rows_invalidate_unchanged_cache(publisher):
    env, publish = publisher
    assert publish(2, [row('b', 0, 7)])
    env['fixture_challenges']['a']['test'].append({})
    assert not env['_mirror_submission'](env['WORK'] / 'competition' / 'submission.json',
                                        env['fixture_challenges'])


def test_malformed_records_rejected_without_losing_submission(publisher):
    env, publish = publisher
    assert publish(2, [row('b', 0, 7)])
    before = env['ROOT_SUBMISSION'].read_bytes()
    records = env['WORK'] / 'competition' / 'records.json'
    payload = json.loads(records.read_text())
    payload['records'] = [None]
    records.write_text(json.dumps(payload))
    assert not env['_mirror_submission'](records.with_name('submission.json'),
                                        {'a': {'test': [{}, {}]}, 'b': {'test': [{}]}})
    assert env['ROOT_SUBMISSION'].read_bytes() == before

def test_generated_runner_uses_supplied_budget(built, tmp_path):
    bundle = tmp_path / 'bundle'; bundle.mkdir()
    (bundle/'COMMANDS.json').write_bytes(built[1]['COMMANDS.json'])
    env = dict(Path=Path, json=json, sys=NS(executable='python'), MODEL_ID='test',
        STATE={'bundle':{'path':str(bundle)}, 'runtime':{'binaries':{'opencode':'o','bwrap':'b','proot':'p'}}},
        STARTED=0, MAX_SECONDS=1000, ARCHIVE_RESERVE=100, now=lambda:100,
        publication_deadline=load_script('opencode_kaggle_deadline_20260918').publication_deadline)
    functions(built[0], ['runner_command'], env)
    cmd = env['runner_command'](tmp_path/'panel',tmp_path/'baseline',tmp_path,[],8,700)
    assert float(cmd[cmd.index('--global-stop-unix')+1]) == 680
    assert cmd[cmd.index('--context-size')+1] == '65536'
    assert '--no-task-timeout' in cmd  # No new arbitrary per-task cap.

def test_bundle_checksums_and_rebuild(built):
    for line in built[1]['SHA256SUMS'].decode().splitlines():
        digest, name = line.split(None,1)
        assert hashlib.sha256(built[1][name]).hexdigest() == digest
    generator = load_script('create_opencode_kaggle_repair_20260918')
    before = generator.OUT.read_bytes()
    generator.build()
    assert generator.OUT.read_bytes() == before
