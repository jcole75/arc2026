"""The inline feedback primitive must never run query inputs or mislabel errors."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.opencode_inline_training_verifier import verify_training_source
from scripts import opencode_inline_training_verifier as verifier
from scripts import eval_opencode_precommit_reconcile_arc2 as evaluator


TASK = {'train': [{'input': [[1]], 'output': [[1]]}], 'test': [{'input': [[2]]}]}


def check(source, tmp_path, *, task=TASK, timeout_seconds=5):
    return verify_training_source(source, source_sha256=hashlib.sha256(source).hexdigest(),
                                  task=task, scratch_parent=tmp_path,
                                  timeout_seconds=timeout_seconds)


def test_training_pass_and_failure_are_distinct_and_query_is_not_run(tmp_path):
    passed = check(b'def transform(grid): return grid\n', tmp_path)
    failed = check(b'def transform(grid): return [[0]]\n', tmp_path)
    assert passed['status'] == 'pass' and 'ALL 1 training pairs: PASSED' in passed['feedback']
    assert failed['status'] == 'fail' and 'training pair 0:' in failed['feedback']
    assert passed['query_inputs_executed'] is False
    assert failed['query_inputs_executed'] is False
    assert passed['training_only'] and failed['training_only']


def test_query_labels_and_wrong_source_hash_are_rejected(tmp_path):
    source = b'def transform(grid): return grid\n'
    task = {'train': TASK['train'], 'test': [{'input': [[2]], 'output': [[2]]}]}
    with pytest.raises(ValueError):
        check(source, tmp_path, task=task)
    with pytest.raises(ValueError, match='hash mismatch'):
        verify_training_source(source, source_sha256='0'*64, task=TASK,
                               scratch_parent=tmp_path)


def test_timeout_is_not_a_training_failure(tmp_path):
    source = b'def transform(grid):\n    while True: pass\n'
    result = check(source, tmp_path, timeout_seconds=0.2)
    assert result['status'] == 'timeout'
    assert result['feedback'] == ''


def test_compile_error_is_actionable_training_feedback(tmp_path):
    result = check(b'def transform(grid):\n  return (\n', tmp_path)
    assert result['status'] == 'fail'
    assert 'compile_error=SyntaxError' in result['feedback']


def test_missing_sandbox_is_unavailable_not_training_failure(tmp_path, monkeypatch):
    def unavailable(*_args, **_kwargs):
        raise FileNotFoundError('bwrap missing')
    monkeypatch.setattr(verifier.protocol, '_run_solver_command', unavailable)
    result = check(b'def transform(grid): return grid\n', tmp_path)
    assert result['status'] == 'unavailable'
    assert result['feedback'] == ''
    assert 'FileNotFoundError' in result['error']


def test_run_stage_opt_in_passes_only_training_fixture_to_relay(tmp_path, monkeypatch):
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    (scratch / 'README.md').write_text('training fixture\n')
    (scratch / 'arc_data.json').write_text(json.dumps({'train': TASK['train']}))
    (scratch / 'tests.py').write_text('print("TRAINING_ONLY_VERIFICATION=true")\n')
    (scratch / 'opencode.json').write_text('{}\n')
    (scratch / 'solver.py').write_text('def transform(grid):\n    raise NotImplementedError\n')
    fixture = evaluator.create_host_fixture(scratch)
    args = SimpleNamespace(
        stage_timeout=30.0, inline_training_feedback=True,
        inline_training_feedback_timeout=5.0, atomic_commit_tool=False,
        native_mutation_auto_verify=False, raw_tool_recovery_rounds=0,
        max_agent_steps=0, max_unmodified_solver_steps=0,
        base_url='http://127.0.0.1:1', model_id='synthetic',
        opencode_bin='/nonexistent', opencode_sandbox=True,
        sandbox_network_mode='isolated', bwrap_bin='/usr/bin/bwrap',
        opencode_variant='xhigh', context_compaction_threshold_chars=0,
        context_compaction_tail_chars=0,
    )

    def fake_run_opencode_agent(fake_scratch: Path, **kwargs):
        assert fake_scratch == scratch
        assert kwargs['inline_feedback_source_path'] == scratch / 'solver.py'
        source = b'def transform(grid): return grid\n'
        (scratch / 'solver.py').write_bytes(source)
        report = kwargs['inline_feedback_handler'](source)
        assert report['status'] == 'pass'
        assert report['query_inputs_executed'] is False
        assert report['source_sha256'] == hashlib.sha256(source).hexdigest()
        assert '[[2]]' not in report['feedback']
        events = scratch / '.sandbox' / 'fake.events.jsonl'
        errors = scratch / '.sandbox' / 'fake.stderr.log'
        events.parent.mkdir()
        events.write_text('{}\n')
        errors.write_text('')
        return ({'event_log': str(events), 'stderr_log': str(errors),
                 'usage': {'steps': 1}, 'inline_feedback_events': [
                     {'source_sha256': report['source_sha256'], 'status': report['status']}]},
                '', [])

    monkeypatch.setattr(evaluator.harness, 'run_opencode_agent', fake_run_opencode_agent)
    result = evaluator.run_stage(scratch, name='solver', prompt='solve',
                                 session_id=None, stop_path=None, args=args,
                                 host_fixture=fixture)
    assert result['model_result']['inline_training_feedback'] is True
    assert len(result['model_result']['inline_feedback_events']) == 1
