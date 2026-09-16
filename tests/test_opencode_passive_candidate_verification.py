import hashlib
import time

import pytest

from scripts.opencode_early_answer_worker import WorkerConfig
from scripts.opencode_passive_candidate_verification import (
    fill_top_two, verify_candidate, verify_candidate_frozen,
)


SOURCE=b'def transform(grid): return grid\n'
SHA=hashlib.sha256(SOURCE).hexdigest()
TASK={'train':[{'input':[[1]],'output':[[1]]}], 'test':[{'input':[[2]]}]}


def verify(tmp_path,execute,clock=lambda:1,**kwargs):
    return verify_candidate(SOURCE,source_sha256=SHA,task=kwargs.pop('task',TASK),
        scratch_parent=tmp_path,cutoff_unix=10,config=WorkerConfig(timeout_seconds=120),
        execute=execute,clock=clock,**kwargs)


@pytest.mark.parametrize('status,grid,expected',[('ok',[[9]],'training_mismatch'),
    ('timeout',None,'training_timeout'),('sandbox_error',None,'training_sandbox_error')])
def test_queries_never_execute_after_training_failure_or_unavailability(tmp_path,status,grid,expected):
    seen=[]
    def execute(source,spec,parent,config):
        seen.append(spec['input']);return {'status':status,'grid':grid}
    result=verify(tmp_path,execute)
    assert result['status']==expected and result['candidates'] is None
    assert seen==[[[1]]] and result['training_ok'] is False


def test_real_sandbox_training_then_query_and_source_are_isolated(tmp_path):
    result=verify_candidate(SOURCE,source_sha256=SHA,task=TASK,scratch_parent=tmp_path,
        cutoff_unix=__import__('time').time()+20,config=WorkerConfig(timeout_seconds=15))
    assert result['training_ok'] is True and result['candidates']==[[[2]]]
    assert result['model_feedback'] is False and result['query_answers_loaded'] is False


def test_single_deadline_covers_training_queries_and_worker_return(tmp_path):
    now=[1];seen=[]
    def execute(source,spec,parent,config):
        seen.append(config.timeout_seconds)
        now[0]+=6
        return {'status':'ok','grid':spec['input']}
    result=verify(tmp_path,execute,clock=lambda:now[0])
    assert seen==[9,3]
    assert result['training_ok'] is True and result['status']=='run_cutoff'
    assert result['candidates'] is None


def test_labels_are_rejected_before_execution(tmp_path):
    task={**TASK,'test':[{'input':[[2]],'output':[[2]]}]}
    with pytest.raises(ValueError):
        verify(tmp_path,lambda *args:pytest.fail('execution must not happen'),task=task)


def test_preserves_real_zero_grid_and_both_distinct_baseline_answers():
    assert fill_top_two([[[0]],None],[[[1]],[[2]]])==[[[0]],[[1]]]
    assert fill_top_two([[[0]],[[1]]],[[[2]]])==[[[0]],[[1]]]
    assert fill_top_two([[[1]],[[1]]],[[[1]],[[2]]])==[[[1]],[[2]]]
    assert fill_top_two([None,None],[[[2]],[[1]]])==[[[2]],[[1]]]


def test_real_infinite_candidate_releases_sandbox_at_shared_deadline(tmp_path):
    source=b'def transform(grid):\n    while True: pass\n'
    started=time.monotonic()
    result=verify_candidate(source,source_sha256=hashlib.sha256(source).hexdigest(),
        task=TASK,scratch_parent=tmp_path,cutoff_unix=time.time()+0.2,
        config=WorkerConfig(timeout_seconds=120))
    assert time.monotonic()-started<3
    assert result['status']=='run_cutoff' and result['candidates'] is None
    assert result['query_execution']==[]


def test_frozen_worker_matches_final_verifier_for_stateful_training(tmp_path):
    source=(b'counter=0\n'
            b'def transform(grid):\n'
            b' global counter\n'
            b' counter+=1\n'
            b' return [[counter]]\n')
    task={'train':[{'input':[[0]],'output':[[1]]},
                   {'input':[[0]],'output':[[2]]}],
          'test':[{'input':[[0]]}]}
    common=dict(source_sha256=hashlib.sha256(source).hexdigest(), task=task,
                scratch_parent=tmp_path, cutoff_unix=time.time()+20)
    old=verify_candidate(source, config=WorkerConfig(timeout_seconds=10), **common)
    frozen=verify_candidate_frozen(source, timeout_seconds=10, **common)
    assert old['status']=='training_mismatch'
    assert frozen['status']=='verified'
    assert frozen['training_ok'] is True and frozen['candidates']==[[[1]]]
    assert frozen['fixture_re_materialized'] is True
    assert frozen['model_feedback'] is False and frozen['query_answers_loaded'] is False


def test_frozen_worker_rejects_query_labels_before_execution(tmp_path):
    task={**TASK, 'test':[{'input':[[2]], 'output':[[2]]}]}
    with pytest.raises(ValueError):
        verify_candidate_frozen(SOURCE,source_sha256=SHA,task=task,
                                scratch_parent=tmp_path,cutoff_unix=time.time()+20)


def test_frozen_worker_bounds_training_at_run_cutoff(tmp_path):
    source=b'def transform(grid):\n    while True: pass\n'
    started=time.monotonic()
    result=verify_candidate_frozen(
        source,source_sha256=hashlib.sha256(source).hexdigest(),task=TASK,
        scratch_parent=tmp_path,cutoff_unix=time.time()+0.2,timeout_seconds=10,
    )
    assert time.monotonic()-started<3
    assert result['status']=='run_cutoff' and result['candidates'] is None
    assert result['query_execution']==[]
