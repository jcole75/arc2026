from __future__ import annotations
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import create_opencode_public2h_live_20260918 as builder
import opencode_public2h_lifecycle_20260918 as lifecycle

@pytest.fixture(scope='module')
def built():
    return builder.build()

def extract(source, names, env):
    defs = {n.name:n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
    exec('from __future__ import annotations\n' + '\n'.join(ast.unparse(defs[n]) for n in names), env)

@pytest.fixture
def live(built, tmp_path):
    env = dict(json=json, os=os, hashlib=hashlib, Path=Path, WORK=tmp_path,
        STATE={'competition':{'task_count':3,'query_count':4}}, STARTED=0, MAX_SECONDS=7200,
        HIDDEN_RERUN=False, COMPETITION_MODE='visible_evaluation', now=lambda:100)
    extract(built[0], ['_valid_grid'], env)
    exec((ROOT/'scripts/opencode_public2h_live_20260918.py').read_text(), env)
    return env


def bound(rows):
    return {'payload':{'records':rows},'metadata':{'checkpoint_sequence':1,
        'last_checkpoint_unix':99,'last_checkpoint_submission_sha256':'test'}}

def record(task='a', index=0, grid=None, verified=True):
    return {'task_id':task,'test_index':index,'attempt_1':grid,'attempt_2':None,
        'training_verified':verified,'audit':{'protocol_clean':True}}

def test_placeholder_and_real_zero_are_distinguished(live):
    payload = {'a':[{'attempt_1':[[0]],'attempt_2':[[0]]} for _ in range(4)]}
    rows = [record(grid=[[0]]),record(index=1,grid=[[0]],verified=False)]
    score = {'query_top1_hits':1,'query_top2_hits':2,'official_top2_rate':0.25}
    live['live_checkpoint'](payload,bound(rows),score,'cp',100)
    summary=live['live_summary'](100)
    assert summary['verified_published_queries']==1
    assert summary['query_top2_rate']==0.5 and summary['task_macro_rate']==0.25
    assert (live['WORK']/'live_progress.json').exists()
    assert 'live_reporting_error' not in live['STATE']

@pytest.mark.parametrize('hidden', [False,True])
def test_unavailable_scores_not_invented(live, hidden):
    live['HIDDEN_RERUN']=hidden
    result=live['live_summary'](100)
    assert result['query_top2_hits'] is None and result['query_top2_rate'] is None

@pytest.mark.parametrize('status', ['completed','deadline_censored','worker_error'])
def test_lifecycle_preserves_return_and_exception(tmp_path,status):
    args=NS(records_output=tmp_path/'records.json'); rows=[record(grid=[[4]])]
    rows[0]['stages']=[{'model_result':{'timed_out':status=='deadline_censored'}}]
    rows[0]['training_verified']=status=='completed'
    def work(job,challenges,local,endpoint):
        assert not hasattr(args,'_lifecycle_task_id')
        if status=='worker_error': raise ValueError('expected')
        return rows
    wrapped=lifecycle.instrument_job(work)
    if status=='worker_error':
        with pytest.raises(ValueError,match='expected'): wrapped({'task_id':'a'},{'a':{'test':[{}]}},args,'local')
    else:
        assert wrapped({'task_id':'a'},{'a':{'test':[{}]}},args,'local') is rows
    saved=json.loads(next((tmp_path/'lifecycle').glob('*.json')).read_text())
    assert saved['status']==status

def test_stage_wrap_preserves_result(tmp_path):
    result={'model_result':{'usage':{'steps':2}},'seconds':1}
    wrapped=lifecycle.instrument_stage(lambda *a,**kw:result)
    args=NS(records_output=tmp_path/'records.json',_lifecycle_task_id='a')
    assert wrapped(tmp_path,args=args,name='no_write_rescue') is result
    item=json.loads(next((tmp_path/'lifecycle').glob('*.json')).read_text())
    assert item['last_stage']=='no_write_rescue' and item['last_stage_steps']==2

def test_snapshot_uses_checkpoint_before_boundary(live):
    live['LIVE_HISTORY'][:]=[{'checkpoint_unix':3599,'checkpoint_id':'before'},
                             {'checkpoint_unix':3602,'checkpoint_id':'after'}]
    live['live_milestones']({'elapsed_seconds':3603},final=False)
    snap=json.loads((live['WORK']/'snapshot_0060m.json').read_text())
    assert snap['checkpoint_at_or_before_target']['checkpoint_id']=='before'
    assert snap['observation_lag_seconds']==3

def test_final_snapshot_does_not_claim_full_elapsed_budget(live):
    live['live_milestones']({'elapsed_seconds':6900},final=True)
    snap=json.loads((live['WORK']/'snapshot_0120m.json').read_text())
    assert snap['run_finished_before_target'] and snap['elapsed_seconds']==6900

def test_heartbeat_is_throttled(live,capsys):
    live['live_tick'](); live['live_tick']()
    assert capsys.readouterr().out.count('ARC_LIVE ')==1
    live['now']=lambda:131
    live['live_tick']()
    assert capsys.readouterr().out.count('ARC_LIVE ')==1

def test_hidden_scorer_never_launches_or_reads(built):
    process=Mock(side_effect=AssertionError('must not execute'))
    env={'PUBLIC_SCORE_CONTEXT':{'solutions_path':'never-read'},'HIDDEN_RERUN':True,
         'COMPETITION_MODE':'hidden_test','subprocess':NS(run=process)}
    extract(built[0],['_score_checkpoint_isolated'],env)
    assert env['_score_checkpoint_isolated'](directory=None,checkpoint_id=None,
        submission_path=None,records_path=None,metadata={},observed=0) is None
    process.assert_not_called()

def test_diagnostic_refuses_competition_rerun(built):
    tree=ast.parse(built[0]); gate=next(n for n in tree.body if isinstance(n,ast.If)
        and isinstance(n.test,ast.Name) and n.test.id=='HIDDEN_RERUN')
    with pytest.raises(RuntimeError,match='refuses'):
        exec(ast.unparse(gate),{'HIDDEN_RERUN':True})
    exec(ast.unparse(gate),{'HIDDEN_RERUN':False})

def test_solver_settings_and_bodies_unchanged(built):
    import base64,gzip,io,tarfile
    original=json.loads(builder.SOURCE.read_text())
    source=''.join(original['cells'][1]['source'])
    def defs(text):
        return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
    for name in ['start_server','runner_command','_competition_file','_load_challenges',
                 '_score_checkpoint_isolated','_prepare_public_score_context']:
        assert defs(source)[name]==defs(built[0])[name],name
    constants=next(ast.literal_eval(n.value) for n in ast.parse(source).body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='CONSTANTS' for t in n.targets))
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(base64.b64decode(constants['BUNDLE_B64']))),mode='r:gz') as tar:
        for path,fn in [('scripts/run_nvarc_opencode_fallback.py','_evaluate_job'),
                        ('scripts/eval_opencode_precommit_reconcile_arc2.py','run_stage')]:
            old=tar.extractfile(path).read().decode()
            assert defs(old)[fn]==defs(built[1][path].decode())[fn]
        assert built[1]['COMMANDS.json']==tar.extractfile('COMMANDS.json').read()
    assert 'if HIDDEN_RERUN:' in built[0]

def test_manifest_and_rebuild(built):
    for line in built[1]['SHA256SUMS'].decode().splitlines():
        digest,name=line.split(None,1)
        assert hashlib.sha256(built[1][name]).hexdigest()==digest
    previous=builder.OUT.read_bytes(); builder.build()
    assert builder.OUT.read_bytes()==previous
