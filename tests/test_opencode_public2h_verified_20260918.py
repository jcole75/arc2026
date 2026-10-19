"""CPU-only diagnostic gates: no model launch and no Kaggle submission."""
from __future__ import annotations
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest
ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def built():
    return load('create_opencode_kaggle_public2h_verified_20260918').build()


def extract(source, names, env):
    nodes = {n.name:n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    exec('from __future__ import annotations\n' + '\n'.join(ast.unparse(nodes[n]) for n in names), env)

@pytest.fixture
def live(built, tmp_path):
    env = dict(Path=Path, json=json, os=os, hashlib=hashlib, STARTED=0.0,
        WORK=tmp_path, HIDDEN_RERUN=False, COMPETITION_MODE='visible_evaluation',
        META={'visible_max_seconds':7200}, STATE={'competition':{'task_count':2,'query_count':3}},
        now=lambda:100.0)
    extract(built[0], ['_valid_grid'], env)
    exec((ROOT/'scripts/opencode_public2h_live_verified_20260918.py').read_text(), env)
    return env


def report(env, *, hidden=False):
    env['HIDDEN_RERUN'] = hidden
    payload = {'a':[{'attempt_1':[[0]],'attempt_2':[[0]]},
                    {'attempt_1':[[0]],'attempt_2':[[0]]}],
               'b':[{'attempt_1':[[0]],'attempt_2':[[0]]}]}
    row = {'task_id':'a','test_index':0,'attempt_1':[[0]],'attempt_2':[[0]],
           'training_verified':True,'audit':{'protocol_clean':True}}
    bound = {'payload':{'records':[row]},'metadata':{'checkpoint_sequence':1,
             'last_checkpoint_unix':99,'last_checkpoint_submission_sha256':'example'}}
    score = {'query_top1_hits':1,'query_top2_hits':1,'official_top2_rate':0.25}
    env['live_checkpoint'](payload,bound,score,'example',100)
    assert 'live_reporting_error' not in env['STATE']
    return env['live_summary'](100)


def test_all_zero_prediction_counted_but_placeholders_not_counted(live, capsys):
    result = report(live)
    assert result['checkpoint']['verified_published_queries'] == 1
    assert result['query_top2_percent'] == pytest.approx(100/3)
    assert result['task_macro_percent'] == 25
    assert '1/3 (33.33%)' in capsys.readouterr().out


def test_hidden_report_never_displays_supplied_score(live, capsys):
    result = report(live, hidden=True)
    assert result['query_top2_percent'] is None
    assert result['task_macro_percent'] is None
    assert result['checkpoint']['query_top2_hits'] is None
    assert 'N/A - hidden_rerun' in capsys.readouterr().out


def test_periodic_reporting_and_real_milestone_times(live, capsys):
    report(live); capsys.readouterr()
    live['now'] = lambda:120.0
    live['live_tick']()
    assert not capsys.readouterr().out
    live['now'] = lambda:3603.0
    live['live_tick']()
    assert 'ARC_LIVE' in capsys.readouterr().out
    snap = json.loads((live['WORK']/'live/snapshots/3600.json').read_text())
    assert snap['actually_observed_elapsed_seconds'] == 3603
    assert snap['checkpoint']['checkpoint_unix'] == 99
    live['now'] = lambda:7000.0
    live['live_tick'](final=True)
    snap = json.loads((live['WORK']/'live/snapshots/final.json').read_text())
    assert snap['nominal_budget_seconds'] == 7200
    assert snap['actually_observed_elapsed_seconds'] == 7000

@pytest.mark.parametrize('timed_out,verified,status', [
    (False,True,'completed'),(False,False,'completed'),
    (True,False,'deadline_censored'),(True,True,'completed')])
def test_lifecycle_passthrough_and_censoring(tmp_path,timed_out,verified,status):
    module = load('opencode_public2h_lifecycle_verified_20260918')
    records = [{'training_verified':verified,'source_written':verified,
                'stages':[{'model_result':{'timed_out':timed_out}}]}]
    original = NS(records_output=tmp_path/'records.json', untouched='sentinel')
    observed = []
    def worker(job, challenges, args, endpoint):
        observed.append(args)
        assert args.untouched == original.untouched and endpoint == 'local'
        return records
    result = module.instrument_job(worker)({'task_id':'a'},{'a':{'test':[{}]}},original,'local')
    assert result is records
    assert observed[0] is not original and not hasattr(original,'_lifecycle_task_id')
    files = list((tmp_path/'lifecycle').glob('*.json'))
    assert len(files) == 1 and json.loads(files[0].read_text())['status'] == status
    events = files[0].with_suffix('.events.jsonl').read_text().splitlines()
    assert len(events) == 2
    assert json.loads(events[0])['status'] == 'running'


def test_lifecycle_worker_error_rethrown(tmp_path):
    module = load('opencode_public2h_lifecycle_verified_20260918')
    worker = Mock(side_effect=ValueError('original failure'))
    with pytest.raises(ValueError, match='original failure'):
        module.instrument_job(worker)({'task_id':'a'},{'a':{'test':[{}]}},
                                     NS(records_output=tmp_path/'records.json'),'local')

def test_lifecycle_counts_separate_censored_from_completed(live):
    directory = live['WORK']/'competition/lifecycle'; directory.mkdir(parents=True)
    for name,status in [('a','completed'),('b','deadline_censored')]:
        (directory/(name+'.json')).write_text(json.dumps({'task_id':name,'status':status,
            'started_unix':10,'finished_unix':90,'training_verified':status=='completed'}))
    summary = live['live_summary'](100)
    assert summary['completed'] == 1 and summary['censored'] == 1
    assert summary['active'] == 0 and summary['unstarted'] == 0


def test_hidden_score_guard_has_no_io(built):
    env = dict(PUBLIC_SCORE_CONTEXT={'solutions_path':'must_not_open'},
        COMPETITION_MODE='hidden_test',HIDDEN_RERUN=True,subprocess=Mock(),Path=Mock())
    extract(built[0], ['_score_checkpoint_isolated','_prepare_public_score_context'],env)
    assert env['_score_checkpoint_isolated'](directory=None,checkpoint_id='x',
        submission_path=None,records_path=None,metadata={},observed=0) is None
    with pytest.raises(RuntimeError,match='disabled'):
        env['_prepare_public_score_context'](None,None)
    env['subprocess'].run.assert_not_called(); env['Path'].assert_not_called()
    gate = next(n for n in ast.parse(built[0]).body if isinstance(n,ast.If)
        and isinstance(n.test,ast.Name) and n.test.id=='HIDDEN_RERUN')
    with pytest.raises(RuntimeError,match='Public-only'):
        exec(compile(ast.Module(body=[gate],type_ignores=[]),'<guard>','exec'),{'HIDDEN_RERUN':True})


def assignments(source):
    return {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(source).body
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
            and n.targets[0].id in ('CONSTANTS','PUBLIC_SCORE_WORKER_SOURCE')}

def test_real_scorer_credits_attempt_two_with_full_denominator(built):
    worker = assignments(built[0])['PUBLIC_SCORE_WORKER_SOURCE']
    env = {'__name__':'cpu_scorer'}; exec(worker, env)
    panel = {'a':{'train':[],'test':[{'input':[[1]]},{'input':[[2]]}]},
             'b':{'train':[],'test':[{'input':[[3]]}]}}
    predictions = {'a':[{'attempt_1':[[1]],'attempt_2':[[9]]},
                       {'attempt_1':[[0]],'attempt_2':[[0]]}],
                   'b':[{'attempt_1':[[0]],'attempt_2':[[0]]}]}
    result = env['score_public_checkpoint'](panel=panel,solutions={'a':[[[9]],[[8]]],'b':[[[7]]]},
        submission=predictions,records=None,started_unix=0,observed_unix=1)
    assert result['query_top1_hits'] == 0 and result['query_top2_hits'] == 1
    assert result['query_count'] == 3 and result['official_top2_rate'] == 0.25


def test_inference_functions_and_scoring_unchanged(built):
    baseline = ''.join(json.loads((ROOT/'notebooks/arc2026-opencode-l4x4-repaired-20260918.ipynb').read_text())['cells'][1]['source'])
    def funcs(source):
        return {n.name:ast.dump(n) for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
    old, new = funcs(baseline), funcs(built[0])
    for name in ('runner_command','start_server','model_admission_request','_load_challenges',
                 '_valid_submission','_atomic_submission','_mirror_submission','run_runner'):
        assert old[name] == new[name], name
    assert assignments(baseline)['PUBLIC_SCORE_WORKER_SOURCE'] == assignments(built[0])['PUBLIC_SCORE_WORKER_SOURCE']
    meta = assignments(built[0])['CONSTANTS']['METADATA']
    assert meta['visible_max_seconds'] == 7200 and meta['concurrency'] == 8
    assert meta['context_size'] == 65536 and meta['root_output_limit'] == 32768
    assert meta['visible_archive_reserve_seconds'] == 180
    assert meta['publication_drain_seconds'] == 120

def test_bundled_solver_changes_are_telemetry_decorators_only(built):
    import base64, gzip, io, tarfile
    baseline = ''.join(json.loads((ROOT/'notebooks/arc2026-opencode-l4x4-repaired-20260918.ipynb').read_text())['cells'][1]['source'])
    constants = assignments(baseline)['CONSTANTS']
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(base64.b64decode(constants['BUNDLE_B64']))),mode='r:gz') as tar:
        old = {m.name:tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    for filename,decorator in [('scripts/run_nvarc_opencode_fallback.py','instrument_job'),
                              ('scripts/eval_opencode_precommit_reconcile_arc2.py','instrument_stage')]:
        addition = f'from opencode_public2h_lifecycle_verified_20260918 import {decorator}\n\n@{decorator}\n'
        assert built[1][filename].decode().replace(addition,'').encode() == old[filename]
    for line in built[1]['SHA256SUMS'].decode().splitlines():
        sha,name = line.split(None,1)
        assert hashlib.sha256(built[1][name]).hexdigest() == sha


def test_rebuild_and_private_metadata(built):
    module = load('create_opencode_kaggle_public2h_verified_20260918')
    original = module.OUT.read_bytes()
    module.build()
    assert module.OUT.read_bytes() == original
    meta = json.loads((module.DIST/'kernel-metadata.json').read_text())
    assert meta['is_private'] is True and meta['enable_internet'] is False
    assert meta['id'] == 'jcole75/opencode-public2h-live-verified-20260918'
    assert 'id_no' not in meta
