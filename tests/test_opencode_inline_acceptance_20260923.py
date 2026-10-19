import ast
import json
import os
import io
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import hashlib

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import opencode_inline_acceptance_20260923 as acceptance
import create_readable_opencode_l4_notebooks_20260922 as builder


def test_hidden_does_not_probe_public_files(tmp_path,monkeypatch):
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN','true')
    monkeypatch.setenv('ARC_INLINE_PUBLIC_VALIDATION','1')
    def reject(*args,**kwargs):raise AssertionError('hidden run touched public files')
    monkeypatch.setattr(Path,'is_file',reject)
    monkeypatch.setattr(Path,'read_text',reject)
    info=acceptance.prepare_inline_acceptance('ensemble',working=tmp_path,roots=[tmp_path])
    assert info['enabled'] is False
    assert 'ARC_INLINE_PUBLIC_VALIDATION' not in os.environ
    assert acceptance.finish_inline_acceptance(info,{},tmp_path,working=tmp_path) is None


def test_public_panel_and_primary_are_separate(tmp_path,monkeypatch):
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN','false')
    for key in ('ARC_INLINE_PUBLIC_VALIDATION','ARC_INLINE_CHALLENGES','ARC_INLINE_PRIMARY_STOP'):
        monkeypatch.delenv(key,raising=False)
    ids=['67a3c6ac','3c9b0459','0d3d703e']
    data={key:{'train':[{'input':[[1]],'output':[[2]]}],
               'test':[{'input':[[3]],'output':[[9]]}]} for key in ids}
    source=tmp_path/'arc-agi_training_challenges.json'
    source.write_text(json.dumps(data))
    info=acceptance.prepare_inline_acceptance('ensemble',working=tmp_path,roots=[tmp_path])
    panel=json.loads(Path(info['challenge_path']).read_text())
    assert set(panel)==set(ids)
    assert all(row=={'input':[[3]]} for task in panel.values() for row in task['test'])
    assert info['primary_task_ids']==['67a3c6ac']
    assert not Path(info['solutions_path']).exists()
    clock=json.loads((tmp_path/'nvarc_opencode_clock.json').read_text())
    assert clock['hard_stop']-clock['start']==2400


@pytest.mark.parametrize('kind',['opencode','ensemble'])
def test_production_entry_and_public_model_execution(kind):
    notebook,_=builder.readable_notebook(kind)
    sources=[builder.source(cell) for cell in notebook['cells'] if cell['cell_type']=='code']
    runtime=sources[-1]
    assert 'Public-only diagnostic refuses competition reruns' not in runtime
    assert 'finish_inline_acceptance(INLINE_VALIDATION_INFO, STATE, WORK)' in runtime
    funcs=[n.name for n in ast.parse(runtime).body if isinstance(n,ast.FunctionDef)]
    assert len(funcs)==len(set(funcs))
    for source in sources:
        compile(source.split('\n',1)[1] if source.startswith('%%writefile ') else source,'notebook','exec')
    if kind=='ensemble':
        assert 'if not HIDDEN_RERUN and not INLINE_VALIDATION_INFO.get("enabled"):' in runtime
        settings=next(s for s in sources if s.startswith('%%writefile settings.py')).split('\n',1)[1]
        assert 'PUBLIC_VALIDATION = not is_rerun()' in settings
        assert 'float(clock["hard_stop"])' in settings
        publisher=next(s for s in sources if s.startswith('%%writefile make_submission.py')).split('\n',1)[1]
        assert 'if not (CFG.is_rerun() or CFG.PUBLIC_VALIDATION) and os.path.exists(CFG.solutions_path()):' in publisher
        execution=next(s for s in sources if 'def _patch_run_all_for_starter_receipt(' in s)
        assert 'if not (CFG.is_rerun() or CFG.PUBLIC_VALIDATION):' in execution
    else:
        assert '"25ff71a9"' in sources[0]


def test_full_shape_output_alone_cannot_pass(tmp_path,monkeypatch):
    monkeypatch.delenv('KAGGLE_IS_COMPETITION_RERUN',raising=False)
    (tmp_path/'submission.json').write_text(json.dumps({'a':[{'attempt_1':[[2]],'attempt_2':[[2]]}]}))
    info={'enabled':True,'scope':'engineering','kind':'opencode','task_ids':['a'],
          'started_unix':acceptance.time.time(),'max_seconds':2400,'solutions_path':str(tmp_path/'missing.json')}
    with pytest.raises(RuntimeError,match='integration checks failed'):
        acceptance.finish_inline_acceptance(info,{'phases':{'competition':{'returncode':0}}},tmp_path,working=tmp_path)
    assert json.loads((tmp_path/'INLINE_ACCEPTANCE.json').read_text())['checks']['model_produced_verified_solver'] is False


def test_gpu_reserve_accounts_for_four_devices():
    from push_readable_opencode_validation_20260923 import REQUIRED_HOURS,GPU_RESERVE_HOURS,TIMEOUT_SECONDS,required_hours
    assert REQUIRED_HOURS - 4 * TIMEOUT_SECONDS/3600 > GPU_RESERVE_HOURS == 10
    assert required_hours(1) - 2 * 4 * TIMEOUT_SECONDS/3600 > GPU_RESERVE_HOURS


def test_primary_deadline_cannot_restart_twelve_hour_clock():
    notebook,_=builder.readable_notebook('ensemble')
    source=next(builder.source(cell) for cell in notebook['cells']
                if builder.source(cell).startswith('%%writefile settings.py')).split('\n',1)[1]
    function=next(node for node in ast.parse(source).body
                  if isinstance(node,ast.FunctionDef) and node.name=='compute_end_time')
    now=[36000]
    scope={'PUBLIC_VALIDATION':False,'TOTAL_RUN_SECONDS':43200,'TIMEOUT_SAFETY_SECONDS':600,
           'time':SimpleNamespace(time=lambda:now[0]),
           'os':SimpleNamespace(path=SimpleNamespace(isfile=lambda path:True),
                                environ={'ARC_INLINE_PRIMARY_STOP':'600'}),
           'open':lambda path:io.StringIO(json.dumps({'start':0,'hard_stop':43200}))}
    exec(compile(ast.Module(body=[function],type_ignores=[]),'embedded-clock','exec'),scope)
    assert scope['compute_end_time']()==42600
    now[0]=42000
    assert scope['compute_end_time']()==42600
    scope['PUBLIC_VALIDATION']=True
    assert scope['compute_end_time']()==600


@pytest.mark.parametrize('kind',['opencode','ensemble'])
def test_hidden_input_routing_ignores_stale_public_panel(kind,monkeypatch):
    notebook,_=builder.readable_notebook(kind)
    runtime=builder.source(notebook['cells'][-1])
    node=next(n for n in ast.parse(runtime).body
              if isinstance(n,ast.FunctionDef) and n.name=='_competition_file')
    scope={'Path':Path,'HIDDEN_RERUN':True,
           'INLINE_VALIDATION_INFO':{'enabled':True,'challenge_path':'/public-integration-panel.json'}}
    monkeypatch.setattr(Path,'is_file',lambda p:p.name=='arc-agi_test_challenges.json')
    exec(compile(ast.Module(body=[node],type_ignores=[]),'embedded-input-route','exec'),scope)
    assert scope['_competition_file']('hidden_test' if kind=='opencode' else True).name=='arc-agi_test_challenges.json'
    scope['HIDDEN_RERUN']=False
    assert str(scope['_competition_file']('visible_evaluation' if kind=='opencode' else False))=='/public-integration-panel.json'


@pytest.mark.parametrize('failure',[None,'changed_primary','missing_task'])
def test_optional_opencode_failure_preserves_only_valid_primary(tmp_path,failure):
    notebook,_=builder.readable_notebook('ensemble')
    runtime=builder.source(notebook['cells'][-1])
    names={'_valid_grid','_valid_submission','_retained_primary_slots',
           'require_preserved_primary_after_failure'}
    nodes=[node for node in ast.parse(runtime).body
           if isinstance(node,ast.FunctionDef) and node.name in names]
    primary={'a':[{'attempt_1':[[2]],'attempt_2':[[0]]}],
             'b':[{'attempt_1':[[0]],'attempt_2':[[0]]}]}
    candidate=json.loads(json.dumps(primary))
    candidate['b'][0]['attempt_1']=[[4]]
    if failure=='changed_primary':candidate['a'][0]['attempt_1']=[[5]]
    if failure=='missing_task':del candidate['b']
    (tmp_path/'nvarc_submission.json').write_text(json.dumps(primary))
    (tmp_path/'submission.json').write_text(json.dumps(candidate))
    (tmp_path/'nvarc_slot_report.json').write_text(json.dumps({'slots':{
        'a':[{'kept':['attempt_1']}],'b':[{'kept':[]}]}}))
    receipts={}
    state={'status':'error','error':'server stopped'}
    scope={'json':json,'Path':lambda path:tmp_path/Path(path).name,
           'ROOT_SUBMISSION':tmp_path/'submission.json','STATE':state,
           '_competition_file':lambda hidden:'hidden_input.json',
           '_load_challenges':lambda path:{key:{'test':[{'input':[[1]]}]} for key in primary},
           'write_json':lambda name,payload:receipts.update({name:payload})}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'hidden-recovery','exec'),scope)
    if failure:
        with pytest.raises(RuntimeError):scope['require_preserved_primary_after_failure']()
        assert not receipts
    else:
        scope['require_preserved_primary_after_failure']()
        assert receipts['FINAL_RECEIPT.json']['optional_opencode_failure_recovery']=={
            'valid_submission_preserved':True,'retained_slots_checked':1,
            'opencode_status':'error','opencode_error':'server stopped'}
        assert json.loads((tmp_path/'submission.json').read_text())==candidate


@pytest.mark.parametrize('tamper',[False,True])
def test_real_handoff_preserves_receipt_bytes_and_rejects_changes(tmp_path,monkeypatch,tamper):
    notebook,_=builder.readable_notebook('ensemble')
    sources=[builder.source(cell) for cell in notebook['cells']]
    helper_source=next(s for s in sources if s.startswith('%%writefile ') and
        s.splitlines()[0].endswith('/src/modules/nvarc_opencode_ensemble.py')).split('\n',1)[1]
    module=ModuleType('src.modules.nvarc_opencode_ensemble')
    monkeypatch.setitem(sys.modules,module.__name__,module)
    exec(compile(helper_source,'actual-inline-ensemble-helper','exec'),module.__dict__)
    primary={'a':[{'attempt_1':[[2]],'attempt_2':[[0]]}],
             'b':[{'attempt_1':[[0]],'attempt_2':[[0]]},
                  {'attempt_1':[[0]],'attempt_2':[[0]]}]}
    # Match the real publisher: valid JSON without a final newline. The old
    # atomic JSON rewrite added one and made the strict receipt gate fail.
    raw=json.dumps(primary,indent=2).encode()
    (tmp_path/'submission.json').write_bytes(raw)
    (tmp_path/'nvarc_primary_process_receipt.json').write_text(json.dumps({
        'status':'success','process_returncode':0,'starter_returncode':0,
        'usable_nonzero_grid_count':1,'submission_sha256':hashlib.sha256(raw).hexdigest()}))
    challenges={key:{'train':[{'input':[[1]],'output':[[2]]}],
                    'test':[{'input':[[3]]} for row in rows]} for key,rows in primary.items()}
    challenge_path=tmp_path/'challenges.json'
    challenge_path.write_text(json.dumps(challenges))
    cfg=ModuleType('settings')
    cfg.is_rerun=lambda:True
    cfg.PUBLIC_VALIDATION=False
    cfg.challenges_path=lambda:str(challenge_path)
    cfg.OUTPUT_DIR=str(tmp_path/'inference_outputs')
    Path(cfg.OUTPUT_DIR).mkdir()
    monkeypatch.setitem(sys.modules,'settings',cfg)
    primary_cell=next(s for s in sources if 'def _patch_run_all_for_starter_receipt(' in s)
    write_bytes=next(node for node in ast.parse(primary_cell).body
        if isinstance(node,ast.FunctionDef) and node.name=='_atomic_write_bytes')
    scope={'Path':Path}
    exec(compile(ast.Module(body=[write_bytes],type_ignores=[]),'primary-file-writer','exec'),scope)
    handoff=next(s for s in sources if 'Published raw NVARC fail-safe submission:' in s)
    gate=next(s for s in sources if 'submission does not match successful NVARC primary receipt' in s)
    handoff=handoff.replace('/kaggle/working',str(tmp_path))
    gate=gate.replace('/kaggle/working',str(tmp_path))
    exec(compile(handoff,'actual-handoff-cell','exec'),scope)
    assert (tmp_path/'nvarc_submission.json').read_bytes()==raw
    assert (tmp_path/'submission.json').read_bytes()==raw
    if tamper:
        altered=json.loads(raw)
        altered['a'][0]['attempt_1']=[[9]]
        (tmp_path/'submission.json').write_text(json.dumps(altered))
        with pytest.raises(RuntimeError,match='does not match successful NVARC primary receipt'):
            exec(compile(gate,'actual-handoff-gate','exec'),scope)
    else:
        exec(compile(gate,'actual-handoff-gate','exec'),scope)
        assert {job['task_id'] for job in scope['jobs']}=={'a','b'}
