import copy
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('rlvr_fresh_policy')


def comparison(policy, second=11):
    coverage = {'returned_outputs':50,'model_attempted_outputs':50,
                'execution_error_outputs':0,'deadline_skipped_outputs':0}
    def arm(hits):
        return {'score':{'total_outputs':50,'correct_top2':hits,'charged_seconds':3600,
                         'correct_outputs_per_hour':hits},
                'execution':{'valid':True,'coverage':coverage.copy()},
                'capture':{'valid':True,'model_ids':['qwen38-nvfp4']}}
    return {'status':'complete','plan':{'policy':policy.POLICY,'comparison':'optional_second_answer',
        'presentation_by_arm':{'base':'external','second':'external'},
        'second_answer_by_arm':{'base':False,'second':True},'system_prompt_date_iso':'2026-09-24'},
        'arms':{'base':arm(9),'second':arm(second)}}


@pytest.mark.parametrize('hits, selected',[(8,False),(9,False),(10,True)])
def test_policy_choice_requires_more_full_denominator_solves_per_hour(policy,hits,selected):
    assert policy.select_policy(comparison(policy,hits))['second_answer_phase'] is selected


@pytest.mark.parametrize('kind',['failed','missing_attempt','deadline','clock','route','sampling','rate'])
def test_parent_selection_fails_closed(policy,kind):
    value = copy.deepcopy(comparison(policy))
    arm = value['arms']['second']
    if kind == 'failed': value['status'] = 'failed'
    if kind == 'missing_attempt': arm['execution']['coverage']['model_attempted_outputs'] = 49
    if kind == 'deadline': arm['execution']['coverage']['deadline_skipped_outputs'] = 1
    if kind == 'clock': arm['score']['charged_seconds'] = 3700
    if kind == 'route': arm['capture']['model_ids'] = ['ignored_adapter']
    if kind == 'sampling': value['plan']['policy']['sampling']['top_k'] = -1
    if kind == 'rate': arm['score']['correct_outputs_per_hour'] = float('nan')
    with pytest.raises(ValueError): policy.select_policy(value)


def test_query_presentation_is_independent_and_keeps_all_inputs_once(policy):
    task = {'train':[{'input':[[1]],'output':[[2]]}], 'test':[{'input':[[1,0]]},{'input':[[3]]}]}
    prompt = policy.query_block(task)
    assert 'Test input 0 (shape 1x2):\n10\nTest output 0:' in prompt
    assert 'Test input 1 (shape 1x1):\n3\nTest output 1:' in prompt
    assert 'Example 1' not in prompt
    template = {'prompt_prefix':'fixed instructions\n','canary_prompt':'old',
                'canary_wrapper':'native old ending'}
    ref = policy.task_reference(template,'new',task)
    assert ref['prompts']['new'] == 'fixed instructions\n'+prompt
    assert ref['control_users']['new'] == 'native '+ref['prompts']['new']+' ending'
    task['test'][0]['output'] = [[9]]
    with pytest.raises(ValueError,match='labels'): policy.query_block(task)


def test_curriculum_all_sizes_balanced_without_canary_or_hidden_labels(policy):
    tasks = {f'{s}{i}':{'train':[{'input':[[0]*(i+1)],'output':[[1]]}], 'test':[{'input':[[0]]}]}
             for s in ('e','t') for i in range(8)}
    source = {tid:'official_evaluation' if tid.startswith('e') else 'official_training' for tid in tasks}
    value = policy.balanced_curriculum(tasks,{'source_by_task':source},7,exclude=())
    assert len(set(value['task_order'])) == len(tasks)
    assert [source[t] for t in value['task_order'][:8]] == ['official_evaluation','official_training']*4
    assert [r['size_quartile'] for r in value['rows'][:8]] == [0,0,1,1,2,2,3,3]


def test_both_sources_are_independently_selected_and_foreign_second_rejected():
    from scripts.rlvr_host_verifier import phase_records
    first = {'task_id':'x','test_index':0,'source_written':True,'solver_source_final':'first'}
    second = {**first,'solver_source_final':'second'}
    row = {**first,'second_answer':{'attempted':True},'second_answer_record':second}
    assert phase_records([row],'x',1)[0]['solver_source_final'] == 'first'
    assert phase_records([row],'x',1,'second')[0]['solver_source_final'] == 'second'
    row['second_answer_record']['task_id'] = 'foreign'
    with pytest.raises(ValueError,match='crossed'): phase_records([row],'x',1,'second')
    with pytest.raises(ValueError,match='incomplete'): phase_records([row],'x',2)
    with pytest.raises(ValueError): phase_records([],'x',0)


@pytest.mark.parametrize('change',['optimizer','prefix','backend','same_adapter','zero_gradient'])
def test_optimizer_receipt_alone_cannot_accept_fresh_training(policy,change):
    value = {'status':'PASS','native_rl_update':True,'optimizer_updates':1,'optimizer_state_preserved':False,
        'full_gradient_coverage':True,'adapter_sha256':'new','changed_adapter_tensors':496,
        'backend_audit':{'usable_with_correction':True,'gradient_selection':{'selected_fraction':1,'skipped_requests':0}},
        'gradient_norm':.2,'loss':-.1}
    preflight = {'max_sequence_tokens':65536,'dropped_tokens':0}
    assert policy.require_update(value,preflight,original_sha='old')
    if change == 'optimizer': value['optimizer_state_preserved'] = True
    if change == 'prefix': preflight['dropped_tokens'] = 1
    if change == 'backend': value['backend_audit']['usable_with_correction'] = False
    if change == 'same_adapter': value['adapter_sha256'] = 'old'
    if change == 'zero_gradient': value['gradient_norm'] = 0
    with pytest.raises(ValueError): policy.require_update(value,preflight,original_sha='old')


def test_manifest_rejects_mutated_or_escape_paths(policy,tmp_path):
    p = tmp_path/'code.py'; p.write_text('original')
    manifest = tmp_path/'SHA256SUMS'
    manifest.write_text(policy.digest(p)+'  code.py\n')
    policy.verify_manifest(tmp_path)
    p.write_text('changed')
    with pytest.raises(ValueError): policy.verify_manifest(tmp_path)
    manifest.write_text('0'*64+'  ../foreign.py\n')
    with pytest.raises(ValueError): policy.verify_manifest(tmp_path)


def test_failed_parent_cannot_dispatch_controller(policy,monkeypatch,tmp_path):
    controller = importlib.import_module('run_arc2_fresh_rl_acceptance_20260924')
    from types import SimpleNamespace
    monkeypatch.setattr(controller,'read_json',lambda path:{'phase':'failed'})
    monkeypatch.setattr(controller.subprocess,'run',lambda *a,**kw:
        SimpleNamespace(stdout='ActiveState=inactive\nExecMainStatus=1\n'))
    with pytest.raises(RuntimeError,match='R59 failed'):
        controller.wait_parent(tmp_path)


def test_longer_bounded_native_gate_still_requires_verified_solver(policy,monkeypatch,tmp_path):
    controller=importlib.import_module('run_arc2_fresh_rl_acceptance_20260924')
    seen=[]
    def episode(*args,**kwargs):
        seen.append(kwargs['seconds'])
        return {'valid':True,'host_phase_receipts':{'first':{'metrics':{'training_perfect':False}}}}
    monkeypatch.setattr(controller,'run_episode',episode)
    p={'second_answer_phase':False,'native_gate_seconds':600}
    with pytest.raises(RuntimeError,match='verification gate failed'):
        controller.native_gate(tmp_path,{controller.CANARY:{}},tmp_path,p,{},1)
    assert seen==[600]
    p['native_gate_seconds']=601
    with pytest.raises(ValueError,match='between 300 and 600'):
        controller.native_gate(tmp_path,{controller.CANARY:{}},tmp_path,p,{},1)
    assert seen==[600]
    assert not (tmp_path/'DISPATCH_RECEIPT.json').exists()
