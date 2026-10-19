import copy
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def posteval(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('run_arc2_fresh_rl_posteval_20260924')


def accepted(e):
    panel={f't{i}':{'test':[{}]*(2 if i<20 else 1)} for i in range(30)}
    keys=[(tid,i) for tid,t in panel.items() for i in range(len(t['test']))]
    plan={'comparison':'fresh_rl_two','accepted_update_count':2,'bundle_sha256':e.PARENT_SHA,
        'dataset_sha256':e.DATA_SHA,'policy':copy.deepcopy(e.POLICY),'reused_control':False,
        'optimizer_updates_permitted':0,'maximum_seconds_per_arm':3600,'concurrency':15,
        'seed':2026092301,'system_prompt_date_iso':'2026-09-24',
        'arm_model_routes':e.evaluation.ARM_ROUTES.copy(),
        'presentation_by_arm':{'base':'external','trained':'external'},
        'second_answer_by_arm':{'base':False,'trained':False},'lora_enabled_in_both_arms':True}
    arms={}
    for arm,indices in [('trained',set(range(10))),('base',set(range(5))|set(range(10,16)))]:
        coverage={'returned_outputs':50,'model_attempted_outputs':50,'execution_error_outputs':0,
            'deadline_skipped_outputs':0,'pending_outputs':0,'not_model_attempted_outputs':0,
            'solver_written_outputs':25,'training_verified_outputs':20}
        score={**coverage,'task_count':30,'total_outputs':50,'correct_top1':len(indices),
            'correct_top2':len(indices),'charged_seconds':3580.,
            'correct_outputs_per_hour':len(indices)*3600/3580.,'tokens':{},
            'rows':[{'task_id':tid,'test_index':i,'top1':j in indices,'top2':j in indices}
                    for j,(tid,i) in enumerate(keys)]}
        arms[arm]={'score':score,'execution':{'valid':True,'coverage':coverage,
            'task_prompt_sha256':{tid:'same' for tid in panel}},
            'capture':{'valid':True,'model_ids':[e.evaluation.ARM_ROUTES[arm]],
                'system_prompt_sha256':['fixed'],'tool_schema_sha256':['same']}}
    pair={k:[list(row) for row in v] for k,v in e.evaluation.require_pair(arms,panel).items()}
    return {'status':'complete','plan':plan,'arms':arms,**pair},plan,{'phase':'completed'}, {'ActiveState':'inactive','ExecMainStatus':'0'},panel


@pytest.mark.parametrize('defect',['none','pending','failed_pair','running','exit_failure','reused_base',
    'four_update_label','sampling','duplicate_row','missing_row','incorrect_score','clock','rate',
    'skipped_output','infrastructure','wrong_route','changed_prompt','changed_system','paired_gain'])
def test_complete_actual_fresh_pair_is_required(posteval,defect):
    e=posteval;r,p,state,service,panel=accepted(e);arm=r['arms']['base']
    if defect=='pending':state['phase']='evaluating'
    if defect=='failed_pair':r['status']='failed'
    if defect=='running':service['ActiveState']='active'
    if defect=='exit_failure':service['ExecMainStatus']='1'
    if defect=='reused_base':p['reused_control']=True
    if defect=='four_update_label':p['accepted_update_count']=4
    if defect=='sampling':p['policy']['sampling']['top_p']=1
    if defect=='duplicate_row':arm['score']['rows'][1]=arm['score']['rows'][0].copy()
    if defect=='missing_row':arm['score']['rows'].pop()
    if defect=='incorrect_score':arm['score']['correct_top1']=49
    if defect=='clock':arm['score']['charged_seconds']=3601
    if defect=='rate':arm['score']['correct_outputs_per_hour']=20
    if defect=='skipped_output':arm['execution']['coverage']['model_attempted_outputs']=49
    if defect=='infrastructure':arm['execution']['coverage']['execution_error_outputs']=1
    if defect=='wrong_route':arm['capture']['model_ids']=['fresh-rl-two']
    if defect=='changed_prompt':arm['execution']['task_prompt_sha256']['t0']='other'
    if defect=='changed_system':arm['capture']['system_prompt_sha256']=['other']
    if defect=='paired_gain':r['gained']=[]
    if defect=='none':
        summary=e.require_summary(r,p,state,service,panel)
        assert len(summary['gained'])==5 and len(summary['lost'])==6 and len(summary['shared'])==5
    else:
        with pytest.raises(ValueError):e.require_summary(r,p,state,service,panel)


def test_new_pilot_advances_after_exact_retained_groups_without_reusing_rollouts(posteval,tmp_path,monkeypatch):
    e=posteval;groups=[]
    for i in range(4,8):
        p=tmp_path/f'group{i}.json';p.write_text('{"identity":{"task_id":"t'+str(i)+'"}}')
        groups.append({'path':str(p)})
    identity={'skipped_groups':groups};policy={'training_boards':'external'};template={}
    ancestor={'index':4,'pending':tmp_path/'old','policy':policy,'template':template,
        'curriculum':{'task_order':[f't{i}' for i in range(20)]},'adapter':'accepted2','optimizer':'preserved2'}
    monkeypatch.setattr(e.evaluation,'admit_parent',lambda _: (identity,policy,template))
    monkeypatch.setattr(e,'review_evaluation',lambda _: {'status':'ASSESSED'})
    monkeypatch.setattr(e.evaluation.pilot,'admit_parent',lambda _:ancestor)
    parent=e.admit_parent({})
    assert parent['index']==8 and parent['pending'] is None
    assert parent['optimizer']=='preserved2' and parent['adapter']=='accepted2'
    assert ancestor['pending']==tmp_path/'old' and ancestor['index']==4
    groups.pop()
    with pytest.raises(ValueError):e.admit_parent({})


def test_posteval_entry_requires_fresh_group_and_two_accepted_updates(posteval,monkeypatch):
    calls=[];monkeypatch.setattr(posteval.pilot,'main',lambda **kw:calls.append(kw))
    posteval.main()
    assert calls==[{'parent_admitter':posteval.admit_parent,'initial_updates':2,
        'parent_path':posteval.PARENT,'parent_sha':posteval.PARENT_SHA,'fresh_initial_group':True}]
