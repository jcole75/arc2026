import ast
import copy
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def evaluation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('run_arc2_fresh_rl_two_update_evaluation_20260924')


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def stopped_pilot(e,tmp,monkeypatch):
    parent=tmp/'r67';root=parent/'work/acceptance';ancestor=tmp/'r66'
    monkeypatch.setattr(e,'PARENT',parent);monkeypatch.setattr(e,'SETUP',tmp/'setup')
    monkeypatch.setattr(e.pilot,'PARENT',ancestor);monkeypatch.setattr(e,'verify_manifest',lambda *a:None)
    monkeypatch.setattr(e,'service_state',lambda:{'ActiveState':'failed','ExecMainStatus':'1'})
    monkeypatch.setattr(e.subprocess,'check_output',lambda *a,**k:'ActiveState=failed\nExecMainStatus=1\n')
    adapter=tmp/'update_002/policy_adapter';adapter.mkdir(parents=True)
    (adapter/'adapter_model.safetensors').write_bytes(b'accepted weights2')
    (adapter/'adapter_config.json').write_text('{}');optimizer=adapter.parent/'optimizer.pt';optimizer.write_bytes(b'optimizer2')
    sha=e.digest(adapter/'adapter_model.safetensors');monkeypatch.setattr(e.pilot.recovery,'ADAPTER_SHA',sha)
    monkeypatch.setattr(e.pilot.recovery,'require_effect',lambda *a:None)
    monkeypatch.setattr(e.pilot.recovery,'require_native',lambda *a:None)
    policy={'second_answer_phase':False,'training_boards':'external'};template={'template':'accepted'}
    curriculum={'task_order':[f't{i}' for i in range(8)],'rows':[{'task_id':f't{i}','source':'official_training','size_quartile':i%4,'visible_cells':100} for i in range(8)]}
    pending=ancestor/'work/acceptance/next_policy_group/GROUP.json'
    write(ancestor/'work/acceptance/RESULT.json',{'status':'PASS','completed_updates':2})
    first={'adapter':adapter,'optimizer':optimizer,'pending':pending,'index':4,'policy':policy,
        'template':template,'curriculum':curriculum,'seed':5,'parent_result_sha256':e.digest(ancestor/'work/acceptance/RESULT.json')}
    monkeypatch.setattr(e.pilot,'admit_parent',lambda _:first)
    rows=[]
    for i in range(4,8):
        tid=f't{i}';seed=5+100*i
        group={'identity':{'task_id':tid,'policy_sha256':sha,'dataset_manifest_sha256':e.DATA_SHA,
            'reward_version':'host_verified_outputs_v2','group_size':4,'episode_seconds':600,
            'policy':policy,'seed':seed,'backend':'BF16 vLLM0.29 without speculative decoding'},
            'valid':True,'valid_siblings':4,'episodes':[{'valid':True,'episode_id':f'episode_{j}',
                'task_id':tid,'seed':seed+j,'policy_adapter_sha256':sha,'protocol_isolation_verified':True,
                'second_answer_phase':False,'training_metrics':{'reward_receipt_version':'host_predictions_v1'},
                'reward':0,'reward_components':{'quality':0,'reward':0,'correct_outputs':0},
                'requests':[{'model':e.pilot.fresh.HARNESS_MODEL_ID,'tool_integrity':{'valid':True},
                    'sampling':{'version':'full_support_029_v1','parameters':e.pilot.SAMPLING['parameters'],'logprobs_mode':'raw_logprobs'}}]} for j in range(4)]}
        write(pending if i==4 else root/f'group_{i:03d}/GROUP.json',group)
        rows.append(e.group_diagnostics(group,curriculum['rows'][i],'skip_low_dense_reward_contrast'))
    plan={'mode':'fresh_pilot','initial_updates':2,'target_updates':4,'max_groups_per_update':4,
        'bundle_sha256':e.PARENT_SHA,'training_sampling':e.pilot.SAMPLING,'dataset_manifest_sha256':e.DATA_SHA,
        'parent_result_sha256':first['parent_result_sha256'],'parent_bundle_sha256':e.pilot.PARENT_SHA,
        'initial_adapter_sha256':sha,'initial_optimizer_sha256':e.digest(optimizer),
        'initial_next_group_sha256':e.digest(pending),'selection':policy,'seed':5}
    state={'phase':'failed','completed_updates':2,'active_update':None,
        'error':"RuntimeError('bounded groups produced no quality contrast; no further update')"}
    for name,value in [('PLAN.json',plan),('STATUS.json',state),('CURRICULUM.json',curriculum),
        ('PRESENTATION_REFERENCE.json',template),('GROUP_DIAGNOSTICS.json',rows)]:write(root/name,value)
    write(tmp/'arc2_fresh_rl_eval_r68_20260924/work/QUEUE_STATUS.json',{'phase':'failed','gpu_job_started':False})
    return root,first


@pytest.mark.parametrize('defect',['none','partial_stop','wrong_failure','extra_update','invalid_sibling',
    'learning_signal','diagnostics','ancestor_failure','blocked_eval_dispatched','changed_optimizer'])
def test_only_accepted_two_update_ancestor_after_exact_no_signal_stop(evaluation,tmp_path,monkeypatch,defect):
    e=evaluation;root,first=stopped_pilot(e,tmp_path,monkeypatch)
    def change(path,fn):
        value=json.loads(path.read_text());fn(value);write(path,value)
    if defect=='partial_stop':change(root/'STATUS.json',lambda d:d.update(phase='collecting_rollouts'))
    if defect=='wrong_failure':change(root/'STATUS.json',lambda d:d.update(error='HTTP 400'))
    if defect=='extra_update':(root/'update_003').mkdir()
    if defect=='invalid_sibling':change(root/'group_007/GROUP.json',lambda d:d['episodes'][0].update(valid=False))
    if defect=='learning_signal':change(root/'group_007/GROUP.json',lambda d:d['episodes'][0]['reward_components'].update(quality=3,reward=3,correct_outputs=1))
    if defect=='diagnostics':write(root/'GROUP_DIAGNOSTICS.json',[])
    if defect=='ancestor_failure':
        def fail(_):raise ValueError('R66 incomplete')
        monkeypatch.setattr(e.pilot,'admit_parent',fail)
    if defect=='blocked_eval_dispatched':write(tmp_path/'arc2_fresh_rl_eval_r68_20260924/work/compare/DISPATCH_RECEIPT.json',{})
    if defect=='changed_optimizer':first['optimizer'].write_bytes(b'changed')
    if defect=='none':
        identity,_,_=e.admit_parent({});assert identity['completed_updates']==2
        assert len(identity['skipped_groups'])==4;e.candidate_unchanged(identity)
        first['optimizer'].write_bytes(b'changed')
        with pytest.raises(ValueError):e.candidate_unchanged(identity)
    else:
        with pytest.raises(ValueError):e.admit_parent({})


def test_two_update_route_and_unchanged_frozen_evaluation_gates(evaluation):
    e=evaluation;old=importlib.import_module('run_arc2_fresh_rl_recovered_evaluation_20260924')
    command=e.server_command('owned',Path('/accepted/adapter'))
    assert e.argument(command,'--lora-modules')=='fresh-rl-two=/models/fresh-adapter'
    names=['server_command','presentation_reference','observed_harness','require_pair','run_arm']
    def bodies(module):
        tree=ast.parse(Path(module.__file__).read_text().replace('arc2-fresh-two-eval-','arc2-fresh-eval-'))
        return {n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names}
    assert bodies(e)==bodies(old)
