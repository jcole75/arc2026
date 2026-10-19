import copy
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture(params=['run_arc2_fresh_rl_evaluation_20260924','run_arc2_fresh_rl_recovered_evaluation_20260924'])
def evaluation(monkeypatch,request):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module(request.param)


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize('phase,active,code,expected',[
    ('updated_policy_rollouts','active','0',False),('completed','deactivating','0',False),
    ('completed','inactive','0',True),('failed','inactive','1','error'),
    ('updated_policy_rollouts','inactive','0','error'),('completed','inactive','1','error')])
def test_waits_for_entire_pilot_and_cleanup(evaluation,phase,active,code,expected):
    if expected=='error':
        with pytest.raises(RuntimeError):
            evaluation.parent_ready({'phase':phase},{'ActiveState':active,'ExecMainStatus':code})
    else:
        assert evaluation.parent_ready({'phase':phase},{'ActiveState':active,'ExecMainStatus':code}) is expected


def test_new_evaluation_server_has_same_base_and_explicit_new_adapter(evaluation):
    command=evaluation.server_command('owned',Path('/new/adapter'))
    assert '--enable-lora' in command
    assert evaluation.argument(command,'--lora-modules')=='fresh-rl-four=/models/fresh-adapter'
    assert evaluation.argument(command,'--served-model-name')==evaluation.BASE_ROUTE
    assert evaluation.argument(command,'--tool-call-parser')=='qwen3_xml'
    assert json.loads(evaluation.argument(command,'--override-generation-config'))==evaluation.POLICY['sampling']
    assert json.loads(evaluation.argument(command,'--speculative-config'))['num_speculative_tokens']==2
    assert not any('checkpoint74' in value or 'r29' in value for value in command)


def accepted_pilot(evaluation,tmp_path,monkeypatch):
    e=evaluation;p=e.pilot;parent=tmp_path/'parent';root=parent/'work/acceptance'
    initial=getattr(e,'INITIAL_UPDATES',1)
    root.mkdir(parents=True)
    monkeypatch.setattr(e,'PARENT',parent);monkeypatch.setattr(e,'verify_manifest',lambda *a:None)
    monkeypatch.setattr(e,'service_state',lambda:{'ActiveState':'inactive','ExecMainStatus':'0'})
    policy={'training_sampling_profile':'full_support','second_answer_phase':False,
        'training_boards':'external','system_date':'2026-09-24'}
    curriculum={'task_order':[f't{i}' for i in range(6)]};template={'accepted':'template'}
    def group(path,tid,adapter):
        sha=e.digest(adapter/'adapter_model.safetensors');index=int(tid[1:]);seed=5+100*index
        contract={'version':'full_support_029_v1','parameters':copy.deepcopy(p.SAMPLING['parameters']),
                  'logprobs_mode':'raw_logprobs'}
        result={'identity':{'task_id':tid,'policy_sha256':sha,'dataset_manifest_sha256':e.DATA_SHA,
            'reward_version':getattr(p,'REWARD_V2','host_verified_outputs_v2'),'group_size':4,'episode_seconds':600,'policy':policy,'seed':seed,
            'backend':'BF16 vLLM0.29 without speculative decoding'},'valid':True,'valid_siblings':4,
            'episodes':[{'valid':True,'episode_id':f'episode_{i}','task_id':tid,'seed':seed+i,
                'policy_adapter_sha256':sha,'protocol_isolation_verified':True,'second_answer_phase':False,
                'training_metrics':{'reward_receipt_version':'host_predictions_v1'},'requests':[
                    {'model':p.fresh.HARNESS_MODEL_ID,'tool_integrity':{'valid':True},'sampling':contract}]}
                for i in range(4)]}
        write(path,result)
    def weights(folder,number):
        adapter=folder/'policy_adapter';adapter.mkdir(parents=True)
        (adapter/'adapter_model.safetensors').write_bytes(f'weights{number}'.encode())
        (adapter/'adapter_config.json').write_text('{}')
        optimizer=folder/'optimizer.pt';optimizer.write_bytes(f'optimizer{number}'.encode())
        return adapter,optimizer
    adapter,optimizer=weights(tmp_path/f'ancestor/update_{initial:03d}',initial)
    pending=tmp_path/'ancestor/next_policy_group/GROUP.json';group(pending,f't{initial}',adapter)
    first={'adapter':adapter,'optimizer':optimizer,'pending':pending,'seed':5,'policy':policy,
        'template':template,'curriculum':curriculum,'parent_result_sha256':'r63-pass'}
    monkeypatch.setattr(p,'admit_parent',lambda _:first)
    plan={'mode':'fresh_pilot','target_updates':4,'initial_updates':initial,'bundle_sha256':e.PARENT_SHA,
        'training_sampling':p.SAMPLING,'dataset_manifest_sha256':e.DATA_SHA,
        'parent_result_sha256':'r63-pass','parent_bundle_sha256':p.PARENT_SHA,
        'initial_adapter_sha256':e.digest(adapter/'adapter_model.safetensors'),
        'initial_optimizer_sha256':e.digest(optimizer),'initial_next_group_sha256':e.digest(pending),
        'selection':policy,'seed':5}
    updates=[]
    for number in range(initial+1,5):
        update=root/f'update_{number:03d}'
        write(root/f'update_{number:03d}.command.json',['python','updater','--adapter',str(adapter),
            '--optimizer',str(optimizer),'--group',str(pending),'--output',str(update)])
        group_sha=e.digest(pending);adapter,optimizer=weights(update,number)
        sha=e.digest(adapter/'adapter_model.safetensors');optsha=e.digest(optimizer)
        result={'status':'PASS','native_rl_update':True,'optimizer_updates':number,
            'optimizer_state_preserved':True,'group_sha256':group_sha,'full_gradient_coverage':True,
            'adapter_sha256':sha,'optimizer_sha256':optsha,'changed_adapter_tensors':992,
            'gradient_norm':.2,'loss':.1,'backend_audit':{'usable_with_correction':True,
                'gradient_selection':{'selected_fraction':1,'skipped_requests':0}}}
        write(update/'RESULT.json',result)
        write(update/'PREFLIGHT.json',{'max_sequence_tokens':65536,'dropped_tokens':0})
        serving=root/f'updated_serving_{number:03d}/owned.SERVING.json'
        write(serving,{'profile':'full_support_029','sampling':p.SAMPLING['parameters'],
            'adapter_effect':{'activation_demonstrated':True},'serving_adapter_identity':{
                'zero_delta':False,'original_adapter_sha256':sha,
                'adapter_config_sha256':e.digest(adapter/'adapter_config.json')}})
        gate=root/f'updated_canary_{number:03d}'
        write(gate/'ACCEPTANCE.json',{'status':'PASS','query_labels_used':False,'policy_adapter_sha256':sha})
        write(gate/'EPISODE.json',{'valid':True,'policy_adapter_sha256':sha,'protocol_isolation_verified':True})
        pending=root/f'group_{number:03d}/GROUP.json';group(pending,f't{number}',adapter)
        updates.append({'optimizer_updates':number,'result_sha256':e.digest(update/'RESULT.json'),
            'adapter_sha256':sha,'optimizer_sha256':optsha,'serving_receipt_sha256':e.digest(serving),
            'canary_acceptance_sha256':e.digest(gate/'ACCEPTANCE.json'),
            'next_policy_group':str(pending),'next_policy_group_sha256':e.digest(pending)})
    result={'status':'PASS','completed_updates':4,'new_updates':4-initial,'plan':plan,'updates':updates,
        'positive_served_effect':True,'new_adapter_used_for_next_generation':True,
        'matched_holdout_evaluation_required':True,'adapter':str(adapter),'adapter_sha256':sha,
        'optimizer':str(optimizer),'optimizer_sha256':optsha,'next_policy_group':str(pending),
        'next_policy_group_sha256':e.digest(pending)}
    for name,value in [('STATUS.json',{'phase':'completed'}),('PLAN.json',plan),('RESULT.json',result),
                       ('UPDATES.json',updates),('CURRICULUM.json',curriculum),('PRESENTATION_REFERENCE.json',template)]:
        write(root/name,value)
    return root,result


@pytest.mark.parametrize('defect',['none','partial_loop','optimizer_reset','old_optimizer_command',
    'altered_optimizer','no_live_effect','failed_canary','old_next_policy','missing_next_group','old_final_path'])
def test_admission_rechecks_all_updates_and_subsequent_generation(evaluation,tmp_path,monkeypatch,defect):
    root,result=accepted_pilot(evaluation,tmp_path,monkeypatch);e=evaluation
    def change(rel,fn):
        path=root/rel;value=json.loads(path.read_text());fn(value);write(path,value)
    if defect=='partial_loop':change('RESULT.json',lambda v:v.update(completed_updates=3))
    if defect=='optimizer_reset':change('update_003/RESULT.json',lambda v:v.update(optimizer_state_preserved=False))
    if defect=='old_optimizer_command':
        change('update_003.command.json',lambda v:v.__setitem__(v.index('--optimizer')+1,'/r29/optimizer.pt'))
    if defect=='altered_optimizer':(root/'update_003/optimizer.pt').write_bytes(b'changed')
    if defect=='no_live_effect':
        change('updated_serving_003/owned.SERVING.json',lambda v:v['adapter_effect'].update(activation_demonstrated=False))
    if defect=='failed_canary':change('updated_canary_003/ACCEPTANCE.json',lambda v:v.update(status='FAIL'))
    if defect=='old_next_policy':change('group_003/GROUP.json',lambda v:v['episodes'][0].update(policy_adapter_sha256='old'))
    if defect=='missing_next_group':(root/'group_004/GROUP.json').unlink()
    if defect=='old_final_path':change('RESULT.json',lambda v:v.update(adapter='/r29/update_074/policy_adapter'))
    if defect=='none':
        identity,policy,_=e.admit_parent({})
        assert identity['completed_updates']==4 and identity['adapter']==result['adapter']
        assert identity['optimizer_sha256']==result['optimizer_sha256']
        e.candidate_unchanged(identity)
    else:
        with pytest.raises((ValueError,OSError)):e.admit_parent({})


def test_wait_failure_does_not_start_a_server(evaluation,tmp_path,monkeypatch):
    monkeypatch.setattr(evaluation,'read_json',lambda _: {'phase':'failed'})
    monkeypatch.setattr(evaluation,'service_state',lambda:{'ActiveState':'failed','ExecMainStatus':'1'})
    monkeypatch.setattr(evaluation,'server_command',lambda *a:pytest.fail('server started during queue'))
    with pytest.raises(RuntimeError):evaluation.wait_parent(tmp_path)
    assert not (tmp_path/'DISPATCH_RECEIPT.json').exists()


def test_process_startup_alone_is_not_generation_acceptance(evaluation,tmp_path,monkeypatch):
    monkeypatch.setattr(evaluation.comparison,'harness',lambda *a,**kw:({}, {}, {}))
    with pytest.raises(ValueError,match='actual generation'):
        evaluation.observed_harness(tmp_path/'eval',tmp_path,{}, {},'base',100,15,1,
            date='2026-09-24',template={},identity={})


@pytest.mark.parametrize('defect',['none','denominator','date','task','tools'])
def test_pair_contract_retains_full_denominator_and_exact_prompt_identity(evaluation,defect):
    panel={'a':{'test':[{'input':[[0]]}]},'b':{'test':[{'input':[[0]]}]}}
    arm={'score':{'total_outputs':2,'rows':[{'task_id':'a','test_index':0,'top2':True},
        {'task_id':'b','test_index':0,'top2':False}]},'execution':{'task_prompt_sha256':{'a':'a','b':'b'}},
        'capture':{'system_prompt_sha256':['date'],'tool_schema_sha256':['tools']}}
    arms={'base':copy.deepcopy(arm),'trained':copy.deepcopy(arm)}
    if defect=='denominator':arms['trained']['score']['total_outputs']=1
    if defect=='date':arms['trained']['capture']['system_prompt_sha256']=['changed-date']
    if defect=='task':arms['trained']['execution']['task_prompt_sha256']['a']='changed'
    if defect=='tools':arms['trained']['capture']['tool_schema_sha256']=['changed']
    if defect=='none':assert evaluation.require_pair(arms,panel)=={'gained':[],'lost':[],'shared':[('a',0)]}
    else:
        with pytest.raises(ValueError):evaluation.require_pair(arms,panel)


@pytest.mark.parametrize('fail_effect',[False,True])
def test_each_arm_requires_live_effect_and_native_gate_before_holdout(evaluation,tmp_path,monkeypatch,fail_effect):
    from types import SimpleNamespace
    e=evaluation;root,result=accepted_pilot(e,tmp_path,monkeypatch)
    identity,policy,template=e.admit_parent({});data=tmp_path/'data'
    write(data/'actor/train_challenges.json',{e.comparison.CANARY_TASK:{'train':[],'test':[{'input':[[0]]}]}})
    write(data/'grader/train_solutions.json',{e.comparison.CANARY_TASK:[[[0]]]})
    monkeypatch.setattr(e,'DATA',data);monkeypatch.setattr(e.pilot.fresh,'gpu_processes',lambda:[])
    monkeypatch.setattr(e.comparison,'models',lambda:{'data':[{'id':e.BASE_ROUTE},{'id':e.TRAINED_ROUTE}]})
    events=[]
    def export(folder,name,model,adapter):
        assert model==e.comparison.BASE and str(adapter)==identity['adapter']
        events.append(('export',folder.name))
        return adapter,{'zero_delta':False,'original_adapter_sha256':identity['adapter_sha256'],
            'serving_adapter_sha256':identity['adapter_sha256']}
    monkeypatch.setattr(e,'prepare_serving_adapter',export)
    def effect(folder,name,base,trained,exported):
        assert (base,trained)==(e.BASE_ROUTE,e.TRAINED_ROUTE)
        events.append(('effect',folder.name));return {'activation_demonstrated':not fail_effect}
    monkeypatch.setattr(e,'adapter_effect_gate',effect)
    monkeypatch.setattr(e.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=0))
    monkeypatch.setattr(e.subprocess,'check_output',lambda *a,**kw:'true\n')
    monkeypatch.setattr(e.comparison,'stop_container',lambda name,folder:events.append(('cleanup',folder.name)))
    def harness(folder,bundle,panel,gold,route,seconds,concurrency,seed,**kw):
        assert kw['date']=='2026-09-24' and seed==2026092301
        assert route==e.ARM_ROUTES[folder.parent.name]
        events.append((folder.name,folder.parent.name))
        if folder.name=='acceptance':
            assert concurrency==1 and 0<seconds<=600 and set(panel)=={e.comparison.CANARY_TASK}
        else:
            assert concurrency==15 and 0<seconds<3600 and set(panel)=={'holdout'}
        return {'correct_top2':0,'solver_written_outputs':1,'training_verified_outputs':1},{},{}
    monkeypatch.setattr(e,'observed_harness',harness)
    destination=tmp_path/'comparison';destination.mkdir()
    for arm in e.ARM_ROUTES:
        if fail_effect:
            with pytest.raises(ValueError,match='live evaluation-backend effect'):
                e.run_arm(arm,destination,tmp_path,{'holdout':{}},{},identity,policy,template,2026092301,lambda *a,**kw:None)
            assert events[-1]==('cleanup',arm)
            assert not any(name in ('acceptance','eval') for name,_ in events)
        else:
            actual=e.run_arm(arm,destination,tmp_path,{'holdout':{}},{},identity,policy,template,2026092301,lambda *a,**kw:None)
            assert actual['score']['correct_top2']==0 and actual['score']['charged_seconds']>0
            assert [name for name,a in events if a==arm]==['export','effect','acceptance','eval','cleanup']
