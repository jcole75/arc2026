import ast
import copy
import hashlib
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def evaluation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('run_arc2_fresh_rl_eight_update_evaluation_20260924')


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize('phase,active,count,code,pid,ready',[
    ('full_action_update','active',6,'0','123',False),
    ('completed','deactivating',8,'0','123',False),
    ('completed','inactive',8,'0','0',True),
    ('failed','failed',6,'1','0',None),
    ('completed','inactive',6,'0','0',None),
    ('completed','inactive',4,'0','0',None),
    ('completed','inactive',9,'0','0',None),
    ('updated_policy_rollouts','inactive',8,'0','0',None),
    ('completed','inactive',8,'1','0',None),
    ('completed','inactive',8,'0','123',None)])
def test_only_eight_updates_and_clean_service_can_leave_queue(evaluation,phase,active,count,code,pid,ready):
    state={'phase':phase,'completed_updates':count}
    service={'ActiveState':active,'ExecMainStatus':code,'MainPID':pid}
    if ready is None:
        with pytest.raises(RuntimeError):evaluation.parent_ready(state,service)
    else:assert evaluation.parent_ready(state,service) is ready


def accepted_parent(e,tmp_path,monkeypatch):
    from test_rlvr_fresh_pilot import good_group
    group_diagnostics,summarize_groups=e.group_diagnostics,e.summarize_groups
    c=e.continuation;root=tmp_path/'r71/work/acceptance';root.mkdir(parents=True)
    ancestor=tmp_path/'r70';monkeypatch.setattr(e,'PARENT',root.parents[1])
    monkeypatch.setattr(c,'PARENT',ancestor);monkeypatch.setattr(e,'verify_manifest',lambda *a:None)
    monkeypatch.setattr(e,'service_state',lambda:{'ActiveState':'inactive','ExecMainStatus':'0','MainPID':'0'})
    for run in [root.parents[1],ancestor]:
        (run/'bundle').mkdir(parents=True);(run/'bundle/SHA256SUMS').write_text('frozen')
    tasks={f't{i}':{'train':[{'input':[[0]],'output':[[1]]}],'test':[{'input':[[0]]}]} for i in range(30)}
    data=tmp_path/'data';write(data/'grader/train_solutions.json',{tid:[[[1]]] for tid in tasks})
    monkeypatch.setattr(e,'DATA',data)
    policy={'training_sampling_profile':'full_support','second_answer_phase':False,'training_boards':'external'}
    curriculum={'task_order':list(tasks),'rows':[{'task_id':tid,'source':'official_training','size_quartile':i%4}
                                               for i,tid in enumerate(tasks)]}
    def weights(folder,n):
        adapter=folder/'policy_adapter';adapter.mkdir(parents=True)
        (adapter/'adapter_model.safetensors').write_bytes(f'weights{n}'.encode())
        (adapter/'adapter_config.json').write_text('{}');write(adapter/'EXPORT_RECEIPT.json',{})
        optimizer=folder/'optimizer.pt';optimizer.write_bytes(f'optimizer{n}'.encode())
        return adapter,optimizer
    adapter,optimizer=weights(ancestor/'work/acceptance/update_004',4);initial_adapter=adapter
    def group(index,ad,signal,folder=None):
        tid=f't{index}';g,_=good_group(c.pilot);g=copy.deepcopy(g);sha=e.digest(ad/'adapter_model.safetensors')
        g['identity'].update(task_id=tid,policy_sha256=sha,policy=policy,seed=5+100*index,
            input_sha256=hashlib.sha256(json.dumps(tasks[tid],sort_keys=True).encode()).hexdigest())
        for i,ep in enumerate(g['episodes']):
            hit=signal and i==0
            metrics={'source_written':hit,'training_perfect':hit,'exact_pair_fraction':float(hit),
                'minimum_pair_accuracy':float(hit),'mean_pair_accuracy':float(hit),'reward_receipt_version':'host_predictions_v1'}
            ep.update(task_id=tid,policy_adapter_sha256=sha,seed=5+100*index+i,training_metrics=metrics,
                selected=[{'attempt_1':[[int(hit)]],'attempt_2':[[int(hit)]]}],generated_tokens=2,query_exact_fraction=float(hit))
            ep['requests'][0].update(prompt_token_ids=[1,2],gen_token_ids=[3,4],gen_logprobs=[-.1,-.2])
            reward=c.verified_reward(query_exact_fraction=float(hit),query_count=1,generated_tokens=2,metrics=metrics)
            ep.update(reward_components=reward,reward=reward['reward'])
        path=(folder or root)/f'group_{index:03d}/GROUP.json';write(path,g);return path,g
    pending,_=group(11,adapter,False,ancestor/'work/acceptance')
    write(ancestor/'work/acceptance/RESULT.json',{'status':'PASS'})
    first={'adapter':adapter,'optimizer':optimizer,'pending':pending,'index':11,'seed':5,'policy':policy,
        'template':{},'curriculum':curriculum,'parent_result_sha256':e.digest(ancestor/'work/acceptance/RESULT.json')}
    monkeypatch.setattr(c,'admit_parent',lambda _:first);monkeypatch.setattr(c,'checked_episode',lambda *a:None)
    monkeypatch.setattr(e,'require_optimizer_continuity',lambda *a:None)
    monkeypatch.setattr(e,'require_export',lambda ad,_:ad)
    def effect(folder,ad,sha):
        path=folder/'owned.SERVING.json'
        if e.read_json(path)!={'adapter':str(ad),'sha':sha,'effect':True}:raise ValueError('effect failed')
        return path
    monkeypatch.setattr(c.recovery,'require_effect',effect)
    def native(folder,sha):
        if e.read_json(folder/'ACCEPTANCE.json')!={'status':'PASS','sha':sha}:raise ValueError('native failed')
    monkeypatch.setattr(c.recovery,'require_native',native)
    def acceptance(folder,number,ad,base=root):
        sha=e.digest(ad/'adapter_model.safetensors');serving=base/f'{folder}_serving_{number:03d}/owned.SERVING.json'
        write(serving,{'adapter':str(ad),'sha':sha,'effect':True})
        write(serving.with_name('owned.ADAPTER_EFFECT.json'),{'activation_demonstrated':True})
        gate=base/f'{folder}_canary_{number:03d}'
        write(gate/'ACCEPTANCE.json',{'status':'PASS','sha':sha});write(gate/'EPISODE.json',{})
        return serving,gate
    acceptance('updated',4,adapter,ancestor/'work/acceptance');acceptance('current',4,adapter)
    plan={'mode':'fresh_pilot','target_updates':8,'initial_updates':4,'maximum_pilot_updates_before_matched_holdout':8,
        'max_groups_per_update':4,'seconds_per_group':600,'siblings':4,'bundle_sha256':e.PARENT_SHA,
        'training_sampling':e.pilot.SAMPLING,'dataset_manifest_sha256':e.DATA_SHA,'kernel_profile':'torch_segmented',
        'gradient_window':65536,'update_watchdog_seconds':7200,'parent_run':str(ancestor),
        'parent_result_sha256':first['parent_result_sha256'],'parent_bundle_sha256':c.PARENT_SHA,
        'initial_adapter_sha256':e.digest(adapter/'adapter_model.safetensors'),'initial_optimizer_sha256':e.digest(optimizer),
        'initial_next_group_sha256':e.digest(pending),'selection':policy,'seed':5,'evaluation_cadence':c.CADENCE}
    diagnostics=[];updates=[]
    for number,index in [(5,12),(6,14),(7,16),(8,18)]:
        path=pending;g=e.read_json(path)
        diagnostics.append(group_diagnostics(g,curriculum['rows'][index-1],'skip_low_dense_reward_contrast'))
        path,g=group(index,adapter,True);update=root/f'update_{number:03d}'
        write(root/f'update_{number:03d}.command.json',['python','updater','--adapter',str(adapter),'--optimizer',str(optimizer),
            '--group',str(path),'--output',str(update),'--lr','2e-6','--max-sequence-tokens','65536','--kernel-profile','torch_segmented'])
        adapter,optimizer=weights(update,number);sha=e.digest(adapter/'adapter_model.safetensors')
        preflight=c.gradient_preflight(g['episodes'],65536)
        audit={'mean_abs':.01,'p99_abs':.1,'max_abs':.2,'max_positive':.2,'fraction_upper_capped':0,
            'fraction_abs_gt_one':0,'tokens':8,'usable_with_correction':True,
            'gradient_selection':{'selected_fraction':1,'skipped_requests':0,'selected_tokens':8,'total_requests':4,'selected_requests':4}}
        result={'status':'PASS','native_rl_update':True,'optimizer_updates':number,'optimizer_state_preserved':True,
            'group_sha256':e.digest(path),'full_gradient_coverage':True,'adapter_sha256':sha,'optimizer_sha256':e.digest(optimizer),
            'changed_adapter_tensors':992,'gradient_norm':.1,'loss':-.1,'backend_audit':audit,
            'training_runtime':{'kernel_profile':{'profile':'torch_segmented','recurrent_state_detached':False,'delta_compute':'FP32'}}}
        write(update/'RESULT.json',result);write(update/'PREFLIGHT.json',preflight);write(update/'BACKEND_AUDIT.json',audit)
        write(update/'PROGRESS.json',{'phase':'backpropagation','request':4,'requests':4})
        diagnostics.append(group_diagnostics(g,curriculum['rows'][index],'update_verified',result))
        serving,gate=acceptance('updated',number,adapter);pending,_=group(index+1,adapter,False)
        updates.append({'optimizer_updates':number,'positive_served_effect':True,'result_sha256':e.digest(update/'RESULT.json'),
            'adapter_sha256':sha,'optimizer_sha256':e.digest(optimizer),'serving_receipt_sha256':e.digest(serving),
            'canary_acceptance_sha256':e.digest(gate/'ACCEPTANCE.json'),'next_policy_group':str(pending),
            'next_policy_group_sha256':e.digest(pending)})
    diagnostics.append(group_diagnostics(e.read_json(pending),curriculum['rows'][19],'next_policy_rollout_verified'))
    result={'status':'PASS','completed_updates':8,'new_updates':4,'plan':plan,'updates':updates,'positive_served_effect':True,
        'new_adapter_used_for_next_generation':True,'matched_holdout_evaluation_required':True,'adapter':str(adapter),
        'optimizer':str(optimizer),'next_policy_group':str(pending),'adapter_sha256':sha,
        'optimizer_sha256':e.digest(optimizer),'next_policy_group_sha256':e.digest(pending)}
    for name,value in {'PLAN':plan,'RESULT':result,'UPDATES':updates,'CURRICULUM':curriculum,'PRESENTATION_REFERENCE':{},
        'STATUS':{'phase':'completed','completed_updates':8,'observed_unix':10},'TERMINAL':{'finished_unix':11},
        'GROUP_DIAGNOSTICS':diagnostics,'TRAINING_DIAGNOSTICS':summarize_groups(diagnostics)}.items():
        write(root/(name+'.json'),value)
    return root,tasks,first,group


@pytest.mark.parametrize('defect',['none','six_only','missing_cleanup','wrong_cadence','optimizer_reset','optimizer_command',
    'prefix','detached','learning_rate','used_skipped_group','group_gap','missing_sibling','wrong_route','reward',
    'unreplayed_actions','undifferentiated_actions','numeric','failed_canary','old_next_policy','extra_group',
    'extra_optimizer','diagnostics','old_final_path','four_group_bound','final_group_missing'])
def test_complete_eight_update_chain_is_required(evaluation,tmp_path,monkeypatch,defect):
    e=evaluation;root,tasks,first,make_group=accepted_parent(e,tmp_path,monkeypatch)
    def change(rel,fn):
        p=root/rel;v=e.read_json(p);fn(v);write(p,v)
    def cmd(flag,value):change('update_005.command.json',lambda v:v.__setitem__(v.index(flag)+1,value))
    if defect=='six_only':change('RESULT.json',lambda v:v.update(completed_updates=6))
    if defect=='missing_cleanup':(root/'TERMINAL.json').unlink()
    if defect=='wrong_cadence':change('PLAN.json',lambda v:v.update(evaluation_cadence={}))
    if defect=='optimizer_reset':change('update_005/RESULT.json',lambda v:v.update(optimizer_state_preserved=False))
    if defect=='optimizer_command':cmd('--optimizer','/old/optimizer.pt')
    if defect=='prefix':cmd('--max-sequence-tokens','20000')
    if defect=='detached':change('update_005/RESULT.json',lambda v:v['training_runtime']['kernel_profile'].update(recurrent_state_detached=True))
    if defect=='learning_rate':cmd('--lr','1e-4')
    if defect=='used_skipped_group':cmd('--group',str(first['pending']))
    if defect=='group_gap':(root/'group_012/GROUP.json').unlink()
    if defect=='missing_sibling':change('group_012/GROUP.json',lambda v:v['episodes'].pop())
    if defect=='wrong_route':change('group_012/GROUP.json',lambda v:v['episodes'][0]['requests'][0].update(model='base'))
    if defect=='reward':change('group_012/GROUP.json',lambda v:v['episodes'][0].update(reward=4))
    if defect=='unreplayed_actions':change('update_005/PREFLIGHT.json',lambda v:v.update(rollout_tokens=7))
    if defect=='undifferentiated_actions':change('update_005/PROGRESS.json',lambda v:v.update(request=3))
    if defect=='numeric':change('update_005/BACKEND_AUDIT.json',lambda v:v.update(mean_abs=.1))
    if defect=='failed_canary':change('updated_canary_005/ACCEPTANCE.json',lambda v:v.update(status='FAIL'))
    if defect=='old_next_policy':change('group_013/GROUP.json',lambda v:v['identity'].update(policy_sha256='old'))
    if defect=='extra_group':write(root/'group_020/GROUP.json',{})
    if defect=='extra_optimizer':write(root/'update_009.command.json',[])
    if defect=='diagnostics':change('GROUP_DIAGNOSTICS.json',lambda v:v.pop())
    if defect=='old_final_path':change('RESULT.json',lambda v:v.update(adapter='/old/adapter'))
    if defect=='four_group_bound':
        for i in [12,13,14]:make_group(i,first['adapter'],False)
    if defect=='final_group_missing':(root/'group_019/GROUP.json').unlink()
    if defect=='none':
        identity,_,_=e.admit_parent(tasks)
        assert identity['completed_updates']==8 and identity['optimizer']==str(root/'update_008/optimizer.pt')
        e.candidate_unchanged(identity)
        (root/'group_019/GROUP.json').write_text('{}')
        with pytest.raises(ValueError):e.candidate_unchanged(identity)
    else:
        with pytest.raises((ValueError,OSError,AssertionError)):e.admit_parent(tasks)


@pytest.mark.parametrize('defect',['none','wrong_step','nonfinite','param_order','adapter_identity','missing_state'])
def test_real_saved_optimizer_continuity(evaluation,tmp_path,defect):
    torch=pytest.importorskip('torch');e=evaluation
    old={'updates':7,'parameter_names':[f'p{i}' for i in range(992)],'adapter_sha256':'old',
        'optimizer':{'param_groups':[{'params':list(range(992))}],'state':{
            i:{'step':torch.tensor(7.),'exp_avg':torch.tensor([.1]),'exp_avg_sq':torch.tensor([.2])} for i in range(992)}}}
    new=copy.deepcopy(old);new.update(updates=8,adapter_sha256='new')
    for row in new['optimizer']['state'].values():row['step']+=1
    if defect=='wrong_step':new['optimizer']['state'][1]['step']+=1
    if defect=='nonfinite':new['optimizer']['state'][1]['exp_avg'][0]=float('nan')
    if defect=='param_order':new['parameter_names'].reverse()
    if defect=='adapter_identity':new['adapter_sha256']='wrong'
    if defect=='missing_state':new['optimizer']['state'].pop(1)
    a,b=tmp_path/'old.pt',tmp_path/'new.pt';torch.save(old,a);torch.save(new,b)
    if defect=='none':e.require_optimizer_continuity(a,b,8,'new')
    else:
        with pytest.raises(ValueError):e.require_optimizer_continuity(a,b,8,'new')


def test_evaluation_core_matches_r69(evaluation):
    old=importlib.import_module('run_arc2_fresh_rl_two_update_evaluation_20260924')
    names=['server_command','presentation_reference','observed_harness','require_pair','run_arm']
    def bodies(module):
        source=Path(module.__file__).read_text().replace('arc2-fresh-eight-eval-','arc2-fresh-two-eval-')
        return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(source).body
                if isinstance(n,ast.FunctionDef) and n.name in names}
    assert bodies(evaluation)==bodies(old)
    command=evaluation.server_command('owned',Path('/accepted/adapter'))
    assert evaluation.argument(command,'--lora-modules')=='fresh-rl-eight=/models/fresh-adapter'


@pytest.mark.parametrize('defect',['none','changed_tensor','nonfinite','missing_mapping','duplicate_mapping'])
def test_serving_export_requires_finite_bitwise_namespace_identity(evaluation,tmp_path,defect):
    torch=pytest.importorskip('torch')
    from safetensors.torch import save_file
    e=evaluation;adapter=tmp_path/'adapter';export=tmp_path/'export'
    adapter.mkdir();export.mkdir()
    src={f's{i}':torch.tensor([i/1000],dtype=torch.float32) for i in range(992)}
    dst={f'd{i}':v.clone() for i,v in enumerate(src.values())}
    mapping=[[f's{i}',f'd{i}'] for i in range(992)]
    if defect=='changed_tensor':dst['d1']+=1
    if defect=='nonfinite':src['s1'][0]=float('nan');dst['d1'][0]=float('nan')
    if defect=='missing_mapping':mapping.pop()
    if defect=='duplicate_mapping':mapping[0]=mapping[1]
    save_file(src,adapter/'adapter_model.safetensors');save_file(dst,export/'adapter_model.safetensors')
    for path in [adapter,export]:write(path/'adapter_config.json',{})
    write(export/'EXPORT_RECEIPT.json',{'tensor_mapping':mapping})
    serving=tmp_path/'SERVING.json';write(serving,{'serving_adapter_identity':{'serving_adapter':str(export)}})
    if defect=='none':assert e.require_export(adapter,serving)==export
    else:
        with pytest.raises(ValueError):e.require_export(adapter,serving)


def test_queue_timeout_preserves_pending_parent_and_starts_no_gpu(evaluation,tmp_path,monkeypatch):
    e=evaluation;times=iter([0,10])
    monkeypatch.setattr(e.time,'monotonic',lambda:next(times))
    monkeypatch.setattr(e,'read_json',lambda _: {'phase':'updated_policy_rollouts','completed_updates':8})
    monkeypatch.setattr(e,'service_state',lambda:{'ActiveState':'active','ExecMainStatus':'0','MainPID':'123'})
    with pytest.raises(TimeoutError):e.wait_parent(tmp_path,maximum=1)
    state=json.loads((tmp_path/'QUEUE_STATUS.json').read_text())
    assert state['phase']=='waiting_for_r71' and state['gpu_job_started'] is False
    assert state['required_accepted_updates']==8 and not (tmp_path/'DISPATCH_RECEIPT.json').exists()


def test_failed_parent_never_dispatches(evaluation,tmp_path,monkeypatch):
    monkeypatch.setattr(evaluation,'read_json',lambda _: {'phase':'failed','completed_updates':6})
    monkeypatch.setattr(evaluation,'service_state',lambda:{'ActiveState':'failed','ExecMainStatus':'1','MainPID':'0'})
    with pytest.raises(RuntimeError):evaluation.wait_parent(tmp_path)
    assert not (tmp_path/'DISPATCH_RECEIPT.json').exists()
