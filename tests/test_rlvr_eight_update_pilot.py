import copy
import hashlib
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def continuation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('run_arc2_fresh_rl_eight_update_pilot_20260924')


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize('phase,active,count,code,ready',[
    ('collecting_rollouts','active',2,'0',False),('completed','deactivating',4,'0',False),
    ('completed','inactive',4,'0',True),('failed','failed',2,'1',None),
    ('completed','inactive',3,'0',None),('updated_policy_rollouts','inactive',4,'0',None),
    ('completed','inactive',4,'1',None)])
def test_wait_requires_all_four_updates_and_cleanup(continuation,phase,active,count,code,ready):
    state={'phase':phase,'completed_updates':count};service={'ActiveState':active,'ExecMainStatus':code}
    if ready is None:
        with pytest.raises(RuntimeError):continuation.parent_ready(state,service)
    else:assert continuation.parent_ready(state,service) is ready


def accepted_parent(e,tmp_path,monkeypatch):
    from test_rlvr_fresh_pilot import good_group
    root=tmp_path/'parent/work/acceptance';root.mkdir(parents=True)
    monkeypatch.setattr(e,'PARENT',root.parents[1]);monkeypatch.setattr(e,'verify_manifest',lambda *a:None)
    monkeypatch.setattr(e,'service_state',lambda:{'ActiveState':'inactive','ExecMainStatus':'0'})
    tasks={f't{i}':{'train':[{'input':[[0]],'output':[[1]]}],'test':[{'input':[[0]]}]} for i in range(20)}
    data=tmp_path/'data';write(data/'grader/train_solutions.json',{tid:[[[1]]] for tid in tasks})
    monkeypatch.setattr(e,'DATA',data)
    policy={'training_sampling_profile':'full_support','second_answer_phase':False,'training_boards':'external'}
    curriculum={'task_order':list(tasks),'rows':[{'task_id':tid,'source':'official_training','size_quartile':i%4}
                                              for i,tid in enumerate(tasks)]}
    def weights(folder,n):
        adapter=folder/'policy_adapter';adapter.mkdir(parents=True)
        (adapter/'adapter_model.safetensors').write_bytes(f'weights{n}'.encode())
        (adapter/'adapter_config.json').write_text('{}')
        optimizer=folder/'optimizer.pt';optimizer.write_bytes(f'optimizer{n}'.encode())
        return adapter,optimizer
    adapter,optimizer=weights(tmp_path/'ancestor',2)
    first={'adapter':adapter,'optimizer':optimizer,'pending':None,'index':8,'seed':5,'policy':policy,
        'template':{},'curriculum':curriculum,'parent_result_sha256':'assessed-result',
        'assessed_evaluation':{'status':'ASSESSED'}}
    monkeypatch.setattr(e.entry,'admit_parent',lambda _:first)
    # These leaves have independent tests and are additionally replayed against real remote captures.
    monkeypatch.setattr(e,'checked_episode',lambda *a:None)
    def effect(folder,ad,sha):
        path=folder/'owned.SERVING.json'
        assert e.read_json(path)=={'adapter':str(ad),'sha':sha,'effect':True}
        return path
    monkeypatch.setattr(e.recovery,'require_effect',effect)
    def native(folder,sha):
        if e.read_json(folder/'ACCEPTANCE.json')!={'status':'PASS','sha':sha}:raise ValueError('native failed')
    monkeypatch.setattr(e.recovery,'require_native',native)
    def acceptance(folder,number,ad):
        sha=e.digest(ad/'adapter_model.safetensors');serving=root/f'{folder}_serving_{number:03d}/owned.SERVING.json'
        write(serving,{'adapter':str(ad),'sha':sha,'effect':True})
        gate=root/f'{folder}_canary_{number:03d}'
        write(gate/'ACCEPTANCE.json',{'status':'PASS','sha':sha});write(gate/'EPISODE.json',{})
        return serving,gate
    serving,gate=acceptance('current',2,adapter)
    def group(index,ad,signal):
        tid=f't{index}';g,_=good_group(e.pilot);g=copy.deepcopy(g);sha=e.digest(ad/'adapter_model.safetensors')
        g['identity'].update(task_id=tid,policy_sha256=sha,policy=policy,seed=5+100*index,
            input_sha256=hashlib.sha256(json.dumps(tasks[tid],sort_keys=True).encode()).hexdigest())
        for i,ep in enumerate(g['episodes']):
            hit=signal and i==0
            metrics={'source_written':hit,'training_perfect':hit,'exact_pair_fraction':float(hit),
                'minimum_pair_accuracy':float(hit),'mean_pair_accuracy':float(hit),'reward_receipt_version':'host_predictions_v1'}
            ep.update(task_id=tid,policy_adapter_sha256=sha,seed=5+100*index+i,training_metrics=metrics,
                selected=[{'attempt_1':[[int(hit)]],'attempt_2':[[int(hit)]]}],generated_tokens=2,query_exact_fraction=float(hit))
            ep['requests'][0].update(prompt_token_ids=[1,2],gen_token_ids=[3,4],gen_logprobs=[-.1,-.2])
            reward=e.verified_reward(query_exact_fraction=float(hit),query_count=1,generated_tokens=2,metrics=metrics)
            ep.update(reward_components=reward,reward=reward['reward'])
        path=root/f'group_{index:03d}/GROUP.json';write(path,g);return path,g
    plan={'mode':'fresh_pilot','target_updates':4,'initial_updates':2,'max_groups_per_update':4,
        'seconds_per_group':600,'siblings':4,'bundle_sha256':e.PARENT_SHA,'training_sampling':e.pilot.SAMPLING,
        'dataset_manifest_sha256':e.DATA_SHA,'kernel_profile':'torch_segmented','gradient_window':65536,
        'update_watchdog_seconds':7200,'curriculum_start_index':8,'initial_group_generated_after_admission':True,
        'initial_next_group_sha256':None,'parent_result_sha256':first['parent_result_sha256'],
        'parent_bundle_sha256':e.entry.PARENT_SHA,'initial_adapter_sha256':e.digest(adapter/'adapter_model.safetensors'),
        'initial_optimizer_sha256':e.digest(optimizer),'assessed_evaluation':first['assessed_evaluation'],
        'selection':policy,'seed':5}
    diagnostics=[];updates=[]
    for number,index in [(3,9),(4,11)]:
        path,g=group(index-1,adapter,False)
        diagnostics.append(e.group_diagnostics(g,curriculum['rows'][index-1],'skip_low_dense_reward_contrast'))
        path,g=group(index,adapter,True);update=root/f'update_{number:03d}'
        write(root/f'update_{number:03d}.command.json',['python','updater','--adapter',str(adapter),'--optimizer',str(optimizer),
            '--group',str(path),'--output',str(update),'--lr','2e-6','--max-sequence-tokens','65536','--kernel-profile','torch_segmented'])
        adapter,optimizer=weights(update,number);sha=e.digest(adapter/'adapter_model.safetensors')
        preflight=e.gradient_preflight(g['episodes'],65536)
        audit={'mean_abs':.01,'p99_abs':.1,'max_abs':.2,'max_positive':.2,'fraction_upper_capped':0,
            'fraction_abs_gt_one':0,'tokens':8,'usable_with_correction':True,
            'gradient_selection':{'selected_fraction':1,'skipped_requests':0,'selected_tokens':8,'total_requests':4,'selected_requests':4}}
        result={'status':'PASS','native_rl_update':True,'optimizer_updates':number,'optimizer_state_preserved':True,
            'group_sha256':e.digest(path),'full_gradient_coverage':True,'adapter_sha256':sha,
            'optimizer_sha256':e.digest(optimizer),'changed_adapter_tensors':992,'gradient_norm':.1,'loss':-.1,'backend_audit':audit}
        write(update/'RESULT.json',result);write(update/'PREFLIGHT.json',preflight);write(update/'BACKEND_AUDIT.json',audit)
        write(update/'PROGRESS.json',{'phase':'backpropagation','request':4,'requests':4})
        diagnostics.append(e.group_diagnostics(g,curriculum['rows'][index],'update_verified',result))
        serving,gate=acceptance('updated',number,adapter);pending,_=group(index+1,adapter,False)
        updates.append({'optimizer_updates':number,'result_sha256':e.digest(update/'RESULT.json'),
            'adapter_sha256':sha,'optimizer_sha256':e.digest(optimizer),'serving_receipt_sha256':e.digest(serving),
            'canary_acceptance_sha256':e.digest(gate/'ACCEPTANCE.json'),'next_policy_group':str(pending),
            'next_policy_group_sha256':e.digest(pending)})
    g=e.read_json(pending);diagnostics.append(e.group_diagnostics(g,curriculum['rows'][12],'next_policy_rollout_verified'))
    result={'status':'PASS','completed_updates':4,'new_updates':2,'plan':plan,'updates':updates,
        'positive_served_effect':True,'new_adapter_used_for_next_generation':True,'matched_holdout_evaluation_required':True,
        'adapter':str(adapter),'optimizer':str(optimizer),'next_policy_group':str(pending),'adapter_sha256':sha,
        'optimizer_sha256':e.digest(optimizer),'next_policy_group_sha256':e.digest(pending)}
    for name,value in {'PLAN':plan,'RESULT':result,'UPDATES':updates,'CURRICULUM':curriculum,'PRESENTATION_REFERENCE':{},
                       'STATUS':{'phase':'completed','completed_updates':4,'observed_unix':10},'TERMINAL':{'finished_unix':11},
                       'GROUP_DIAGNOSTICS':diagnostics,'TRAINING_DIAGNOSTICS':e.summarize_groups(diagnostics)}.items():
        write(root/(name+'.json'),value)
    return root,tasks


@pytest.mark.parametrize('defect',['none','short','missing_cleanup','assessment','optimizer_reset','optimizer_command',
    'prefix','kernel','learning_rate','used_skipped_group','group_gap','missing_sibling','wrong_route',
    'reward','unreplayed_actions','undifferentiated_actions','numeric','failed_canary','old_next_policy',
    'extra_group','extra_optimizer','diagnostics','old_final_path'])
def test_complete_parent_chain_is_required(continuation,tmp_path,monkeypatch,defect):
    e=continuation;root,tasks=accepted_parent(e,tmp_path,monkeypatch)
    def change(rel,fn):
        path=root/rel;v=e.read_json(path);fn(v);write(path,v)
    def cmd(flag,value):
        change('update_003.command.json',lambda v:v.__setitem__(v.index(flag)+1,value))
    if defect=='short':change('RESULT.json',lambda v:v.update(completed_updates=3))
    if defect=='missing_cleanup':(root/'TERMINAL.json').unlink()
    if defect=='assessment':change('PLAN.json',lambda v:v.update(assessed_evaluation={}))
    if defect=='optimizer_reset':change('update_003/RESULT.json',lambda v:v.update(optimizer_state_preserved=False))
    if defect=='optimizer_command':cmd('--optimizer','/old/optimizer.pt')
    if defect=='prefix':cmd('--max-sequence-tokens','20000')
    if defect=='kernel':cmd('--kernel-profile','native')
    if defect=='learning_rate':cmd('--lr','1e-4')
    if defect=='used_skipped_group':cmd('--group',str(root/'group_008/GROUP.json'))
    if defect=='group_gap':(root/'group_008/GROUP.json').unlink()
    if defect=='missing_sibling':change('group_008/GROUP.json',lambda v:v['episodes'].pop())
    if defect=='wrong_route':change('group_008/GROUP.json',lambda v:v['episodes'][0]['requests'][0].update(model='base'))
    if defect=='reward':change('group_008/GROUP.json',lambda v:v['episodes'][0].update(reward=4))
    if defect=='unreplayed_actions':change('update_003/PREFLIGHT.json',lambda v:v.update(rollout_tokens=7))
    if defect=='undifferentiated_actions':change('update_003/PROGRESS.json',lambda v:v.update(request=3))
    if defect=='numeric':change('update_003/BACKEND_AUDIT.json',lambda v:v.update(mean_abs=.1))
    if defect=='failed_canary':change('updated_canary_003/ACCEPTANCE.json',lambda v:v.update(status='FAIL'))
    if defect=='old_next_policy':change('group_010/GROUP.json',lambda v:v['identity'].update(policy_sha256='old'))
    if defect=='extra_group':write(root/'group_013/GROUP.json',{})
    if defect=='extra_optimizer':write(root/'update_005.command.json',[])
    if defect=='diagnostics':change('GROUP_DIAGNOSTICS.json',lambda v:v.pop())
    if defect=='old_final_path':change('RESULT.json',lambda v:v.update(adapter='/old/adapter'))
    if defect=='none':
        parent=e.admit_parent(tasks)
        assert parent['index']==12 and parent['evaluation_cadence']==e.CADENCE
        assert parent['optimizer']==root/'update_004/optimizer.pt'
    else:
        with pytest.raises((ValueError,OSError,AssertionError)):e.admit_parent(tasks)


def test_entry_uses_eight_update_cap_without_an_evaluation(continuation,monkeypatch):
    calls=[];e=continuation;monkeypatch.setattr(e.pilot,'main',lambda **kw:calls.append(kw));e.main()
    assert calls==[{'parent_admitter':e.admit_parent,'initial_updates':4,'target_updates':8,
        'parent_path':e.PARENT,'parent_sha':e.PARENT_SHA,'parent_waiter':e.wait_parent}]


def test_failed_parent_never_starts_gpu_work(continuation,tmp_path,monkeypatch):
    e=continuation
    monkeypatch.setattr(e,'read_json',lambda _: {'phase':'failed','completed_updates':2})
    monkeypatch.setattr(e,'service_state',lambda:{'ActiveState':'failed','ExecMainStatus':'1'})
    with pytest.raises(RuntimeError):e.wait_parent(tmp_path)
    assert not (tmp_path/'DISPATCH_RECEIPT.json').exists()
