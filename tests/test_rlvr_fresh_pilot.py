import copy
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('run_arc2_fresh_rl_pilot_20260924')


@pytest.mark.parametrize('phase,active,exit_code,ready',[
    ('full_action_update','active','0',False),
    ('updated_policy_rollouts','active','0',False),
    ('completed','deactivating','0',False),
    ('completed','inactive','0',True),
])
def test_partial_loop_or_cleanup_cannot_dispatch(pilot,phase,active,exit_code,ready):
    assert pilot.parent_ready({'phase':phase},{'ActiveState':active,'ExecMainStatus':exit_code}) is ready


@pytest.mark.parametrize('phase,active,exit_code',[
    ('failed','active','0'),('full_action_update','failed','1'),
    ('full_action_update','inactive','0'),('completed','inactive','1'),
])
def test_parent_failure_stops_queue(pilot,phase,active,exit_code):
    with pytest.raises(RuntimeError):
        pilot.parent_ready({'phase':phase},{'ActiveState':active,'ExecMainStatus':exit_code})


def good_group(pilot):
    policy={'second_answer_phase':False,'training_sampling_profile':'full_support'}
    contract={'version':'full_support_029_v1','parameters':pilot.SAMPLING['parameters'],
              'logprobs_mode':'raw_logprobs'}
    group={'identity':{'policy_sha256':'current','task_id':'task',
        'dataset_manifest_sha256':pilot.DATA_SHA,'reward_version':pilot.REWARD_V2,
        'group_size':4,'episode_seconds':600,'policy':policy,'seed':5,
        'backend':'BF16 vLLM0.29 without speculative decoding'},
        'valid':True,'valid_siblings':4,'episodes':[]}
    for i in range(4):
        group['episodes'].append({'episode_id':f'episode_{i}','task_id':'task','seed':5+i,
            'valid':True,'policy_adapter_sha256':'current','protocol_isolation_verified':True,
            'second_answer_phase':False,'training_metrics':{'reward_receipt_version':'host_predictions_v1'},
            'requests':[{'sampling':contract,'tool_integrity':{'valid':True},'model':pilot.fresh.HARNESS_MODEL_ID}]})
    return group,policy


@pytest.mark.parametrize('defect',['none','old_policy','mixed_sibling','duplicate','missing',
    'infrastructure','sampling','raw_vs_processed','label_isolation','wrong_seed','reward','route'])
def test_saved_group_must_be_complete_current_policy_and_replayable(pilot,defect):
    group,policy=good_group(pilot);group=copy.deepcopy(group)
    if defect=='old_policy':group['identity']['policy_sha256']='old'
    if defect=='mixed_sibling':group['episodes'][0]['policy_adapter_sha256']='old'
    if defect=='duplicate':group['episodes'][1]['episode_id']='episode_0'
    if defect=='missing':group['episodes'].pop()
    if defect=='infrastructure':group['episodes'][0]['valid']=False
    if defect=='sampling':group['episodes'][0]['requests'][0]['sampling']['parameters']['top_p']=.95
    if defect=='raw_vs_processed':group['episodes'][0]['requests'][0]['sampling']['logprobs_mode']='processed_logprobs'
    if defect=='label_isolation':group['episodes'][0]['protocol_isolation_verified']=False
    if defect=='wrong_seed':group['episodes'][0]['seed']=9
    if defect=='reward':group['identity']['reward_version']='unverified'
    if defect=='route':group['episodes'][0]['requests'][0]['model']='base'
    if defect=='none':
        pilot.require_group(group,adapter_sha='current',policy=policy,task_id='task',seed=5)
    else:
        with pytest.raises(ValueError):
            pilot.require_group(group,adapter_sha='current',policy=policy,task_id='task',seed=5)


@pytest.mark.parametrize('defect',['none','reset_optimizer','skipped_update','prefix',
    'skipped_request','backend','wrong_group','same_adapter','nonfinite','zero_gradient','over_cap'])
def test_continuation_requires_preserved_optimizer_and_all_actions(pilot,defect):
    result={'status':'PASS','native_rl_update':True,'optimizer_updates':2,
        'optimizer_state_preserved':True,'group_sha256':'group','full_gradient_coverage':True,
        'adapter_sha256':'new','changed_adapter_tensors':992,'gradient_norm':.2,'loss':.1,
        'backend_audit':{'usable_with_correction':True,'gradient_selection':{'selected_fraction':1,'skipped_requests':0}}}
    preflight={'max_sequence_tokens':65536,'dropped_tokens':0};prior=1
    if defect=='reset_optimizer':result['optimizer_state_preserved']=False
    if defect=='skipped_update':result['optimizer_updates']=3
    if defect=='prefix':preflight['dropped_tokens']=1
    if defect=='skipped_request':result['backend_audit']['gradient_selection']['skipped_requests']=1
    if defect=='backend':result['backend_audit']['usable_with_correction']=False
    if defect=='wrong_group':result['group_sha256']='other'
    if defect=='same_adapter':result['adapter_sha256']='old'
    if defect=='nonfinite':result['loss']=float('nan')
    if defect=='zero_gradient':result['gradient_norm']=0
    if defect=='over_cap':prior=8;result['optimizer_updates']=9
    if defect=='none':
        pilot.require_continued_update(result,preflight,prior_updates=prior,original_sha='old',group_sha='group')
    else:
        with pytest.raises(ValueError):
            pilot.require_continued_update(result,preflight,prior_updates=prior,original_sha='old',group_sha='group')


def test_queue_failure_creates_no_gpu_work(pilot,tmp_path,monkeypatch):
    monkeypatch.setattr(pilot,'read_json',lambda _: {'phase':'failed'})
    monkeypatch.setattr(pilot,'service_state',lambda:{'ActiveState':'failed','ExecMainStatus':'1'})
    def forbidden(*a,**kw):
        raise AssertionError('queue must not invoke GPU work')
    monkeypatch.setattr(pilot.fresh,'spawn',forbidden)
    monkeypatch.setattr(pilot,'start_pinned_server',forbidden)
    with pytest.raises(RuntimeError,match='R63 failed'):
        pilot.wait_parent(tmp_path)
    assert not (tmp_path/'DISPATCH_RECEIPT.json').exists()


@pytest.mark.parametrize('prior,maximum,accepted',[(7,8,True),(8,8,False),
    (8,32,True),(31,32,True),(32,32,False),(31,64,False)])
def test_update_ceiling_is_explicit_and_old_default_is_preserved(pilot,prior,maximum,accepted):
    result={'status':'PASS','native_rl_update':True,'optimizer_updates':prior+1,
        'optimizer_state_preserved':True,'group_sha256':'group','full_gradient_coverage':True,
        'adapter_sha256':'new','changed_adapter_tensors':992,'gradient_norm':.2,'loss':.1,
        'backend_audit':{'usable_with_correction':True,
                         'gradient_selection':{'selected_fraction':1,'skipped_requests':0}}}
    preflight={'max_sequence_tokens':65536,'dropped_tokens':0}
    def check():
        pilot.require_continued_update(result,preflight,prior_updates=prior,
            maximum_updates=maximum,original_sha='old',group_sha='group')
    if accepted:check()
    else:
        with pytest.raises(ValueError):check()


@pytest.mark.parametrize('initial,target,contract',[(8,32,None),(4,8,{'extended':True}),
    (8,64,{'extended':True}),(32,64,{'extended':True})])
def test_unsupported_long_entries_fail_before_any_io(pilot,initial,target,contract,monkeypatch):
    monkeypatch.setattr(pilot,'verify_manifest',lambda *a:pytest.fail('must reject before filesystem or GPU access'))
    with pytest.raises(ValueError):
        pilot.main(initial_updates=initial,target_updates=target,extended_contract=contract)


@pytest.mark.parametrize('fail_effect',[False,True])
@pytest.mark.parametrize('no_signal',[False,True])
@pytest.mark.parametrize('initial_updates,fresh_initial',[(1,False),(2,False),(2,True),(4,False),(8,False)])
def test_pilot_orders_real_generation_checks_between_updates_and_stops_at_target(pilot,tmp_path,monkeypatch,fail_effect,no_signal,initial_updates,fresh_initial):
    """Exercise controller I/O/order with tiny receipts; this is no GPU acceptance."""
    # The controller changes process-wide policy variables; isolate this fake run.
    monkeypatch.setattr(pilot.os,'environ',dict(pilot.os.environ))
    import json
    import sys
    from types import SimpleNamespace
    write=lambda p,v: (p.parent.mkdir(parents=True,exist_ok=True),p.write_text(json.dumps(v)))
    bundle=tmp_path/'bundle';bundle.mkdir();(bundle/'SHA256SUMS').write_text('test')
    data=tmp_path/'data';data.mkdir();(data/'MANIFEST.json').write_text('{}')
    setup=tmp_path/'setup';setup.mkdir()
    parent=tmp_path/'parent';adapter=parent/'policy_adapter';adapter.mkdir(parents=True)
    (adapter/'adapter_model.safetensors').write_bytes(f'weights{initial_updates}'.encode())
    (adapter/'adapter_config.json').write_text('{}')
    optimizer=parent/'optimizer.pt';optimizer.write_bytes(f'optimizer{initial_updates}'.encode())
    policy={'second_answer_phase':False,'training_sampling_profile':'full_support','system_date':'2026-09-24'}
    target=32 if initial_updates==8 else 8 if initial_updates==4 else 4
    task_count=128 if target==32 else 6
    curriculum={'task_order':[f't{i}' for i in range(task_count)],
                'rows':[{'task_id':f't{i}','source':'official_training','size_quartile':i%4} for i in range(task_count)]}
    events=[];active={'server':False,'sha':None}
    def make_group(tid,sha,seed):
        group,_=good_group(pilot);group=copy.deepcopy(group)
        group['identity'].update(task_id=tid,policy_sha256=sha,policy=policy,seed=seed,
                                 dataset_manifest_sha256=pilot.DATA_SHA)
        for i,e in enumerate(group['episodes']):
            success=i==0 and not no_signal
            e.update(task_id=tid,policy_adapter_sha256=sha,seed=seed+i,
                reward=float(success),reward_components={'quality':float(success),'reward':float(success),'correct_outputs':int(success)})
        return group
    monkeypatch.setattr(pilot,'DATA',data);monkeypatch.setattr(pilot,'DATA_SHA',pilot.digest(data/'MANIFEST.json'))
    pending=parent/'next_policy_group/GROUP.json'
    write(pending,make_group('t1',pilot.digest(adapter/'adapter_model.safetensors'),105))
    parent_receipt={'adapter':adapter,'optimizer':optimizer,'pending':pending,'index':1,
        'policy':policy,'template':{},'curriculum':curriculum,'seed':5,'parent_result_sha256':'accepted'}
    if fresh_initial:
        parent_receipt.update(pending=None,assessed_evaluation={'status':'ASSESSED'})
    if target==8:
        parent_receipt['evaluation_cadence']={'next_full_comparison_after_cumulative_updates':8}
    if target==32:
        parent_receipt.update(extended_contract={'test_contract':True},
            evaluation_cadence={'next_full_comparison_after_cumulative_updates':32},
            assessed_evaluation={'status':'ASSESSED'})
        evaluation=importlib.import_module('run_arc2_fresh_rl_eight_update_evaluation_20260924')
        monkeypatch.setattr(evaluation,'require_export',lambda *a:events.append(('export',active['sha'])))
        def saved_check(update,old_optimizer,group,number):
            assert old_optimizer.read_bytes()==f'optimizer{number-1}'.encode()
            assert not active['server']
            events.append(('validated',number))
        monkeypatch.setattr(pilot,'require_extended_update_files',saved_check)
    monkeypatch.setattr(pilot,'admit_parent',lambda _:parent_receipt)
    monkeypatch.setattr(pilot,'verify_manifest',lambda *a:None)
    monkeypatch.setattr(pilot.fresh,'validate_evaluation_source',lambda *a:None)
    monkeypatch.setattr(pilot,'validate_data',lambda:{f't{i}':{} for i in range(task_count)})
    monkeypatch.setattr(pilot,'SETUP',setup)
    monkeypatch.setattr(pilot.signal,'signal',lambda *a:None)
    monkeypatch.setattr(pilot.fresh,'gpu_processes',lambda:['owned'] if active['server'] else [])
    def serve(folder,model,tokenizer,ad,*a,**kw):
        assert not active['server'];active['server']=True
        sha=pilot.digest(ad/'adapter_model.safetensors');active['sha']=sha
        events.append(('serve',sha));receipt=folder/'serving.json'
        write(receipt,{'adapter_effect':{'activation_demonstrated':not fail_effect}})
        def stop():
            active['server']=False;events.append(('stop',sha))
        return SimpleNamespace(receipt_path=receipt,stop_server=stop)
    monkeypatch.setattr(pilot,'start_pinned_server',serve)
    def gate(folder,*a,**kw):
        assert active['server'];events.append(('gate',active['sha']))
        write(folder/'ACCEPTANCE.json',{'status':'PASS'})
        return {'policy_adapter_sha256':active['sha']}
    monkeypatch.setattr(pilot.fresh,'native_gate',gate)
    def collect(folder,tid,task,ad,source,pol,template,seed,seconds):
        sha=pilot.digest(ad/'adapter_model.safetensors')
        assert active['server'] and sha==active['sha'] and seconds==600
        events.append(('generate',sha));group=make_group(tid,sha,seed)
        write(folder/'GROUP.json',group);return group
    monkeypatch.setattr(pilot.fresh,'collect_group',collect)
    def spawn(command,*a):
        assert not active['server']
        arg=lambda flag:Path(command[command.index(flag)+1])
        update=arg('--output');number=int(update.name.removeprefix('update_'))
        old=arg('--adapter');opt=arg('--optimizer');group_path=arg('--group')
        assert opt.read_bytes()==f'optimizer{number-1}'.encode()
        assert old.joinpath('adapter_model.safetensors').read_bytes()==f'weights{number-1}'.encode()
        events.append(('update',number))
        new=update/'policy_adapter';new.mkdir(parents=True)
        (new/'adapter_model.safetensors').write_bytes(f'weights{number}'.encode())
        (update/'optimizer.pt').write_bytes(f'optimizer{number}'.encode())
        result={'status':'PASS','native_rl_update':True,'optimizer_updates':number,
            'optimizer_state_preserved':True,'group_sha256':pilot.digest(group_path),
            'adapter_sha256':pilot.digest(new/'adapter_model.safetensors'),
            'optimizer_sha256':pilot.digest(update/'optimizer.pt'),'full_gradient_coverage':True,
            'changed_adapter_tensors':992,'gradient_norm':.1,'loss':-.1,
            'backend_audit':{'usable_with_correction':True,'gradient_selection':{'selected_fraction':1,'skipped_requests':0}}}
        write(update/'RESULT.json',result);write(update/'PREFLIGHT.json',{'max_sequence_tokens':65536,'dropped_tokens':0})
        return SimpleNamespace(wait=lambda **kw:0,poll=lambda:0)
    monkeypatch.setattr(pilot.fresh,'spawn',spawn)
    output=tmp_path/'run/work/acceptance'
    monkeypatch.setattr(sys,'argv',['pilot','--bundle',str(bundle),'--output',str(output)])
    run=lambda:pilot.main(initial_updates=initial_updates,fresh_initial_group=fresh_initial,target_updates=target,
                          extended_contract=parent_receipt.get('extended_contract'))
    if fail_effect:
        with pytest.raises(ValueError,match='positive live effect'):run()
        expected_updates=[] if fresh_initial or no_signal else [initial_updates+1]
        assert [v for kind,v in events if kind=='update']==expected_updates
        assert not any(kind in ('gate','generate') for kind,_ in events)
        assert json.loads((output/'STATUS.json').read_text())['phase']=='failed'
        assert not (output/'RESULT.json').exists()
    elif no_signal:
        with pytest.raises(RuntimeError,match='bounded groups produced no quality contrast'):run()
        assert not any(kind=='update' for kind,_ in events)
        assert sum(kind=='generate' for kind,_ in events)==(4 if fresh_initial else 3)
        assert len(json.loads((output/'GROUP_DIAGNOSTICS.json').read_text()))==4
        assert json.loads((output/'STATUS.json').read_text())['completed_updates']==initial_updates
        assert not (output/'RESULT.json').exists()
    else:
        run()
        result=json.loads((output/'RESULT.json').read_text())
        assert result['completed_updates']==target and result['new_updates']==target-initial_updates
        assert result['matched_holdout_evaluation_required'] is True
        assert [v for kind,v in events if kind=='update']==list(range(initial_updates+1,target+1))
        prefix=['serve','gate','generate','stop'] if fresh_initial else []
        cycle=['update','validated','serve','export','gate','generate','stop'] if target==32 else ['update','serve','gate','generate','stop']
        assert [kind for kind,_ in events]==prefix+cycle*(target-initial_updates)
    assert not active['server']


@pytest.mark.parametrize('initial,target',[(2,8),(4,9),(4,4),(3,8),(0,4)])
def test_pilot_rejects_unadmitted_entry_or_target(pilot,initial,target):
    with pytest.raises(ValueError,match='explicit accepted entry'):
        pilot.main(initial_updates=initial,target_updates=target)
