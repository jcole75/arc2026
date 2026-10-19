import copy
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def resume(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('run_arc2_fresh_rl_resume_20260924')


@pytest.mark.parametrize('phase,active,code,expected',[
    ('updated_policy_rollouts','active','0',False),('completed','deactivating','0',False),
    ('completed','inactive','0',True),('failed','failed','1','error'),
    ('updated_policy_rollouts','inactive','0','error'),('completed','inactive','1','error')])
def test_requires_complete_recovery_and_cleanup(resume,phase,active,code,expected):
    args=({'phase':phase},{'ActiveState':active,'ExecMainStatus':code})
    if expected=='error':
        with pytest.raises(RuntimeError):resume.parent_ready(*args)
    else:assert resume.parent_ready(*args) is expected


@pytest.mark.parametrize('defect',['none','extra_update','partial_loop','no_effect','no_generation',
    'wrong_bundle','changed_sampling','changed_dataset','wrong_counter'])
def test_no_admission_without_zero_update_complete_recovery(resume,defect):
    plan={'mode':'fresh_recovery','optimizer_updates_permitted':0,'bundle_sha256':resume.PARENT_SHA,
        'training_sampling':copy.deepcopy(resume.SAMPLING),'dataset_manifest_sha256':resume.DATA_SHA,
        'context_counter':'chat_completion_render_v1'}
    result={'status':'PASS','completed_updates':2,'new_updates':0,'recovered_pending_update':2,
        'positive_served_effect':True,'new_adapter_used_for_next_generation':True,'plan':plan}
    if defect=='extra_update':result['new_updates']=1
    if defect=='partial_loop':result['status']='PENDING'
    if defect=='no_effect':result['positive_served_effect']=False
    if defect=='no_generation':result['new_adapter_used_for_next_generation']=False
    if defect=='wrong_bundle':plan['bundle_sha256']='different'
    if defect=='changed_sampling':plan['training_sampling']['parameters']['top_k']=20
    if defect=='changed_dataset':plan['dataset_manifest_sha256']='different'
    if defect=='wrong_counter':plan['context_counter']='tokenize'
    if defect=='none':resume.require_summary(result,plan)
    else:
        with pytest.raises(ValueError):resume.require_summary(result,plan)


def test_failed_recovery_queue_never_dispatches(resume,tmp_path,monkeypatch):
    monkeypatch.setattr(resume,'read_json',lambda _: {'phase':'failed'})
    monkeypatch.setattr(resume,'service_state',lambda:{'ActiveState':'failed','ExecMainStatus':'1'})
    with pytest.raises(RuntimeError):resume.wait_parent(tmp_path)
    assert not (tmp_path/'DISPATCH_RECEIPT.json').exists()


def test_resume_uses_strict_admission_and_only_two_additional_updates(resume,monkeypatch):
    calls=[]
    monkeypatch.setattr(resume.pilot,'main',lambda **kw:calls.append(kw))
    resume.main()
    assert calls==[{'parent_admitter':resume.admit_parent,'initial_updates':2,
        'parent_path':resume.PARENT,'parent_sha':resume.PARENT_SHA,'parent_waiter':resume.wait_parent}]
