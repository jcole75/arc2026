import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import eval_opencode_precommit_reconcile_arc2 as evaluator
import run_nvarc_opencode_fallback as scheduler
import rlvr_second_answer_audit as audit
from rlvr_eval_policy import evaluation_command
from run_rlvr_matched_dev32_20260922 import score_submission


@pytest.fixture
def executed(monkeypatch,tmp_path):
    args=SimpleNamespace(scratch_root=tmp_path/'scratch',base_url='http://127.0.0.1:8085',
        model_id='qwen38-nvfp4',opencode_variant='xhigh',context_size=65536,output_limit=32768,
        stage_timeout=450,opencode_bin='opencode',bwrap_bin='bwrap',opencode_sandbox=True,
        sandbox_network_mode='isolated',prompt_only_test_inputs=True,rlm_training_context=True,
        disable_runtime_recovery=True,disable_direct_candidates=True,code_delivery_reserve_seconds=0,
        solver_tool_first=False,code_only_phase2_prompt=False,post_code_second_candidate=False,
        solver_use_precommit_reasoning=False,second_answer_phase=True,task_budget_seconds=600,
        stop_at_unix=time.time()+600,max_unmodified_solver_steps=6,rescue_capture_first_candidate=True,
        rlm_compaction_policy='default',airv_mode='single',single_code_only=True)
    prompts=[]
    def stage(scratch,*,name,prompt,**kwargs):
        prompts.append(prompt)
        value=2 if '/second/' in str(scratch) else 1
        (scratch/'solver.py').write_text(f'def transform(grid): return [[{value}]]\n')
        folder=tmp_path/'capture'/str(len(prompts));folder.mkdir(parents=True)
        (folder/'forwarded_request.body').write_text(json.dumps({'messages':[
            {'role':'user','content':'"'+prompt.replace('"','\\"')+'"'}],
            'tools':[{'type':'function','function':{'name':'bash'}}]}))
        (folder/'result.json').write_text(json.dumps({'complete':True,'upstream_status':200}))
        (folder/'response.body').write_text('data: '+json.dumps({'choices':[{'delta':{
            'tool_calls':[{'index':0,'function':{'name':'bash','arguments':'{}'}}]}}]})+'\n\n')
        (folder/'usage.json').write_text(json.dumps({'usage':{'completion_tokens':5,
            'completion_tokens_details':{'reasoning_tokens':3}}}))
        return {'name':name,'content':'','reasoning':'','tool_trace':[],
                'model_result':{'usage':{'output_tokens':5}}}
    monkeypatch.setattr(evaluator,'run_stage',stage)
    monkeypatch.setattr(evaluator,'execute_task_solver',lambda scratch,**kw:
        {'candidates':[[[2 if '/second/' in str(scratch) else 1]]]*2,'training_ok':True,'error':None})
    task={'train':[{'input':[[0]],'output':[[1]]}],
          'test':[{'input':[[7]]},{'input':[[8]]}]}
    rows=scheduler._evaluate_job({'task_id':'abcdef12','priority':0,'all_test_indices':[0,1],
        'queries':[{'test_index':i,'empty_slots':['attempt_1','attempt_2']} for i in range(2)]},
        {'abcdef12':task},args,args.base_url)
    reference={'prompts':{'abcdef12':prompts[0]},
               'control_users':{'abcdef12':'"'+prompts[0].replace('"','\\"')+'"'}}
    return tmp_path,{'abcdef12':task},rows,reference


def test_both_phase_records_and_native_requests_are_audited(executed):
    folder,panel,rows,reference=executed
    result=audit.audit_records(folder,panel,rows,inline=False,final=True)
    assert result['first_phase']['coverage']['training_verified_outputs']==2
    assert result['second_phase']['coverage']['training_verified_outputs']==2
    assert result['promoted_outputs']==[('abcdef12',0),('abcdef12',1)]
    assert all(r['fallback_priority']==0 and r['endpoint']==r['settings']['base_url'] for r in rows)
    presentation=audit.audit_presentation(folder,panel,reference,final=True,records=rows)
    assert presentation['task_ids_by_phase']=={'first':['abcdef12'],'second':['abcdef12']}
    assert all(presentation['tokens_by_phase'][p]['native_tool_calls']==1 for p in ('first','second'))
    scores=audit.score_phases(panel,{'abcdef12':[[[1]],[[2]]]},rows,score_submission)
    assert scores['first_preserved_score']['correct_top2']==1
    assert scores['second_alone_score']['correct_top2']==1


@pytest.mark.parametrize('damage',['first_answer','first_program','first_json','second_labels','second_prompt',
                                  'second_deadline','scheduler_endpoint','settings'])
def test_audit_rejects_evidence_or_isolation_damage(executed,damage):
    folder,panel,rows,reference=executed
    if damage=='first_answer':
        rows[0]['attempt_1']=[[8]]
    elif damage=='first_program':
        (Path(rows[0]['workspace'])/'solver.py').write_text('overwritten')
    elif damage=='first_json':
        Path(rows[0]['second_answer']['first_records_path']).write_text('[]')
    elif damage=='second_labels':
        rows[0]['second_answer_record']['audit']['workspace_preflight']['test_solution_keys_present']=True
    elif damage=='second_prompt':
        rows[0]['second_answer_record']['prompt']+='The host query prediction was...'
    elif damage=='second_deadline':
        rows[0]['second_answer']['second_deadline_unix']+=10000
    elif damage=='scheduler_endpoint':
        rows[0]['endpoint']='http://wrong-model-endpoint'
    else:
        rows[0]['settings']['stage_timeout']+=100
    with pytest.raises((ValueError,KeyError)):
        audit.audit_records(folder,panel,rows,inline=False,final=True)


def test_capture_must_contain_exact_source_only_second_prompt(executed):
    folder,panel,rows,reference=executed
    path=folder/'capture/2/forwarded_request.body'
    request=json.loads(path.read_text());request['messages'][0]['content']+='extra feedback'
    path.write_text(json.dumps(request))
    with pytest.raises(ValueError,match='exact declared'):
        audit.audit_presentation(folder,panel,reference,final=True,records=rows)


def test_phase_command_is_explicit_and_off_means_identical_baseline(tmp_path):
    def command(**kwargs):
        return evaluation_command(tmp_path,tmp_path,tmp_path/'entry',Path('python3'),port=1,seconds=600,**kwargs)
    assert command(second_answer_phase=False)==command()
    assert command(second_answer_phase=True)==command()+[
        '--second-answer-phase','--second-answer-max-seconds','180','--second-answer-reserve-fraction','0.25']
