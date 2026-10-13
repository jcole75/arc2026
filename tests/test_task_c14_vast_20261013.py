import importlib.util
import json
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
import task_c14_vast_20261013 as c14
import task_c10b_vast_20261012 as old
import task_c10_vast_20261012 as api
from task_c14_prepare_20261013 import extract


def test_full_runs_fit_authorization_and_keep_floor():
    c14.configure()
    offer = dict(dph_base=1.0666666667, storage_cost=0.2)
    rate = api.hourly(offer)
    usable = min(27.8452612903, c14.BUDGET) - c14.FLOOR - c14.RESERVE
    assert (11.3 + 9 + .65) * rate < usable
    assert usable + c14.RESERVE < c14.BUDGET
    assert 27.8452612903 - usable - c14.RESERVE > 1


def test_only_authorized_offer_is_selected():
    c14.configure()
    other = dict(id=123, gpu_name='L4', num_gpus=4, rentable=True, rented=False,
                 disk_space=1300, cpu_ram=250000, dph_base=.5, storage_cost=.2)
    with pytest.raises(RuntimeError, match='authorized offer'):
        c14.choose([other])
    other['id'] = api.OFFER_ID
    assert c14.choose([other])['id'] == api.OFFER_ID


def test_exact_candidate_argv_and_runner():
    base = Path(__file__).parents[1]
    settings, runner, template, command = extract(base / 'notebooks/arc2026-27b-only-promptorder-n24-flashinfer-v030-20261013.ipynb')
    assert '--task-order' in runner and '--prompt-tokenizer' in runner
    assert command[command.index('--kv-cache-dtype')+1] == 'fp8'
    assert command[command.index('--attention-backend')+1] == 'FLASHINFER'
    assert json.loads(command[command.index('--speculative-config')+1]) == {'method':'mtp','num_speculative_tokens':2,'attention_backend':'FLASHINFER'}
    assert '--profiler-config' not in command
    assert settings['direct_second_guess']


def test_host_cap_accounting_and_unfinished_outputs():
    from task_c14_score_20261013 import outcome
    solutions={'t': [[[1]],[[2]],[[3]]]}
    submission={'t':[{'attempt_1':[[1]]},{'attempt_1':[[2]]},{'attempt_1':[[3]]}]}
    records=[{'task':'t','test_index':0,'attempt':1,'parsed':True,'usage':{'completion_tokens':102400}},
             {'task':'t','test_index':1,'attempt':1,'parsed':True,'usage':{'completion_tokens':102401}}]
    rows,stats=outcome(records,submission,solutions)
    assert stats['top1']==1
    assert stats['uncompleted_outputs']==1
    assert stats['over_cap_records']==1
    assert rows[0]['top1'] and not rows[1]['top1'] and not rows[2]['top1']


def test_task_bootstrap_clusters_multiple_outputs():
    from task_c14_score_20261013 import paired
    a=[{'task':'t','test_index':j,'top1':True,'first_record':True} for j in range(2)]
    b=[{'task':'t','test_index':j,'top1':False,'first_record':True} for j in range(2)]
    result=paired(a,b)
    assert result['tasks']==1 and result['outputs']==2
    assert result['delta_solves']==2
    assert result['task_bootstrap_95_ci_percentage_points']==[100,100]


def test_inactive_acceptance_zero_is_not_a_failure(tmp_path):
    from task_c14_score_20261013 import telemetry
    samples=[]
    for i in range(3):
        samples.append({'unix':1000+300*i,'elapsed_seconds':300*i,'counters_and_counts':{
            'vllm:generation_tokens_total':100*i,'vllm:spec_decode_num_draft_tokens_total':0,
            'vllm:spec_decode_num_accepted_tokens_total':0}})
    (tmp_path/'metrics.jsonl').write_text('\n'.join(json.dumps(x) for x in samples)+'\n')
    result=telemetry(tmp_path)
    assert result['zero_acceptance_spans']==[]
    assert result['generation_tokens']==200
    samples[-1]['counters_and_counts']['vllm:spec_decode_num_draft_tokens_total']=100
    (tmp_path/'metrics.jsonl').write_text('\n'.join(json.dumps(x) for x in samples)+'\n')
    result=telemetry(tmp_path)
    assert len(result['zero_acceptance_spans'])==1
