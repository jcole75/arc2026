"""Money boundaries, new-key scope, and cleanup on a failed provider DELETE."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
import task_c19c_vast_20261014 as guard
import task_c19c_key_20261014 as key
from task_c19c_parallel_transfer_20261014 import partition
import task_c19_remote_20261014 as remote_base
from task_c19c_score_20261014 import audit
from task_c19c_dev40_queue_20261014 import rate, workload_minutes
from task_c19c_watch_20261014 import read_json, tail_jsonl


@pytest.mark.parametrize('credit,remaining',[(12.0341419497,10),(8,10),(12,3),(1.35,10)])
def test_lease_preserves_budget_and_account_floor(credit,remaining):
    allowance=guard.usable(credit,remaining)
    assert allowance+guard.RESERVE<=remaining
    assert credit-allowance-guard.RESERVE>=guard.FLOOR-1e-10


def test_frozen_image_and_time_and_attempts():
    guard.configure()
    assert guard.BUDGET==10
    assert guard.MAX_HOURS<9
    assert guard.old.MAX_ATTEMPTS==2
    assert all(guard.old.creation_payload(n)['image']==guard.STOCK_IMAGE for n in (1,2))
    with pytest.raises(RuntimeError): guard.old.creation_payload(3)


def test_key_is_restricted_to_read_only_model():
    line=key.public_line('ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAabc c19c-vast-temp\n')
    assert line.startswith('restrict,command="/usr/bin/rrsync -ro '+key.MODEL_DIR+'" ')
    assert line.endswith(' c19c-vast-temp')


@pytest.mark.parametrize('text',['-----BEGIN OPENSSH PRIVATE KEY-----','ssh-rsa AAAA c19c-vast-temp',
    'ssh-ed25519 AAAA old-key','ssh-ed25519 AAAA c19c-vast-temp\nssh-ed25519 BBBB injected'])
def test_existing_private_or_injected_key_rejected(text):
    with pytest.raises(RuntimeError): key.public_line(text)


def test_revoke_is_attempted_even_when_destroy_fails(tmp_path,monkeypatch):
    attempt=tmp_path/'attempt1';attempt.mkdir();(attempt/'creation_intent.json').write_text('{}')
    def fail(*args): raise RuntimeError('provider unavailable')
    calls=[]
    monkeypatch.setattr(guard.old,'destroy_attempt',fail)
    monkeypatch.setattr(guard,'cleanup',lambda root:calls.append(root))
    with pytest.raises(RuntimeError,match='provider unavailable'): guard.destroy('fake',tmp_path,'test')
    assert calls==[tmp_path]


def test_parallel_file_lists_are_disjoint_complete_and_balanced():
    rows=[dict(name=f'file_{i}',size=size) for i,size in enumerate([10727]+[1416]*48+[2400]*43+[5]*16)]
    bins=partition(rows)
    flattened=[row for group in bins for row in group]
    assert sorted(row['name'] for row in flattened)==sorted(row['name'] for row in rows)
    assert len({row['name'] for row in flattened})==len(rows)
    sizes=[sum(row['size'] for row in group) for group in bins]
    assert sum(sizes)==sum(row['size'] for row in rows)
    assert max(sizes)-min(sizes)<=max(row['size'] for row in rows)


def test_gpu_telemetry_timeout_does_not_abort_engine_sampling(tmp_path,monkeypatch):
    import subprocess,time
    monkeypatch.setattr(remote_base,'http',lambda path:b'counter 1\n')
    def timeout(argv,**kwargs): raise subprocess.TimeoutExpired(argv,10)
    monkeypatch.setattr(remote_base.subprocess,'run',timeout)
    remote_base.sample(tmp_path,time.time())
    row=json.loads((tmp_path/'metrics.jsonl').read_text())
    assert row['gpu_csv']==''
    assert row['gpu_query_error']['error']=='nvidia_smi_timeout'
    assert row['metrics']=='counter 1\n'


def test_accuracy_audit_distinguishes_errors_from_api_returns():
    solutions={'a':[[[1]]],'b':[[[2]]],'c':[[[3]]]}
    targets=[['a',0],['b',0],['c',0]]
    records=[dict(task='a',test_index=0,attempt=1,parsed=True,grid=[[1]],
                  finish='stop',usage=dict(completion_tokens=100)),
             dict(task='b',test_index=0,attempt=1,error='connection closed')]
    reference={'outcomes':[dict(task=t,test_index=0,top1=True) for t in solutions]}
    result=audit(records,{},solutions,targets,{'ref':reference})
    assert result['api_returned']==1
    assert result['censored_outputs']==2
    assert result['error_records']==1
    assert result['full_panel_exact_bounds']==[1,3]
    assert result['paired']['ref']['covered']['outputs']==1
    assert result['paired']['ref']['reference_covered_exact']==1
    assert result['complete_panel'] is False


def test_accuracy_audit_counts_a_capped_parse_failure_as_a_return():
    result=audit([dict(task='a',test_index=0,attempt=1,parsed=False,finish='length',
                       usage=dict(completion_tokens=102400))],{},
                 {'a':[[[1]]]},[['a',0]],{})
    assert result['api_returned']==1
    assert result['exact']==0
    assert result['complete_panel'] is True
    assert result['cap_hits']==1
    assert result['parse_failures']==1


def test_accuracy_audit_rejects_duplicate_first_answers():
    record=dict(task='a',test_index=0,attempt=1,usage=dict(completion_tokens=1))
    with pytest.raises(ValueError,match='duplicate first-answer'):
        audit([record,record],{}, {'a':[[[1]]]},[['a',0]],{})


def test_dev40_queue_reserves_reload_and_never_launches_past_end():
    assert workload_minutes(1000,1000)==0
    assert workload_minutes(1000,500)==2
    assert 500+360+workload_minutes(1000,500)*60<=1000


def test_dev40_queue_rejects_incomplete_or_reset_counters(tmp_path):
    p=tmp_path/'metrics.jsonl'
    def write(rows):
        p.write_text(''.join(json.dumps(dict(unix=t,metrics=f'vllm:generation_tokens_total{{engine="0"}} {n}\n'))+'\n' for t,n in rows))
    write([(0,0),(1800,180000)])
    assert rate(p)==100
    write([(0,0),(900,90000)])
    with pytest.raises(ValueError,match='incomplete'):rate(p)
    write([(0,100),(1800,0)])
    with pytest.raises(ValueError,match='reset'):rate(p)


def test_observer_distinguishes_pretty_json_from_jsonl_and_partial_tails(tmp_path):
    p=tmp_path/'budget.json'
    p.write_text(json.dumps({'observed_debit':5.7163},indent=2))
    assert read_json(p)['observed_debit']==5.7163
    p=tmp_path/'progress.jsonl'
    p.write_text('{"unix":1}\n{"unix":2')
    assert tail_jsonl(p)=={'unix':1}
    assert read_json(tmp_path/'missing.json')=={}
