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
