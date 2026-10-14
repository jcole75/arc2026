"""C21 spending boundaries, single-contract cleanup, timing and checkpoint scope."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]/"scripts"))
import task_c21_vast_20261014 as guard
import task_c21_remote_20261014 as remote
from task_c21_analyze_20261014 import metrics, summarize


@pytest.mark.parametrize("credit,remaining", [(3.112506516,3.5),(5,3.5),(2,1),(1.15,3.5)])
def test_allowance_respects_floor_and_total_cap(credit, remaining):
    usable = guard.allowance(credit,remaining)
    assert usable+guard.RESERVE <= remaining
    assert credit-usable-guard.RESERVE >= guard.FLOOR-1e-9


def test_two_stock_attempts_and_wall_bound():
    guard.configure()
    assert guard.MAX_HOURS < 2
    assert guard.BUDGET == 2.5
    assert guard.FLOOR > 1
    for n in (1,2):
        assert guard.old.creation_payload(n)["image"] == guard.IMAGE
    with pytest.raises(RuntimeError):
        guard.old.creation_payload(3)


def test_no_rental_over_existing_instance(tmp_path,monkeypatch):
    chain = tmp_path/"chain"
    (chain/"attempt1").mkdir(parents=True)
    (chain/"finished.json").write_text('{}')
    (chain/"attempt1/destroyed.json").write_text('{}')
    (chain/"closeout.json").write_text(json.dumps({"account_credit_after":3.11}))
    monkeypatch.setattr(guard,"CHAIN_STATE",chain)
    (tmp_path/"heartbeat.json").write_text(json.dumps({"unix":guard.time.time()}))
    monkeypatch.setattr(guard.api,"list_instances",lambda token:[{"id":1}])
    with pytest.raises(RuntimeError,match="an account instance"):
        guard.rent("fake",tmp_path)


def test_chain_must_be_finished(tmp_path,monkeypatch):
    monkeypatch.setattr(guard,"CHAIN_STATE",tmp_path/"missing")
    with pytest.raises(RuntimeError,match="C19c has not finished"):
        guard.rent("fake",tmp_path)


def test_spec_fallback_uses_same_checkpoint_and_precision():
    spec = remote.server_command(True)
    plain = remote.server_command(False)
    assert spec[:len(plain)] == plain
    assert "--speculative-draft-model-path" not in spec
    assert "--language-model-only" not in plain  # Stock SGLang rejects Qwen3_5 VL.
    assert "--disable-prefill-cuda-graph" in plain  # Leave headroom for late-loaded SM89 kernels.
    assert "EAGLE" in spec
    for flag,value in [("--tp","4"),("--context-length","139264"),("--max-running-requests","24"),
                       ("--kv-cache-dtype","fp8_e4m3"),("--mamba-ssm-dtype","float32"),
                       ("--max-mamba-cache-size","120")]:
        assert plain[plain.index(flag)+1] == value


def test_n16_reserves_its_own_state_pool():
    command=remote.server_command(True,16)
    assert command[command.index('--max-running-requests')+1]=='16'
    assert command[command.index('--max-mamba-cache-size')+1]=='80'


def test_handoff_groups_require_exact_argv_and_parent(tmp_path,monkeypatch):
    cases=[(101,[b'python3',b'-m',b'sglang.launch_server',b'--model-path',b'/root/task_c10/model'],6638),
           (102,[b'python3',b'-c',b'sglang.launch_server /root/task_c10/model'],6638),
           (103,[b'python3',b'/root/task_c10/direct_arm.py'],9999)]
    for pid,argv,parent in cases:
        entry=tmp_path/str(pid);entry.mkdir()
        (entry/'cmdline').write_bytes(b'\0'.join(argv)+b'\0')
        (entry/'status').write_text('Name:\tfixture\nPPid:\t'+str(parent)+'\n')
    monkeypatch.setattr(remote.os,'getpgid',lambda pid:pid)
    assert remote.owned_groups(6638,tmp_path)==[101]


def test_realtime_decode_counts_exclude_prefill_and_completed_request_counter():
    raw = 'sglang:realtime_tokens_total{mode="decode"} 50\nsglang:realtime_tokens_total{mode="prefill_compute"} 500\nsglang:generation_tokens_total 0\n'
    assert metrics(raw)['decode_tokens'] == 50
    rows=[dict(unix=0,metrics=raw),dict(unix=10,metrics=raw.replace(' 50\n',' 150\n'))]
    assert summarize(rows)['tokens_per_second'] == 10


def test_counter_reset_invalidates_the_window():
    rows=[dict(unix=0,metrics='sglang:realtime_tokens_total{mode="decode"} 50'),
          dict(unix=10,metrics='sglang:realtime_tokens_total{mode="decode"} 10')]
    assert summarize(rows)['tokens_per_second'] is None
    assert summarize(rows)['counter_resets'] == 1


def test_observed_mean_sequence_length_uses_actual_running_count():
    raw='sglang:num_running_reqs 23\nsglang:decode_sum_seq_lens 230000\n'
    assert metrics(raw)['sglang:mean_running_seq_len']==10000


def test_lazy_retraction_counter_and_unknown_metric_are_distinct():
    rows=[dict(unix=0,metrics='sglang:realtime_tokens_total{mode="decode"} 0\nsglang:num_retracted_reqs 0'),
          dict(unix=10,metrics='sglang:realtime_tokens_total{mode="decode"} 100\nsglang:num_retracted_requests_total 3')]
    assert summarize(rows)['retractions']==3
    for row in rows:
        row['metrics']=row['metrics'].split('\n')[0]
    assert summarize(rows)['retractions'] is None


def test_c21b_prioritizes_n24_then_nospec_before_optional_n16(tmp_path,monkeypatch):
    monkeypatch.setattr(remote,"ROOT",tmp_path)
    monkeypatch.setattr(remote,"download",lambda:None)
    monkeypatch.setattr(remote,"archive",lambda:None)
    calls=[]
    monkeypatch.setattr(remote,"serve",lambda spec,windows,deadline:calls.append((spec,windows)) or True)
    class Receipt:
        stdout="fixture"
    monkeypatch.setattr(remote.subprocess,"run",lambda *a,**k:Receipt())
    remote.run(remote.time.time()+7200)
    assert calls==[(True,[("eagle_n24",24,1800)]),(False,[("nospec_n24",24,600)]),
                   (True,[("eagle_n16",16,1800)])]


def test_failed_eagle_window_measures_nospec_and_skips_optional(tmp_path,monkeypatch):
    monkeypatch.setattr(remote,"ROOT",tmp_path)
    monkeypatch.setattr(remote,"download",lambda:None)
    monkeypatch.setattr(remote,"archive",lambda:None)
    calls=[]
    monkeypatch.setattr(remote,"serve",lambda spec,windows,deadline:calls.append((spec,windows)) or not spec)
    class Receipt:
        stdout="fixture"
    monkeypatch.setattr(remote.subprocess,"run",lambda *a,**k:Receipt())
    remote.run(remote.time.time()+7200)
    assert calls==[(True,[("eagle_n24",24,1800)]),(False,[("nospec_n24",24,600)])]
