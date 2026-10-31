"""CPU checks of state_reload.py on test_stub_host_tier.py's fake vLLM (its packed FN-shaped pool, fake Scheduler and
GPUModelRunner, host_tier installed), with the real wrappers of both plugins:

  a finished turn (stop token in step N's output; step N+1 in flight or not) -> save op -> worker copy-out after the
  step that wrote the state, before the stock zeroer -> a continuation whose prompt extends the saved ids -> commit
  at c -> stock admission with fresh blocks -> load op -> copy-in after the zeroer (+ MTP canonicalisation)
The restored blocks are compared byte for byte with the saved blocks as they were at the copy (canonicalised by
kv_roll.py's _canon_mamba where the valid column is not 0). Also: misses (no save, other prefix, prompt too short),
a stop token trimmed from an output while the next step is in flight (refused), two loads of one save, slot release,
eviction under the saves' share of the host slots, TTL expiry.
Run: PYTHONPATH=<cpu torch> python test_stub_state_reload.py"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("tsh", HERE / "test_stub_host_tier.py")
tsh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tsh)  # stubs vllm, loads host_tier.py and installs it
sys.modules["host_tier"] = tsh.ht
sr = tsh.load("state_reload")
sr.install()

NB, BPB, BS, SPEC, GROUPS = tsh.NB, tsh.BPB, tsh.BS, tsh.SPEC, tsh.GROUPS
RS = tsh.RequestStatus
STOP = 248046


def turn(sched, rid, prompt_len, out_len, inflight, key, uses=1):
    r = tsh.running_request(sched, rid, prompt_len, out_len, inflight)
    r.sampling_params = types.SimpleNamespace(extra_args={"arc2_save": key, "arc2_save_uses": uses})
    r.stop_ids = {STOP}
    return r


def continuation(sched, rid, ids, key):
    b = tsh.Request(rid, ids, [])
    b.num_computed_tokens = 0
    b.prompt_token_ids = list(ids)
    b.sampling_params = types.SimpleNamespace(extra_args={"arc2_load": key} if key else {})
    b.prefill_stats = None
    sched.add_request(b)
    return b


def finish(sched, r, toks, inflight):
    """Step N's output (toks) arrives; inflight: step N + 1 (with r in it) was scheduled before it."""
    st = sched._arc2_sr
    out_n = types.SimpleNamespace(num_scheduled_tokens={r.request_id: 1 + SPEC})
    st["last_out"] = types.SimpleNamespace(num_scheduled_tokens={r.request_id: 1 + SPEC}) if inflight else out_n
    sched.update_from_output(out_n, {r.request_id: toks})


def ops_of(out, kind):
    return [o for o in (getattr(out, tsh.ht.OP_ATTR, None) or []) if o["kind"] == kind]


def check_restored(view, ref_view, old, new, c, acc):
    for g, (kind, _, _) in enumerate(GROUPS):
        k = -(-c // BS) if kind == "token" else len(old[g])
        for j in range(k):
            assert torch.equal(view[new[g][j]], ref_view[old[g][j]]), (g, kind, j, acc)


def test_inflight_roundtrip():
    sched, runner = tsh.setup()
    st, hst = sched._arc2_sr, sched._arc2_ht
    assert st is not None and hst["cap"] == 64
    a = turn(sched, "a", 30, 18, inflight=True, key="k1")  # 48 tokens, a verify step in flight
    tsh.running_request(sched, "z", 400, 60, inflight=False)  # fills the pool: a's freed blocks are the only free ones
    assert not sched.pool.free
    old = tsh.block_ids(sched, "a")
    torch.manual_seed(0)
    runner.buf.copy_(torch.randint(0, 256, (NB * BPB,), dtype=torch.uint8))
    finish(sched, a, [5, STOP], inflight=True)  # step N: draft accepted, the stop token last: 50 tokens
    assert a.status == RS.FINISHED_STOPPED and a.num_tokens == 50 and not tsh.block_ids(sched, "a")[0]
    save = st["saves"]["k1"]
    assert (save["c"], save["acc"], save["inflight"]) == (50, 1, True), save
    assert len(hst["ops"]) == 1 and hst["ops"][0]["kind"] == "out"
    # step N + 1 (in flight) writes a's blocks, fed the stop token; then the worker reaches step N + 2
    view = runner.buf.view(NB, BPB)
    for b in sum(old, []):
        view[b].copy_(torch.randint(0, 256, (BPB,), dtype=torch.uint8))
    at_copy = runner.buf.clone()
    other = tsh.Request("o", range(30), [])  # a new request takes a's freed blocks in the same step
    other.num_computed_tokens = 0
    out2 = sched.schedule(admit=[other])
    assert ops_of(out2, "out") and set(sum(old, [])) & set(out2.new_block_ids_to_zero)
    runner.update_requests(out2)  # copy-out first, then the zeroer clears the reused blocks
    for b, s in ops_of(out2, "out")[0]["pairs"]:
        assert torch.equal(runner._arc2_ht.host[s], at_copy.view(NB, BPB)[b]), (b, s)
    sched.running.remove(other)  # (frees the pool for the continuation)
    for m in sched.mgrs:
        sched.pool.free_blocks(m.req_to_blocks.pop("o", []))
    # the continuation: the saved 50 ids + a 4-token turn; its prefix is reloaded, 4 tokens are prefilled
    b = continuation(sched, "b", list(a._all_token_ids) + [9001, 9002, 9003, 9004], "k1")
    out3 = sched.schedule()
    nrd = next(n for n in out3.scheduled_new_reqs if n.req_id == "b")
    assert nrd.num_computed_tokens == 50 and b.num_computed_tokens == 54
    ins = ops_of(out3, "in")
    assert len(ins) == 1 and ins[0]["acc"] == 1 and set(ins[0]["mamba"]) == {0, 1, 2}
    runner.update_requests(out3)  # zeroer on b's new blocks, then the copy-in
    check_restored(view, at_copy.view(NB, BPB), old, [list(x) for x in nrd.block_ids], 50, 1)
    checks = [e.get("check") for e in tsh.events("copy_in") if e.get("req") == "save:a"]
    assert checks and checks[-1] == "ok", checks
    s = st["stats"]
    assert (s["saves"], s["commits"], s["loads"], s["load_tokens"]) == (1, 1, 1, 50), s
    assert "k1" not in st["saves"] and len(hst["release_next"]) == 11, "one use: retired after its load"
    sched.schedule()
    assert len(hst["free"]) == 64 and st["held"] == 0
    print("in-flight save + reload ok", {"c": 50, "blocks": len(ins[0]["pairs"])})


def test_settled_save_canonicalised():
    # nothing in flight (sync step): c = num_tokens - 1, the valid MTP column is (tokens kept) - 1 = 1
    sched, runner = tsh.setup()
    st = sched._arc2_sr
    a = turn(sched, "a", 20, 12, inflight=False, key="k2")
    a.num_computed_tokens += 1 + SPEC  # step N was scheduled; its output is what finish() delivers
    old = tsh.block_ids(sched, "a")
    torch.manual_seed(3)
    runner.buf.copy_(torch.randint(0, 256, (NB * BPB,), dtype=torch.uint8))
    at_copy = runner.buf.clone()
    finish(sched, a, [7, STOP], inflight=False)  # 34 tokens, the state covers 33 in column 1
    rec = st["saves"]["k2"]
    assert (rec["c"], rec["acc"], rec["inflight"]) == (33, 2, False), rec
    b = continuation(sched, "b", list(a._all_token_ids) + [9001, 9002], "k2")
    out = sched.schedule()  # out (save) and in (load) ride one SchedulerOutput: worker out, zeroer, in
    assert [o["kind"] for o in getattr(out, tsh.ht.OP_ATTR)] == ["out", "in"]
    nrd = out.scheduled_new_reqs[0]
    assert nrd.num_computed_tokens == 33 and b.num_tokens - b.num_computed_tokens == 0
    runner.update_requests(out)
    ref = at_copy.clone()
    ref_ctx, _ = tsh.bind(ref)
    tsh.kr._canon_mamba(types.SimpleNamespace(kv_cache_config=tsh.kv_config()),
                        {"acc": 2, "mamba": {g: old[g] for g in (0, 1, 2)}}, {n: l.kv_cache for n, l in ref_ctx.items()})
    check_restored(runner.buf.view(NB, BPB), ref.view(NB, BPB), old, [list(x) for x in nrd.block_ids], 33, 2)
    print("settled save + canonicalised reload ok", {"c": 33, "acc": 2})


def test_misses_and_refusals():
    sched, runner = tsh.setup()
    st = sched._arc2_sr
    # the stop token was trimmed from step N's output while step N + 1 is in flight: N + 1 fed the token after it
    a = turn(sched, "a", 20, 10, inflight=True, key="t")
    finish(sched, a, [STOP, 77], inflight=True)
    assert "t" not in st["saves"] and "stop token not the last sampled" in str(st["stats"]["save_skip"])
    # trimmed with nothing in flight is fine: c = num_tokens - 1 (the stop token not computed), column 0
    a2 = turn(sched, "a2", 20, 10, inflight=False, key="t2")
    a2.num_computed_tokens += 1 + SPEC
    finish(sched, a2, [STOP, 77], inflight=False)
    assert (st["saves"]["t2"]["c"], st["saves"]["t2"]["acc"]) == (30, 1)
    sched.schedule()  # its copy-out
    # misses: other prefix, no save, prompt not longer than the save; each is admitted as a full prefill
    ids = list(a2._all_token_ids)
    bad = ids[:]
    bad[7] = 1
    m1 = continuation(sched, "m1", bad + [1, 2], "t2")
    m2 = continuation(sched, "m2", ids + [1], "nope")
    m3 = continuation(sched, "m3", ids[:30], "t2")
    out = sched.schedule()
    got = {n.req_id: n.num_computed_tokens for n in out.scheduled_new_reqs}
    assert got == {"m1": 0, "m2": 0, "m3": 0}, got
    miss = st["stats"]["load_miss"]
    assert miss == {"prefix differs": 1, "no save": 1, "prompt not longer than the save": 1}, miss
    assert next(e for e in tsh.events("load_miss") if e["req"] == "m1")["at"] == 7
    assert "t2" in st["saves"], "a miss does not use the save up"
    print("misses and refusals ok", miss)


def test_two_uses_and_eviction():
    sched, runner = tsh.setup()
    st, hst = sched._arc2_sr, sched._arc2_ht
    a = turn(sched, "a", 20, 10, inflight=True, key="u", uses=2)
    finish(sched, a, [3, STOP], inflight=True)  # c = 32: 2 token blocks + 7 state blocks
    ids = list(a._all_token_ids)
    sched.schedule()
    for i in (1, 2):
        continuation(sched, f"c{i}", ids + [100 + i], "u")
        out = sched.schedule()
        assert out.scheduled_new_reqs[0].num_computed_tokens == 32 and ops_of(out, "in")
        sched.running.remove(sched.requests[f"c{i}"])
        for m in sched.mgrs:
            sched.pool.free_blocks(m.req_to_blocks.pop(f"c{i}", []))
        assert ("u" in st["saves"]) == (i == 1)
    sched.schedule()
    assert len(hst["free"]) == 64 and st["held"] == 0
    # eviction: saves may hold 0.75 x 64 = 48 slots; 9-block saves, so the sixth evicts the oldest
    for i in range(6):
        r = turn(sched, f"e{i}", 20, 10, inflight=True, key=f"e{i}")
        finish(sched, r, [3, STOP], inflight=True)
        sched.schedule()
    assert list(st["saves"]) == ["e1", "e2", "e3", "e4", "e5"] and st["held"] == 45, (list(st["saves"]), st["held"])
    assert st["stats"]["evict"] == 1
    # TTL: old saves go one schedule() later
    for rec in st["saves"].values():
        rec["t"] -= 10_000
    sched.schedule()
    sched.schedule()
    assert not st["saves"] and len(hst["free"]) == 64 and st["stats"]["expire"] == 5
    print("two uses, eviction and expiry ok")


if __name__ == "__main__":
    os.environ.setdefault("ARC2_FNX_STATE_RELOAD", "1")
    test_inflight_roundtrip()
    test_settled_save_canonicalised()
    test_misses_and_refusals()
    test_two_uses_and_eviction()
    print("STATE RELOAD STUB CHECK OK")
