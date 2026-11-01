"""CPU checks of state_reload.py + host_tier.py on v2's state layouts (ARC2_FNX_GDN_REPLAY + ARC2_FNX_GDN_SPEC_PRIVATE +
ARC2_FNX_STATE_SLOTS), on test_stub_host_tier.py's fake vLLM with its managers and worker caches swapped for v2's:
  GDN groups 0, 1  column 0 a pool block, column 1 a private slot (gdn_spec_private's SlotPool); each GDN layer's
                   private buffer row holds replay's counter and entries. A fake replay flush: fresh=0 adds the
                   min(counter + acc, B) counted entries to the column-0 state, then counter -1; fresh=1 only empties
  PLE group 2      state_slots' private [S, conv] tensor, one slot per MTP column
  ring group 3     state_slots' private [S, page] tensor, one slot
  token group 4    pool blocks
A save canonicalises in place before its copy-out (flush into column 0, conv windows shifted by acc - 1), copies
column 0's pool block and the private rows; the load puts them into the continuation's new blocks / slots and empties
its new GDN buffers. Expected states are computed here by hand from the bytes as they were. Also: preemptions stay
stock, slots and private slots go back.
Run: PYTHONPATH=<cpu torch> python test_stub_state_reload_v2.py"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import torch

os.environ.update(ARC2_FNX_GDN_REPLAY="4", ARC2_FNX_GDN_SPEC_PRIVATE="1", ARC2_FNX_STATE_RELOAD="1")
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("tsh", HERE / "test_stub_host_tier.py")
tsh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tsh)  # stubs vllm, loads host_tier.py and installs it (V2: GDN_REPLAY is set)
ht = tsh.ht
assert ht._STATE["v2"] and ht._STATE["replay"] == 4
ht._STATE["slots"] = True  # (the host tier stub drops ARC2_FNX_STATE_SLOTS from the env before its install)
ht.PRIV_ALIGN = 16  # the stub's host slot is 512 B (the box's ~4.9 MB)
sys.modules["host_tier"] = ht
sr = tsh.load("state_reload")
sr.install()

NB, BS, SPEC, GROUPS = tsh.NB, tsh.BS, tsh.SPEC, tsh.GROUPS
RS = tsh.RequestStatus
STOP = 248046
S, B = 12, 4  # private slots per group (slot 0 null), replay buffer entries
E = 2 * 4 * 4  # one SSM state's elements (tsh.SSM)
ROLE = {id(GROUPS[0][1]): "gdn", id(GROUPS[1][1]): "gdn", id(GROUPS[2][1]): "ple", id(GROUPS[3][1]): "ring"}


# --- v2 managers: private slots (state_slots / gdn_spec_private), pool frees routed by a block's pool -------------
class SlotPool:
    def __init__(self):
        self.free = list(range(S - 1, 0, -1))

    def take(self):
        b = tsh.Block(self.free.pop())
        b.pool = self
        return b

    def free_blocks(self, blocks):
        self.free.extend(b.block_id for b in blocks)


BaseMgr = tsh.Mgr


def v2_mgr(kind, spec):
    m = BaseMgr(kind, spec)
    m.role = ROLE.get(id(spec), "token")
    if m.role == "gdn":
        m._arc2_gdn_spec_mgr = True
        m.spool = SlotPool()
    elif m.role in ("ple", "ring"):
        m._arc2_private = m.role
        m.spool = SlotPool()
    return m


tsh.Mgr = v2_mgr
stock_pool_free = tsh.Pool.free_blocks


def pool_free(self, blocks):
    mine = []
    for b in blocks:
        p = getattr(b, "pool", None)
        (p.free_blocks([b]) if p is not None and p is not self else mine.append(b))
    stock_pool_free(self, mine)


tsh.Pool.free_blocks = pool_free


class V2Scheduler(tsh.Scheduler):
    def allocate(self, req, num_tokens):
        for m in self.mgrs:
            have = m.req_to_blocks.setdefault(req.request_id, [])
            if m.role == "token":
                have += self.pool.get_new_blocks(-(-num_tokens // BS) - len(have))
            elif m.role == "gdn":
                if not have:
                    have += self.pool.get_new_blocks(1) + [m.spool.take()]
            else:
                have += [m.spool.take() for _ in range((1 + SPEC if m.role == "ple" else 1) - len(have))]
        return tuple([b.block_id for b in m.req_to_blocks[req.request_id]] for m in self.mgrs)


# --- v2 worker caches: private PLE / ring tensors, GDN buffers, a fake replay flush ----------------------------
BUFS: dict = {}  # id(SSM view) -> private [S, 1 + B * E] buffer (counter, entries)
FLUSHES: list = []
stock_bind = tsh.bind


def bind_v2(buf):
    ctx, raw = stock_bind(buf)
    for name in GROUPS[2][2]:
        ctx[name].kv_cache = (torch.zeros((S,) + tsh.PCONV, dtype=torch.float32),)
    for name in GROUPS[3][2]:
        ctx[name].kv_cache = torch.zeros((S, tsh.PAGES["ring"]), dtype=torch.uint8)
    for g in (0, 1):
        for name in GROUPS[g][2]:
            BUFS[id(ctx[name].kv_cache[1])] = torch.zeros((S, 1 + B * E), dtype=torch.float32)
    return ctx, raw


tsh.bind = bind_v2


def fake_flush(ssm, s0, s1, acc, fresh, b):
    assert b == B
    buf = BUFS[id(ssm)]
    s0, s1, acc, fresh = (int(x[0]) for x in (s0, s1, acc, fresh))
    if fresh == 0:
        n = max(0, min(int(buf[s1, 0]) + acc, B))
        if n:
            ssm[s0] += buf[s1, 1:1 + n * E].view(n, *tsh.SSM).sum(0)
    buf[s1, 0] = -1
    FLUSHES.append((s0, s1, acc, fresh))


ht._STATE["replay_flush"] = fake_flush


def setup():
    sched, runner = V2Scheduler(), tsh.GPUModelRunner()
    runner.initialize_kv_cache(tsh.kv_config(wrapped=True))
    wt = runner._arc2_ht
    assert sorted(wt.plan) == [0, 1, 2] and sorted(wt.gdn) == [0, 1] and sorted(wt.priv) == [2, 3], \
        (sorted(wt.plan), sorted(wt.gdn), sorted(wt.priv))
    assert [g["kind"] for g in sched._arc2_ht["groups"]] == ["mamba", "mamba", "private", "private", "token"]
    return sched, runner


def ctx_of(runner):
    return runner.compilation_config.static_forward_context


def randomize(runner, seed, base=2):
    torch.manual_seed(seed)
    runner.buf.copy_(torch.randint(0, 256, runner.buf.shape, dtype=torch.uint8))
    ctx = ctx_of(runner)
    view = runner.buf.view(NB, tsh.BPB)
    for g in (0, 1, 2):  # finite floats in every state page (the stub pool is raw bytes)
        for name in GROUPS[g][2]:
            for t in ctx[name].kv_cache:
                t.copy_(torch.randn(t.shape))
    for name in GROUPS[3][2]:
        ctx[name].kv_cache.copy_(torch.randint(0, 256, ctx[name].kv_cache.shape, dtype=torch.uint8))
    for bf in BUFS.values():
        bf.copy_(torch.randn(bf.shape))
        bf[:, 0] = base  # replay's base count
    return view


def snapshot(runner):
    ctx = ctx_of(runner)
    return {"buf": runner.buf.clone(),
            "conv": {n: ctx[n].kv_cache[0].clone() for g in (0, 1) for n in GROUPS[g][2]},
            "ssm": {n: ctx[n].kv_cache[1].clone() for g in (0, 1) for n in GROUPS[g][2]},
            "bufs": {n: BUFS[id(ctx[n].kv_cache[1])].clone() for g in (0, 1) for n in GROUPS[g][2]},
            "ple": {n: ctx[n].kv_cache[0].clone() for n in GROUPS[2][2]},
            "ring": {n: ctx[n].kv_cache.clone() for n in GROUPS[3][2]}}


def shifted(row, o):
    out = row.clone()
    if o:
        w = row.shape[0]
        out[:w - o] = row[o:]
    return out


def turn(sched, rid, prompt_len, out_len, inflight, key):
    r = tsh.running_request(sched, rid, prompt_len, out_len, inflight)
    r.sampling_params = types.SimpleNamespace(extra_args={"arc2_save": key})
    r.stop_ids = {STOP}
    return r


def continuation(sched, rid, ids, key):
    b = tsh.Request(rid, ids, [])
    b.num_computed_tokens = 0
    b.prompt_token_ids = list(ids)
    b.sampling_params = types.SimpleNamespace(extra_args={"arc2_load": key})
    b.prefill_stats = None
    sched.add_request(b)
    return b


def finish(sched, r, toks, inflight):
    st = sched._arc2_sr
    out_n = types.SimpleNamespace(num_scheduled_tokens={r.request_id: 1 + SPEC})
    st["last_out"] = types.SimpleNamespace(num_scheduled_tokens={r.request_id: 1 + SPEC}) if inflight else out_n
    sched.update_from_output(out_n, {r.request_id: toks})


def ops_of(out, kind):
    return [o for o in (getattr(out, ht.OP_ATTR, None) or []) if o["kind"] == kind]


def roundtrip(inflight, acc_expect, seed):
    sched, runner = setup()
    st, hst = sched._arc2_sr, sched._arc2_ht
    a = turn(sched, "a", 30, 18, inflight=inflight, key="k")
    if not inflight:
        a.num_computed_tokens += 1 + SPEC  # step N was scheduled; its output is what finish() delivers
    old = [[b.block_id for b in m.req_to_blocks["a"]] for m in sched.mgrs]
    view = randomize(runner, seed)
    finish(sched, a, [5, STOP], inflight=inflight)
    rec = st["saves"]["k"]
    assert rec["acc"] == acc_expect and rec["priv_slot"] is not None, rec
    op = hst["ops"][-1]
    assert op["kind"] == "out" and op["v2"]["acc"] == acc_expect
    assert op["v2"]["mamba"] == {0: old[0], 1: old[1]} and op["v2"]["priv"] == {2: old[2], 3: old[3]}, op["v2"]
    assert {b for b, _ in op["pairs"]} == {old[0][0], old[1][0]} | set(old[4][:-(-rec["c"] // BS)])
    snap = snapshot(runner)  # the bytes the save canonicalises (the in-flight step has written them)
    FLUSHES.clear()
    out2 = sched.schedule()
    runner.update_requests(out2)  # canonicalise + copy-out, then the stock zeroer
    assert len(FLUSHES) == 4 and all(f[3] == 0 and f[2] == acc_expect for f in FLUSHES), FLUSHES
    ctx = ctx_of(runner)
    for g in (0, 1):
        for n in GROUPS[g][2]:
            assert int(BUFS[id(ctx[n].kv_cache[1])][old[g][1], 0]) == -1, "the old buffer is emptied by the flush"
    # the continuation: saved ids + 3 new tokens
    ids = list(a._all_token_ids)[:rec["c"]] + [9001, 9002, 9003]
    continuation(sched, "b", ids, "k")
    for bf in BUFS.values():  # whatever the continuation's new GDN slots held before
        bf[:, 0] = 7
    for n in GROUPS[2][2]:
        ctx[n].kv_cache[0].fill_(-5.0)
    out3 = sched.schedule()
    nrd = next(x for x in out3.scheduled_new_reqs if x.req_id == "b")
    new = [list(x) for x in nrd.block_ids]
    assert nrd.num_computed_tokens == rec["c"], nrd
    ins = ops_of(out3, "in")
    assert len(ins) == 1 and ins[0]["acc"] == 1 and ins[0]["mamba"] == {}
    assert ins[0]["v2"]["gdn"] == {0: new[0], 1: new[1]} and ins[0]["v2"]["priv"] == {2: new[2], 3: new[3]}
    FLUSHES.clear()
    runner.update_requests(out3)
    assert sorted(f[3] for f in FLUSHES) == [1, 1, 1, 1], FLUSHES
    o = acc_expect - 1
    nview = runner.buf.view(NB, tsh.BPB)
    ref = snap["buf"].view(NB, tsh.BPB)
    for j in range(-(-rec["c"] // BS)):  # token pages byte for byte
        assert torch.equal(nview[new[4][j]], ref[old[4][j]]), ("token", j)
    for g in (0, 1):
        for n in GROUPS[g][2]:
            conv, ssm = ctx[n].kv_cache
            want_conv = shifted(snap["conv"][n][old[g][0]], o)
            cnt = max(0, min(int(snap["bufs"][n][old[g][1], 0]) + acc_expect, B))
            want_ssm = snap["ssm"][n][old[g][0]] + snap["bufs"][n][old[g][1], 1:1 + cnt * E].view(cnt, *tsh.SSM).sum(0)
            assert torch.equal(conv[new[g][0]], want_conv), ("gdn conv", g, n)
            assert torch.allclose(ssm[new[g][0]], want_ssm), ("gdn ssm", g, n)
            assert int(BUFS[id(ssm)][new[g][1], 0]) == -1, ("new buffer emptied", g, n)
    for n in GROUPS[2][2]:
        assert torch.equal(ctx[n].kv_cache[0][new[2][0]], shifted(snap["ple"][n][old[2][0]], o)), ("ple", n)
    for n in GROUPS[3][2]:
        assert torch.equal(ctx[n].kv_cache[new[3][0]], snap["ring"][n][old[3][0]]), ("ring", n)
    s = st["stats"]
    assert (s["saves"], s["loads"], s.get("in_errors", 0)) == (1, 1, 0), s
    sched.schedule()  # the save's slots (pool pairs + the private-row slot) go back one schedule() later
    assert len(hst["free"]) == hst["cap"] and st["held"] == 0, (len(hst["free"]), hst["cap"], st["held"])
    print(f"v2 {'in-flight' if inflight else 'settled'} save + reload ok", {"c": rec["c"], "acc": acc_expect,
                                                                           "pairs": len(ins[0]["pairs"])})


def test_inflight():
    roundtrip(inflight=True, acc_expect=1, seed=0)


def test_settled():
    roundtrip(inflight=False, acc_expect=2, seed=5)


def test_preempt_stays_stock():
    sched, runner = setup()
    r = tsh.running_request(sched, "p", 40, 10, inflight=False)
    sched.running.remove(r)
    r.status = RS.RUNNING
    sched._preempt_request(r, 0.0)
    assert not sched._arc2_ht["ops"] and r.status == RS.PREEMPTED and r.num_computed_tokens == 0
    e = [x for x in tsh.events("stock") if x.get("req") == "p"]
    assert e and e[-1]["why"] == "v2 layout: reload saves only", e
    print("v2 preemption stays stock ok")


def test_length_capped_save():
    """A first pass the server stopped at max_tokens: kept (one use) only with arc2_save_cap; a stopped turn with
    arc2_save_uses 0 is not kept; the capped turn's continuation re-sends exactly its ids and prefills one token."""
    RS.FINISHED_LENGTH_CAPPED = "finished_length_capped"
    tsh.Request.is_finished = lambda self: self.status in (RS.FINISHED_STOPPED, RS.FINISHED_LENGTH_CAPPED)
    sched, runner = setup()
    st = sched._arc2_sr

    def capped(rid, key, flag):
        r = tsh.running_request(sched, rid, 30, 18, inflight=False)
        r.num_computed_tokens += 1 + SPEC
        r.sampling_params = types.SimpleNamespace(extra_args={"arc2_save": key, "arc2_save_uses": 0,
                                                              **({"arc2_save_cap": 1} if flag else {})})
        out_n = types.SimpleNamespace(num_scheduled_tokens={rid: 1 + SPEC})
        st["last_out"] = st["cur"] = out_n
        sched._update_request_with_output(r, [5, 6])  # max_tokens reached: no stop token
        r.status = RS.FINISHED_LENGTH_CAPPED
        sched.running.remove(r)
        sched._free_request(r)
        st["cur"] = None
        return r

    a = capped("ca", "kc", True)
    rec = st["saves"].get("kc")
    assert rec and rec["uses"] == 1 and rec["capped"] and (rec["c"], rec["acc"]) == (a.num_tokens - 1, 2), rec
    capped("cb", "kn", False)
    assert "kn" not in st["saves"] and "length capped without arc2_save_cap" in str(st["stats"]["save_skip"])
    z = turn(sched, "z", 20, 10, inflight=False, key="kz")
    z.sampling_params.extra_args["arc2_save_uses"] = 0
    z.num_computed_tokens += 1 + SPEC
    finish(sched, z, [7, STOP], inflight=False)
    assert "kz" not in st["saves"]
    sched.schedule()
    continuation(sched, "cc", list(a._all_token_ids), "kc")  # the capped turn as it stands
    out = sched.schedule()
    nrd = next(x for x in out.scheduled_new_reqs if x.req_id == "cc")
    assert nrd.num_computed_tokens == a.num_tokens - 1 and ops_of(out, "in"), nrd
    assert st["stats"].get("capped_saves") == 1, st["stats"]
    print("length-capped saves ok", {"c": rec["c"], "uses": rec["uses"]})


def test_no_stop_draft():
    """install_no_stop_draft: the greedy draft is the best non-stop id; other draft paths run stock."""
    class DraftModelSpeculator:
        use_local_argmax_reduction = False

        def __init__(self, logits):
            self.model = types.SimpleNamespace(compute_logits=lambda h: logits.clone())
            self.predicted = []

        def sample_draft(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step,
                         draft_logits):
            if draft_logits is not None:
                return "probabilistic"
            return self.model.compute_logits(hidden_states).argmax(dim=-1)

        def _maybe_predict_acceptance(self, logits, idx_mapping, draft_step):
            self.predicted.append(logits)

    tsh.stub("vllm.v1.worker.gpu.spec_decode")
    tsh.stub("vllm.v1.worker.gpu.spec_decode.speculator", DraftModelSpeculator=DraftModelSpeculator)
    assert sr.install_no_stop_draft([7, 3]) == "on" and sr.install_no_stop_draft([7, 3]) == "on"
    logits = torch.tensor([[0.0, 1.0, 2.0, 9.0, 0.5, 0.0, 0.0, 8.0], [5.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    spec_ = DraftModelSpeculator(logits)
    got = spec_.sample_draft(None, None, None, None, None, None, None)
    assert got.tolist() == [2, 0], got  # row 0: 9 (id 3) and 8 (id 7) are stop ids
    assert spec_.predicted and torch.isinf(spec_.predicted[0][:, [3, 7]]).all()
    assert spec_.sample_draft(None, None, None, None, None, None, torch.zeros(1)) == "probabilistic"
    print("no stop-token drafts ok")


if __name__ == "__main__":
    test_inflight()
    test_settled()
    test_preempt_stays_stock()
    test_length_capped_save()
    test_no_stop_draft()
    print("STATE RELOAD V2 STUB CHECK OK")
