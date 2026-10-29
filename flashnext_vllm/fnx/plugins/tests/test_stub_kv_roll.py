"""CPU checks of kv_roll.py's bookkeeping without vLLM: the scheduler-side roll (tokens, blocks, budgets, ops) on fake
managers, and the worker-side tensor moves (QSA compressed rows, GDN/PLE state canonicalisation, per-token position
offsets) on small torch tensors. Run: python test_stub_kv_roll.py (needs torch + numpy; stubs vllm's few imports)."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


# --- minimal vllm stubs ---------------------------------------------------------------------------------------
class MambaSpec:
    def __init__(self, mamba_type="GDN", block_size=98304):
        self.mamba_type, self.block_size = mamba_type, block_size


class MLAAttentionSpec:
    def __init__(self, block_size):
        self.block_size = block_size


class CircularBufferSpec:
    block_size = 4


def get_conv_copy_spec(*a):  # identities only; kv_roll compares the functions
    raise AssertionError


def get_temporal_copy_spec(*a):
    raise AssertionError


class RequestStatus:
    RUNNING, PREEMPTED = "running", "preempted"


class Qwen4ExpForCausalLM:
    @classmethod
    def get_mamba_state_copy_funcs(cls, types_):
        return {"GDN": (get_conv_copy_spec, get_temporal_copy_spec), "PLE": (get_conv_copy_spec,)}


def stub(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


for pkg in ("vllm", "vllm.v1", "vllm.model_executor", "vllm.model_executor.layers", "vllm.models",
            "vllm.models.qwen4_exp", "vllm.models.qwen4_exp.nvidia", "vllm.model_executor.layers.mamba"):
    stub(pkg)
stub("vllm.v1.kv_cache_interface", MambaSpec=MambaSpec)
stub("vllm.v1.request", RequestStatus=RequestStatus)
stub("vllm.model_executor.layers.mamba.mamba_utils", get_conv_copy_spec=get_conv_copy_spec,
     get_temporal_copy_spec=get_temporal_copy_spec, is_conv_state_dim_first=lambda: False)
stub("vllm.models.qwen4_exp.nvidia.model", Qwen4ExpForCausalLM=Qwen4ExpForCausalLM)

spec = importlib.util.spec_from_file_location("kv_roll", HERE.parent / "arc2_fnx_plugins" / "kv_roll.py")
kr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kr)


# --- fake scheduler -------------------------------------------------------------------------------------------
class Block:
    def __init__(self, i):
        self.block_id = i


class Mgr:
    def __init__(self, spec, block_size):
        self.kv_cache_spec, self.block_size = spec, block_size
        self.req_to_blocks = {}


class Pool:
    def __init__(self):
        self.freed = []

    def get_num_free_blocks(self):
        return 0

    def free_blocks(self, blocks):
        self.freed += list(blocks)


class Waiting(list):
    def prepend_request(self, r):
        self.insert(0, r)


class Request:
    def __init__(self, rid, prompt, out, max_tokens):
        self.request_id = rid
        self._all_token_ids = list(prompt) + list(out)
        self._output_token_ids = list(out)
        self.num_prompt_tokens = len(prompt)
        self.max_tokens = max_tokens
        self.num_output_placeholders = 0
        self.num_computed_tokens = len(self._all_token_ids) - 1
        self.spec_token_ids = [-1]
        self.status = RequestStatus.RUNNING
        self.sampling_params = types.SimpleNamespace(extra_args=None, thinking_token_budget=None)

    @property
    def num_tokens(self):
        return len(self._all_token_ids)

    @property
    def num_output_tokens(self):
        return len(self._output_token_ids)


def make_sched(block, n_tokens, rid="r1"):
    mgrs = [Mgr(MambaSpec("GDN"), 98304), Mgr(MambaSpec("PLE"), 98304), Mgr(CircularBufferSpec(), 4),
            Mgr(MLAAttentionSpec(block), block)]
    nb = -(-n_tokens // block) + 1  # one lookahead block
    mgrs[3].req_to_blocks[rid] = [Block(1000 + i) for i in range(nb)]
    mgrs[0].req_to_blocks[rid] = [Block(10), Block(11)]
    mgrs[1].req_to_blocks[rid] = [Block(20), Block(21)]
    mgrs[2].req_to_blocks[rid] = [Block(30)]
    s = types.SimpleNamespace()
    s.kv_cache_manager = types.SimpleNamespace(coordinator=types.SimpleNamespace(single_type_managers=mgrs),
                                               block_pool=Pool())
    s.running, s.waiting, s.reset_preempted_req_ids = [], Waiting(), set()
    s.num_spec_tokens = 1
    return s, mgrs


def test_scheduler_roll():
    block, keep, head = 32, 640, 64
    kr._STATE.update(keep=keep, head=head, maxpos=4096, roll_at=0)
    prompt, out = list(range(100)), list(range(100, 1020))
    s, mgrs = make_sched(block, len(prompt) + len(out))
    token, mamba, ring, b = kr._groups(s)
    assert (token, mamba, ring, b) == ([3], [0, 1], [2], block)
    s._arc2_roll = {"token": token, "mamba": mamba, "ring": ring, "block": b, "roll_at": 1000, "free_next": [],
                    "ops": [], "rolls": 0, "stash": {}}
    r = Request("r1", prompt, out, max_tokens=5000)
    r._arc2_acc = 2
    s.running.append(r)
    r.num_output_placeholders = 1
    assert kr.roll_gate(s, r) == 1, "a step in flight: hold"
    r.num_output_placeholders = 0
    old_ids = [x.block_id for x in mgrs[3].req_to_blocks["r1"]]
    n = r.num_tokens
    assert kr.roll_gate(s, r) == 2
    h, t0 = kr.plan(n, 100, block, keep, head)
    assert h == 192 and h % block == 0 and t0 % block == 0
    full = prompt + out
    assert r._all_token_ids == full[:h] + full[t0:n]
    assert r._output_token_ids == r._all_token_ids[100:]
    k = len(r._all_token_ids)
    assert keep <= k < keep + block
    assert r.num_computed_tokens == k - 1 and r.spec_token_ids == []
    assert r.status == RequestStatus.PREEMPTED and s.waiting[0] is r and r not in s.running
    assert "r1" in s.reset_preempted_req_ids
    # max_tokens still counts every generated token, and positions stay under maxpos
    assert r.max_tokens == min(5000 - (t0 - h), (k - 100) + 4096 - kr.POS_MARGIN - n)
    new_ids = [x.block_id for x in mgrs[3].req_to_blocks["r1"]]
    assert new_ids == old_ids[:h // block] + old_ids[t0 // block:]
    assert [x.block_id for x in s._arc2_roll["free_next"]] == old_ids[h // block:t0 // block]
    op = s._arc2_roll["ops"][0]
    assert op["tok"][3] == (old_ids, new_ids) and op["mamba"] == {0: [10, 11], 1: [20, 21]}
    assert op["off"] == t0 - h and op["acc"] == 2 and r._arc2_off == t0 - h
    # positions: the last kept token keeps its position
    assert (k - 1) + op["off"] == n - 1
    # a second roll composes the offset
    r.status = RequestStatus.RUNNING
    s.running.append(r)
    s.waiting.clear()
    r._all_token_ids += list(range(5000, 5000 + 400))
    r._output_token_ids += list(range(5000, 5000 + 400))
    mgrs[3].req_to_blocks["r1"] += [Block(2000 + i) for i in range(400 // block + 1)]  # as allocate_slots would
    r.num_computed_tokens = r.num_tokens - 1
    n2 = r.num_tokens
    assert kr.roll_gate(s, r) == 2
    op2 = s._arc2_roll["ops"][1]
    h2, t02 = kr.plan(n2, 100, block, keep, head)
    assert op2["off"] == (t0 - h) + (t02 - h2)
    assert (len(r._all_token_ids) - 1) + op2["off"] == n2 - 1 + (t0 - h)
    print("scheduler roll ok", {"h": h, "t0": t0, "kept": k, "off": op["off"], "off2": op2["off"]})


class PoolWithNew(Pool):
    def __init__(self):
        super().__init__()
        self.next = 500

    def get_new_blocks(self, k):
        out = [Block(self.next + i) for i in range(k)]
        self.next += k
        return out


def test_refresh_roll():
    block, keep, head, refresh = 32, 640, 64, 96
    kr._STATE.update(keep=keep, head=head, maxpos=4096, roll_at=0, refresh=refresh)
    try:
        prompt, out = list(range(100)), list(range(100, 950))  # 950 tokens: inside [roll_at - refresh, roll_at)
        s, mgrs = make_sched(block, 1100)
        s.kv_cache_manager.block_pool = PoolWithNew()
        s.requests = {"r1": None}
        s._arc2_roll = {"token": [3], "mamba": [0, 1], "ring": [2], "block": block, "roll_at": 1000, "free_next": [],
                        "ops": [], "rolls": 0, "stash": {}}
        r = Request("r1", prompt, out, max_tokens=5000)
        r._arc2_acc = 2
        s.running.append(r)
        r.num_output_placeholders = 2
        assert kr.roll_gate(s, r) == 1, "hold before the snapshot"
        r.num_output_placeholders = 0
        assert kr.roll_gate(s, r) == 0, "snapshot, then scheduled as usual"
        snap_op = s._arc2_roll["ops"][-1]
        assert snap_op["kind"] == "snap" and set(snap_op["stash"]) == {0, 1, 2} and snap_op["acc"] == 2
        assert snap_op["src"][0] == [10, 11] and snap_op["src"][2] == [30]
        assert r._arc2_snap["n"] == 950 and len(s._arc2_roll["stash"]["r1"]) == 3
        assert kr.roll_gate(s, r) == 0, "one snapshot per roll"
        # decode on to the roll point
        more = list(range(3000, 3000 + 60))
        r._all_token_ids += more
        r._output_token_ids += more
        r.num_computed_tokens = r.num_tokens - 1
        n = r.num_tokens
        assert kr.roll_gate(s, r) == 2
        op = s._arc2_roll["ops"][-1]
        h, t0 = op["h"], op["t0"]
        s_proc = 950 - 1
        assert t0 <= s_proc and t0 % block == 0
        k = len(r._all_token_ids)
        assert r.num_computed_tokens == h + (s_proc - t0), "the refresh prefills from the snapshot point"
        assert k - r.num_computed_tokens == n - s_proc
        assert op["restore"] == {0: (snap_op["stash"][0], 10), 1: (snap_op["stash"][1], 20), 2: (snap_op["stash"][2], 30)}
        assert op["n_valid"] == 950 and op["acc"] == 1 and r._arc2_snap is None
        assert "r1" not in s._arc2_roll["stash"]
        assert {b.block_id for b in s._arc2_roll["free_next"]} >= set(snap_op["stash"].values())
        # a lane that finishes holding a snapshot gives the blocks back
        r2 = Request("r2", prompt, out, max_tokens=5000)
        mgrs[3].req_to_blocks["r2"] = [Block(4000 + i) for i in range(40)]
        for g, ids in ((0, [12, 13]), (1, [22, 23]), (2, [32])):
            mgrs[g].req_to_blocks["r2"] = [Block(i) for i in ids]
        s.running.append(r2)
        assert kr.roll_gate(s, r2) == 0 and "r2" in s._arc2_roll["stash"]
        print("refresh roll ok", {"h": h, "t0": t0, "kept": k, "refresh_tokens": k - r.num_computed_tokens})
    finally:
        kr._STATE["refresh"] = 0


def test_snap_restore_tensors():
    num_blocks, L, dim = 60, 4, 5
    gdn = types.SimpleNamespace(kv_cache_spec=MambaSpec("GDN"), layer_names=["l0.linear_attn"])
    ple = types.SimpleNamespace(kv_cache_spec=MambaSpec("PLE"), layer_names=["l1.ple"])
    ringg = types.SimpleNamespace(kv_cache_spec=CircularBufferSpec(), layer_names=["l3.raw_key_cache"])
    runner = fake_runner(32, num_blocks, 4, [gdn, ple, ringg])
    conv = torch.randn(num_blocks, L, dim)
    ssm = torch.randn(num_blocks, 2, 3)
    pconv = torch.randn(num_blocks, 9, 2)
    ring = torch.randn(num_blocks, 4, 6)
    caches = {"l0.linear_attn": [conv, ssm], "l1.ple": [pconv], "l3.raw_key_cache": ring}
    c0, s0, p0, r0 = conv.clone(), ssm.clone(), pconv.clone(), ring.clone()
    snap = {"acc": 2, "src": {0: [10, 11], 1: [20, 21], 2: [30]}, "stash": {0: 50, 1: 51, 2: 52}}
    assert kr._snap_states(runner, snap, caches) == 4
    assert torch.equal(ssm[50], s0[11]) and torch.equal(conv[50, :L - 1], c0[10, 1:])
    assert torch.equal(pconv[51, :8], p0[20, 1:]) and torch.equal(ring[52], r0[30])
    # the lane decodes on: its live blocks change
    conv[10].normal_(); ssm[10].normal_(); ssm[11].normal_(); pconv[20].normal_(); ring[30].normal_()
    op = {"restore": {0: (50, 10), 1: (51, 20), 2: (52, 30)}}
    assert kr._restore_states(runner, op, caches) == 4
    assert torch.equal(ssm[10], s0[11]) and torch.equal(conv[10, :L - 1], c0[10, 1:])
    assert torch.equal(pconv[20, :8], p0[20, 1:]) and torch.equal(ring[30], r0[30])
    print("snapshot / restore tensors ok")


def test_resume_shaped_roll():
    """A resume: the prompt is the chat prompt + earlier reasoning; the client names the chat prompt's length."""
    block, keep = 32, 640
    kr._STATE.update(keep=keep, head=0, maxpos=4096, roll_at=0, refresh=0)
    chat, earlier, out = list(range(100)), list(range(100, 900)), list(range(900, 1020))
    s, mgrs = make_sched(block, 1020)
    s._arc2_roll = {"token": [3], "mamba": [0, 1], "ring": [2], "block": block, "roll_at": 1000, "free_next": [],
                    "ops": [], "rolls": 0, "stash": {}}
    r = Request("r1", chat + earlier, out, max_tokens=5000)
    r.prompt_token_ids = chat + earlier
    r.sampling_params = types.SimpleNamespace(extra_args={"arc2_roll_head": 100}, thinking_token_budget=None)
    s.running.append(r)
    assert kr.roll_gate(s, r) == 2
    op = s._arc2_roll["ops"][-1]
    h, t0 = op["h"], op["t0"]
    assert h == 128 and 128 < t0 < 900, (h, t0)  # head = chat prompt rounded to the block; the cut lands in the
    full = chat + earlier + out                    # earlier reasoning the prompt carried
    assert r._all_token_ids == full[:h] + full[t0:1020]
    new_p = h + (900 - t0)
    assert r.num_prompt_tokens == new_p and r.prompt_token_ids == full[:h] + full[t0:900]
    assert r._output_token_ids == out, "every generated token is kept"
    assert r.max_tokens == min(5000, (len(r._all_token_ids) - new_p) + 4096 - kr.POS_MARGIN - 1020)
    assert (len(r._all_token_ids) - 1) + op["off"] == 1020 - 1, "the last token keeps its position"
    # no head hint: the whole prompt is the head and nothing can be cut
    r2 = Request("r2", chat + earlier, out, max_tokens=5000)
    r2.sampling_params = types.SimpleNamespace(extra_args=None, thinking_token_budget=None)
    mgrs[3].req_to_blocks["r2"] = [Block(3000 + i) for i in range(40)]
    assert kr.roll_gate(s, r2) == 0 and r2._arc2_noroll
    print("resume-shaped roll ok", {"h": h, "t0": t0, "kept": len(r._all_token_ids)})


def test_noroll():
    kr._STATE.update(keep=640, head=64, maxpos=4096)
    s, mgrs = make_sched(32, 1020)
    s._arc2_roll = {"token": [3], "mamba": [0, 1], "ring": [2], "block": 32, "roll_at": 1000, "free_next": [],
                    "ops": [], "rolls": 0, "stash": {}}
    r = Request("r1", list(range(100)), list(range(100, 1020)), max_tokens=5000)
    r.num_computed_tokens = 900  # mid-prefill (a recompute): never rolled
    assert kr.roll_gate(s, r) == 0 and not getattr(r, "_arc2_noroll", False)
    r = Request("r1", list(range(100)), list(range(100, 1020)), max_tokens=920 + 100)  # nearly done: no roll
    s.running.append(r)
    assert kr.roll_gate(s, r) == 0 and r._arc2_noroll
    r2 = Request("r1", list(range(100)), list(range(100, 990)), max_tokens=5000)  # below roll_at
    assert kr.roll_gate(s, r2) == 0
    print("no-roll cases ok")


# --- worker side ----------------------------------------------------------------------------------------------
def fake_runner(block, num_blocks, ratio, groups):
    return types.SimpleNamespace(
        kv_cache_config=types.SimpleNamespace(num_blocks=num_blocks, kv_cache_groups=groups),
        model_config=types.SimpleNamespace(hf_text_config=types.SimpleNamespace(indexer_compress_ratio=ratio)))


def test_move_compressed():
    block, ratio, num_blocks, dim = 32, 4, 64, 3
    g = types.SimpleNamespace(kv_cache_spec=MLAAttentionSpec(block),
                              layer_names=["l3.self_attn.indexer.compressed_key_cache", "l3.self_attn.attn"])
    runner = fake_runner(block, num_blocks, ratio, [g])
    n, h, t0 = 1020, 192, 512
    old = list(range(40, 40 + (-(-n // block) + 1)))
    new = old[:h // block] + old[t0 // block:]
    cache = torch.full((num_blocks, block, dim), -1.0)
    # the old layout: compressed group c lives at old[c // block], row c % block, value = c
    for c in range((n - 1) // ratio):
        cache[old[c // block], c % block] = float(c)
    snapshot = cache.clone()
    op = {"h": h, "t0": t0, "n": n, "tok": {0: (old, new)}}
    moved = kr._move_compressed(runner, op, {g.layer_names[0]: cache, g.layer_names[1]: None})
    assert moved == 1
    shift = (t0 - h) // ratio
    for c in range(t0 // ratio, (n - 1) // ratio):  # tail groups read through the new table at c - shift
        cn = c - shift
        assert cache[new[cn // block], cn % block, 0].item() == c, (c, cn)
    for c in range(h // ratio):  # head groups untouched
        assert cache[new[c // block], c % block, 0].item() == c
    changed = (cache != snapshot).any(dim=-1).nonzero().tolist()
    assert all(new.index(b) * block + row >= h // ratio for b, row in changed), "only rows past the head's groups"
    print("compressed rows ok", {"moved_groups": (n - 1) // ratio - t0 // ratio, "shift": shift})


def test_compressed_real_layout():
    """vLLM's QSA layout (smoke 4, 28-Oct): block // ratio rows per block, group c at table[c // S], row c % S.
    Block-aligned cuts leave every tail row where the rolled table reads it, so nothing moves and nothing raises."""
    block, ratio, num_blocks, dim = 32, 4, 128, 3
    rows = block // ratio
    g = types.SimpleNamespace(kv_cache_spec=MLAAttentionSpec(block),
                              layer_names=["l3.self_attn.indexer.compressed_key_cache", "l3.self_attn.attn"])
    runner = fake_runner(block, num_blocks, ratio, [g])
    n, h, t0 = 1020, 192, 512
    old = list(range(40, 40 + (-(-n // block) + 1)))
    new = old[:h // block] + old[t0 // block:]
    for per, kbs in ((1, rows), (2, rows // 2)):  # one kernel row per block, or the block split in two
        cache = torch.full((num_blocks * per, kbs, dim), -1.0)
        for c in range((n - 1) // ratio):
            r = c % rows
            cache[old[c // rows] * per + r // kbs, r % kbs] = float(c)
        snapshot = cache.clone()
        op = {"h": h, "t0": t0, "n": n, "tok": {0: (old, new)}}
        moved = kr._move_compressed(runner, op, {g.layer_names[0]: cache, g.layer_names[1]: None})
        assert moved == 0 and torch.equal(cache, snapshot), (per, moved)
        shift = (t0 - h) // ratio
        for c in range(t0 // ratio, (n - 1) // ratio):
            cn = c - shift
            r = cn % rows
            assert cache[new[cn // rows] * per + r // kbs, r % kbs, 0].item() == c, (per, c, cn)
    print("compressed real layout ok", {"rows_per_block": rows, "shift_groups": (t0 - h) // ratio})


def test_canon_mamba():
    num_blocks, L, dim = 40, 4, 5
    gdn = types.SimpleNamespace(kv_cache_spec=MambaSpec("GDN"), layer_names=["l0.linear_attn"])
    ple = types.SimpleNamespace(kv_cache_spec=MambaSpec("PLE"), layer_names=["l1.ple"])
    runner = fake_runner(32, num_blocks, 4, [gdn, ple])
    conv = torch.arange(num_blocks * L * dim, dtype=torch.float32).view(num_blocks, L, dim)
    ssm = torch.randn(num_blocks, 2, 3)
    pconv = torch.arange(num_blocks * 9 * 2, dtype=torch.float32).view(num_blocks, 9, 2)
    c0, s0, p0 = conv.clone(), ssm.clone(), pconv.clone()
    op = {"acc": 2, "mamba": {0: [10, 11], 1: [20, 21]}}
    n = kr._canon_mamba(runner, op, {"l0.linear_attn": [conv, ssm], "l1.ple": [pconv]})
    assert n == 3
    assert torch.equal(ssm[10], s0[11]), "SSM column acc-1 -> column 0"
    assert torch.equal(conv[10, :L - 1], c0[10, 1:]), "conv window offset acc-1 -> 0, in block col 0"
    assert torch.equal(pconv[20, :8], p0[20, 1:]), "PLE short-conv window"
    assert torch.equal(conv[11], c0[11]) and torch.equal(ssm[12], s0[12])
    op1 = {"acc": 1, "mamba": {0: [10, 11]}}
    assert kr._canon_mamba(runner, op1, {}) == 0
    print("state canonicalisation ok")


def test_canon_uniform_spec():
    """29-Oct L4 eval60: the worker saw a GDN group as vLLM's UniformTypeKVCacheSpecs (layer -> spec), with no
    mamba_type of its own. Canonicalisation, snapshot and restore must read each layer's own spec."""
    num_blocks, L, dim = 40, 4, 5
    uni = types.SimpleNamespace(kv_cache_specs={"l0.linear_attn": MambaSpec("GDN"), "l4.linear_attn": MambaSpec("GDN")})
    gdn = types.SimpleNamespace(kv_cache_spec=uni, layer_names=["l0.linear_attn", "l4.linear_attn"])
    runner = fake_runner(32, num_blocks, 4, [gdn])
    caches = {}
    for name in gdn.layer_names:
        caches[name] = [torch.arange(num_blocks * L * dim, dtype=torch.float32).view(num_blocks, L, dim),
                        torch.randn(num_blocks, 2, 3)]
    before = {n: [t.clone() for t in v] for n, v in caches.items()}
    n = kr._canon_mamba(runner, {"acc": 2, "mamba": {0: [10, 11]}}, caches)
    assert n == 4
    for name in gdn.layer_names:
        conv, ssm = caches[name]
        c0, s0 = before[name]
        assert torch.equal(ssm[10], s0[11]) and torch.equal(conv[10, :L - 1], c0[10, 1:]), name
    snap = {"acc": 2, "src": {0: [10, 11]}, "stash": {0: 30}}
    assert kr._snap_states(runner, snap, caches) == 4
    assert all(torch.equal(caches[n][1][30], caches[n][1][11]) for n in gdn.layer_names), "snapshot reads column acc-1"
    assert kr._restore_states(runner, {"restore": {0: (30, 12)}}, caches) == 4
    assert all(torch.equal(caches[n][1][12], caches[n][1][30]) for n in gdn.layer_names), "restore copies states, not ring rows"
    print("uniform-type state groups ok")


def test_offsets():
    kr._OFF.clear()
    kr._OFF["b"] = (1000, 64)
    kr._BUF["t"] = torch.full((32,), 7, dtype=torch.int64)
    kr._BUF["dirty"] = False
    ib = types.SimpleNamespace(req_ids=["a", "b", "c"], query_start_loc_np=np.array([0, 1, 4, 5]),
                               num_computed_tokens_np=np.array([10, 300, 5]), num_tokens_after_padding=8)
    orig_pin = torch.Tensor.pin_memory
    torch.Tensor.pin_memory = lambda self: self  # CPU-only box
    try:
        kr._fill_offsets(ib)
        assert kr._BUF["t"][:8].tolist() == [0, 1000, 1000, 1000, 0, 0, 0, 0] and kr._BUF["t"][8:].sum() == 0
        # a recompute after a stock preemption: only tokens past the head move
        ib2 = types.SimpleNamespace(req_ids=["b"], query_start_loc_np=np.array([0, 6]),
                                    num_computed_tokens_np=np.array([60]), num_tokens_after_padding=8)
        kr._fill_offsets(ib2)
        assert kr._BUF["t"][:8].tolist() == [0, 0, 0, 0, 1000, 1000, 0, 0]
        kr._OFF.clear()
        kr._fill_offsets(ib2)  # dirty: zeroed once
        assert kr._BUF["t"].sum() == 0 and not kr._BUF["dirty"]
        pos = torch.arange(8)
        kr._BUF["t"][:8] = torch.tensor([0, 5, 5, 0, 0, 0, 0, 0])
        assert kr._offset_add(pos).tolist() == [0, 6, 7, 3, 4, 5, 6, 7]
    finally:
        torch.Tensor.pin_memory = orig_pin
    print("position offsets ok")


if __name__ == "__main__":
    test_scheduler_roll()
    test_refresh_roll()
    test_snap_restore_tensors()
    test_resume_shaped_roll()
    test_noroll()
    test_move_compressed()
    test_compressed_real_layout()
    test_canon_mamba()
    test_canon_uniform_spec()
    test_offsets()
    print("KV ROLL STUB CHECK OK")
