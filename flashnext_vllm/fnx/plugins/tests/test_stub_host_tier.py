"""CPU checks of host_tier.py without vLLM: its real wrappers installed on a fake Scheduler / GPUModelRunner over a
packed block-outermost pool shaped like FN's (GDN groups with conv + SSM states in two MTP columns, a PLE short-conv
group, an indexer raw-key ring, a token group of attention + compressed-key pages, every group aliasing one buffer).

  preempt (async: a verify step in flight) -> swap-out op -> worker copy-out before the stock zeroer -> the in-flight
  output arrives -> commit at num_tokens - 1 -> stock admission with fresh blocks -> swap-in op -> worker copy-in after
  the zeroer + MTP canonicalisation
The restored blocks are compared byte for byte with the blocks as they were at the copy, canonicalised by kv_roll.py's
_canon_mamba (the resume path smoke-tested on the box). Also: checksums, fallbacks (prefilling, host full, drop-stale,
engine filter), a victim finishing while swapped, a victim with nothing in flight, slot release, refused layouts.
Run: PYTHONPATH=<cpu torch> python test_stub_host_tier.py (needs torch + numpy; stubs vllm's few imports)."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import types
from collections import deque
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


# --- minimal vllm stubs ---------------------------------------------------------------------------------------
class _Enum:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return "MambaAttentionBackendEnum." + self.name


GDN, SC = _Enum("GDN_ATTN"), _Enum("SHORT_CONV")


class MambaSpec:
    def __init__(self, mamba_type, shapes, dtypes, num_speculative_blocks=1):
        self.mamba_type, self.shapes, self.dtypes = mamba_type, shapes, dtypes
        self.block_size, self.num_speculative_blocks, self.mamba_cache_mode = 4096, num_speculative_blocks, "none"


class CircularBufferSpec:
    block_size = 4


class MLAAttentionSpec:
    def __init__(self, block_size):
        self.block_size = block_size


def get_conv_copy_spec(*a):  # identities only
    raise AssertionError


def get_temporal_copy_spec(*a):
    raise AssertionError


class RequestStatus:
    WAITING, RUNNING, PREEMPTED, FINISHED_STOPPED = "waiting", "running", "preempted", "finished_stopped"


class Qwen4ExpForCausalLM:
    @classmethod
    def get_mamba_state_copy_funcs(cls, types_):
        table = {GDN: (get_conv_copy_spec, get_temporal_copy_spec), SC: (get_conv_copy_spec,)}
        return {t: table[t] for t in types_}


def stub(name, **attrs):
    mod = sys.modules.get(name) or types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


for pkg in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched", "vllm.v1.worker", "vllm.v1.worker.gpu",
            "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.mamba", "vllm.models",
            "vllm.models.qwen4_exp", "vllm.models.qwen4_exp.nvidia"):
    stub(pkg)
stub("vllm.v1.kv_cache_interface", MambaSpec=MambaSpec)
stub("vllm.v1.request", RequestStatus=RequestStatus)
stub("vllm.model_executor.layers.mamba.mamba_utils", get_conv_copy_spec=get_conv_copy_spec,
     get_temporal_copy_spec=get_temporal_copy_spec, is_conv_state_dim_first=lambda: False)
stub("vllm.models.qwen4_exp.nvidia.model", Qwen4ExpForCausalLM=Qwen4ExpForCausalLM)
stub("vllm.distributed", get_tensor_model_parallel_rank=lambda: 0)


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / "arc2_fnx_plugins" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- a packed block-outermost pool (vLLM 0.30 kv_cache_utils: groups alias from byte 0) --------------------------
NB, BS, SPEC = 48, 16, 1                      # pool blocks, token block size, MTP draft tokens
CONV, SSM, PCONV = (3 + SPEC, 8), (2, 4, 4), (5 + SPEC, 8)   # GDN conv window (kernel-1 + spec), SSM, PLE conv
F32 = 4


def nbytes(shape):
    n = F32
    for x in shape:
        n *= x
    return n


GROUPS = [  # (kind, spec, layer names); each layer's page sits at its own offset inside the block
    ("mamba", MambaSpec(GDN, (CONV, SSM), (torch.float32,) * 2), ["l0.linear_attn", "l4.linear_attn"]),
    ("mamba", MambaSpec(GDN, (CONV, SSM), (torch.float32,) * 2), ["l1.linear_attn", "l5.linear_attn"]),
    ("mamba", MambaSpec(SC, (PCONV,), (torch.float32,)), ["l1.ple"]),
    ("ring", CircularBufferSpec(), ["l3.indexer.raw_key_cache", "l7.indexer.raw_key_cache"]),
    ("token", MLAAttentionSpec(BS), ["l3.indexer.compressed_key_cache", "l3.attn",
                                     "l7.indexer.compressed_key_cache", "l7.attn"]),
]
PAGES = {"ring": 4 * 8 * 2, "compressed": (BS // 4) * 8 * 2, "attn": BS * 8}


def page_of(kind, spec, name):
    if kind == "mamba":
        return sum(nbytes(s) for s in spec.shapes)
    if kind == "ring":
        return PAGES["ring"]
    return PAGES["compressed"] if "compressed" in name else PAGES["attn"]


BPB = max(sum(page_of(k, s, n) for n in names) for k, s, names in GROUPS)


class Layer:
    kv_cache = None


def bind(buf):
    """Per-layer views as vLLM builds them: a [B, page] byte view at the layer's offset with block stride BPB; Mamba
    layers unpack conv / SSM states from it (MambaBase.bind_kv_cache)."""
    ctx, raw = {}, []
    for kind, spec, names in GROUPS:
        off = 0
        for name in names:
            page = page_of(kind, spec, name)
            pages = buf.as_strided((NB, page), (BPB, 1), off)
            raw.append(pages)
            layer = ctx.setdefault(name, Layer())
            if kind == "mamba":
                states, o = [], 0
                for shape in spec.shapes:
                    states.append(pages[:, o:o + nbytes(shape)].view(torch.float32).view(-1, *shape))
                    o += nbytes(shape)
                layer.kv_cache = tuple(states)
            else:
                layer.kv_cache = pages
            off += page
    return ctx, raw


class UniformTypeKVCacheSpecs:  # vLLM's per-layer spec dict for a group (what the box's worker groups carry)
    def __init__(self, layer_names, spec):
        self.kv_cache_specs = {n: spec for n in layer_names}
        self.block_size = spec.block_size


def kv_config(wrapped=False):
    """wrapped: the worker's view on the box (29-Oct): every group's spec a UniformTypeKVCacheSpecs, while the
    scheduler's managers hold the plain specs."""
    groups = [types.SimpleNamespace(kv_cache_spec=UniformTypeKVCacheSpecs(n, s) if wrapped else s,
                                    layer_names=list(n)) for _, s, n in GROUPS]
    tensors = [types.SimpleNamespace(size=NB * BPB, block_stride=BPB, host_resident=False) for _ in range(5)]
    return types.SimpleNamespace(num_blocks=NB, kv_cache_groups=groups, kv_cache_tensors=tensors)


# --- fake vLLM classes (stock semantics of the bits host_tier touches) ---------------------------------------------
class Block:
    def __init__(self, i):
        self.block_id, self.is_null = i, False


class Pool:
    def __init__(self):
        self.free = deque(Block(i) for i in range(1, NB))  # block 0: the null block
        self.new_ids: list = []

    def get_new_blocks(self, k):
        if k > len(self.free):
            raise RuntimeError("pool exhausted")
        out = [self.free.popleft() for _ in range(k)]
        self.new_ids += [b.block_id for b in out]
        return out

    def free_blocks(self, blocks):
        self.free.extend(blocks)


class Mgr:
    def __init__(self, kind, spec):
        self.kind, self.kv_cache_spec = kind, spec
        self.block_size = spec.block_size
        self.req_to_blocks: dict = {}


class Request:
    def __init__(self, rid, prompt, out):
        self.request_id = rid
        self._all_token_ids = list(prompt) + list(out)
        self._output_token_ids = list(out)
        self.num_prompt_tokens = len(prompt)
        self.num_computed_tokens = len(self._all_token_ids) - 1
        self.num_output_placeholders = self.num_in_flight_tokens = self.num_stale_output_tokens = 0
        self.drop_stale_output = False
        self.spec_token_ids = []
        self.status = RequestStatus.RUNNING
        self.num_preemptions = 0

    @property
    def num_tokens(self):
        return len(self._all_token_ids)

    @property
    def num_output_tokens(self):
        return len(self._output_token_ids)

    def is_finished(self):
        return self.status == RequestStatus.FINISHED_STOPPED


class Waiting(list):
    def prepend_request(self, r):
        self.insert(0, r)


class Scheduler:
    def __init__(self, dp=0):
        self.vllm_config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(data_parallel_index=dp, tensor_parallel_size=1),
            model_config=types.SimpleNamespace(tokenizer=None))
        self.kv_cache_config = kv_config()
        self.use_v2_model_runner = True
        self.num_spec_tokens = SPEC
        self.pool = Pool()
        self.mgrs = [Mgr(k, s) for k, s, _ in GROUPS]
        self.kv_cache_manager = types.SimpleNamespace(
            coordinator=types.SimpleNamespace(single_type_managers=self.mgrs), block_pool=self.pool)
        self.running, self.waiting, self.requests = [], Waiting(), {}
        self.reset_preempted_req_ids, self.finished_req_ids = set(), set()

    def allocate(self, req, num_tokens):
        """allocate_slots for a request with no blocks: token blocks for num_tokens, 1 + spec state columns, 1 ring."""
        for m in self.mgrs:
            have = m.req_to_blocks.setdefault(req.request_id, [])
            need = -(-num_tokens // BS) if m.kind == "token" else (1 + SPEC if m.kind == "mamba" else 1)
            have += self.pool.get_new_blocks(need - len(have))
        return tuple([b.block_id for b in m.req_to_blocks[req.request_id]] for m in self.mgrs)

    def _preempt_request(self, request, timestamp, drop_stale_output=False):  # vLLM 0.30's body
        assert request.status == RequestStatus.RUNNING
        for m in self.mgrs:
            self.pool.free_blocks(m.req_to_blocks.pop(request.request_id, []))
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        request.spec_token_ids = []
        request.drop_stale_output = drop_stale_output
        request.num_stale_output_tokens = request.num_in_flight_tokens
        request.num_output_placeholders = 0
        request.num_preemptions += 1
        self.waiting.prepend_request(request)
        self.reset_preempted_req_ids.add(request.request_id)

    def schedule(self, admit=()):
        """Only the WAITING pass matters here: admit `admit` (new) and every waiting request whose in-flight output
        has drained, as the stock pass does (num_computed > 0: allocate the whole length, one token to prefill)."""
        self.pool.new_ids = []
        new = []
        for req in list(self.waiting) + list(admit):
            if req.num_stale_output_tokens > 0:
                continue
            nc = req.num_computed_tokens
            n_new = req.num_tokens - nc
            if n_new == 1 and nc > 0:
                n_new = 1 + SPEC  # pad_spec_decode
            block_ids = self.allocate(req, nc + n_new + SPEC)
            new.append(types.SimpleNamespace(req_id=req.request_id, block_ids=block_ids, num_computed_tokens=nc))
            if req in self.waiting:
                self.waiting.remove(req)
            self.requests[req.request_id] = req
            self.running.append(req)
            req.status = RequestStatus.RUNNING
            req.num_computed_tokens = nc + n_new
        out = types.SimpleNamespace(scheduled_new_reqs=new, num_scheduled_tokens={}, scheduled_spec_decode_tokens={},
                                    total_num_scheduled_tokens=0, preempted_req_ids=self.reset_preempted_req_ids,
                                    new_block_ids_to_zero=list(self.pool.new_ids))
        self.reset_preempted_req_ids = set()
        return out

    def _update_request_with_output(self, request, new_token_ids, is_stale=False):
        stopped = False
        for i, t in enumerate(new_token_ids, 1):
            request._all_token_ids.append(t)
            request._output_token_ids.append(t)
            if t in getattr(request, "stop_ids", ()):  # check_stop: trim after the stop token (state_reload stubs)
                del new_token_ids[i:]
                stopped = True
                break
        return new_token_ids, stopped

    def add_request(self, request):  # vLLM 0.30: a new request waits (state_reload stubs)
        request.status = RequestStatus.WAITING
        self.waiting.append(request)
        self.requests[request.request_id] = request

    def update_from_output(self, scheduler_output, outputs):
        """outputs {rid: sampled ids}: append, and a stopped request is freed (stock update_from_output's order)."""
        for rid, toks in outputs.items():
            req = self.requests[rid]
            _, stopped = self._update_request_with_output(req, list(toks))
            if stopped:
                req.status = RequestStatus.FINISHED_STOPPED
                self.running.remove(req)
                self._free_request(req)

    def _free_request(self, request, delay_free_blocks=False):
        assert request.is_finished()
        for m in self.mgrs:
            self.pool.free_blocks(m.req_to_blocks.pop(request.request_id, []))
        self.requests.pop(request.request_id, None)
        return None, None


class FakeModel:
    get_mamba_state_copy_funcs = Qwen4ExpForCausalLM.get_mamba_state_copy_funcs


class GPUModelRunner:
    def __init__(self, dp=0):
        self.vllm_config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(data_parallel_index=dp, tensor_parallel_size=1))
        self.compilation_config = types.SimpleNamespace(static_forward_context={})
        self.model = FakeModel()
        self.kv_caches = []
        self.zeroed: list = []

    def initialize_kv_cache(self, kv_cache_config, is_profiling=False, kv_cache_allocation_context=None):
        self.kv_cache_config = kv_cache_config
        self.buf = torch.zeros(NB * BPB, dtype=torch.uint8)
        ctx, raw = bind(self.buf)
        self.compilation_config.static_forward_context.update(ctx)
        self.kv_caches = raw

    def update_requests(self, scheduler_output):  # the stock zeroer of freshly allocated blocks
        view = self.buf.view(NB, BPB)
        for b in scheduler_output.new_block_ids_to_zero or ():
            view[b].zero_()
            self.zeroed.append(b)


stub("vllm.v1.core.sched.scheduler", Scheduler=Scheduler)
stub("vllm.v1.worker.gpu.model_runner", GPUModelRunner=GPUModelRunner)

LOG = Path(tempfile.mkdtemp()) / "host_tier.jsonl"
os.environ.update(ARC2_FNX_HOST_TIER=str(64 * BPB / (1 << 30)), ARC2_FNX_HOST_TIER_LOG=str(LOG),
                  ARC2_FNX_HOST_TIER_CHECK="1")
os.environ.pop("ARC2_FNX_ROLL", None)
os.environ.pop("ARC2_FNX_STATE_SLOTS", None)
ht = load("host_tier")
kr = load("kv_roll")
ht.install()


def events(kind=None):
    rows = [json.loads(x) for x in LOG.read_text().splitlines() if x.strip()] if LOG.exists() else []
    return [r for r in rows if kind is None or r.get("event") == kind]


def setup(dp=0):
    sched, runner = Scheduler(dp), GPUModelRunner(dp)
    runner.initialize_kv_cache(kv_config(wrapped=True))
    if runner.__dict__.get("_arc2_ht") is not None:
        assert sorted(runner._arc2_ht.plan) == [0, 1, 2], "the worker finds the Mamba groups behind the wrapper"
    return sched, runner


def running_request(sched, rid, prompt_len, out_len, inflight):
    """A decoding request admitted with its blocks; inflight: a verify step (1 + SPEC tokens) scheduled, not back."""
    r = Request(rid, range(prompt_len), range(1000, 1000 + out_len))
    sched.allocate(r, r.num_tokens + SPEC + SPEC)
    sched.requests[rid] = r
    sched.running.append(r)
    r._arc2_ht_acc = 1
    if inflight:
        r.num_computed_tokens += 1 + SPEC
        r.num_output_placeholders = r.num_in_flight_tokens = 1 + SPEC
    return r


def block_ids(sched, rid):
    return [[b.block_id for b in m.req_to_blocks.get(rid, [])] for m in sched.mgrs]


# --- tests ----------------------------------------------------------------------------------------------------
def test_layout_and_runs():
    nb, bpb = ht.pool_layout(kv_config())
    assert (nb, bpb) == (NB, BPB)
    bad = kv_config()
    bad.kv_cache_tensors[1].block_stride = 64
    try:
        ht.pool_layout(bad)
        raise AssertionError("layer-outermost pool accepted")
    except ValueError:
        pass
    assert ht._runs([(5, 0), (6, 1), (7, 2), (9, 3), (10, 7)]) == [[5, 0, 3], [9, 3, 1], [10, 7, 1]]
    t, how = ht.alloc_host(3, BPB, pin=False)
    assert tuple(t.shape) == (3, BPB) and how == "pageable"
    t[2].fill_(7)
    assert int(t.sum()) == 7 * BPB
    print("layout, runs, host alloc ok", {"bytes_per_block": BPB})


def test_swap_roundtrip():
    sched, runner = setup()
    st = sched._arc2_ht
    assert st is not None and st["enabled"] and st["cap"] == 64, sched.__dict__.get("_arc2_ht")
    assert [g["kind"] for g in st["groups"]] == ["mamba", "mamba", "mamba", "ring", "token"]
    wt = runner._arc2_ht
    assert wt is not None and wt.cap == 64 and set(wt.plan) == {0, 1, 2}
    other = running_request(sched, "r0", 30, 10, inflight=False)
    r = running_request(sched, "r1", 40, 30, inflight=True)  # 70 tokens, a verify step [69, 71) in flight
    filler = running_request(sched, "z", 200, 50, inflight=False)  # the pool is nearly full
    assert len(sched.pool.free) == 2
    old = block_ids(sched, "r1")
    assert [len(b) for b in old] == [2, 2, 2, 1, 5]
    torch.manual_seed(0)
    runner.buf.copy_(torch.randint(0, 256, (NB * BPB,), dtype=torch.uint8))
    # step N+1: the pool is short, r1 (the newest) is preempted; its blocks go to a new request in the same step
    sched.running.remove(r)
    sched._preempt_request(r, 0.0, drop_stale_output=sched.__dict__.get("requires_kv_delivery", False))
    assert r.status == RequestStatus.PREEMPTED and r.num_computed_tokens == 0 and sched.waiting[0] is r
    assert "r1" in st["swapped"] and len(st["ops"]) == 1 and st["ops"][0]["kind"] == "out"
    assert len(st["free"]) == 64 - 12, "token blocks: ceil(71 / 16) = 5, lookahead not saved"
    newcomer = Request("r2", range(40), [])
    newcomer.num_computed_tokens = 0
    out1 = sched.schedule(admit=[newcomer])
    assert [n.req_id for n in out1.scheduled_new_reqs] == ["r2"], "r1 waits for its in-flight output"
    ops = getattr(out1, ht.OP_ATTR)
    assert [o["kind"] for o in ops] == ["out"]
    reused = set(sum(old, [])) & set(out1.new_block_ids_to_zero)
    assert reused, "the victim's blocks went to the newcomer in the same step (and are zeroed by the worker)"
    # the in-flight step N writes r1's blocks before the worker reaches step N+1 (GPU stream order)
    view = runner.buf.view(NB, BPB)
    for b in sum(old, []):
        view[b].copy_(torch.randint(0, 256, (BPB,), dtype=torch.uint8))
    at_copy = runner.buf.clone()
    runner.update_requests(out1)  # copy-out, then the stock zeroer clears the reused blocks
    assert all(int(view[b].sum()) == 0 for b in reused), "the zeroer ran after the copy"
    pairs = ops[0]["pairs"]
    for b, s in pairs:
        assert torch.equal(wt.host[s], at_copy.view(NB, BPB)[b]), (b, s)
    # step N's output arrives (stale): draft accepted -> 2 tokens, the valid SSM state is column 1; the filler finishes
    sched._update_request_with_output(r, [7001, 7002], is_stale=True)
    r.num_stale_output_tokens = r.num_in_flight_tokens = 0
    assert r._arc2_ht_acc == 2 and r.num_tokens == 72
    filler.status = RequestStatus.FINISHED_STOPPED
    sched.running.remove(filler)
    sched._free_request(filler)
    # step N+2: the commit, then the stock waiting pass admits r1 with fresh blocks and one token to prefill
    out2 = sched.schedule()
    assert [n.req_id for n in out2.scheduled_new_reqs] == ["r1"]
    nrd = out2.scheduled_new_reqs[0]
    assert nrd.num_computed_tokens == 71 == r.num_tokens - 1, "resumed at num_tokens - 1: nothing recomputed"
    new = [list(b) for b in nrd.block_ids]
    assert new != old, "fresh blocks"
    ops2 = getattr(out2, ht.OP_ATTR)
    assert [o["kind"] for o in ops2] == ["in"] and ops2[0]["acc"] == 2
    assert set(ops2[0]["mamba"]) == {0, 1, 2}
    runner.update_requests(out2)  # the stock zeroer clears r1's new blocks, then the copy-in + canonicalisation
    # expected: the blocks as they were at the copy, canonicalised by kv_roll.py (acc 2) in their OLD places
    ref = at_copy.clone()
    ref_ctx, _ = bind(ref)
    ref_runner = types.SimpleNamespace(kv_cache_config=kv_config())
    kr._canon_mamba(ref_runner, {"acc": 2, "mamba": {g: old[g] for g in (0, 1, 2)}},
                    {n: l.kv_cache for n, l in ref_ctx.items()})
    rv = ref.view(NB, BPB)
    for g, (kind, _, _) in enumerate(GROUPS):
        k = -(-71 // BS) if kind == "token" else len(old[g])
        for j in range(k):
            assert torch.equal(view[new[g][j]], rv[old[g][j]]), (g, kind, j)
    # the copy-in was bit-exact before the canonicalisation (checksums at copy-out vs copy-in)
    checks = [e.get("check") for e in events("copy_in")]
    assert checks and checks[-1] == "ok", checks
    # and r0 was never touched
    for g, ids in enumerate(block_ids(sched, "r0")):
        for b in ids:
            assert torch.equal(view[b], at_copy.view(NB, BPB)[b])
    # one schedule later the slots are free again
    assert len(st["free"]) == 64 - 12 and len(st["release_next"]) == 12
    sched.schedule()
    assert len(st["free"]) == 64 and not st["swapped"]
    s = st["stats"]
    assert (s["swap_out"], s["commits"], s["swap_in"], s["stock"], s["saved_tokens"]) == (1, 1, 1, 0, 71), s
    assert other.status == RequestStatus.RUNNING
    print("swap round trip ok", {"blocks": len(pairs), "restored": len(ops2[0]["pairs"]), "acc": 2,
                                 "resume_at": nrd.num_computed_tokens})


def test_idle_victim_and_finish_while_swapped():
    # a victim with nothing in flight, preempted outside schedule(): the next sweep commits it at once and the same
    # step admits it, so out and in ride one SchedulerOutput (worker: out, the zeroer, in); its last output had 2 tokens
    sched2, runner2 = setup()
    st2 = sched2._arc2_ht
    a = running_request(sched2, "a", 20, 15, inflight=False)
    a._arc2_ht_acc = 2
    old = block_ids(sched2, "a")
    torch.manual_seed(2)
    runner2.buf.copy_(torch.randint(0, 256, (NB * BPB,), dtype=torch.uint8))
    at_copy = runner2.buf.clone()
    sched2.running.remove(a)
    sched2._preempt_request(a, 0.0)
    out = sched2.schedule()
    nrd = out.scheduled_new_reqs[0]
    ops = getattr(out, ht.OP_ATTR)
    assert [o["kind"] for o in ops] == ["out", "in"] and ops[1]["acc"] == 2
    assert nrd.num_computed_tokens == a.num_tokens - 1 == 34
    runner2.update_requests(out)
    ref = at_copy.clone()
    ref_ctx, _ = bind(ref)
    kr._canon_mamba(types.SimpleNamespace(kv_cache_config=kv_config()), {"acc": 2, "mamba": {g: old[g] for g in (0, 1, 2)}},
                    {n: l.kv_cache for n, l in ref_ctx.items()})
    new = [list(b) for b in nrd.block_ids]
    view, rv = runner2.buf.view(NB, BPB), ref.view(NB, BPB)
    for g, (kind, _, _) in enumerate(GROUPS):
        for j in range(-(-34 // BS) if kind == "token" else len(old[g])):
            assert torch.equal(view[new[g][j]], rv[old[g][j]]), (g, j)
    # a request admitted before its commit (cannot happen in vLLM: no admission in a step with preemptions) is an
    # ordinary recompute: slots back, no swap-in
    c = running_request(sched2, "u", 20, 15, inflight=True)
    sched2.running.remove(c)
    sched2._preempt_request(c, 0.0)
    free_before = len(st2["free"])
    ht.emit_swap_ins(sched2, st2, types.SimpleNamespace(scheduled_new_reqs=[types.SimpleNamespace(
        req_id="u", block_ids=block_ids(sched2, "u"), num_computed_tokens=0)]))
    assert events("fallback")[-1]["why"] == "admitted uncommitted" and "u" not in st2["swapped"]
    assert len(st2["free"]) > free_before
    # a victim that finishes while swapped (EOS in its in-flight output): slots back, no swap-in
    b = running_request(sched2, "b", 20, 15, inflight=True)
    sched2.running.remove(b)
    free0 = len(st2["free"])
    sched2._preempt_request(b, 0.0)
    assert len(st2["free"]) < free0
    b.status = RequestStatus.FINISHED_STOPPED
    sched2.waiting.remove(b)
    sched2._free_request(b)
    assert "b" not in st2["swapped"] and len(st2["free"]) == free0
    print("idle victim, uncommitted admission, finish while swapped ok")


def test_fallbacks():
    sched, runner = setup()
    st = sched._arc2_ht
    p = running_request(sched, "p", 200, 0, inflight=False)
    p.num_computed_tokens = 64  # still prefilling (chunked)
    sched.running.remove(p)
    sched._preempt_request(p, 0.0)
    d = running_request(sched, "d", 20, 5, inflight=False)
    sched.running.remove(d)
    sched._preempt_request(d, 0.0, drop_stale_output=True)
    st["free"] = st["free"][:3]  # the tier is nearly full
    f = running_request(sched, "f", 20, 5, inflight=False)
    sched.running.remove(f)
    sched._preempt_request(f, 0.0)
    whys = {e["req"]: e["why"] for e in events("stock") if e["req"] in ("p", "d", "f")}
    assert whys["p"] == "prefilling" and whys["d"] == "drop_stale_output" and whys["f"].startswith("host full"), whys
    assert not st["swapped"] and st["stats"]["stock"] == 3 and st["stats"]["stock_tokens"] == 200 + 25 + 25
    assert all(x._arc2_ht_acc == 1 for x in (p, d, f))
    # an engine outside ARC2_FNX_HOST_TIER_ENGINES only counts
    ht._STATE["engines"] = {1}
    try:
        s0, r0 = setup(dp=0)
        assert s0._arc2_ht["enabled"] is False and r0.__dict__.get("_arc2_ht") is None
        x = running_request(s0, "x", 20, 5, inflight=False)
        s0.running.remove(x)
        s0._preempt_request(x, 0.0)
        assert events("stock")[-1]["why"] == "engine off" and s0._arc2_ht["stats"]["stock"] == 1
    finally:
        ht._STATE["engines"] = None
    print("fallbacks ok", whys)


def test_checksum_catches_corruption():
    sched, runner = setup()
    r = running_request(sched, "c", 30, 20, inflight=False)
    r._arc2_ht_acc = 1
    torch.manual_seed(1)
    runner.buf.copy_(torch.randint(0, 256, (NB * BPB,), dtype=torch.uint8))
    sched.running.remove(r)
    sched._preempt_request(r, 0.0)
    sched.waiting.remove(r)
    out = sched.schedule()
    runner.update_requests(out)
    slot = getattr(out, ht.OP_ATTR)[0]["pairs"][-1][1]
    runner._arc2_ht.host[slot, 5] ^= 0xFF  # host memory corrupted while swapped
    sched.waiting.prepend_request(r)
    out = sched.schedule()
    runner.update_requests(out)
    assert events("copy_in")[-1]["check"].startswith("mismatch in 1 of"), events("copy_in")[-1]
    print("checksum mismatch detected ok")


def test_refused_with_roll():
    os.environ["ARC2_FNX_ROLL"] = "40960,8192"
    try:
        saved = dict(ht._STATE)
        ht._STATE["on"] = False
        ht.install()  # refused: nothing re-installed, state untouched
        assert ht._STATE["on"] is False
        ht._STATE.update(saved)
    finally:
        os.environ.pop("ARC2_FNX_ROLL", None)
    print("refused with ARC2_FNX_ROLL ok")


if __name__ == "__main__":
    test_layout_and_runs()
    test_swap_roundtrip()
    test_idle_victim_and_finish_while_swapped()
    test_fallbacks()
    test_checksum_catches_corruption()
    test_refused_with_roll()
    print("HOST TIER STUB CHECK OK")
