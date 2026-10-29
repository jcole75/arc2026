"""CPU checks of state_slots.py without vLLM: private slot managers (take / allocate / free / pop, admission when the
slots run out), the worker's private tensors and new-slot zeroing, and kv_roll's snapshot drawing PLE / ring slots from
those managers. Then the warm-up fix (29-Oct): vLLM 0.30's own V2 warm-up (gpu/warmup.py from the vllm030 source tree,
VLLM030_SRC, run against a stub runner whose "kernels" index the bound caches, so an id past a private tensor raises
IndexError, the CPU face of the Kaggle illegal memory access) with and without the clamp, the dummy-run paths
(valid_dummy_state_slots, set_dummy_context), the layer check at initialize_kv_cache, a real request's slot ids passing
unchanged, and the capacity report. Run: PYTHONPATH=<cpu torch> python test_stub_state_slots.py (torch + numpy; stubs
vllm's few imports)."""
from __future__ import annotations

import importlib.util
import logging
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PAGE = 4096  # stub page bytes: every group shares one page size, as in vLLM's hybrid pool
MAX_LEN = 98304


def cdiv(a, b):
    return -(-a // b)


class KVCacheSpec:
    pass


class MambaSpec(KVCacheSpec):
    mamba_cache_mode = "none"
    page_size_bytes = PAGE

    def __init__(self, mamba_type, num_speculative_blocks=1):
        self.mamba_type, self.num_speculative_blocks, self.block_size = mamba_type, num_speculative_blocks, 98304

    def max_memory_usage_bytes(self, vllm_config):
        return PAGE * (1 + self.num_speculative_blocks)


class CircularBufferSpec(KVCacheSpec):
    block_size = 4
    page_size_bytes = PAGE

    def max_memory_usage_bytes(self, vllm_config):
        return PAGE


class MLAAttentionSpec(KVCacheSpec):
    block_size = 32


class FullAttentionSpec(KVCacheSpec):
    page_size_bytes = PAGE

    def __init__(self, block_size=1248):
        self.block_size = block_size

    def max_memory_usage_bytes(self, vllm_config):
        return cdiv(MAX_LEN, self.block_size) * PAGE


class CrossAttentionSpec(KVCacheSpec):
    pass


class UniformTypeKVCacheSpecs(KVCacheSpec):
    def __init__(self, kv_cache_specs):
        self.kv_cache_specs = kv_cache_specs


@dataclass(slots=True)
class KVCacheBlock:  # as vLLM 0.30: a slots dataclass, so no attribute can be added to an instance
    block_id: int
    ref_cnt: int = 0
    pool: object = field(default=None, repr=False, compare=False, kw_only=True)


def stub(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod


for pkg in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.model_executor", "vllm.model_executor.layers",
            "vllm.model_executor.layers.mamba"):
    stub(pkg)
def stock_concurrency(vllm_config, kv_cache_config):  # vLLM 0.30 get_max_concurrency_for_kv_cache_config's logic
    per_req = host = 0
    for group in kv_cache_config.kv_cache_groups:
        need = cdiv(group.kv_cache_spec.max_memory_usage_bytes(vllm_config), group.kv_cache_spec.page_size_bytes)
        if group.host_resident:
            host += need
        else:
            per_req += need
    limits = [kv_cache_config.num_blocks / per_req]
    if host:
        limits.append(kv_cache_config.hisparse_host_num_blocks / host)
    return min(limits)


stub("vllm.v1.core.kv_cache_utils", KVCacheBlock=KVCacheBlock,
     get_max_concurrency_for_kv_cache_config=stock_concurrency)
stub("vllm.v1.kv_cache_interface", MambaSpec=MambaSpec, CircularBufferSpec=CircularBufferSpec,
     CrossAttentionSpec=CrossAttentionSpec, KVCacheSpec=KVCacheSpec, UniformTypeKVCacheSpecs=UniformTypeKVCacheSpecs)


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / "arc2_fnx_plugins" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ss = load("state_slots")
kr = load("kv_roll")


class BaseMgr:  # the shape of a SingleTypeKVCacheManager the subclass relies on
    def __init__(self, spec):
        self.kv_cache_spec = spec
        self.req_to_blocks = {}
        self.num_cached_block = {}
        self.block_pool = types.SimpleNamespace(num_gpu_blocks=1000)
        self._record_new_block_ids = True


def test_private_managers():
    ss._STATE.update(lanes=3)
    ple = BaseMgr(MambaSpec("MambaAttentionBackendEnum.SHORT_CONV"))
    ring = BaseMgr(CircularBufferSpec())
    gdn = BaseMgr(MambaSpec("MambaAttentionBackendEnum.GDN_ATTN"))
    assert ss._is_private_spec(ple.kv_cache_spec) == "ple" and ss._is_private_spec(ring.kv_cache_spec) == "ring"
    assert ss._is_private_spec(gdn.kv_cache_spec) is None and ss._is_private_spec(MLAAttentionSpec()) is None
    ss._make_private(ple, "ple", 1)
    ss._make_private(ring, "ring", 1)
    assert ss.num_slots("ple", 1) == 7 and ss.num_slots("ring", 1) == 4
    assert ple._record_new_block_ids is False
    for rid in ("a", "b", "c"):
        ple.req_to_blocks.setdefault(rid, [])
        ring.req_to_blocks.setdefault(rid, [])
        assert ple.get_num_blocks_to_allocate(rid, 100, [], 0, 0, 100) == 0
        got = ple.allocate_new_blocks(rid, 100, 100)
        assert len(got) == 2 and all(b.block_id for b in got)
        assert ple.allocate_new_blocks(rid, 200, 200) == []  # one allocation per request
        assert len(ring.allocate_new_blocks(rid, 100, 100)) == 1
    ids = [b.block_id for r in "abc" for b in ple.req_to_blocks[r]]
    assert sorted(ids) == list(range(1, 7)), "slot 0 stays the null slot"
    ple.req_to_blocks.setdefault("d", [])
    assert ple.get_num_blocks_to_allocate("d", 100, [], 0, 0, 100) == 1001, "out of slots: wait like a full pool"
    assert ple.pop_blocks_for_free("b") == [] and "b" not in ple.req_to_blocks
    assert ple.get_num_blocks_to_allocate("d", 100, [], 0, 0, 100) == 0
    ple.free("a")
    assert len(ple._arc2_free) == 4
    stash = ple.arc2_take()
    assert stash._arc2_slot_mgr is ple and stash.block_id and isinstance(stash, KVCacheBlock)
    try:
        KVCacheBlock(5)._arc2_slot_mgr = ple
    except AttributeError:
        pass  # the stub matches vLLM 0.30: slot blocks need their own class (box smoke arc2fnx-slotsfix-1029)
    else:
        raise AssertionError("stub KVCacheBlock should be a slots dataclass")
    ple.arc2_release([stash])
    assert len(ple._arc2_free) == 4
    print("private managers ok")


def test_worker_tensors():
    ss._STATE.update(lanes=3)
    raw = torch.ones(50, 1, 1, 16, dtype=torch.int8)
    p = ss._private_raw(raw, "ple", 1)
    assert p.shape == (7, 1, 1, 16) and p.dtype == torch.int8 and int(p.abs().sum()) == 0
    ring_raw = torch.ones(50, 1, 4, 8, dtype=torch.bfloat16)
    assert ss._private_raw(ring_raw, "ring", 1).shape == (4, 1, 4, 8)
    ple_state = torch.ones(7, 9, 2)
    ring_state = torch.ones(4, 4, 8)
    groups = [types.SimpleNamespace(kv_cache_spec=MambaSpec("SHORT_CONV"), layer_names=["l1.ple"]),
              types.SimpleNamespace(kv_cache_spec=CircularBufferSpec(), layer_names=["l3.raw_key_cache"]),
              types.SimpleNamespace(kv_cache_spec=MLAAttentionSpec(), layer_names=["l3.attn"])]
    ctx = {"l1.ple": types.SimpleNamespace(kv_cache=[ple_state]),
           "l3.raw_key_cache": types.SimpleNamespace(kv_cache=ring_state),
           "l3.attn": types.SimpleNamespace(kv_cache=torch.ones(3))}
    runner = types.SimpleNamespace(kv_cache_config=types.SimpleNamespace(kv_cache_groups=groups),
                                   compilation_config=types.SimpleNamespace(static_forward_context=ctx))
    req = types.SimpleNamespace(block_ids=([3, 4], [2], [9, 10]), num_computed_tokens=0)
    ss._zero_new_slots(runner, [req])
    assert ple_state[3].sum() == 0 and ple_state[4].sum() == 0 and ple_state[5].sum() > 0
    assert ring_state[2].sum() == 0 and ring_state[1].sum() > 0
    assert ctx["l3.attn"].kv_cache.sum() == 3, "pool groups untouched"
    # kv_roll's ring copy accepts the private tensor (one row block per slot)
    t, per = kr._ring_rows(ring_state, 1782)
    assert per == 1
    print("worker tensors ok")


def test_roll_snapshot_with_private():
    ss._STATE.update(lanes=3)
    kr._STATE.update(keep=640, head=0, maxpos=4096, roll_at=0, refresh=96)
    ple = BaseMgr(MambaSpec("SHORT_CONV"))
    ring = BaseMgr(CircularBufferSpec())
    ss._make_private(ple, "ple", 1)
    ss._make_private(ring, "ring", 1)
    gdn = BaseMgr(MambaSpec("GDN_ATTN"))
    for m, n in ((ple, 2), (ring, 1)):
        m.req_to_blocks["r1"] = []
        m.allocate_new_blocks("r1", 10, 10)
    gdn.req_to_blocks["r1"] = [KVCacheBlock(10), KVCacheBlock(11)]
    freed = []
    pool = types.SimpleNamespace(get_new_blocks=lambda k: [KVCacheBlock(500 + i) for i in range(k)],
                                 free_blocks=lambda bl: freed.extend(b.block_id for b in bl),
                                 get_num_free_blocks=lambda: 0)
    s = types.SimpleNamespace(kv_cache_manager=types.SimpleNamespace(
        coordinator=types.SimpleNamespace(single_type_managers=[gdn, ple, ring]), block_pool=pool))
    st = {"mamba": [0, 1], "ring": [2], "stash": {}, "ops": []}
    r = types.SimpleNamespace(request_id="r1", num_tokens=900, _arc2_acc=1)
    before = len(ple._arc2_free), len(ring._arc2_free)
    kr.snapshot(s, st, r)
    stash = r._arc2_snap["stash"]
    assert stash[0].block_id == 500, "GDN stash from the pool"
    assert getattr(stash[1], "_arc2_slot_mgr", None) is ple and getattr(stash[2], "_arc2_slot_mgr", None) is ring
    assert (len(ple._arc2_free), len(ring._arc2_free)) == (before[0] - 1, before[1] - 1)
    kr._free(s, st["stash"].pop("r1"))
    assert freed == [500] and (len(ple._arc2_free), len(ring._arc2_free)) == before
    print("roll snapshot with private slots ok")


# ------------------------------------------------------------ worker world: the vLLM 0.30 V2 pieces the plugin patches
def stub_mod(name, **attrs):
    """stub() that also hangs the module on its parent package, so `from parent import child` finds it."""
    stub(name, **attrs)
    parent, _, child = name.rpartition(".")
    if parent:
        if parent not in sys.modules:
            stub_mod(parent)
        setattr(sys.modules[parent], child, sys.modules[name])
    return sys.modules[name]


class QSAKeyStateCache:  # vLLM's _QSAStateCache.bind_kv_cache: the unified [B, 1, N, C] view as QSA's [B, N, 1, C]
    def bind_kv_cache(self, kv_cache):
        self.kv_cache = kv_cache.transpose(1, 2)


class Qwen4ExpPLELayer:  # MambaBase.bind_kv_cache: the [B, 1, 1, C] int8 page view unpacked into a state view
    num_spec_tokens = 1

    def bind_kv_cache(self, kv_cache):
        self.kv_cache = (kv_cache.squeeze(1).squeeze(1).view(torch.bfloat16).view(-1, 2, 4),)


class PoolLayer:  # GDN / attention layers (and a ring layer nobody privatized): the pool view as is
    def bind_kv_cache(self, kv_cache):
        self.kv_cache = kv_cache


class KVBlockZeroer:
    def __init__(self, device, attn_groups_iter, *args, **kwargs):
        self.groups = list(attn_groups_iter)


class BlockTables:  # vllm.v1.worker.gpu.block_table.BlockTables on CPU, writes applied at once
    def __init__(self, block_sizes, kernel_block_sizes, max_num_reqs, widths):
        self.block_sizes, self.kernel_block_sizes = block_sizes, kernel_block_sizes
        self.blocks_per_kv_block = [b // k for b, k in zip(block_sizes, kernel_block_sizes)]
        self.block_tables = [torch.zeros(max_num_reqs, w * p, dtype=torch.int32)
                             for w, p in zip(widths, self.blocks_per_kv_block)]
        self.input_block_tables = [torch.zeros_like(t) for t in self.block_tables]
        self.num_blocks = np.zeros((len(widths), max_num_reqs), dtype=np.int64)

    def append_block_ids(self, req_index, new_block_ids, overwrite):
        for i, table in enumerate(self.block_tables):
            start = 0 if overwrite else int(self.num_blocks[i, req_index])
            bpk = self.blocks_per_kv_block[i]
            ids = [b * bpk + k for b in new_block_ids[i] for k in range(bpk)]
            end = start + len(ids)
            if end > table.shape[1]:
                raise RuntimeError(f"group {i} row capacity ({end} > {table.shape[1]})")
            if ids:
                table[req_index, start:end] = torch.tensor(ids, dtype=torch.int32)
            self.num_blocks[i, req_index] = end

    def get_dummy_block_tables(self, num_reqs):
        return tuple(t[:num_reqs].zero_() for t in self.input_block_tables)


def set_dummy_context(input_batch, block_tables, context_len, num_kv_blocks, max_model_len, input_block_tables=None):
    """vLLM 0.30 input_batch.set_dummy_context's block-table part: a pool-wide arange in every group."""
    if input_block_tables is None:
        input_block_tables = block_tables.input_block_tables
    num_reqs = input_batch.num_reqs
    seq_len = min(context_len, max_model_len - 1) + 1
    for table, block_size, bpk in zip(input_block_tables, block_tables.kernel_block_sizes,
                                      block_tables.blocks_per_kv_block):
        n = min(cdiv(seq_len, block_size), table.shape[1])
        ids = torch.arange(num_reqs * n, dtype=table.dtype) % (num_kv_blocks * bpk)
        table[:num_reqs, :n] = ids.view(num_reqs, n)


class GPUModelRunner:
    """The V2 runner's request and dummy-run paths around the block tables. kernels() reads every bound cache at the
    table entries a step hands it (index_select: an id past the tensor raises IndexError, the CPU face of the GPU's
    illegal memory access)."""

    def __init__(self, layers, max_num_reqs=128, num_spec=1, kernel_block_sizes=None):
        self.vllm_config = types.SimpleNamespace(num_speculative_tokens=num_spec, is_mm_encoder_only=False,
                                                 num_lookahead_tokens=num_spec)
        self.compilation_config = types.SimpleNamespace(static_forward_context=layers)
        self.max_num_reqs, self.kernel_block_sizes = max_num_reqs, kernel_block_sizes
        self.req_index, self.free_index = {}, list(range(max_num_reqs - 1, -1, -1))
        self.kernel_steps = 0
        # what vLLM's warm-up reads
        self.num_speculative_steps, self.decode_query_len = num_spec, 1 + num_spec
        self.is_pooling_model = self.is_encoder_decoder = False
        self.is_last_pp_rank = True
        self.model_state = types.SimpleNamespace()
        self.max_model_len = MAX_LEN
        self.scheduler_config = types.SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=2048)
        self.kv_block_zeroer = None
        self.kv_connector = types.SimpleNamespace(set_disabled=lambda flag: None)
        self.model_config = types.SimpleNamespace(get_vocab_size=lambda: 64)
        self.adaptive_verification = self.rejection_sampler = None

    def initialize_kv_cache(self, kv_cache_config, is_profiling=False):
        self.kv_cache_config = kv_cache_config
        specs = [g.kv_cache_spec for g in kv_cache_config.kv_cache_groups]
        widths = [cdiv(MAX_LEN, s.block_size) if isinstance(s, FullAttentionSpec) else
                  1 + s.num_speculative_blocks if isinstance(s, MambaSpec) else 1 for s in specs]
        sizes = [s.block_size for s in specs]
        self.block_tables = BlockTables(sizes, self.kernel_block_sizes or sizes, self.max_num_reqs, widths)
        n = kv_cache_config.num_blocks
        for g in kv_cache_config.kv_cache_groups:
            for name in g.layer_names:
                ring = isinstance(g.kv_cache_spec, CircularBufferSpec)
                raw = torch.zeros(n, 1, 8, 4, dtype=torch.bfloat16) if ring else torch.zeros(n, 1, 1, 16, dtype=torch.int8)
                self.compilation_config.static_forward_context[name].bind_kv_cache(raw)

    def add_requests(self, scheduler_output):
        for r in scheduler_output.scheduled_new_reqs:
            if r.req_id not in self.req_index:
                self.req_index[r.req_id] = self.free_index.pop()
            self.block_tables.append_block_ids(self.req_index[r.req_id], r.block_ids, overwrite=True)

    def update_requests(self, scheduler_output):
        reqs = scheduler_output.scheduled_cached_reqs
        for rid, new in zip(reqs.req_ids, reqs.new_block_ids):
            if new is not None:
                self.block_tables.append_block_ids(self.req_index[rid], new, overwrite=False)

    def prepare_dummy_attn(self, input_batch, valid_state_slots=False):  # as vLLM 0.30
        tables = self.block_tables.get_dummy_block_tables(input_batch.num_reqs)
        if valid_state_slots:
            for t in tables:
                t[:, 0] = torch.arange(1, input_batch.num_reqs + 1, dtype=t.dtype)
        return tables, None

    def execute_model(self, so, dummy_run=False, valid_dummy_state_slots=False, context_len=0):
        if dummy_run:
            batch = types.SimpleNamespace(num_reqs=len(so.num_scheduled_tokens))
            tables, _ = self.prepare_dummy_attn(batch, valid_dummy_state_slots)
            if context_len:
                MR.set_dummy_context(batch, self.block_tables, context_len, self.kv_cache_config.num_blocks,
                                     self.max_model_len, input_block_tables=tables)
            return self.kernels(tables)
        for rid in so.finished_req_ids:
            if rid in self.req_index:
                self.free_index.append(self.req_index.pop(rid))
        self.add_requests(so)
        self.update_requests(so)
        if so.total_num_scheduled_tokens:
            idx = [self.req_index[r] for r in so.num_scheduled_tokens]
            self.kernels([t[idx] for t in self.block_tables.block_tables], idx)

    def kernels(self, tables, idx=None):
        ctx = self.compilation_config.static_forward_context
        for gid, g in enumerate(self.kv_cache_config.kv_cache_groups):
            for r, row in enumerate(tables[gid]):
                n = int(self.block_tables.num_blocks[gid, idx[r]]) if idx is not None else row.shape[0]
                for name in g.layer_names:
                    for t in ss._layer_tensors(ctx[name]):
                        t.index_select(0, row[:n].long())
        self.kernel_steps += 1


class NewRequestData(types.SimpleNamespace):
    @classmethod
    def from_request(cls, request, block_ids, prefill_token_ids=None):
        return cls(req_id=request.request_id, prompt_token_ids=request.prompt_token_ids, block_ids=block_ids,
                   num_computed_tokens=0, prefill_token_ids=prefill_token_ids)


class CachedRequestData(types.SimpleNamespace):
    @classmethod
    def make_empty(cls):
        return cls(req_ids=[], num_computed_tokens=[], num_output_tokens=[], new_block_ids=[])


class SchedulerOutput(types.SimpleNamespace):
    @classmethod
    def make_empty(cls):
        return cls(scheduled_new_reqs=[], scheduled_cached_reqs=CachedRequestData.make_empty(),
                   num_scheduled_tokens={}, total_num_scheduled_tokens=0, scheduled_spec_decode_tokens={},
                   finished_req_ids=set(), num_common_prefix_blocks=[])


class Request:
    def __init__(self, request_id, prompt_token_ids, sampling_params=None, pooling_params=None, **kwargs):
        self.request_id, self.prompt_token_ids = request_id, prompt_token_ids


class SamplingParams(types.SimpleNamespace):
    @classmethod
    def for_sampler_warmup(cls):
        return cls(temperature=0.7)


MR = None
VLLM030 = Path(os.environ.get("VLLM030_SRC", "D:/codex-work/vllm030-src"))


def setup_worker():
    global MR
    if MR is not None:
        return
    stub_mod("vllm.models.qwen4_exp.common.qsa_cache", QSAKeyStateCache=QSAKeyStateCache)
    stub_mod("vllm.models.qwen4_exp.nvidia.ple_layer", Qwen4ExpPLELayer=Qwen4ExpPLELayer)
    stub_mod("vllm.v1.worker.utils", KVBlockZeroer=KVBlockZeroer)
    stub_mod("vllm.v1.worker.gpu.block_table", BlockTables=BlockTables)
    stub_mod("vllm.v1.worker.gpu.input_batch", set_dummy_context=set_dummy_context)
    MR = stub_mod("vllm.v1.worker.gpu.model_runner", GPUModelRunner=GPUModelRunner, set_dummy_context=set_dummy_context)
    assert ss.install_worker() == "on" and ss.install_worker() == "on", "install once, then a no-op"


def load_vllm_warmup():
    """vLLM 0.30's own gpu/warmup.py (VLLM030_SRC), its imports stubbed; None when the source tree is absent."""
    src = VLLM030 / "src/vllm/v1/worker/gpu/warmup.py"
    if not src.exists():
        return None
    setup_worker()  # its GPUModelRunner import
    stub_mod("vllm.logger", init_logger=logging.getLogger)
    stub_mod("vllm.multimodal.inputs", MultiModalFeatureSpec=types.SimpleNamespace, PlaceholderRange=types.SimpleNamespace)
    stub_mod("vllm.utils.math_utils", cdiv=cdiv)
    stub_mod("vllm.v1.core.sched.output", CachedRequestData=CachedRequestData, GrammarOutput=types.SimpleNamespace,
             NewRequestData=NewRequestData, SchedulerOutput=SchedulerOutput)
    stub_mod("vllm.v1.request", Request=Request)
    sys.modules["vllm"].SamplingParams, sys.modules["vllm"].PoolingParams = SamplingParams, types.SimpleNamespace
    spec = importlib.util.spec_from_file_location("vllm030_gpu_warmup", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PLE_GID, RING_GID = 7, 8


def fn_specs():
    ring = CircularBufferSpec()
    ring.block_size = 8  # QSA ring capacity: compress ratio 4 + 1 MTP row, rounded up to whole groups
    return [FullAttentionSpec(1248)] + [MambaSpec("MambaAttentionBackendEnum.GDN_ATTN") for _ in range(6)] + [
        MambaSpec("MambaAttentionBackendEnum.SHORT_CONV"), ring]


def fn_world(lanes=96, num_blocks=1775, max_num_reqs=128, ring_layer=QSAKeyStateCache, kernel_block_sizes=None):
    """One FN engine's groups: attention, 6 GDN groups (2 columns under MTP-1), PLE (2 columns), the indexer ring
    (the MTP drafter's ring layer too), initialized through the patched initialize_kv_cache."""
    setup_worker()
    ss._STATE.update(lanes=lanes)
    names = [["l3.attn", "l7.attn"]] + [[f"l{i}.gdn"] for i in range(6)] + [["l0.ple"]] + [
        ["l3.raw_key_cache", "l7.raw_key_cache", "mtp.raw_key_cache"]]
    layers = {n: Qwen4ExpPLELayer() if n == "l0.ple" else ring_layer() if "raw_key" in n else PoolLayer()
              for ns in names for n in ns}
    groups = [types.SimpleNamespace(kv_cache_spec=s, layer_names=ns, host_resident=False)
              for s, ns in zip(fn_specs(), names)]
    runner = GPUModelRunner(layers, max_num_reqs, kernel_block_sizes=kernel_block_sizes)
    runner.initialize_kv_cache(types.SimpleNamespace(kv_cache_groups=groups, num_blocks=num_blocks))
    return runner


def test_clamp_ids():
    ids = ([5, 6], [300], [7, 8])
    assert ss._clamp_ids(ids, {0: 193, 1: 97}) == ([5, 6], [0], [7, 8])
    assert ss._clamp_ids(ids, {0: 193, 2: 97}) is ids, "nothing past the slots: the same object back"
    assert ss._clamp_ids([[1], [96]], {1: 97}) == [[1], [96]]
    assert ss._clamp_ids(([], [97, 3]), {0: 5, 1: 97}) == ([], [0, 3])
    t = torch.tensor([[1, 96, 97, 500]], dtype=torch.int32)
    ss._clamp_tables((torch.zeros(1, 4, dtype=torch.int32), t), {1: 97})
    assert t.tolist() == [[1, 96, 0, 0]]
    ring = CircularBufferSpec()
    assert ss._is_private_spec(UniformTypeKVCacheSpecs({"l3.raw_key_cache": ring})) == "ring"
    assert ss._is_private_spec(UniformTypeKVCacheSpecs({"l3.attn": FullAttentionSpec()})) is None
    print("clamp helpers ok")


def test_external_blocks_take_slots():
    ss._STATE.update(lanes=3)
    ring = BaseMgr(CircularBufferSpec())
    ss._make_private(ring, "ring", 1)
    ring.req_to_blocks["x"] = []
    ring.allocate_external_computed_blocks("x", 0, 4096)  # a KV connector's external tokens: a slot, not a pool block
    got = [b.block_id for b in ring.req_to_blocks["x"]]
    assert len(got) == 1 and 0 < got[0] < ss.num_slots("ring", 1)
    print("external computed blocks take slots ok")


def test_vllm_warmup():
    wu = load_vllm_warmup()
    if wu is None:
        print(f"vLLM 0.30 warmup.py not under {VLLM030} (VLLM030_SRC): warm-up test SKIPPED")
        return
    sync = torch.accelerator.synchronize
    torch.accelerator.synchronize = lambda *a, **k: None
    try:
        old = fn_world()  # the 28-Oct plugin: private tensors, but no clamp
        del old.block_tables._arc2_private
        try:
            wu.warmup_kernels(old, old.execute_model, lambda grammar: None)
        except IndexError as exc:
            print(f"  without the clamp vLLM's warm-up indexes past the private tensors: {exc}")
        else:
            raise AssertionError("expected the old warm-up ids to run past the private tensors")
        runner = fn_world()
        before = ss._CLAMP["ids"]
        wu.warmup_kernels(runner, runner.execute_model, lambda grammar: None)
        clamped = ss._CLAMP["ids"] - before
        assert clamped > 0 and runner.kernel_steps >= 5 and not runner.req_index, (clamped, runner.kernel_steps)
        assert wu.run_mixed_prefill_decode_warmup(runner, runner.execute_model, lambda grammar: None, 64)
        assert ss._CLAMP["unexpected"] == 0 and not runner.req_index
        tables = runner.block_tables.block_tables
        assert int(tables[PLE_GID].max()) < 193 and int(tables[RING_GID].max()) < 97
        assert int(tables[0].max()) > 97, "pool groups keep their warm-up ids"
        print(f"vLLM warm-up (prefill, 5 decode shapes, mixed step) ok: {clamped} private ids -> null slot 0, "
              f"{runner.kernel_steps} kernel steps")
    finally:
        torch.accelerator.synchronize = sync


def test_dummy_runs():
    so = SchedulerOutput.make_empty()
    so.num_scheduled_tokens = {f"_dummy_req_{i}": 1 for i in range(120)}
    old = fn_world()
    del old.block_tables._arc2_private
    try:
        old.execute_model(so, dummy_run=True, valid_dummy_state_slots=True)
    except IndexError:
        pass
    else:
        raise AssertionError("expected 1..120 to run past the 97-slot ring")
    runner = fn_world()
    runner.execute_model(so, dummy_run=True, valid_dummy_state_slots=True)  # 1..num_reqs in column 0
    ring, ple, gdn = (runner.block_tables.input_block_tables[g] for g in (RING_GID, PLE_GID, 1))
    assert int(ring[:96, 0].max()) == 96 and int(ring[96:120, 0].abs().sum()) == 0
    assert int(ple[:120, 0].max()) == 120 and int(gdn[:120, 0].max()) == 120, "in range / pool groups untouched"
    runner.execute_model(so, dummy_run=True, context_len=4096)  # adaptive-verification profiling: a pool arange
    assert int(ring[:120].max()) < 97 and int(ple[:120].max()) < 193
    assert int(runner.block_tables.input_block_tables[0][:120].max()) > 193
    so.num_scheduled_tokens = {f"_dummy_req_{i}": 2 for i in range(32)}
    runner.execute_model(so, dummy_run=True)  # capture / profile shape: zeroed tables, the null slot
    assert int(ring[:32].abs().sum()) == 0
    print("dummy runs (valid_dummy_state_slots, set_dummy_context, zeroed tables) ok")


def test_real_requests_unchanged():
    runner = fn_world()
    ctx = runner.compilation_config.static_forward_context
    private = [t for n in ("l0.ple", "l3.raw_key_cache", "l7.raw_key_cache", "mtp.raw_key_cache")
               for t in ss._layer_tensors(ctx[n])]
    for t in private:
        t.fill_(1)  # warm-up leftovers in every slot
    ple, ring = BaseMgr(fn_specs()[PLE_GID]), BaseMgr(fn_specs()[RING_GID])
    ss._make_private(ple, "ple", 1)
    ss._make_private(ring, "ring", 1)
    before, sent = ss._CLAMP["ids"], {}
    for i in range(96):  # every slot, up to S - 1 (192 and 96)
        rid = f"cmpl-{i}"
        for m in (ple, ring):
            m.req_to_blocks[rid] = []
            assert m.get_num_blocks_to_allocate(rid, 100) == 0
            m.allocate_new_blocks(rid, 100)
        ids = ([1000 + i],) + tuple([200 + 2 * i, 201 + 2 * i] for _ in range(6)) + (
            [b.block_id for b in ple.req_to_blocks[rid]], [b.block_id for b in ring.req_to_blocks[rid]])
        so = SchedulerOutput.make_empty()
        so.scheduled_new_reqs = [NewRequestData(req_id=rid, block_ids=ids, num_computed_tokens=0)]
        so.num_scheduled_tokens, so.total_num_scheduled_tokens = {rid: 7}, 7
        runner.execute_model(so)
        sent[rid] = ids
    assert ss._CLAMP["ids"] == before and ss._CLAMP["unexpected"] == 0, "slot-manager ids pass unchanged"
    for rid, ids in sent.items():
        idx = runner.req_index[rid]
        for gid, want in enumerate(ids):
            assert runner.block_tables.block_tables[gid][idx, :len(want)].tolist() == list(want), (rid, gid)
    top = [sent[r][PLE_GID] for r in sent] + [sent[r][RING_GID] for r in sent]
    assert max(max(x) for x in top) in (192, 96) and {b for x in top for b in x} >= {192, 96}
    for t in private:
        assert int(t[0].float().abs().sum()) > 0 and int(t[1:].float().abs().sum()) == 0, "every handed slot zeroed"
    print("real requests: slot ids up to S - 1 reach the tables unchanged, fresh slots zeroed ok")


def test_layer_check():
    for kwargs, want in (({"ring_layer": PoolLayer}, "mtp.raw_key_cache"),
                         ({"kernel_block_sizes": [1248] + [98304] * 7 + [4]}, "kernel blocks per KV block")):
        try:
            fn_world(**kwargs)
        except RuntimeError as exc:
            assert want in str(exc), exc
        else:
            raise AssertionError(f"initialize_kv_cache should refuse {kwargs}")
    z = KVBlockZeroer("cpu", iter([types.SimpleNamespace(kv_cache_spec=s) for s in fn_specs()]))
    assert [type(g.kv_cache_spec).__name__ for g in z.groups] == ["FullAttentionSpec"] + ["MambaSpec"] * 6
    print("initialize_kv_cache layer check and zeroer filter ok")


def test_capacity_report():
    ss._STATE.update(lanes=96)
    assert ss.install_report() == "on" and ss.install_report() == "on"
    kcu = sys.modules["vllm.v1.core.kv_cache_utils"]
    groups = [types.SimpleNamespace(kv_cache_spec=s, host_resident=False) for s in fn_specs()]
    for nb in (1774, 1775):  # the two engines of the 28-Oct block-1248 box (1,855,226 / 1,856,272 tokens)
        cfg = types.SimpleNamespace(kv_cache_groups=groups, num_blocks=nb)
        old, new = stock_concurrency(None, cfg), kcu.get_max_concurrency_for_kv_cache_config(None, cfg)
        assert abs(old - nb / 94) < 1e-12 and abs(new - nb / 91) < 1e-12, (old, new)
        print(f"  {nb} blocks: {int(old * MAX_LEN):,} tokens {old:.2f}x -> {int(new * MAX_LEN):,} tokens {new:.2f}x "
              f"(+{int(new * MAX_LEN) - int(old * MAX_LEN):,})")
    assert int(1775 / 94 * MAX_LEN) == 1_856_272
    plain = types.SimpleNamespace(kv_cache_groups=groups[:7], num_blocks=1775)
    assert kcu.get_max_concurrency_for_kv_cache_config(None, plain) == stock_concurrency(None, plain)
    ss._STATE.update(lanes=10)
    assert kcu.get_max_concurrency_for_kv_cache_config(None, types.SimpleNamespace(
        kv_cache_groups=groups, num_blocks=1775)) == 10.0, "the slots cap the concurrency"
    ss._STATE.update(lanes=96)
    print("capacity report ok")


def real_source(rel: str, cls: str, method: str | None = None) -> str:
    """One class (or one of its methods) from the vLLM 0.30 source tree, decorators included."""
    import ast
    import textwrap

    text = (VLLM030 / "src/vllm" / rel).read_text(encoding="utf-8")
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == cls)
    if method:
        node = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == method)
    lines = text.splitlines()
    start = min([d.lineno for d in node.decorator_list] + [node.lineno]) - 1
    return textwrap.dedent("\n".join(lines[start:node.end_lineno]))


def test_real_block_classes():
    """vLLM 0.30's own KVCacheBlock (slots dataclass: box 1 died setting _arc2_slot_mgr on one) and
    BlockPool.free_blocks (it routes a block whose pool is another object to that object), exec'd from the source."""
    if not (VLLM030 / "src/vllm/v1/core/block_pool.py").exists():
        print(f"real block classes: SKIPPED (no vLLM 0.30 source under {VLLM030})")
        return
    from typing import Any

    ns = {"dataclass": dataclass, "field": field, "BlockHashWithGroupId": Any, "BlockPool": Any, "Any": Any}
    exec(compile("from __future__ import annotations\n" + real_source("v1/core/kv_cache_utils.py", "KVCacheBlock"),
                 "kv_cache_utils.KVCacheBlock", "exec"), ns)
    Real = ns["KVCacheBlock"]
    try:
        Real(3)._arc2_slot_mgr = None
    except AttributeError:
        pass
    else:
        raise AssertionError("vLLM 0.30's KVCacheBlock should be a slots dataclass")
    fns = {"Iterable": Any, "KVCacheBlock": Real}
    exec(compile("from __future__ import annotations\n" + real_source("v1/core/block_pool.py", "BlockPool",
                                                                      "free_blocks"), "BlockPool.free_blocks", "exec"),
         fns)
    queue = []
    pool = types.SimpleNamespace(enable_caching=False, free_block_queue=types.SimpleNamespace(
        prepend_n=queue.extend, append_n=queue.extend))
    kcu = sys.modules["vllm.v1.core.kv_cache_utils"]
    stub_cls, kcu.KVCacheBlock = kcu.KVCacheBlock, Real
    ss._STATE.pop("slot_block", None)
    try:
        ss._STATE.update(lanes=3)
        ring = BaseMgr(CircularBufferSpec())
        ss._make_private(ring, "ring", 1)
        ring.req_to_blocks["r"] = []
        (slot,) = ring.allocate_new_blocks("r", 10)
        assert isinstance(slot, Real) and slot.block_id == 1 and slot._arc2_slot_mgr is ring
        assert slot.pool is ring._arc2_pool and 1 not in ring._arc2_free
        pool_block = Real(17, ref_cnt=1, pool=pool)
        fns["free_blocks"](pool, reversed([pool_block, slot]))  # a stray pool free path, e.g. a deferred free
        assert [b.block_id for b in queue] == [17], "the slot never enters the pool's free queue"
        assert ring._arc2_free[-1] == 1, "the slot is back with its manager"
        ring.arc2_release([slot])
        assert ring._arc2_free.count(1) == 1, "a second release does not hand the slot out twice"
        ring.req_to_blocks["r2"] = []
        ring.allocate_new_blocks("r2", 10)
        freed = []
        s = types.SimpleNamespace(kv_cache_manager=types.SimpleNamespace(
            block_pool=types.SimpleNamespace(free_blocks=lambda bl: freed.extend(b.block_id for b in bl))))
        stash = [Real(500, pool=pool), ring.arc2_take()]
        before = len(ring._arc2_free)
        kr._free(s, stash)  # kv_roll hands a stash back by _arc2_slot_mgr (pool blocks to the pool)
        assert freed == [500] and len(ring._arc2_free) == before + 1
    finally:
        kcu.KVCacheBlock = stub_cls
        ss._STATE.pop("slot_block", None)
    print("real KVCacheBlock + BlockPool.free_blocks: slot blocks carry their manager, route back to it")


if __name__ == "__main__":
    test_private_managers()
    test_worker_tensors()
    test_roll_snapshot_with_private()
    test_clamp_ids()
    test_external_blocks_take_slots()
    test_vllm_warmup()
    test_dummy_runs()
    test_real_requests_unchanged()
    test_layer_check()
    test_capacity_report()
    test_real_block_classes()
    print("STATE SLOTS STUB CHECK OK")
