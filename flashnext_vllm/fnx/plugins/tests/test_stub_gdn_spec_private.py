"""CPU checks of gdn_spec_private.py without vLLM or Triton: the GDN group managers (one pool block + one private slot
per request, on a copy of vLLM 0.30's none-mode MambaManager logic and a strict block pool), the spec patch and the
capacity math it changes, the buffer layout and memory accounting, the bind / lookup of private buffers, the kernel
launch arguments and the bitwise check plumbing (fake kernels with the kernels' addressing), the kernel copies against
gdn_replay's, and install() with its guards on stubbed vLLM classes.
Run: PYTHONPATH=<cpu torch> python test_stub_gdn_spec_private.py"""
from __future__ import annotations

import inspect
import difflib
import os
import sys
import types
from math import prod
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def cdiv(a, b):
    return -(-a // b)


def stub(name, **attrs):
    mod = sys.modules.get(name) or types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


# --- vLLM 0.30 pieces (copied logic, none mode) ---------------------------------------------------------------
class MambaSpec:  # kv_cache_interface.MambaSpec: page size and the per-request page counts
    def __init__(self, mamba_type, page, num_speculative_blocks=1, block_size=98304, mode="none"):
        self.mamba_type, self.page, self.num_speculative_blocks = mamba_type, page, num_speculative_blocks
        self.block_size, self.mamba_cache_mode = block_size, mode

    @property
    def page_size_bytes(self):
        return self.page

    def max_memory_usage_bytes(self, vllm_config):
        if vllm_config.cache_config.mamba_cache_mode == "align":
            return self.page_size_bytes * (2 + self.num_speculative_blocks)
        return self.page_size_bytes * (1 + self.num_speculative_blocks)

    def max_num_blocks_per_req(self, vllm_config, max_len):
        if vllm_config.cache_config.mamba_cache_mode == "align":
            return cdiv(max_len, self.block_size) + self.num_speculative_blocks
        return cdiv(self.max_memory_usage_bytes(vllm_config), self.page_size_bytes)


class AttnSpec:
    def __init__(self, page, block_size):
        self.page_size_bytes, self.block_size = page, block_size

    def max_memory_usage_bytes(self, vllm_config):
        return cdiv(vllm_config.model_config.max_model_len, self.block_size) * self.page_size_bytes


class KVCacheBlock:  # kv_cache_utils.KVCacheBlock is @dataclass(slots=True): no extra attributes; `pool` is kw-only
    __slots__ = ("block_id", "ref_cnt", "pool")

    def __init__(self, block_id, ref_cnt=0, *, pool=None):
        self.block_id, self.ref_cnt, self.pool = block_id, ref_cnt, pool


class BlockPool:  # strict: a private slot must never come back here
    def __init__(self, n):
        self.num_gpu_blocks = n
        self.null_block = KVCacheBlock(0, pool=self)
        self.free = [KVCacheBlock(i, pool=self) for i in range(n - 1, 0, -1)]

    def get_num_free_blocks(self):
        return len(self.free)

    def get_new_blocks(self, n):
        assert n <= len(self.free), "pool overdrawn"
        return [self.free.pop() for _ in range(n)]

    def free_blocks(self, blocks):  # block_pool.BlockPool.free_blocks: a block of another pool goes to that pool
        other = {}
        for b in blocks:
            if b.pool is not None and b.pool is not self:
                other.setdefault(b.pool, []).append(b)
                continue
            assert b.pool is self and b.block_id != 0, "a foreign block freed into the pool"
            self.free.append(b)
        for pool, bl in other.items():
            pool.free_blocks(bl)


class MambaManager:  # single_type_kv_cache_manager.SingleTypeKVCacheManager + MambaManager, none mode, no caching
    def __init__(self, spec, pool):
        self.kv_cache_spec, self.block_pool, self.block_size = spec, pool, spec.block_size
        self.mamba_cache_mode, self.num_speculative_blocks = spec.mamba_cache_mode, spec.num_speculative_blocks
        self.req_to_blocks, self.num_cached_block, self.cached_blocks_this_step = {}, {}, set()
        self._null_block = pool.null_block

    def get_num_skipped_tokens(self, n):
        return n - 1

    def _base_num(self, request_id, num_tokens, new_computed_blocks, total_computed_tokens):
        num_required_blocks = cdiv(num_tokens, self.block_size)
        num_req_blocks = len(self.req_to_blocks.get(request_id, ()))
        if request_id in self.num_cached_block:
            return max(num_required_blocks - num_req_blocks, 0)
        num_skipped_blocks = self.get_num_skipped_tokens(total_computed_tokens) // self.block_size
        num_local = len(new_computed_blocks) + num_req_blocks
        return max(num_required_blocks - max(num_skipped_blocks, num_local), 0)

    def get_num_blocks_to_allocate(self, request_id, num_tokens, new_computed_blocks, total_computed_tokens,
                                   num_local_computed_tokens, num_tokens_main_model, apply_admission_cap=False):
        if new_computed_blocks and new_computed_blocks[-1].block_hash in self.cached_blocks_this_step:
            return self.block_pool.num_gpu_blocks + 1
        if self.num_speculative_blocks > 0:
            num_tokens += self.kv_cache_spec.block_size * self.num_speculative_blocks
        return self._base_num(request_id, num_tokens, new_computed_blocks, total_computed_tokens)

    def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
        if self.num_speculative_blocks > 0:
            num_tokens += self.block_size * self.num_speculative_blocks
        req_blocks = self.req_to_blocks.setdefault(request_id, [])
        num_new = cdiv(num_tokens, self.block_size) - len(req_blocks)
        if num_new <= 0:
            return []
        new = self.block_pool.get_new_blocks(num_new)
        req_blocks.extend(new)
        return new

    def remove_skipped_blocks(self, request_id, processed, num_prompt_tokens=None):
        skipped = self.get_num_skipped_tokens(processed)
        if skipped <= 0:
            return
        blocks = self.req_to_blocks[request_id]
        last = min(skipped // self.block_size, len(blocks))
        freed = []
        for i in range(last - 1, -1, -1):
            if blocks[i] is self._null_block:
                break
            freed.append(blocks[i])
            blocks[i] = self._null_block
        if freed:
            self.block_pool.free_blocks(freed)

    def pop_blocks_for_free(self, request_id):
        blocks = self.req_to_blocks.pop(request_id, [])
        self.num_cached_block.pop(request_id, None)
        return blocks

    def free(self, request_id):
        self.block_pool.free_blocks(reversed(self.pop_blocks_for_free(request_id)))


class AttnManager(MambaManager):
    def __init__(self, spec, pool):
        super().__init__(MambaSpec("ATTN", spec.page_size_bytes, 0, spec.block_size), pool)

    def get_num_skipped_tokens(self, n):
        return 0


def allocate_slots(mgrs, pool, rid, num_tokens, computed=0):
    """kv_cache_manager.allocate_slots without caching: skip, count over groups, check, allocate."""
    for m in mgrs:
        m.remove_skipped_blocks(rid, computed)
    need = sum(m.get_num_blocks_to_allocate(rid, num_tokens, [], computed, computed, num_tokens) for m in mgrs)
    if need > pool.get_num_free_blocks():
        return None
    return [m.allocate_new_blocks(rid, num_tokens, num_tokens) for m in mgrs]


# --- fake Triton / torch-only vLLM modules ------------------------------------------------------------------
triton = types.SimpleNamespace(jit=lambda f: f, cdiv=cdiv, next_power_of_2=lambda n: 1 << (n - 1).bit_length())
for pkg in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched", "vllm.v1.worker", "vllm.v1.worker.gpu",
            "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.mamba",
            "vllm.model_executor.layers.mamba.gdn", "vllm.v1.attention", "vllm.v1.attention.backends"):
    stub(pkg)
stub("vllm.triton_utils", triton=triton, tl=types.SimpleNamespace())
stub("vllm.v1.kv_cache_interface", MambaSpec=MambaSpec)
stub("vllm.v1.core.kv_cache_utils", KVCacheBlock=KVCacheBlock)

HV, V, K, B = 2, 128, 128, 8
CONV = (8, 5)  # conv state elements per block (shape), bf16


class MambaBase:  # abstract.MambaBase.bind_kv_cache
    def bind_kv_cache(self, kv_cache):
        pages = kv_cache.squeeze(dim=(1, 2))
        states, offset = [], 0
        for shape, dtype in zip(self.get_state_shape(), self.get_state_dtype()):
            nbytes = prod(shape) * torch.empty(0, dtype=dtype).element_size()
            states.append(pages[:, offset:offset + nbytes].view(dtype).view(-1, *shape))
            offset += nbytes
        self.kv_cache = tuple(states)


class QwenGatedDeltaNetAttention(MambaBase):
    _arc2_gdn_replay = True

    def get_state_shape(self):
        return CONV, (HV, V, K)

    def get_state_dtype(self):
        return torch.bfloat16, torch.bfloat16


PAGE = (prod(CONV) + HV * V * K) * 2


def raw_pool(n):
    return torch.zeros(n, 1, 1, PAGE, dtype=torch.int8)


class Scheduler:
    def __init__(self, vllm_config, mgrs):
        self.vllm_config = vllm_config
        self.kv_cache_manager = types.SimpleNamespace(coordinator=types.SimpleNamespace(single_type_managers=mgrs))


class GPUModelRunner:
    def __init__(self, vllm_config, layers, groups):
        self.vllm_config = vllm_config
        self.compilation_config = types.SimpleNamespace(static_forward_context=layers)
        self.kv_cache_config = types.SimpleNamespace(kv_cache_groups=groups)
        self.added = []

    def initialize_kv_cache(self, kv_cache_config, is_profiling=False, kv_cache_allocation_context=None):
        raw = raw_pool(4 if is_profiling else 64)
        for layer in self.compilation_config.static_forward_context.values():
            layer.bind_kv_cache(raw)

    def add_requests(self, scheduler_output):
        self.added += [r.req_id for r in scheduler_output.scheduled_new_reqs]


class Worker:
    def __init__(self, vllm_config, runner):
        self.vllm_config, self.model_runner = vllm_config, runner

    def determine_available_memory(self):
        return 10 * 2**30


stub("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn", QwenGatedDeltaNetAttention=QwenGatedDeltaNetAttention)
stub("vllm.v1.core.sched.scheduler", Scheduler=Scheduler)
stub("vllm.v1.worker.gpu.model_runner", GPUModelRunner=GPUModelRunner)
stub("vllm.v1.worker.gpu_worker", Worker=Worker)

import arc2_fnx_plugins.gdn_replay as gr  # noqa: E402
import arc2_fnx_plugins.gdn_spec_private as sp  # noqa: E402

GDN = "MambaAttentionBackendEnum.GDN_ATTN"
PLE = "MambaAttentionBackendEnum.SHORT_CONV"


def cfg(lanes=32, mode="none", max_len=98304):
    return types.SimpleNamespace(scheduler_config=types.SimpleNamespace(max_num_seqs=lanes),
                                 cache_config=types.SimpleNamespace(mamba_cache_mode=mode),
                                 model_config=types.SimpleNamespace(max_model_len=max_len))


# --- tests ---------------------------------------------------------------------------------------------------
def test_managers():
    lanes = 32
    slots = sp.num_slots(cfg(lanes))
    assert slots == 35, slots
    for private in (False, True):
        pool = BlockPool(1782)
        attn = AttnManager(AttnSpec(4_960_000, 1248), pool)
        gdn = [MambaManager(MambaSpec(GDN, 4_960_000), pool) for _ in range(6)]
        ple = MambaManager(MambaSpec(PLE, 4_960_000), pool)
        if private:
            for m in gdn:
                sp.make_private(m, slots)
            assert all(type(m).__name__ == "GDNSpecPrivateMambaManager" for m in gdn)
        mgrs = [attn, *gdn, ple]
        for i in range(lanes):
            got = allocate_slots(mgrs, pool, f"r{i}", 3000)
            assert got is not None
            for m in gdn:
                ids = [b.block_id for b in m.req_to_blocks[f"r{i}"]]
                assert len(ids) == 2
                if private:  # [pool column 0, private slot column 1], in block-table order
                    assert m.req_to_blocks[f"r{i}"][1].pool is m._arc2_spec_pool
                    assert m.req_to_blocks[f"r{i}"][0].pool is pool
                    assert ids[1] == i + 1, ids
            # a running request's next steps (decode, near the window) need nothing more in the state groups
            for n in (3001, 3003, 98303):
                assert all(m.get_num_blocks_to_allocate(f"r{i}", n, [], n - 2, n - 2, n) == 0 for m in gdn + [ple])
                assert all(m.allocate_new_blocks(f"r{i}", n, n) == [] for m in gdn + [ple])
        used = 1781 - pool.get_num_free_blocks()
        per_lane_state = (used - lanes * 3) / lanes  # 3 attention blocks per lane at 3,000 tokens
        assert per_lane_state == (8 if private else 14), per_lane_state  # 6 GDN (+6 stock) + PLE 2
        if private:
            private_used = used
        else:
            stock_used = used
    assert stock_used - private_used == 6 * lanes == 192, (stock_used, private_used)
    # slots run out before the pool: the next request waits (no pool block taken), a free lets it in
    free_before = pool.get_num_free_blocks()
    for i in range(lanes, lanes + 2):  # lanes + 2 slots
        assert allocate_slots(mgrs, pool, f"r{i}", 100) is not None
    assert allocate_slots(mgrs, pool, "late", 100) is None
    assert gdn[0].get_num_blocks_to_allocate("late", 100, [], 0, 0, 100) == pool.num_gpu_blocks + 1
    assert pool.get_num_free_blocks() == free_before - 2 * (1 + 6 + 2)
    for m in mgrs:
        m.free("r5")
    assert pool.get_num_free_blocks() == free_before - 2 * 9 + 3 + 6 + 2  # r5's pool blocks back, its slots not
    got = allocate_slots(mgrs, pool, "late", 100)
    assert got is not None and gdn[3].req_to_blocks["late"][1].block_id == 6, "slot 6 (r5's) reused"
    # the scheduler's deferred free: pop_blocks_for_free now, block_pool.free_blocks after the in-flight step; the
    # slot stays taken until then and goes back to its SlotPool, the column-0 block to the pool
    m = gdn[0]
    m.remove_skipped_blocks("late", 98303)  # never frees a slot
    popped = m.pop_blocks_for_free("late")
    assert [b.pool for b in popped] == [pool, m._arc2_spec_pool] and 6 not in m._arc2_spec_pool.free
    n_free = pool.get_num_free_blocks()
    pool.free_blocks(reversed(popped))
    assert 6 in m._arc2_spec_pool.free and pool.get_num_free_blocks() == n_free + 1
    assert m.pop_blocks_for_free("late") == []
    print("managers ok: 6 GDN pool blocks per lane instead of 12 (192 at 32 lanes), slots gate admission")


VLLM_SRC = Path(os.environ.get("VLLM030_SRC", r"D:\codex-work\vllm030-src\src")) / "vllm"


def real_source(rel: str, cls: str, method: str | None = None) -> str:
    import ast
    import textwrap

    text = (VLLM_SRC / rel).read_text(encoding="utf-8")
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == cls)
    if method:
        node = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == method)
    lines = text.splitlines()
    start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno]) - 1
    return textwrap.dedent("\n".join(lines[start:node.end_lineno]))


def test_real_block_classes():
    """vLLM 0.30's own KVCacheBlock (a slots dataclass: the 29-Oct box crash was an attribute set on one) and
    BlockPool.free_blocks (its routing of other pools' blocks), exec'd from the source tree."""
    if not VLLM_SRC.exists():
        print("real block classes: skipped (no vLLM 0.30 source)")
        return
    from dataclasses import dataclass, field
    from typing import Any

    ns = {"dataclass": dataclass, "field": field, "BlockHashWithGroupId": Any, "BlockPool": Any, "Any": Any}
    exec(compile("from __future__ import annotations\n" + real_source("v1/core/kv_cache_utils.py", "KVCacheBlock"),
                 "kv_cache_utils.KVCacheBlock", "exec"), ns)
    Real = ns["KVCacheBlock"]
    try:
        Real(3)._arc2_gdn_spec = True
        raise AssertionError("expected a slots dataclass")
    except AttributeError:
        pass
    fns = {"Iterable": Any, "KVCacheBlock": Real}
    exec(compile("from __future__ import annotations\n" + real_source("v1/core/block_pool.py", "BlockPool",
                                                                      "free_blocks"), "BlockPool.free_blocks", "exec"),
         fns)
    queue = []
    pool = types.SimpleNamespace(enable_caching=False, free_block_queue=types.SimpleNamespace(
        prepend_n=queue.extend, append_n=queue.extend))
    stub_cls = sys.modules["vllm.v1.core.kv_cache_utils"].KVCacheBlock
    sys.modules["vllm.v1.core.kv_cache_utils"].KVCacheBlock = Real
    try:
        sp_pool = sp.SlotPool(4)
        slot = sp_pool.take()
        assert type(slot) is Real and slot.block_id == 1 and slot.pool is sp_pool and 1 not in sp_pool.free
        col0 = Real(17, ref_cnt=1, pool=pool)
        fns["free_blocks"](pool, reversed([col0, slot]))
        assert [b.block_id for b in queue] == [17] and slot.ref_cnt == 0, "the slot never reaches the pool queue"
        assert sp_pool.free[-1] == 1, "the slot is back in its SlotPool"
    finally:
        sys.modules["vllm.v1.core.kv_cache_utils"].KVCacheBlock = stub_cls
    print("real KVCacheBlock + BlockPool.free_blocks: slot blocks route back to their SlotPool")


def test_spec_and_capacity():
    sp.install_spec()
    sp.install_spec()  # idempotent
    page = 4_960_000
    gdn, ple = MambaSpec(GDN, page), MambaSpec(PLE, page)
    c = cfg()
    assert gdn.max_memory_usage_bytes(c) == page and gdn.max_num_blocks_per_req(c, 98304) == 2
    assert ple.max_memory_usage_bytes(c) == 2 * page and ple.max_num_blocks_per_req(c, 98304) == 2
    a = cfg(mode="align")
    assert gdn.max_memory_usage_bytes(a) == 3 * page, "align mode untouched"
    assert MambaSpec(GDN, page, num_speculative_blocks=2).max_memory_usage_bytes(c) == 3 * page, "MTP-2 untouched"

    # vLLM's get_max_concurrency_for_kv_cache_config on the r64 groups: attention (79 blocks at 98,304 / 1,248),
    # 6 GDN, PLE, ring (1)
    ring = types.SimpleNamespace(page_size_bytes=page, max_memory_usage_bytes=lambda vc: page)
    groups = [AttnSpec(page, 1248)] + [gdn] * 6 + [ple, ring]
    per_req = sum(cdiv(s.max_memory_usage_bytes(c), s.page_size_bytes) for s in groups)
    assert per_req == 79 + 6 + 2 + 1 == 88, per_req
    stock = 79 + 12 + 2 + 1
    bytes_per_slot = 36 * 24 * sp.buffer_width(8, 128, 128) * 2
    lost = cdiv(35 * bytes_per_slot, page)
    print(f"capacity at 98,304: stock {1782 / stock:.2f}x, private {(1782 - lost) / per_req:.2f}x "
          f"({lost} blocks for the buffers at 35 slots, {bytes_per_slot / 2**20:.2f} MiB per slot per GPU)")
    assert abs(1782 / stock - 18.96) < 0.01 and (1782 - lost) / per_req > 19.7


def test_layout():
    assert sp.buffer_elems(8, 128, 128) == 3152 and sp.buffer_width(8, 128, 128) == 3200
    lay = gr.layout(8, 128, 128)
    W = sp.buffer_width(8, 128, 128)
    # fp32 L and int32 counters stay 4-byte aligned in the compact layout (bf16 elements: even offsets)
    assert lay["OFF_L"] % 2 == 0 and lay["OFF_C"] % 2 == 0 and W % 2 == 0
    # every (slot, head) region [slot * HV * W + head * W, + 3152) is inside its own W
    n = sp.buffer_elems(8, 128, 128)
    assert n <= W and 24 * W * 2 == 153_600
    for b in (1, 4, 8, 12, 16):
        assert sp.buffer_elems(b, 128, 128) <= sp.buffer_width(b, 128, 128) <= 128 * 128
    layers = [QwenGatedDeltaNetAttention() for _ in range(3)]
    assert sp.private_bytes(layers, 35, 8) == 3 * 35 * HV * 3200 * 2
    print("layout ok: 3,152 elements per head -> 3,200 (6,400 B), 5.53 MB per slot for 36 x 24 heads")


def bind(layer, raw, slots):
    sp._STATE["bind_slots"] = slots
    layer.bind_kv_cache(raw)
    return sp.attach(layer)


def test_attach_lookup():
    sp._STATE.update(B=8)
    raw = raw_pool(6)
    l1, l2 = QwenGatedDeltaNetAttention(), QwenGatedDeltaNetAttention()
    b1, b2 = bind(l1, raw, 5), bind(l2, raw, 5)  # same pool tensor: the same data_ptr, distinct views
    assert l1.kv_cache[1].data_ptr() == l2.kv_cache[1].data_ptr()
    assert sp.buffer_for(l1.kv_cache[1]) is b1 and sp.buffer_for(l2.kv_cache[1]) is b2 and b1 is not b2
    assert b1.shape == (5, HV, 3200) and b1.dtype == torch.bfloat16 and int(b1.abs().sum()) == 0
    old = l1.kv_cache[1]
    del old
    l1.kv_cache = []  # clear_layer_kv_caches after profiling
    b3 = bind(l1, raw_pool(6), 7)
    assert sp.buffer_for(l1.kv_cache[1]) is b3 and b3.shape[0] == 7
    try:
        sp.buffer_for(torch.zeros(3, HV, V, K, dtype=torch.bfloat16))
        raise AssertionError("an unbound state must not fall back to pool addressing")
    except RuntimeError:
        pass
    print("attach / lookup ok")


class Launch:  # fake Triton launch: kernel[grid](*args, **kw) -> effect(grid, args, kw)
    def __init__(self, effect):
        self.effect, self.calls = effect, []

    def __getitem__(self, grid):
        return lambda *a, **kw: (self.calls.append((grid, a, kw)), self.effect(grid, a, kw))[1]


def region(h, buf, slot1, hv, n, priv):
    """The kernels' p_bf: buf + slot1 * stride_buf + hv * W if slot1 < num_priv, else h + slot1 * stride_state + ..."""
    if priv is not None and slot1 < priv:
        return buf[slot1, hv, :n]
    return h[slot1, hv].view(-1)[:n]


def fake_verify(private):
    def effect(grid, a, kw):
        if private:
            (A_log, a_, b_, dt, q, k, v, o, h, buf, cu, idx, acc, scale, ss, sb, npriv) = a
            assert ss == h.stride(0) and sb == buf.stride(0) and npriv == buf.shape[0] and kw["W"] == buf.stride(1)
        else:
            (A_log, a_, b_, dt, q, k, v, o, h, cu, idx, acc, scale, ss) = a
            buf, npriv = None, None
        n = sp.buffer_elems(kw["B"], kw["K"], kw["V"])
        assert grid == (kw["V"] // 32, (cu.shape[0] - 1) * kw["HV"])
        for i in range(cu.shape[0] - 1):
            s0, s1 = int(idx[i, 0]), int(idx[i, 1])
            if s0 <= 0 or s1 <= 0:
                continue
            for hv in range(kw["HV"]):
                r = region(h, buf, s1, hv, n, npriv)
                r += float(acc[i])  # buffer update
                h[s0, hv] *= 0.5  # checkpoint update
                h[s0, hv, 0, :8] += r[:8].float().to(h.dtype)
                o[0, int(cu[i]):int(cu[i + 1]), hv] = h[s0, hv, 0, :V] + r[:V]
    return effect


def fake_flush(private):
    def effect(grid, a, kw):
        if private:
            h, buf, s0s, s1s, accs, fresh, ss, sb, npriv = a
        else:
            h, s0s, s1s, accs, fresh, ss = a
            buf, npriv = None, None
        n = sp.buffer_elems(kw["B"], kw["K"], kw["V"])
        for i in range(s0s.shape[0]):
            s0, s1 = int(s0s[i]), int(s1s[i])
            if s0 <= 0 or s1 <= 0:
                continue
            for hv in range(kw["HV"]):
                r = region(h, buf, s1, hv, n, npriv)
                if not int(fresh[i]):
                    h[s0, hv] += r[:16].float().sum().to(h.dtype)
                r[-4:] = -1
    return effect


def test_launch_and_check():
    """The drop-ins pass gdn_replay's arguments plus (buf, its strides, S) and, under the check, compare against the
    pool-layout reference; the fake kernels apply the same effect through each kernel's own addressing."""
    sp._STATE.update(B=8, check=4)
    sp._CHECK.update(verify=0, flush=0, bad=0, skipped=0)
    stock = (gr.replay_verify_kernel, gr.replay_flush_kernel, sp.spec_verify_kernel, sp.spec_flush_kernel)
    gr.replay_verify_kernel, gr.replay_flush_kernel = Launch(fake_verify(False)), Launch(fake_flush(False))
    sp.spec_verify_kernel, sp.spec_flush_kernel = Launch(fake_verify(True)), Launch(fake_flush(True))
    sp._ORIG.update(verify=gr.replay_verify, flush=gr.replay_flush)
    try:
        layer = QwenGatedDeltaNetAttention()
        buf = bind(layer, raw_pool(40), 6)
        ssm = layer.kv_cache[1]
        g = torch.Generator().manual_seed(1)
        ssm.copy_(torch.randn(ssm.shape, generator=g).to(ssm.dtype))
        buf.copy_(torch.randn(buf.shape, generator=g).to(buf.dtype))
        N = 3
        idx = torch.tensor([[11, 2], [20, 5], [33, 1]], dtype=torch.int32)
        cu = torch.tensor([0, 2, 4, 6], dtype=torch.int32)
        acc = torch.tensor([1, 2, 1], dtype=torch.int32)
        q = torch.zeros(1, 2 * N, 1, K, dtype=torch.bfloat16)
        v = torch.zeros(1, 2 * N, HV, V, dtype=torch.bfloat16)
        pool_col1 = ssm[[2, 5, 1]].clone()  # pool pages with the private ids: must stay untouched
        o = sp.replay_verify(None, q, q, None, q, q, v, 1.0, ssm, cu, idx, acc, 8)
        assert o.shape == v.shape and sp._CHECK["verify"] == 1 and sp._CHECK["bad"] == 0, sp._CHECK
        assert torch.equal(ssm[[2, 5, 1]], pool_col1), "private ids must not touch pool pages"
        sp.replay_flush(ssm, idx[:, 0].contiguous(), idx[:, 1].contiguous(), acc, torch.tensor([0, 1, 0]), 8)
        assert sp._CHECK["flush"] == 1 and sp._CHECK["bad"] == 0, sp._CHECK
        sp.CHECK_ROWS = 2  # the check compares a call's first rows only (tokens [0, cu[2]))
        sp._STATE["check"] += 2
        sp.replay_verify(None, q, q, None, q, q, v, 1.0, ssm, cu, idx, acc, 8)
        sp.replay_flush(ssm, idx[:, 0].contiguous(), idx[:, 1].contiguous(), acc, torch.tensor([1, 0, 0]), 8)
        assert (sp._CHECK["verify"], sp._CHECK["flush"], sp._CHECK["bad"]) == (2, 2, 0), sp._CHECK
        sp.CHECK_ROWS = 8
        # a corrupted private address is caught by the bitwise compare
        ref = sp._ref_verify(None, q, q, None, q, q, v, 1.0, ssm, buf, cu, idx, acc, 8)
        o2 = sp.spec_verify(None, q, q, None, q, q, v, 1.0, ssm, buf, cu, idx, acc, 8)
        buf[5, 1, 3] += 1
        res = sp.compare_rows(ref, ssm, buf, 8, o2)
        assert res["o"] and res["ckpt"] and not res["buf"] and not res["ok"], res
        # warm-up: fake pool ids >= S use the pool page (as replay alone), no private index out of range
        before = sp._CHECK["skipped"]
        idx_w = torch.tensor([[7, 30], [8, 3], [9, 31]], dtype=torch.int32)
        page30 = ssm[30].clone()
        sp.replay_verify(None, q, q, None, q, q, v, 1.0, ssm, cu, idx_w, acc, 8)
        assert sp._CHECK["skipped"] == before + 1, "rows with pool ids are not checked"
        assert not torch.equal(ssm[30], page30), "pool id 30 wrote its own pool page"
        # the launch carried buf, its slot stride and S
        grid, args, kw = sp.spec_verify_kernel.calls[-1]
        assert args[9] is buf and args[15] == HV * 3200 and args[16] == 6 and kw["W"] == 3200
    finally:
        gr.replay_verify_kernel, gr.replay_flush_kernel, sp.spec_verify_kernel, sp.spec_flush_kernel = stock
        sp._STATE["check"] = 0
    print("launch args and bitwise check plumbing ok")


def test_kernel_copies():
    assert sp.kernel_hash() == sp.PINNED, (sp.kernel_hash(), sp.PINNED)
    allowed = {"    p_bf = h + slot1 * stride_state + i_hv * V * K"}
    for orig, mine in ((gr.replay_verify_kernel, sp.spec_verify_kernel), (gr.replay_flush_kernel, sp.spec_flush_kernel)):
        x, y = inspect.getsource(orig).splitlines(), inspect.getsource(mine).splitlines()
        body_x = x[x.index(next(l for l in x if l.rstrip().endswith("):") and "OFF_C" in l)) + 1:]
        body_y = y[y.index(next(l for l in y if l.rstrip().endswith("):") and "OFF_C" in l)) + 1:]
        removed = [l[1:] for l in difflib.unified_diff(body_x, body_y, lineterm="", n=0)
                   if l.startswith("-") and not l.startswith("---")]
        added = [l[1:].strip() for l in difflib.unified_diff(body_x, body_y, lineterm="", n=0)
                 if l.startswith("+") and not l.startswith("+++")]
        assert set(removed) == allowed, removed
        assert [a.split("#")[0].strip() for a in added] == [
            "if slot1 < num_priv:", "p_bf = buf + slot1 * stride_buf + i_hv * W", "else:",
            "p_bf = h + slot1 * stride_state + i_hv * V * K"], added
    print("kernel copies = gdn_replay's except the buffer address")


def test_install():
    env0 = dict(os.environ)
    try:
        for env, exc in (({}, ValueError), ({"ARC2_FNX_GDN_SPEC_PRIVATE": "1"}, ValueError),
                         ({"ARC2_FNX_GDN_SPEC_PRIVATE": "1", "ARC2_FNX_GDN_REPLAY": "8", "ARC2_FNX_ROLL": "1,0"},
                          ValueError),
                         ({"ARC2_FNX_GDN_SPEC_PRIVATE": "1", "ARC2_FNX_GDN_REPLAY": "8", "ARC2_FNX_GDN_STATE": "int8row"},
                          ValueError)):
            for key in ("ARC2_FNX_GDN_SPEC_PRIVATE", "ARC2_FNX_GDN_REPLAY", "ARC2_FNX_ROLL", "ARC2_FNX_GDN_STATE"):
                os.environ.pop(key, None)
            os.environ.update(env)
            try:
                sp.install()
                raise AssertionError(f"install accepted {env}")
            except exc:
                pass
        os.environ.pop("ARC2_FNX_ROLL", None)
        os.environ.pop("ARC2_FNX_GDN_STATE", None)
        os.environ.update(ARC2_FNX_GDN_SPEC_PRIVATE="1", ARC2_FNX_GDN_REPLAY="8", ARC2_FNX_GDN_SPEC_CHECK="0")
        pinned = sp.PINNED
        sp.PINNED = "0" * 16
        try:
            sp.install()
            raise AssertionError("a changed gdn_replay kernel must refuse")
        except RuntimeError:
            pass
        sp.PINNED = pinned
        sp._ORIG.clear()
        stock_v, stock_f = gr.replay_verify, gr.replay_flush
        sp.install()
        assert gr.replay_verify is sp.replay_verify and gr.replay_flush is sp.replay_flush
        assert sp._ORIG["verify"] is stock_v and sp._ORIG["flush"] is stock_f
        # scheduler: GDN groups converted, PLE and attention untouched
        pool = BlockPool(100)
        mgrs = [AttnManager(AttnSpec(1, 1248), pool), MambaManager(MambaSpec(GDN, 1), pool),
                MambaManager(MambaSpec(PLE, 1), pool)]
        Scheduler(cfg(4), mgrs)
        assert [type(m).__name__ for m in mgrs] == ["AttnManager", "GDNSpecPrivateMambaManager", "MambaManager"]
        assert mgrs[1]._arc2_spec_pool.free == [6, 5, 4, 3, 2, 1] and mgrs[1].num_speculative_blocks == 0
        try:
            Scheduler(cfg(4), [MambaManager(MambaSpec(GDN, 1, mode="align"), pool)])
            raise AssertionError("prefix caching (align) must refuse")
        except ValueError:
            pass
        # worker: profiling bind -> 1 slot (pool addressing), real bind -> S slots, memory subtracted
        layers = {f"model.layers.{i}.linear_attn": QwenGatedDeltaNetAttention() for i in range(3)}
        groups = [types.SimpleNamespace(kv_cache_spec=AttnSpec(1, 1248)),
                  types.SimpleNamespace(kv_cache_spec=types.SimpleNamespace(first_spec=MambaSpec(GDN, 1)))]
        runner = GPUModelRunner(cfg(4), layers, groups)
        runner.initialize_kv_cache(None, is_profiling=True)
        assert all(x._arc2_spec_buf.shape[0] == 1 for x in layers.values())
        runner.initialize_kv_cache(None)
        assert all(x._arc2_spec_buf.shape == (7, HV, 3200) for x in layers.values())
        worker = Worker(cfg(4), runner)
        assert worker.determine_available_memory() == 10 * 2**30 - 3 * 7 * HV * 3200 * 2
        ok = types.SimpleNamespace(req_id="a", block_ids=([1, 2], [9, 6]))
        warm = types.SimpleNamespace(req_id="_warmup_3_", block_ids=([1], [40, 41]))
        runner.add_requests(types.SimpleNamespace(scheduled_new_reqs=[ok, warm]))
        assert runner.added == ["a", "_warmup_3_"]
        bad = types.SimpleNamespace(req_id="b", block_ids=([1], [9, 7]))
        try:
            runner.add_requests(types.SimpleNamespace(scheduled_new_reqs=[bad]))
            raise AssertionError("a real request with a non-private column-1 id must raise")
        except RuntimeError:
            pass
    finally:
        os.environ.clear()
        os.environ.update(env0)
    print("install ok: guards, scheduler conversion, worker bind sizes, memory subtraction, id check")


if __name__ == "__main__":
    test_managers()
    test_real_block_classes()
    test_spec_and_capacity()
    test_layout()
    test_attach_lookup()
    test_launch_and_check()
    test_kernel_copies()
    test_install()
    print("GDN SPEC PRIVATE STUB CHECK OK")
