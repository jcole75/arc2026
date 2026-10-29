"""PLE and indexer-ring states out of the paged KV pool (ARC2_FNX_STATE_SLOTS=<lanes>): 3 more blocks of context per lane.

FN's packed hybrid pool gives every lane one block per state group and draft column. The 6 GDN groups fill their
blocks (6 x 0.82 MB states in a 4.9-5.3 MB block), but the PLE short-conv state (0.18 MB, 2 columns under MTP-1) and
the QSA indexer's raw-key ring (about 1 KB per layer) each take a whole block: 3 of a lane's 15 state blocks, about
3,700 tokens of context per lane, 5.4% of the pool at 64 lanes (fn-lane-choice, 28-Oct).

Here those two groups draw from small private tensors instead: <lanes> request slots (the most requests that may hold
state at once: running plus rolled or preempted ones; use about 3 x max-num-seqs), each slot one state per column.
  scheduler  the PLE and ring groups' managers hand out private slot ids (1..S-1; 0 is the null slot dummy runs
             write to) and report 0 pool blocks needed; free / pop_blocks_for_free give the slots back. Block tables
             carry the slot ids exactly where they carried block ids, so metadata builders and kernels are unchanged.
  worker     the PLE layer's and each ring layer's raw cache is replaced at bind time by a zeroed [S, ...] tensor of the
             same per-block format; vLLM's KV-block zeroer skips the ring group (its block ids are not pool ids), and a
             new request's slots are zeroed here (never a resumed one's: kv_roll re-adds a rolled lane with its state).
Exact: same kernels, same values; only where the bytes live changes. kv_roll.py takes its snapshot slots from the same
managers (arc2_take / arc2_release).
  ids that are not slot ids  V2 warm-up (gpu/warmup.py) builds fake requests with consecutive pool block ids over every
             group, a dummy run with valid_dummy_state_slots writes 1..num_reqs and set_dummy_context a pool-wide arange.
             In a private group those run past the [S, ...] tensor (the 28-Oct Kaggle warm-up: "CUDA error: an illegal
             memory access"). BlockTables.append_block_ids (every request path, warm-up included), prepare_dummy_attn
             and set_dummy_context send any private-group id >= S to the null slot 0, where stock dummy runs write too;
             CUDA-graph capture and profile runs already use zeroed tables. Slot-manager ids are 1..S-1 and pass
             unchanged, so serving is untouched. initialize_kv_cache checks every private layer got its [S, ...] tensor.
  report     vLLM's "GPU KV cache size" / "Maximum concurrency" leave the private groups' blocks out of a max-length
             request's pool blocks (get_max_concurrency_for_kv_cache_config; informational, also
             cache_config.kv_cache_size_tokens).
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("vllm.arc2_fnx_plugins")

_STATE = {"on": False, "lanes": 0}


def _is_private_spec(spec) -> str | None:
    specs = getattr(spec, "kv_cache_specs", None)  # UniformTypeKVCacheSpecs (worker-side groups): one spec type inside
    if isinstance(specs, dict) and specs:
        spec = next(iter(specs.values()))
    name = type(spec).__name__
    if "CircularBuffer" in name:
        return "ring"
    if name == "MambaSpec" and str(getattr(spec, "mamba_type", "")).upper().endswith("SHORT_CONV"):
        return "ple"
    return None


def slots_per_request(kind: str, num_spec: int) -> int:
    return 1 + num_spec if kind == "ple" else 1


def num_slots(kind: str, num_spec: int) -> int:
    return 1 + _STATE["lanes"] * slots_per_request(kind, num_spec)


# ----------------------------------------------------------------------------------------------- scheduler side
def _slot_block_cls():
    """KVCacheBlock plus one slot naming the manager that owns it (kv_roll's _free hands a stash slot back by it).
    vLLM 0.30's KVCacheBlock is a slots dataclass, so the attribute cannot go on a plain instance (box smoke
    arc2fnx-slotsfix-1029: AttributeError at the first allocate_new_blocks)."""
    from vllm.v1.core.kv_cache_utils import KVCacheBlock

    cls = _STATE.get("slot_block")
    if cls is None or cls.__bases__ != (KVCacheBlock,):
        class SlotBlock(KVCacheBlock):
            __slots__ = ("_arc2_slot_mgr",)

        cls = _STATE["slot_block"] = SlotBlock
    return cls


class _SlotPool:
    """A slot block's `pool`. vLLM's BlockPool.free_blocks hands a block whose pool is another object to that
    object's free_blocks, so a slot that reaches any pool free path (none does today: pop_blocks_for_free and free
    release slots themselves; the scheduler's deferred frees only run with a KV connector) still comes back to its
    manager and never enters the pool's free queue."""

    def __init__(self, mgr):
        self.mgr = mgr

    def free_blocks(self, blocks) -> None:
        self.mgr.arc2_release(list(blocks))


def _make_private(mgr, kind: str, num_spec: int) -> None:
    KVCacheBlock = _slot_block_cls()  # noqa: N806 - a private slot's block
    base = type(mgr)
    per_req = slots_per_request(kind, num_spec)
    total = num_slots(kind, num_spec)

    class PrivateSlots(base):  # noqa: D401 - a manager whose blocks are private slot ids
        _arc2_private = kind

        def get_num_blocks_to_allocate(self, request_id, num_tokens, *args, **kwargs):
            need = per_req - len(self.req_to_blocks.get(request_id) or ())
            if need > len(self._arc2_free):
                return self.block_pool.num_gpu_blocks + 1  # no slot: this request waits, as with a full pool
            return 0

        def allocate_new_blocks(self, request_id, num_tokens, *args, **kwargs):
            blocks = self.req_to_blocks[request_id]
            need = per_req - len(blocks)
            if need <= 0:
                return []
            new = [self.arc2_take() for _ in range(need)]
            blocks.extend(new)
            return new

        def allocate_external_computed_blocks(self, request_id, *args, **kwargs):  # (KV connector) slots, not pool ids
            self.allocate_new_blocks(request_id, 0)

        def arc2_take(self):
            if not self._arc2_free:
                raise RuntimeError(f"no free {kind} state slot ({total - 1} slots)")
            blk = KVCacheBlock(self._arc2_free.pop(), pool=self._arc2_pool)
            blk._arc2_slot_mgr = self  # a SlotBlock slot, which kv_roll's _free reads
            return blk

        def arc2_release(self, blocks) -> None:
            for b in blocks:
                if b.block_id and b.block_id not in self._arc2_free:  # never hand a slot out twice
                    self._arc2_free.append(b.block_id)

        def pop_blocks_for_free(self, request_id):
            self.arc2_release(self.req_to_blocks.pop(request_id, []))
            self.num_cached_block.pop(request_id, None)
            return []

        def free(self, request_id):
            self.pop_blocks_for_free(request_id)

        def remove_skipped_blocks(self, *args, **kwargs):
            return None

    PrivateSlots.__name__ = PrivateSlots.__qualname__ = f"Private{base.__name__}"
    mgr.__class__ = PrivateSlots
    mgr._arc2_pool = _SlotPool(mgr)
    mgr._arc2_free = list(range(total - 1, 0, -1))
    mgr._record_new_block_ids = False


def install_scheduler() -> None:
    from vllm.v1.core.sched import scheduler as sched_mod

    cls = sched_mod.Scheduler
    if getattr(cls.__init__, "_arc2_state_slots", False):
        return
    stock_init = cls.__init__

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        num_spec = int(getattr(self, "num_spec_tokens", 0) or 0)
        done = {}
        for gid, mgr in enumerate(self.kv_cache_manager.coordinator.single_type_managers):
            kind = _is_private_spec(mgr.kv_cache_spec)
            if kind:
                _make_private(mgr, kind, num_spec)
                done[gid] = (kind, num_slots(kind, num_spec))
        log.warning("arc2_fnx_plugins: private state slots %s (lanes %d, pid %d)", done, _STATE["lanes"], os.getpid())

    __init__._arc2_state_slots = True
    __init__.__wrapped_original__ = stock_init
    cls.__init__ = __init__


# -------------------------------------------------------------------------------------------------- worker side
def _private_raw(raw, kind: str, num_spec: int):
    import torch

    return torch.zeros((num_slots(kind, num_spec),) + tuple(raw.shape[1:]), dtype=raw.dtype, device=raw.device)


_CLAMP = {"ids": 0, "logged": False, "unexpected": 0}


def _clamp_ids(block_ids, limits: dict):
    """One id list per group, with every private-group id >= that group's slot count sent to the null slot 0.

    Only warm-up and dummy ids are ever that large (slot managers hand out 1..S-1); the input comes back as is when
    nothing needs a change, so the serving path pays one max() per private group per request add."""
    out = None
    for gid, n in limits.items():
        ids = block_ids[gid] if gid < len(block_ids) else None
        if ids and max(ids) >= n:
            out = list(block_ids) if out is None else out
            out[gid] = [b if b < n else 0 for b in ids]
            _CLAMP["ids"] += sum(1 for b in ids if b >= n)
    if out is None:
        return block_ids
    return tuple(out) if isinstance(block_ids, tuple) else out


def _clamp_tables(tables, limits: dict) -> None:
    """The same on device block tables (dummy runs), in place: entries >= the group's slot count -> 0."""
    for gid, n in limits.items():
        if gid < len(tables):
            t = tables[gid]
            t.masked_fill_(t >= n, 0)


def _layer_tensors(layer) -> list:
    cache = getattr(layer, "kv_cache", None)
    return [t for t in (cache if isinstance(cache, (list, tuple)) else [cache]) if getattr(t, "ndim", 0)]


def _private_limits(runner) -> dict:
    """{group id: slot count S} for the private groups, after checking that bind_kv_cache gave every layer of those
    groups its [S, ...] tensor and that one block-table entry is one KV block (no kernel-block split); otherwise a
    pool block id or a split id would address past the private tensor."""
    ctx = runner.compilation_config.static_forward_context
    num_spec = int(getattr(runner.vllm_config, "num_speculative_tokens", 0) or 0)
    bpk = list(getattr(runner.block_tables, "blocks_per_kv_block", ()) or ())
    limits, bad = {}, []
    for gid, group in enumerate(runner.kv_cache_config.kv_cache_groups):
        kind = _is_private_spec(group.kv_cache_spec)
        if kind is None:
            continue
        want = num_slots(kind, num_spec)
        if gid < len(bpk) and bpk[gid] != 1:
            bad.append(f"group {gid} ({kind}): {bpk[gid]} kernel blocks per KV block")
        for name in group.layer_names:
            if name in ctx:
                bad.extend(f"{name}: {t.shape[0]} rows, not {want} slots" for t in _layer_tensors(ctx[name])
                           if t.shape[0] != want)
        limits[gid] = want
    if bad:
        raise RuntimeError("arc2_fnx_plugins: private state slots do not cover these layers: " + "; ".join(bad[:8]))
    return limits


def _note_clamp(reqs, n: int) -> None:
    real = [r.req_id for r in reqs if not str(r.req_id).startswith("_")]  # warm-up / dummy request ids start with _
    if real:  # never expected: a real request's ids come from the slot managers
        _CLAMP["unexpected"] += n
        log.error("arc2_fnx_plugins: private state slots: %d block ids past the slots for requests %s", n, real[:4])
    elif not _CLAMP["logged"]:
        _CLAMP["logged"] = True
        log.warning("arc2_fnx_plugins: private state slots: warm-up block ids past the slots go to the null slot 0 "
                    "(%d ids at %s, pid %d)", n, reqs[0].req_id if reqs else "?", os.getpid())


def install_worker() -> str:
    try:
        from vllm.models.qwen4_exp.common import qsa_cache
        from vllm.models.qwen4_exp.nvidia import ple_layer
    except Exception as exc:  # noqa: BLE001
        return f"no Qwen4Exp: {exc!r}"[:200]
    ple_cls, ring_cls = ple_layer.Qwen4ExpPLELayer, qsa_cache.QSAKeyStateCache
    if getattr(ple_cls.bind_kv_cache, "_arc2_state_slots", False):
        return "on"
    stock_ple, stock_ring = ple_cls.bind_kv_cache, ring_cls.bind_kv_cache

    def bind_ple(self, kv_cache):
        return stock_ple(self, _private_raw(kv_cache, "ple", int(getattr(self, "num_spec_tokens", 0) or 0)))

    def bind_ring(self, kv_cache):
        return stock_ring(self, _private_raw(kv_cache, "ring", 0))

    for fn, stock in ((bind_ple, stock_ple), (bind_ring, stock_ring)):
        fn._arc2_state_slots = True
        fn.__wrapped_original__ = stock
    ple_cls.bind_kv_cache, ring_cls.bind_kv_cache = bind_ple, bind_ring

    from vllm.v1.worker import utils as wutils

    zeroer = wutils.KVBlockZeroer
    stock_zinit = zeroer.__init__

    def zinit(self, device, attn_groups_iter, *args, **kwargs):  # ring block ids are slot ids, not pool blocks
        groups = [g for g in attn_groups_iter if _is_private_spec(g.kv_cache_spec) is None]
        return stock_zinit(self, device, iter(groups), *args, **kwargs)

    zinit.__wrapped_original__ = stock_zinit
    zeroer.__init__ = zinit

    from vllm.v1.worker.gpu import model_runner as mr

    cls = mr.GPUModelRunner
    stock_add = cls.add_requests

    def add_requests(self, scheduler_output, *args, **kwargs):
        clamped = _CLAMP["ids"]
        out = stock_add(self, scheduler_output, *args, **kwargs)
        if _CLAMP["ids"] != clamped:
            _note_clamp(scheduler_output.scheduled_new_reqs, _CLAMP["ids"] - clamped)
        fresh = [r for r in scheduler_output.scheduled_new_reqs if not r.num_computed_tokens]
        if fresh:
            _zero_new_slots(self, fresh)
        return out

    add_requests.__wrapped_original__ = stock_add
    cls.add_requests = add_requests

    # ids that are not slot ids (warm-up, dummy runs): the null slot instead of past the private tensors
    stock_init_kv = cls.initialize_kv_cache

    def initialize_kv_cache(self, *args, **kwargs):
        out = stock_init_kv(self, *args, **kwargs)
        limits = _private_limits(self)
        self.block_tables._arc2_private = limits
        log.warning("arc2_fnx_plugins: private state slots on the worker: {group: slots} %s (pid %d)", limits,
                    os.getpid())
        return out

    initialize_kv_cache.__wrapped_original__ = stock_init_kv
    cls.initialize_kv_cache = initialize_kv_cache

    from vllm.v1.worker.gpu import block_table as bt_mod

    stock_append = bt_mod.BlockTables.append_block_ids

    def append_block_ids(self, req_index, new_block_ids, overwrite, *args, **kwargs):
        limits = getattr(self, "_arc2_private", None)
        if limits:
            new_block_ids = _clamp_ids(new_block_ids, limits)
        return stock_append(self, req_index, new_block_ids, overwrite, *args, **kwargs)

    append_block_ids.__wrapped_original__ = stock_append
    bt_mod.BlockTables.append_block_ids = append_block_ids

    stock_dummy_attn = cls.prepare_dummy_attn

    def prepare_dummy_attn(self, input_batch, valid_state_slots=False, *args, **kwargs):
        block_tables, slot_mappings = stock_dummy_attn(self, input_batch, valid_state_slots, *args, **kwargs)
        limits = getattr(self.block_tables, "_arc2_private", None)
        if limits and valid_state_slots and any(input_batch.num_reqs >= n for n in limits.values()):
            _clamp_tables(block_tables, limits)  # stock wrote 1..num_reqs into column 0 of every group
        return block_tables, slot_mappings

    prepare_dummy_attn.__wrapped_original__ = stock_dummy_attn
    cls.prepare_dummy_attn = prepare_dummy_attn

    from vllm.v1.worker.gpu import input_batch as ib_mod

    stock_ctx = mr.set_dummy_context

    def set_dummy_context(input_batch, block_tables, *args, **kwargs):
        out = stock_ctx(input_batch, block_tables, *args, **kwargs)
        limits = getattr(block_tables, "_arc2_private", None)
        if limits:  # stock wrote a pool-wide arange into every group
            tables = kwargs.get("input_block_tables", args[3] if len(args) > 3 else None)
            _clamp_tables(block_tables.input_block_tables if tables is None else tables, limits)
        return out

    set_dummy_context.__wrapped_original__ = stock_ctx
    mr.set_dummy_context = ib_mod.set_dummy_context = set_dummy_context
    return "on"


def _zero_new_slots(runner, reqs) -> None:
    import torch

    groups = runner.kv_cache_config.kv_cache_groups
    ctx = runner.compilation_config.static_forward_context
    for gid, group in enumerate(groups):
        if _is_private_spec(group.kv_cache_spec) is None:
            continue
        ids = sorted({b for r in reqs for b in (r.block_ids[gid] if gid < len(r.block_ids) else ()) if b})
        if not ids:
            continue
        for name in group.layer_names:
            cache = getattr(ctx[name], "kv_cache", None)
            for t in cache if isinstance(cache, (list, tuple)) else [cache]:
                rows = [b for b in ids if b < t.shape[0]] if t is not None else ()  # warm-up ids past S: null slot
                if rows:
                    t[torch.tensor(rows, dtype=torch.long, device=t.device)] = 0


# ----------------------------------------------------------------------------------------------- capacity report
def install_report() -> str:
    """vLLM's "GPU KV cache size: N tokens, Maximum concurrency for L tokens per request: Cx" (engine core, from
    get_max_concurrency_for_kv_cache_config) sums every group's pool blocks for one max-length request; the private
    groups draw none, so they leave the sum, and the slot count caps the concurrency. The value only feeds that log
    line and cache_config.kv_cache_size_tokens / kv_cache_max_concurrency (preempt_policy.py reads the token count as
    the pool's tokens per block rate)."""
    try:
        from vllm.v1.core import kv_cache_utils as kcu
    except Exception as exc:  # noqa: BLE001
        return f"no kv_cache_utils: {exc!r}"[:200]
    stock = getattr(kcu, "get_max_concurrency_for_kv_cache_config", None)
    if stock is None:
        return "no get_max_concurrency_for_kv_cache_config"
    if getattr(stock, "_arc2_state_slots", False):
        return "on"

    def get_max_concurrency_for_kv_cache_config(vllm_config, kv_cache_config):
        pool = private = 0
        for group in kv_cache_config.kv_cache_groups:
            if getattr(group, "host_resident", False):  # a second (host) pool: stock rules
                return stock(vllm_config, kv_cache_config)
            spec = group.kv_cache_spec
            need = -(-spec.max_memory_usage_bytes(vllm_config) // spec.page_size_bytes)
            if _is_private_spec(spec):
                private += need
            else:
                pool += need
        if not private or pool <= 0:
            return stock(vllm_config, kv_cache_config)
        num_blocks = kv_cache_config.num_blocks
        out = min(num_blocks / pool, float(_STATE["lanes"]))
        if not _STATE.get("reported"):
            _STATE["reported"] = True
            log.warning("arc2_fnx_plugins: private state slots: %d -> %d pool blocks per max-length request, max "
                        "concurrency %.2fx -> %.2fx (%d blocks)", pool + private, pool, num_blocks / (pool + private),
                        out, num_blocks)
        return out

    get_max_concurrency_for_kv_cache_config._arc2_state_slots = True
    get_max_concurrency_for_kv_cache_config.__wrapped_original__ = stock
    kcu.get_max_concurrency_for_kv_cache_config = get_max_concurrency_for_kv_cache_config
    return "on"


def install() -> None:
    if _STATE["on"]:
        return
    lanes = int(os.environ.get("ARC2_FNX_STATE_SLOTS", "0"))
    if lanes <= 0:
        raise ValueError("ARC2_FNX_STATE_SLOTS=<lanes>: request slots per engine (about 3 x max-num-seqs)")
    _STATE.update(on=True, lanes=lanes)
    install_scheduler()
    report = install_report()
    if report != "on":
        log.warning("arc2_fnx_plugins: private state slots: capacity report %s", report)
    worker = install_worker()
    if worker != "on":
        log.warning("arc2_fnx_plugins: private state slots: worker %s", worker)
