"""Name the kernel behind an asynchronous CUDA fault (ARC2_FNX_FAULT_PROBE=1; diagnosis only, slow eager steps).

A CUDA illegal address surfaces at whatever launch or sync comes next, often in another module (24-Oct: s56k and
the REAP-256 stack died on their first served prefill, reported at the launch of the HC combine or the P2P all-reduce
after a GDN layer). Here every eager nn.Module call is followed by torch.cuda.synchronize(), and every collective of
CudaCommunicator is synchronized before and after: the first sync that raises names the innermost module (class and
vLLM prefix when it has one) or the collective whose work faulted, with the call path of modules above it. Graph
capture is untouched (no syncs while a stream captures), so decode graphs are captured as served; decode replays run
no Python and are not probed. Logs once per process at the first fault, then re-raises.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("vllm.arc2_fnx_plugins")


def install() -> None:
    import torch
    from torch import nn

    if getattr(nn.Module, "_arc2_fault_probe", False):
        return
    stack: list[str] = []
    state = {"reported": False}

    def name(mod) -> str:
        prefix = getattr(mod, "prefix", None) or getattr(mod, "layer_name", None) or ""
        return f"{type(mod).__name__}({prefix})" if prefix else type(mod).__name__

    def check(where: str):
        if torch.cuda.is_current_stream_capturing():
            return
        try:
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001 - report once, then let it propagate
            if not state["reported"]:
                state["reported"] = True
                log.error("arc2_fnx_plugins: FAULT PROBE: first CUDA error at %s; module path %s; %r (pid %d)",
                          where, " > ".join(stack[-8:]), exc, os.getpid())
            raise

    guard = {"first": 4, "bad": 0}

    def p2p_ranges() -> list:
        """(kind, own buffer start, end, peer mapping start) of every live P2P Pair in this process."""
        import gc

        from . import p2p_comm

        out = []
        for obj in gc.get_objects():
            if isinstance(obj, p2p_comm.Pair):
                for kind, buf in obj.mine.items():
                    start = buf.data_ptr()
                    out.append((kind, hex(start), hex(start + buf.numel()), hex(start + obj.delta[kind])))
        return out

    def slot_guard(key, value, key_cache, value_cache, slot_mapping, *rest):
        """hunt2-1024: the first QSA layer's INT4 KV write faults on the first prefill. Check its slots against the
        cache before the write (outside capture) and log what the kernel is about to index."""
        if torch.cuda.is_current_stream_capturing():
            return
        n = key.shape[0]
        blocks, block = key_cache.shape[0], key_cache.shape[1]
        slots = slot_mapping[:n]
        lo, hi = int(slots.min()), int(slots.max())
        bad = int(((slots >= blocks * block) | (slots < -1)).sum())
        # furthest byte the key view can reach (uint8 elements), against its storage: a view past its storage would
        # fault with valid slots
        view_end = key_cache.storage_offset() + sum((d - 1) * s for d, s in zip(key_cache.shape, key_cache.stride())) + 1
        info = dict(rows=n, slot_mapping_len=int(slot_mapping.shape[0]), min=lo, max=hi, limit=blocks * block,
                    bad=bad, slot_ptr=hex(slot_mapping.data_ptr()), cache_ptr=hex(key_cache.data_ptr()),
                    cache_shape=tuple(key_cache.shape), cache_stride=tuple(key_cache.stride()),
                    view_end_bytes=view_end, cache_storage_bytes=key_cache.untyped_storage().nbytes())
        if guard["first"] > 0:
            guard["first"] -= 1
            log.warning("arc2_fnx_plugins: FAULT PROBE slot check: %s (pid %d)", info, os.getpid())
        if bad and guard["bad"] == 0:
            guard["bad"] += 1
            log.error("arc2_fnx_plugins: FAULT PROBE BAD SLOTS before reshape_and_cache_int4: %s; first slots %s; "
                      "p2p buffers %s (pid %d)", info, slots[:48].tolist(), p2p_ranges(), os.getpid())

    orig_call = nn.Module.__call__

    def call(self, *args, **kwargs):
        stack.append(name(self))
        try:
            out = orig_call(self, *args, **kwargs)
            check(f"after {stack[-1]}")
            return out
        finally:
            stack.pop()

    nn.Module.__call__ = call
    nn.Module._arc2_fault_probe = True

    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator as CC

    for meth in ("all_reduce", "all_gather", "all_gatherv", "reduce_scatter", "reduce_scatterv"):
        fn = getattr(CC, meth, None)
        if fn is None:
            continue

        def wrap(fn=fn, meth=meth):
            def probed(self, *args, **kwargs):
                check(f"before {meth} on {getattr(self, 'unique_name', '?')}")
                out = fn(self, *args, **kwargs)
                check(f"{meth} on {getattr(self, 'unique_name', '?')}")
                return out
            return probed

        setattr(CC, meth, wrap())

    # functions that run between module calls (hunt-1024 put the fault between the QSA indexer module and o_proj's
    # all-reduce in layer 3): sync before and after each, by module attribute so call-time imports see the wrapper
    import importlib

    wrapped = []
    for spec in SUSPECTS + [s for s in os.environ.get("ARC2_FNX_FAULT_PROBE_FUNCS", "").split(",") if s]:
        mod_name, _, attr = spec.partition(":")
        try:
            owner = importlib.import_module(mod_name)
            *path, leaf = attr.split(".")
            for p in path:
                owner = getattr(owner, p)
            fn = getattr(owner, leaf)
        except Exception as exc:  # noqa: BLE001 - a suspect this build does not have
            log.warning("arc2_fnx_plugins: fault probe: no %s (%r)", spec, exc)
            continue

        def wrap_fn(fn=fn, label=attr):
            def probed(*args, **kwargs):
                check(f"before {label}")
                if label == "reshape_and_cache_int4":
                    slot_guard(*args)
                out = fn(*args, **kwargs)
                check(f"after {label}")
                return out
            return probed

        setattr(owner, leaf, wrap_fn())
        wrapped.append(attr)
    log.warning("arc2_fnx_plugins: fault probe on: eager module calls, collectives and %s synchronized (pid %d)",
                wrapped, os.getpid())


SUSPECTS = [
    "vllm.v1.attention.ops.int4_per_token_head:reshape_and_cache_int4",
    "arc2_fnx_plugins.qsa_int4_kernel:qsa_sparse_paged_attention_int4",
    "arc2_fnx_plugins.qsa_int4_kernel:rht_rows",
    "arc2_fnx_plugins.qsa_int4_kernel:launch_with_stage_fallback",
    "vllm.model_executor.layers.quantization.auto_gptq:AutoGPTQLinearMethod.apply",
]
