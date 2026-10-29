"""KV cache census at scheduler start (ARC2_FNX_KV_CENSUS=<file>): what a token of KV costs, by component.

One JSON line per engine core: the pool's block count, and for every KV cache group its spec class, layer count
(with sample layer names), block size in tokens, page size in bytes, the per-token bytes that implies, and the
spec's own fields (dtype, KV heads, head size, Mamba state shapes / dtypes, sliding window). Phase A (22-Oct) uses it
to split FN's KV bytes per token into INT4 attention, indexer keys and GDN state, and to see whether the indexer cache
is bf16 and held whole on both TP ranks (one KV head cannot be split).
"""
from __future__ import annotations

import json
import logging
import os
import time

log = logging.getLogger("vllm.arc2_fnx_plugins")


def _plain(v):
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return str(v)


def census(kv_cache_config) -> dict:
    groups = []
    for g in getattr(kv_cache_config, "kv_cache_groups", []) or []:
        spec = g.kv_cache_spec
        names = list(getattr(g, "layer_names", []) or [])
        fields = {k: _plain(v) for k, v in vars(spec).items()} if hasattr(spec, "__dict__") else {}
        block, page = getattr(spec, "block_size", None), getattr(spec, "page_size_bytes", None)
        groups.append({"spec": type(spec).__name__, "layers": len(names), "sample_layers": names[:3],
                       "block_size": block, "page_size_bytes": page,
                       "bytes_per_token_per_layer": round(page / block, 2) if page and block else None,
                       "fields": fields})
    return {"num_blocks": getattr(kv_cache_config, "num_blocks", None), "groups": groups,
            "tensors": len(getattr(kv_cache_config, "kv_cache_tensors", []) or [])}


def install(path: str) -> None:
    from vllm.v1.core.sched import scheduler as sched_mod

    stock_init = sched_mod.Scheduler.__init__

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        try:
            rec = {"t": round(time.time(), 3), "pid": os.getpid(), **census(self.kv_cache_config)}
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            log.warning("arc2_fnx_plugins: KV census %s groups, %s blocks -> %s", len(rec["groups"]), rec["num_blocks"],
                        path)
        except Exception as exc:  # noqa: BLE001 - a census must never stop a server
            log.warning("arc2_fnx_plugins: KV census failed: %r", exc)

    __init__.__wrapped_original__ = stock_init
    sched_mod.Scheduler.__init__ = __init__
