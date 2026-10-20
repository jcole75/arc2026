"""Measured headroom at the QSA indexer's prefill logits allocation (ARC2_FNX_OOM_MARGIN=<dir>). Observation only.

Qwen4Exp's qsa_select_paged_prefill allocates fp32 logits [query rows x compressed context] per sub-chunk, capped by
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB (default 512). vLLM's startup memory profile runs a short context, so this
transient is not reserved: at a 65k-token re-prefill after a preemption it ran a DP2 x TP2 rank out of memory
(338 MiB asked, 327 MiB free; arc2fnx-dp2d-k384-1020d). This wraps _prefill_logits and records, per worker process:
  - request: the bytes of the logits it allocates;
  - free: device free (cudaMemGetInfo) + PyTorch reserved-but-unallocated at entry (what the allocator can use);
  - margin: free - request (negative = an OOM there).
<dir>/margin_<pid>.json holds the minimum-margin call, the largest request and the call count; it is rewritten when a
new minimum appears and every 500 calls. Skipped while a CUDA graph is being captured.
"""
from __future__ import annotations

import json
import logging
import os
import time

log = logging.getLogger("arc2_fnx_plugins")
_INSTALLED = False


def install(out_dir: str) -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    import torch
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qi

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"margin_{os.getpid()}.json")
    stock = qi._prefill_logits
    state = {"calls": 0, "min": None, "max_request": None}

    def flush():
        try:
            with open(path, "w") as fh:
                json.dump({"pid": os.getpid(), "t": round(time.time(), 1), "calls": state["calls"],
                           "min_margin": state["min"], "max_request": state["max_request"]}, fh)
        except OSError:
            pass

    def _prefill_logits(q, k_cache, page_table, query_start_loc, visible_blocks, max_query_len, logits_width,
                        query_offset, num_queries):
        rec = None
        try:
            if not torch.cuda.is_current_stream_capturing():
                free_dev, _ = torch.cuda.mem_get_info(q.device)
                spare = torch.cuda.memory_reserved(q.device) - torch.cuda.memory_allocated(q.device)
                request = int(num_queries) * int(logits_width) * 4
                mib = 1024 * 1024
                rec = {"t": round(time.time(), 1), "rows": int(num_queries), "width": int(logits_width),
                       "request_mib": round(request / mib, 1), "free_mib": round((free_dev + spare) / mib, 1),
                       "margin_mib": round((free_dev + spare - request) / mib, 1),
                       "device_free_mib": round(free_dev / mib, 1)}
        except Exception:  # noqa: BLE001 - measurement must never break the forward pass
            rec = None
        out = stock(q, k_cache, page_table, query_start_loc, visible_blocks, max_query_len, logits_width,
                    query_offset, num_queries)
        if rec is not None:
            state["calls"] += 1
            new_min = state["min"] is None or rec["margin_mib"] < state["min"]["margin_mib"]
            if new_min:
                state["min"] = rec
            if state["max_request"] is None or rec["request_mib"] > state["max_request"]["request_mib"]:
                state["max_request"] = rec
            if new_min or state["calls"] % 500 == 0:
                flush()
        return out

    qi._prefill_logits = _prefill_logits
    _INSTALLED = True
    log.warning("arc2_fnx_plugins: indexer prefill headroom log to %s (pid %d)", path, os.getpid())


def register() -> None:
    """Entry point for a standalone `vllm.general_plugins` registration (inert unless ARC2_FNX_OOM_MARGIN is set)."""
    out = os.environ.get("ARC2_FNX_OOM_MARGIN")
    if out:
        install(out)
