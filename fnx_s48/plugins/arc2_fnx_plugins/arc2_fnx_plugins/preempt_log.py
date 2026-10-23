"""One JSON line per V1 scheduler preemption (ARC2_FNX_PREEMPT_LOG=<file>): sizes what a host KV tier would save.

vLLM 0.30's V1 scheduler preempts by recompute: the victim's blocks are freed and its num_computed_tokens drops to 0,
so on resume it prefills prompt + generated tokens again. Each record carries the tokens thrown away ("computed"),
the request's length, its preemption count, and the scheduler state (running / waiting, KV usage before the free).
Runs in the engine-core process (one per DP engine; "pid" tells them apart). Observation only.
"""
from __future__ import annotations

import json
import logging
import os
import time

log = logging.getLogger("arc2_fnx_plugins")
_INSTALLED = False


def install(path: str) -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from vllm.v1.core.sched import scheduler as sched_mod

    stock = sched_mod.Scheduler._preempt_request

    def _preempt_request(self, request, timestamp, drop_stale_output: bool = False):
        try:
            rec = {"t": round(time.time(), 3), "pid": os.getpid(), "req": request.request_id,
                   "computed": int(request.num_computed_tokens), "prompt": int(request.num_prompt_tokens),
                   "output": int(request.num_output_tokens), "n": int(request.num_preemptions) + 1,
                   "running": len(self.running), "waiting": len(self.waiting),
                   "kv_usage": round(float(self.kv_cache_manager.usage), 4), "stale_drop": bool(drop_stale_output)}
        except Exception as exc:  # noqa: BLE001 - logging must never break scheduling
            rec = {"t": round(time.time(), 3), "pid": os.getpid(), "error": repr(exc)[:200]}
        stock(self, request, timestamp, drop_stale_output)
        try:
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError:
            pass

    sched_mod.Scheduler._preempt_request = _preempt_request
    _INSTALLED = True
    log.warning("arc2_fnx_plugins: preemption log to %s (pid %d)", path, os.getpid())
