"""KV block-ownership check on the V1 scheduler (ARC2_FNX_OWNER_CHECK=<file>): JSON lines of violations.

After every schedule(), every block ID held by a live request, in any KV cache group, must have exactly one owner
(request, group) and a ref count of at least 1. With prefix caching off nothing is shared legitimately. Every group
aliases one per-block tile (QSA main + indexer, GDN state, PLE, ring), so two owners of one ID means one request's
writes land in another's state. This tests that idea for the 4-at-once corruption with K4V4 KV + FP8 indexer.
Records:
  "two_owners" / "dup_in_list" / "held_free"   one per violation (first 200 per process), with both owners'
                                               progress and this step's scheduled tokens;
  "summary"                                    every 500 steps and at the first violation: steps, checks, violations,
                                               the most live blocks seen.
Runs in the engine-core process. Observation only: a failing check is logged, never raised.
"""
from __future__ import annotations

import json
import logging
import os
import time

log = logging.getLogger("arc2_fnx_plugins")
_INSTALLED = False
MAX_RECORDS = 200


def _write(path: str, rec: dict) -> None:
    try:
        with open(path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def check(sched, out, path: str, state: dict) -> None:
    """One pass over the scheduler's live requests (also used by the stub test)."""
    mgr = sched.kv_cache_manager
    coord = mgr.coordinator
    null_id = mgr.block_pool.null_block.block_id
    scheduled = getattr(out, "num_scheduled_tokens", None) or {}
    owners: dict[int, tuple[str, int]] = {}
    found = []
    for req_id in list(sched.requests):
        for g, blocks in enumerate(coord.get_blocks(req_id)):
            for b in blocks:
                if getattr(b, "is_null", False) or b.block_id == null_id:
                    continue
                if b.ref_cnt < 1:
                    found.append(("held_free", b.block_id, (req_id, g), None, b.ref_cnt))
                prev = owners.get(b.block_id)
                if prev is None:
                    owners[b.block_id] = (req_id, g)
                elif prev == (req_id, g):
                    found.append(("dup_in_list", b.block_id, prev, (req_id, g), b.ref_cnt))
                else:
                    found.append(("two_owners", b.block_id, prev, (req_id, g), b.ref_cnt))
    state["steps"] += 1
    state["checks"] += len(owners)
    state["max_live"] = max(state["max_live"], len(owners))

    def who(o):
        if o is None:
            return None
        r = sched.requests.get(o[0])
        return {"req": o[0], "group": o[1], "computed": int(getattr(r, "num_computed_tokens", -1) or 0),
                "prompt": int(getattr(r, "num_prompt_tokens", -1) or 0), "sched": int(scheduled.get(o[0], 0)),
                "running": any(x.request_id == o[0] for x in sched.running)}

    for kind, bid, a, b, ref in found:
        state["violations"] += 1
        if state["violations"] <= MAX_RECORDS:
            _write(path, {"t": round(time.time(), 3), "pid": os.getpid(), "step": state["steps"], "kind": kind,
                          "block": bid, "ref_cnt": ref, "a": who(a), "b": who(b)})
    if state["steps"] % 500 == 0 or (found and state["violations"] == len(found)):
        _write(path, {"t": round(time.time(), 3), "pid": os.getpid(), "kind": "summary", "steps": state["steps"],
                      "checks": state["checks"], "violations": state["violations"], "max_live": state["max_live"],
                      "groups": len(coord.single_type_managers)})


def install(path: str) -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from vllm.v1.core.sched import scheduler as sched_mod

    stock = sched_mod.Scheduler.schedule
    state = {"steps": 0, "checks": 0, "violations": 0, "max_live": 0, "errors": 0}

    def schedule(self, *args, **kwargs):
        out = stock(self, *args, **kwargs)
        try:
            check(self, out, path, state)
        except Exception as exc:  # noqa: BLE001 - the check must never break scheduling
            state["errors"] += 1
            if state["errors"] <= 3:
                _write(path, {"t": round(time.time(), 3), "pid": os.getpid(), "kind": "error", "error": repr(exc)[:300]})
        return out

    sched_mod.Scheduler.schedule = schedule
    _INSTALLED = True
    log.warning("arc2_fnx_plugins: KV block-ownership check to %s (pid %d)", path, os.getpid())
