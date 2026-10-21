"""V1 scheduler preemption policy (ARC2_FNX_PREEMPT_POLICY=fewest | headroom | fewest,headroom): stops the resume ->
recompute -> re-preempt loop on deep lanes measured on the keep-384 INT4 stack under Jack's KV-aware admission
(hostkv-04: 10 preemptions on 4 requests, 6 of them repeats, ~50k tokens recomputed each).

Stock vLLM 0.30 (FCFS) frees running[-1] when a running request cannot get a KV block (Scheduler.schedule). The victim
is prepended to waiting and resumed as soon as its whole sequence fits (scheduler_reserve_full_isl, on by default). A
resumed request is appended to running, so it is running[-1] again and the next KV pressure throws its freshly
recomputed tokens away again.

Modes (comma or + separated):
  fewest    the victim is the running request with the fewest computed tokens, the cheapest recompute (ties: the later
            one in running, so stock's running[-1] when it is among the fewest). Anchored source patch of the victim
            choice in Scheduler.schedule. The victim may already be scheduled in this step, so the patch routes every
            victim through the bookkeeping vLLM already runs for the priority policy (drop it from running, give back its
            token / encoder budget). Not installed, with a warning, if the anchors are not found exactly once.
  headroom  a preempted request (num_preemptions > 0) is resumed only when the free KV blocks cover its whole sequence
            plus a margin of ARC2_FNX_PREEMPT_MARGIN tokens (default 65536, about one lane's growth to the 64k cap). The
            margin is converted to blocks at the pool's own rate (KV blocks / "GPU KV cache size" tokens) and added to the
            watermark of the stock full-sequence check in KVCacheManager.allocate_slots. Until then the request stays at
            the head of waiting and, as in stock FCFS, nothing behind it is admitted. Like the stock watermark it is not
            applied when nothing is running, so it cannot deadlock.

Lossless: it changes only which request runs and which waits. Every token is still computed by the same kernels, up to the
batch-composition noise the stack has anyway. Prefix caching and KV connectors are not involved.

ARC2_FNX_PREEMPT_POLICY_LOG=<file>: JSON lines from the engine core: "install" (mode, pool, margin blocks, patch state)
when the scheduler is built, "victim" per preemption under fewest (the chosen request and stock's running[-1]), and
"hold" / "resume" per preempted request under headroom (first refusal; resume after N refused steps / seconds).
"""
from __future__ import annotations

import __future__
import inspect
import json
import logging
import math
import os
import textwrap
import time

log = logging.getLogger("arc2_fnx_plugins")

MODES = ("fewest", "headroom")
DEFAULT_MARGIN = 65536
# Scheduler.schedule, vLLM 0.30, as textwrap.dedent leaves it (method body at 4 spaces)
VICTIM_ANCHOR = """\
                if self.policy == SchedulingPolicy.PRIORITY:
                    preempted_req = max(
                        self.running,
                        key=lambda r: (r.priority, r.arrival_time),
                    )
                else:
                    preempted_req = self.running[-1]
"""
VICTIM_PATCH = """\
                if self.policy == SchedulingPolicy.PRIORITY:
                    preempted_req = max(
                        self.running,
                        key=lambda r: (r.priority, r.arrival_time),
                    )
                else:
                    preempted_req = _arc2_fnx_pick_victim(self, request)
"""
BOOKKEEP_ANCHOR = """\
                if self.policy == SchedulingPolicy.PRIORITY:
                    victim_index = self.running.index(preempted_req)
"""
BOOKKEEP_PATCH = """\
                if True:  # arc2_fnx fewest: the victim can be anywhere in running
                    victim_index = self.running.index(preempted_req)
"""
_STATE = {"modes": (), "margin_tokens": 0, "fewest": "off", "path": None}


def parse_modes(value: str) -> tuple[str, ...]:
    modes = tuple(sorted({m.strip() for m in value.replace("+", ",").split(",") if m.strip()}))
    bad = [m for m in modes if m not in MODES]
    if bad or not modes:
        raise ValueError(f"ARC2_FNX_PREEMPT_POLICY={value!r}: expected a comma list of {MODES}")
    return modes


def record(rec: dict) -> None:
    path = _STATE["path"]
    if not path:
        return
    rec = {"t": round(time.time(), 3), "pid": os.getpid(), **rec}
    try:
        with open(path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def pick_victim(sched, request):
    """FCFS victim under `fewest`: the running request with the fewest computed tokens whose blocks can be freed now."""
    best = None
    for r in sched.running:
        if not sched._request_blocks_can_be_freed(r):
            continue
        if best is None or r.num_computed_tokens <= best.num_computed_tokens:
            best = r
    if best is None:  # nothing freeable: stock then stops trying for this request
        best = sched.running[-1]
    stock = sched.running[-1]
    try:
        record({"event": "victim", "req": best.request_id, "computed": int(best.num_computed_tokens),
                "stock_req": stock.request_id, "stock_computed": int(stock.num_computed_tokens),
                "for_req": request.request_id, "running": len(sched.running)})
    except Exception:  # noqa: BLE001 - logging must never break scheduling
        pass
    return best


def patch_schedule(sched_mod) -> str:
    """Install `fewest` into Scheduler.schedule; returns "on" or why not."""
    cls = sched_mod.Scheduler
    fn = cls.schedule
    try:
        lines, first = inspect.getsourcelines(fn)
    except (OSError, TypeError) as exc:
        return f"no source: {exc!r}"[:200]
    src = textwrap.dedent("".join(lines))
    counts = (src.count(VICTIM_ANCHOR), src.count(BOOKKEEP_ANCHOR))
    if counts != (1, 1):
        return f"anchors found {counts}, expected (1, 1)"
    src = src.replace(VICTIM_ANCHOR, VICTIM_PATCH).replace(BOOKKEEP_ANCHOR, BOOKKEEP_PATCH)
    sched_mod._arc2_fnx_pick_victim = pick_victim
    ns: dict = {}
    # the patches keep the line count, so tracebacks point at the right lines of the installed scheduler.py
    code = compile("\n" * (first - 1) + src, inspect.getsourcefile(fn), "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, sched_mod.__dict__, ns)  # noqa: S102 - the module's own globals, as the stock method
    new = ns["schedule"]
    new.__wrapped_original__ = fn
    new.__qualname__ = fn.__qualname__
    cls.schedule = new
    return "on"


def margin_blocks(sched, margin_tokens: int) -> tuple[int, int, int]:
    """(margin blocks, pool blocks, pool tokens) at the pool's blocks-per-token rate."""
    num_blocks = int(sched.kv_cache_config.num_blocks)
    try:
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity

        pool_tokens = int(get_kv_cache_capacity(sched.vllm_config, sched.kv_cache_config)[0])
    except Exception:  # noqa: BLE001
        pool_tokens = int(getattr(sched.vllm_config.cache_config, "kv_cache_size_tokens", 0) or 0)
    if pool_tokens <= 0:
        pool_tokens = num_blocks * int(sched.block_size)
    return math.ceil(margin_tokens * num_blocks / pool_tokens), num_blocks, pool_tokens


def install_headroom(sched_mod, kvm_mod) -> None:
    from vllm.v1.request import RequestStatus

    mgr_cls = kvm_mod.KVCacheManager
    stock_alloc = mgr_cls.allocate_slots
    sig = inspect.signature(stock_alloc)

    def allocate_slots(self, request, *args, **kwargs):
        margin = getattr(self, "_arc2_fnx_margin_blocks", 0)
        if not margin or request.status != RequestStatus.PREEMPTED or request.num_preemptions <= 0:
            return stock_alloc(self, request, *args, **kwargs)
        ba = sig.bind(self, request, *args, **kwargs)
        free = self.block_pool.get_num_free_blocks()
        if not ba.arguments.get("has_scheduled_reqs", True):  # nothing runs: stock admission, no deadlock
            out = stock_alloc(*ba.args, **ba.kwargs)
        else:
            ba.arguments["full_sequence_must_fit"] = True
            base = self.watermark_blocks
            self.watermark_blocks = base + margin
            try:
                out = stock_alloc(*ba.args, **ba.kwargs)
            finally:
                self.watermark_blocks = base
        holds = self.__dict__.setdefault("_arc2_fnx_holds", {})
        key = (request.request_id, int(request.num_preemptions))
        try:
            if out is None:
                h = holds.get(key)
                if h is None:
                    holds[key] = [time.monotonic(), 1]
                    record({"event": "hold", "req": request.request_id, "n": int(request.num_preemptions),
                            "tokens": int(request.num_tokens), "free_blocks": int(free), "margin_blocks": margin})
                else:
                    h[1] += 1
            else:
                h = holds.pop(key, None)
                record({"event": "resume", "req": request.request_id, "n": int(request.num_preemptions),
                        "tokens": int(request.num_tokens), "held_steps": h[1] if h else 0,
                        "held_s": round(time.monotonic() - h[0], 2) if h else 0.0, "free_blocks": int(free),
                        "margin_blocks": margin, "nothing_running": not ba.arguments.get("has_scheduled_reqs", True)})
        except Exception:  # noqa: BLE001 - logging must never break scheduling
            pass
        return out

    allocate_slots.__wrapped_original__ = stock_alloc
    mgr_cls.allocate_slots = allocate_slots


def install(value: str) -> None:
    if _STATE["modes"]:
        return
    modes = parse_modes(value)
    margin_tokens = int(os.environ.get("ARC2_FNX_PREEMPT_MARGIN", str(DEFAULT_MARGIN)))
    if margin_tokens < 0:
        raise ValueError(f"ARC2_FNX_PREEMPT_MARGIN={margin_tokens}: must be >= 0")
    _STATE.update(modes=modes, margin_tokens=margin_tokens, path=os.environ.get("ARC2_FNX_PREEMPT_POLICY_LOG") or None)
    from vllm.v1.core import kv_cache_manager as kvm_mod
    from vllm.v1.core.sched import scheduler as sched_mod

    if "fewest" in modes:
        _STATE["fewest"] = patch_schedule(sched_mod)
        if _STATE["fewest"] != "on":
            log.warning("arc2_fnx_plugins: preemption policy 'fewest' NOT installed (%s)", _STATE["fewest"])
    if "headroom" in modes:
        install_headroom(sched_mod, kvm_mod)
    stock_init = sched_mod.Scheduler.__init__

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        info = {"event": "install", "modes": list(modes), "fewest": _STATE["fewest"],
                "reserve_full_isl": bool(getattr(self, "scheduler_reserve_full_isl", None)),
                "watermark_blocks": int(getattr(self.kv_cache_manager, "watermark_blocks", 0))}
        try:
            mb, nb, pt = margin_blocks(self, margin_tokens)
            info.update(pool_blocks=nb, pool_tokens=pt, block_size=int(self.block_size))
            if "headroom" in modes:
                self.kv_cache_manager._arc2_fnx_margin_blocks = mb
                info.update(margin_tokens=margin_tokens, margin_blocks=mb)
        except Exception as exc:  # noqa: BLE001 - without a margin, headroom is off (stock admission)
            info["error"] = repr(exc)[:300]
        record(info)
        log.warning("arc2_fnx_plugins: preemption policy %s (pid %d)", info, os.getpid())

    __init__.__wrapped_original__ = stock_init
    sched_mod.Scheduler.__init__ = __init__
    log.warning("arc2_fnx_plugins: preemption policy %s, margin %d tokens, fewest %s (pid %d)", "+".join(modes),
                margin_tokens, _STATE["fewest"], os.getpid())
