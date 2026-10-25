"""Pause in place on KV overflow (ARC2_FNX_PAUSE_IN_PLACE=1): a started puzzle keeps its KV until it finishes.

Son's design (22-Oct): solve the puzzles in waves; when a running puzzle overflows the KV pool, pause it, wait until
another puzzle completes, and let it take the space that one leaves. Once a puzzle starts it completes without its KV
ever leaving GPU memory.

Stock vLLM 0.30 (FCFS) frees running[-1] when a running request cannot get KV blocks for its next tokens: the victim's
KV is dropped and its whole sequence (up to ~65k tokens here) is recomputed when it resumes. Patched into
Scheduler.schedule (exact source anchors, as preempt_policy; not installed, with a warning, unless each is found once):
  pause  a running request whose allocate_slots fails skips this step and keeps every block; the loop moves on to the
         next running request. Running order is admission order, so older (deeper) lanes take free blocks first and
         the newest ones pause; when a finished puzzle frees blocks, the oldest paused lane gets them first.
  waves  ARC2_FNX_PAUSE_ADMIT=strict (default): while any running request is paused, no waiting request is admitted
         (neither new nor preempted), so started puzzles get freed space before new ones. =margin (Son, 22-Oct):
         admission goes on while lanes are paused, but a waiting request needs ARC2_FNX_PAUSE_RESERVE_BLOCKS free
         blocks per paused lane on top of the margin below, so each paused lane keeps the blocks it waits for. Default:
         the pool's KV cache group count, since on a hybrid pool a lane crossing a block boundary can need one block in
         every group (the 27B port's point: 1 attention + 3 GDN state groups there).
         Either way a waiting request is admitted only if the free blocks also cover ARC2_FNX_PAUSE_ADMIT_MARGIN tokens
         (default 16384) beyond what it allocates (allocate_slots reserved_blocks). On the 27B (32 lanes) strict waves
         held admission 6,717 steps and drained running lanes from 32 to ~25: pauses are short (median 1.8 s) but
         nearly continuous at high KV.
  guard  if requests are paused and nothing is scheduled for ARC2_FNX_PAUSE_STALL_STEPS steps in a row (default 2),
         nothing can finish and free space: stock preemption of the newest running request, logged as a fallback.
         Every lane is bounded by the 65k cap, so a pool that held a lane's start holds most of its growth.
Lossless: only which request runs in a step changes; every token is computed once by the same kernels, up to the batch-
composition noise the stack has anyway. Prior art, a different mechanism: arc2-vllm's ARC2_COHORT_PARK (27B, closed at
230e88f) moved parked lanes' KV to the host tier and parked up to half the lanes at 95% KV; it lost to stock at n24/n32.
Here nothing moves, and only a lane that cannot grow pauses.

ARC2_FNX_PAUSE_LOG=<file>: JSON lines from each engine core: "install", "pause" / "resume" (seconds paused) / "gone"
(finished or aborted while paused), "fallback", and a "summary" every 60 s (paused now, pauses, resumes, paused lane
seconds, fallbacks, steps with admission held (strict) / waiting requests admitted while lanes were paused (margin)).
"""
from __future__ import annotations

import __future__
import inspect
import json
import logging
import os
import textwrap
import time

# a child of vLLM's logger: its handler reaches the server log from the engine core
log = logging.getLogger("vllm.arc2_fnx_plugins")

DEFAULT_MARGIN = 16384
DEFAULT_STALL_STEPS = 2
SUMMARY_EVERY_S = 60.0
# Scheduler.schedule, vLLM 0.30, as textwrap.dedent leaves it (method body at 4 spaces)
PAUSE_ANCHOR = """\
                # The request cannot be scheduled.
                # Preempt the lowest-priority request.
"""
PAUSE_PATCH = """\
                # The request cannot be scheduled.
                if _arc2_fnx_pause(self, request):
                    break
                # Preempt the lowest-priority request.
"""
SKIP_ANCHOR = """\
        if new_blocks is None:
            # Cannot schedule this request.
            break
"""
SKIP_PATCH = """\
        if new_blocks is None:
            # Cannot schedule this request.
            if request.request_id in self._arc2_fnx_paused:  # paused in place: the next running request may fit
                req_index += 1
                continue
            break
"""
WAVE_ANCHOR = """\
    # Next, schedule the WAITING requests.
    if not preempted_reqs and self._pause_state == PauseState.UNPAUSED:
"""
WAVE_PATCH = """\
    _arc2_fnx_after_running(self, scheduled_running_reqs, preempted_reqs, scheduled_timestamp)
    # Next, schedule the WAITING requests.
    if not preempted_reqs and not _arc2_fnx_hold(self) and self._pause_state == PauseState.UNPAUSED:
"""
ADMIT_MODES = ("strict", "margin")
_STATE = {"on": False, "patch": "off", "path": None, "margin_tokens": DEFAULT_MARGIN, "stall_steps": DEFAULT_STALL_STEPS,
          "admit": "strict", "reserve_blocks": None}  # None: the KV cache group count, set per scheduler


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


def patch_source(src: str) -> str:
    """The three patches applied to schedule()'s dedented source; raises ValueError unless each anchor is found once."""
    counts = (src.count(PAUSE_ANCHOR), src.count(SKIP_ANCHOR), src.count(WAVE_ANCHOR))
    if counts != (1, 1, 1):
        raise ValueError(f"anchors found {counts}, expected (1, 1, 1)")
    return src.replace(PAUSE_ANCHOR, PAUSE_PATCH).replace(SKIP_ANCHOR, SKIP_PATCH).replace(WAVE_ANCHOR, WAVE_PATCH)


def _stats(sched) -> dict:
    return sched.__dict__.setdefault("_arc2_fnx_pause_stats", {
        "pauses": 0, "resumes": 0, "gone": 0, "paused_s": 0.0, "fallbacks": 0, "held_steps": 0, "stall": 0,
        "last_summary": time.monotonic()})


def pause(sched, request) -> bool:
    """allocate_slots failed for a running request: keep its blocks and skip it this step (True = do not preempt)."""
    rid = request.request_id
    if rid not in sched._arc2_fnx_paused:
        sched._arc2_fnx_paused[rid] = time.monotonic()
        st = _stats(sched)
        st["pauses"] += 1
        try:
            record({"event": "pause", "req": rid, "tokens": int(request.num_tokens),
                    "computed": int(request.num_computed_tokens), "running": len(sched.running),
                    "paused": len(sched._arc2_fnx_paused),
                    "free_blocks": int(sched.kv_cache_manager.block_pool.get_num_free_blocks())})
        except Exception:  # noqa: BLE001 - logging must never break scheduling
            pass
    return True


def hold(sched) -> bool:
    """Skip the WAITING pass this step? strict: while any lane is paused; margin: never (the reserve gates it)."""
    return _STATE["admit"] == "strict" and bool(sched._arc2_fnx_paused)


def after_running(sched, scheduled_running_reqs, preempted_reqs, timestamp) -> None:
    """Between the RUNNING and WAITING passes: resumes, lanes gone while paused, the stall guard, the summary."""
    paused = sched._arc2_fnx_paused
    st = _stats(sched)
    now = time.monotonic()
    for r in scheduled_running_reqs:
        t0 = paused.pop(r.request_id, None)
        if t0 is not None:
            st["resumes"] += 1
            st["paused_s"] += now - t0
            record({"event": "resume", "req": r.request_id, "paused_s": round(now - t0, 3), "tokens": int(r.num_tokens),
                    "paused": len(paused)})
    if paused:
        live = {r.request_id for r in sched.running}
        for rid in [rid for rid in paused if rid not in live]:  # finished or aborted while paused
            t0 = paused.pop(rid)
            st["gone"] += 1
            st["paused_s"] += now - t0
            record({"event": "gone", "req": rid, "paused_s": round(now - t0, 3)})
    # vLLM's own pause (PAUSED_ALL, weight updates) also schedules nothing; that is not a KV stall
    unpaused = getattr(getattr(sched, "_pause_state", None), "name", "UNPAUSED") == "UNPAUSED"
    if paused and not scheduled_running_reqs and unpaused:
        st["stall"] += 1
    else:
        st["stall"] = 0
    if st["stall"] >= _STATE["stall_steps"] and sched.running:
        victim = sched.running[-1]  # stock FCFS victim: the newest running request
        if sched._request_blocks_can_be_freed(victim):
            sched.running.pop()
            t0 = paused.pop(victim.request_id, None)
            if t0 is not None:
                st["paused_s"] += now - t0
            computed = int(victim.num_computed_tokens)
            sched._preempt_request(victim, timestamp, drop_stale_output=sched.requires_kv_delivery)
            preempted_reqs.append(victim)
            st["fallbacks"] += 1
            st["stall"] = 0
            record({"event": "fallback", "req": victim.request_id, "computed": computed, "running": len(sched.running),
                    "paused": len(paused)})
    if paused and _STATE["admit"] == "strict" and (sched.waiting or getattr(sched, "skipped_waiting", None)):
        st["held_steps"] += 1
    # the admission wrapper reserves blocks for the lanes paused now (margin mode)
    sched.kv_cache_manager._arc2_fnx_paused_n = len(paused)
    if now - st["last_summary"] >= SUMMARY_EVERY_S:
        st["last_summary"] = now
        try:
            record({"event": "summary", "paused_now": len(paused), "running": len(sched.running),
                    "waiting": len(sched.waiting), "pauses": st["pauses"], "resumes": st["resumes"], "gone": st["gone"],
                    "paused_s": round(st["paused_s"] + sum(now - t for t in paused.values()), 1),
                    "fallbacks": st["fallbacks"], "held_steps": st["held_steps"],
                    "admitted_while_paused": int(getattr(sched.kv_cache_manager, "_arc2_fnx_admits_paused", 0)),
                    "free_blocks": int(sched.kv_cache_manager.block_pool.get_num_free_blocks())})
        except Exception:  # noqa: BLE001
            pass


def patch_schedule(sched_mod) -> str:
    cls = sched_mod.Scheduler
    fn = cls.schedule
    try:
        lines, first = inspect.getsourcelines(fn)
    except (OSError, TypeError) as exc:
        return f"no source: {exc!r}"[:200]
    try:
        src = patch_source(textwrap.dedent("".join(lines)))
    except ValueError as exc:
        return str(exc)
    sched_mod._arc2_fnx_pause = pause
    sched_mod._arc2_fnx_after_running = after_running
    sched_mod._arc2_fnx_hold = hold
    ns: dict = {}
    code = compile("\n" * (first - 1) + src, inspect.getsourcefile(fn), "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, sched_mod.__dict__, ns)  # noqa: S102 - the module's own globals, as the stock method
    new = ns["schedule"]
    new.__wrapped_original__ = fn
    new.__qualname__ = fn.__qualname__
    cls.schedule = new
    return "on"


def install_admit_margin(kvm_mod) -> None:
    """A waiting request (new, or preempted by the guard) is admitted only with the margin left free afterwards, plus
    (margin mode) the reserve for each lane paused now."""
    from vllm.v1.request import RequestStatus

    mgr_cls = kvm_mod.KVCacheManager
    stock_alloc = mgr_cls.allocate_slots
    sig = inspect.signature(stock_alloc)

    def allocate_slots(self, request, *args, **kwargs):
        paused_n = getattr(self, "_arc2_fnx_paused_n", 0)
        margin = getattr(self, "_arc2_fnx_admit_margin_blocks", 0) + paused_n * getattr(self, "_arc2_fnx_reserve", 1)
        if not margin or request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
            return stock_alloc(self, request, *args, **kwargs)
        ba = sig.bind(self, request, *args, **kwargs)
        if not ba.arguments.get("has_scheduled_reqs", True):  # nothing runs: stock admission, no deadlock
            return stock_alloc(*ba.args, **ba.kwargs)
        ba.arguments["reserved_blocks"] = int(ba.arguments.get("reserved_blocks", 0) or 0) + margin
        out = stock_alloc(*ba.args, **ba.kwargs)
        if out is not None and paused_n:
            self._arc2_fnx_admits_paused = getattr(self, "_arc2_fnx_admits_paused", 0) + 1
        return out

    allocate_slots.__wrapped_original__ = stock_alloc
    mgr_cls.allocate_slots = allocate_slots


def install() -> None:
    if _STATE["on"]:
        return
    margin = int(os.environ.get("ARC2_FNX_PAUSE_ADMIT_MARGIN", str(DEFAULT_MARGIN)))
    stall = int(os.environ.get("ARC2_FNX_PAUSE_STALL_STEPS", str(DEFAULT_STALL_STEPS)))
    admit = os.environ.get("ARC2_FNX_PAUSE_ADMIT", "strict")
    reserve_env = os.environ.get("ARC2_FNX_PAUSE_RESERVE_BLOCKS")
    reserve = int(reserve_env) if reserve_env else None
    if margin < 0 or stall < 1 or admit not in ADMIT_MODES or (reserve is not None and reserve < 0):
        raise ValueError(f"ARC2_FNX_PAUSE_ADMIT_MARGIN={margin} (>= 0), ARC2_FNX_PAUSE_STALL_STEPS={stall} (>= 1), "
                         f"ARC2_FNX_PAUSE_ADMIT={admit!r} ({'|'.join(ADMIT_MODES)}), "
                         f"ARC2_FNX_PAUSE_RESERVE_BLOCKS={reserve_env} (>= 0)")
    _STATE.update(on=True, path=os.environ.get("ARC2_FNX_PAUSE_LOG") or None, margin_tokens=margin, stall_steps=stall,
                  admit=admit, reserve_blocks=reserve)
    from vllm.v1.core import kv_cache_manager as kvm_mod
    from vllm.v1.core.sched import scheduler as sched_mod

    from .preempt_policy import margin_blocks

    _STATE["patch"] = patch_schedule(sched_mod)
    if _STATE["patch"] != "on":
        log.warning("arc2_fnx_plugins: pause in place NOT installed (%s)", _STATE["patch"])
        record({"event": "install", "patch": _STATE["patch"]})
        return
    if margin or admit == "margin":
        install_admit_margin(kvm_mod)
    stock_init = sched_mod.Scheduler.__init__

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        self._arc2_fnx_paused = {}
        groups = len(getattr(self.kv_cache_config, "kv_cache_groups", None) or [None])
        self.kv_cache_manager._arc2_fnx_reserve = groups if reserve is None else reserve
        info = {"event": "install", "patch": _STATE["patch"], "margin_tokens": margin, "stall_steps": stall,
                "admit": admit, "reserve_blocks_per_paused_lane": self.kv_cache_manager._arc2_fnx_reserve,
                "kv_cache_groups": groups, "max_running": int(getattr(self, "max_num_running_reqs", 0))}
        try:
            mb, nb, pt = margin_blocks(self, margin)
            self.kv_cache_manager._arc2_fnx_admit_margin_blocks = mb if margin else 0
            info.update(margin_blocks=mb, pool_blocks=nb, pool_tokens=pt, block_size=int(self.block_size))
        except Exception as exc:  # noqa: BLE001 - without a margin, admission is stock
            info["error"] = repr(exc)[:300]
        record(info)
        log.warning("arc2_fnx_plugins: pause in place %s (pid %d)", info, os.getpid())

    __init__.__wrapped_original__ = stock_init
    sched_mod.Scheduler.__init__ = __init__
