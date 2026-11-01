"""Reload a finished request's KV + recurrent state for the request that continues its conversation
(ARC2_FNX_STATE_RELOAD=1, with ARC2_FNX_HOST_TIER=<GiB per engine>), instead of prefilling the history again.

FN serves with prefix caching off, so every continuation re-reads its whole history: on the v2 eval60 run
(arc2fnx-e60h-v2od-1029) follow-up second guesses re-read 3.69M tokens (69 x 53.5k), chained test inputs 0.71M
(14 x 50.8k), tail resumes 0.37M, of 5.70M prompt tokens. Here the finished turn's blocks go to host_tier.py's pinned
host slots and come back into the continuation's new blocks, so it prefills only its new suffix (~200 tokens).

Client protocol (direct_arm.py --state-reload):
  save  vllm_xargs {"arc2_save": key[, "arc2_save_uses": n]} on a request whose conversation may continue; the header
        X-data-parallel-rank pins the conversation to one DP engine (each engine's scheduler holds its own saves)
  load  vllm_xargs {"arc2_load": key} on the continuation, a /v1/completions request whose prompt token ids start with
        the saved request's prompt + output ids (return_token_ids), then the new turn's ids
Anything that does not match (no save, evicted, other engine, a prompt that differs anywhere in the saved prefix, no
new token) is an ordinary request: full prefill, same output distribution.

Server, on top of host_tier's machinery (its host slot heap, its "out" / "in" ops and its worker, unchanged):
  save  Scheduler._free_request of a FINISHED_STOPPED (or, 1-Nov, FINISHED_LENGTH_CAPPED: the client's first pass ends at
        its soft cap, and the capped output continues from the save in place or in the tail) request with arc2_save,
        before the stock free: its blocks get host
        slots (oldest unused saves are evicted for room; saves hold at most ARC2_FNX_STATE_RELOAD_FRAC of the slots, so
        preemption swaps keep room) and an "out" op rides on the next SchedulerOutput. host_tier's worker runs it before
        the stock update_requests (whose zeroer may clear these blocks for their next owner) and after every step that
        wrote them, on the forward's stream. The computed point c and its MTP column, by what wrote the state last:
          a step still in flight (async scheduling: the step after the one that sampled the stop token was scheduled
          before that output arrived, so it fed the stop token): c = num_tokens, column 0. Refused when the stop token
          was not that output's last sampled token (the step fed the token after it instead).
          nothing in flight: c = num_tokens - 1, column (tokens kept from the last output) - 1, as host_tier's resume.
  load  Scheduler.add_request notes arc2_load. Before the next stock schedule() a waiting, never-scheduled request whose
        prompt holds the save's c ids exactly, plus at least one more, gets num_computed_tokens = c: the stock WAITING
        pass takes its num_computed_tokens > 0 branch (the path host_tier's resumes take), allocates every block and
        schedules only the suffix. After the stock schedule() the admitted request gets an "in" op: host -> its new
        blocks, after the zeroer, then the MTP columns canonicalised (host_tier WorkerTier.canonicalize).
Lossless for the target model: the restored bytes are the computed bytes. The MTP drafter's KV at position c - 1 was
written with the token sampled after the stop (in-flight case), so early draft acceptance can differ; drafts are
verified, so outputs keep the target distribution. Saves are released after their last use (arc2_save_uses, default
1), on eviction, or after ARC2_FNX_STATE_RELOAD_TTL seconds (default 900).
V2 layouts (state_slots, gdn_spec_private, GDN replay; host_tier's "V2 layouts"): a save lists every state column's id
and the private slots; the worker canonicalises them in place before the copy-out (GDN replay buffers flushed into
column 0), so only column 0 travels (its pool block, plus the private rows in one extra host slot); the load restores
the rows into the continuation's new slots and empties its new GDN buffers. The in op then has acc 1.
ARC2_FNX_NO_STOP_DRAFT (install_no_stop_draft below) keeps the stop token out of MTP drafts, so the in-flight refusal
above stops happening.
Env: ARC2_FNX_STATE_RELOAD=1; _FRAC (0.75); _TTL (900). Logs go to ARC2_FNX_HOST_TIER_LOG (events save, save_skip,
load, load_miss, load_in, in_error, evict, expire, reload_summary). Refused unless host_tier installed on the engine.
"""
from __future__ import annotations

import collections
import logging
import os
import time

try:
    from . import host_tier as ht
except ImportError:  # stub tests load the modules by path
    import host_tier as ht

log = logging.getLogger("vllm.arc2_fnx_plugins")
_CFG = {"on": False, "frac": 0.75, "ttl": 900.0}
SUMMARY_EVERY_S = 60.0


def _xarg(request, name):
    sp = getattr(request, "sampling_params", None)
    ea = getattr(sp, "extra_args", None) or {}
    return ea.get(name)


def _count(st, key, why=None) -> None:
    s = st["stats"]
    if why is None:
        s[key] = s.get(key, 0) + 1
    else:
        d = s.setdefault(key, {})
        d[why] = d.get(why, 0) + 1


def _slots(rec) -> list:
    extra = [rec["priv_slot"]] if rec.get("priv_slot") is not None else []
    return [s for ss in rec["slots"] for s in ss] + extra


def _retire(st, hst, rec, now: bool) -> None:
    """A save that takes no more loads: its slots go back once nothing still reads them (now: straight to the heap;
    else one schedule() later, as host_tier does after a swap-in)."""
    rec["dead"] = True
    if rec["pins"] > 0 or rec.get("released"):
        return
    rec["released"] = True
    if now:
        ht._release(hst, _slots(rec))
    else:
        hst["release_next"] += _slots(rec)
    st["held"] -= len(_slots(rec))


def _evict_for(st, hst, need: int) -> bool:
    """Free host slots for `need` blocks by dropping the oldest unpinned saves; False if it cannot."""
    while len(hst["free"]) < need:
        victim = next((k for k, r in st["saves"].items() if r["pins"] == 0), None)
        if victim is None:
            return False
        rec = st["saves"].pop(victim)
        _retire(st, hst, rec, now=True)
        _count(st, "evict")
        ht.record({"event": "evict", "key": victim, "blocks": len(_slots(rec)), "age_s": round(time.monotonic() - rec["t"], 1),
                   "dp": st["dp"]})
    return True


def plan_save(sched, st, hst, request) -> None:
    from vllm.v1.request import RequestStatus

    key = _xarg(request, "arc2_save")
    if not key:
        return
    rid = request.request_id
    pre, kept = st["kept"].pop(rid, (None, None))

    def skip(why):
        _count(st, "save_skip", why)
        ht.record({"event": "save_skip", "req": rid, "key": key, "why": why, "dp": st["dp"]})

    if not hst["enabled"]:
        return skip("engine off")
    # a turn that stopped (kept for arc2_save_uses continuations; 0: none), or one that reached its max_tokens with
    # arc2_save_cap (the client's first pass stops at its soft cap; kept for one continuation, in place or the tail's
    # resume, whatever arc2_save_uses says, so a turn that may or may not reach the cap holds no unused save)
    capped = request.status == getattr(RequestStatus, "FINISHED_LENGTH_CAPPED", object())
    raw_uses = _xarg(request, "arc2_save_uses")
    uses = 1 if capped else (1 if raw_uses is None else int(raw_uses))
    if capped and not _xarg(request, "arc2_save_cap"):
        return skip("length capped without arc2_save_cap")
    if request.status != RequestStatus.FINISHED_STOPPED and not capped:
        return skip(f"status {request.status}")
    if uses <= 0:
        return
    if st["cur"] is None:
        return skip("not from a step output")
    n = int(request.num_tokens)
    last = st["last_out"]
    inflight = last is not None and last is not st["cur"] and rid in (getattr(last, "num_scheduled_tokens", None) or {})
    if pre is None or kept is None or kept < 1:
        return skip("no output this step")
    if inflight:
        if pre != kept:  # (the stop token, or max_tokens, trimmed the output: the step in flight fed a later token)
            return skip("stop token not the last sampled, next step in flight")
        c, acc = n, 1
    else:
        c, acc = n - 1, int(kept)
    if acc > hst["num_spec"] + 1 or c < 1:
        return skip(f"acc {acc}, c {c}")
    mgrs = sched.kv_cache_manager.coordinator.single_type_managers
    v2 = bool(ht._STATE.get("v2"))
    blocks, cols, priv = [], {}, {}
    for gid, g in enumerate(hst["groups"]):
        bl = list(mgrs[gid].req_to_blocks.get(rid) or ())
        if any(getattr(b, "is_null", False) for b in bl):
            return skip(f"null block in group {gid}")
        if g["kind"] == "token":
            need = ht._cdiv(c, g["block"])
            if len(bl) < need:
                return skip(f"group {gid}: {len(bl)} blocks for {c} tokens")
            bl = bl[:need]
        elif len(bl) != g["per_req"]:
            return skip(f"group {gid}: {len(bl)} state blocks, expected {g['per_req']}")
        ids = [int(b.block_id) for b in bl]
        if v2 and g["kind"] == "mamba":  # canonicalised into column 0 on the worker; only that pool block travels
            cols[gid], ids = ids, ids[:1]
        elif g["kind"] == "private":  # state_slots ids: canonicalised in place, column 0's rows in the extra slot
            priv[gid], ids = ids, []
        blocks.append(ids)
    total = sum(len(b) for b in blocks) + (1 if priv else 0)
    if st["held"] + total > _CFG["frac"] * hst["cap"]:
        # older saves first; then the cap on what saves may hold
        while st["saves"] and st["held"] + total > _CFG["frac"] * hst["cap"]:
            victim = next((k for k, r in st["saves"].items() if r["pins"] == 0), None)
            if victim is None:
                break
            rec = st["saves"].pop(victim)
            _retire(st, hst, rec, now=True)
            _count(st, "evict")
        if st["held"] + total > _CFG["frac"] * hst["cap"]:
            return skip(f"saves full ({st['held']} + {total} blocks, cap {int(_CFG['frac'] * hst['cap'])})")
    if not _evict_for(st, hst, total):
        return skip(f"host full ({total} blocks, {len(hst['free'])} free)")
    import heapq

    slots = [[heapq.heappop(hst["free"]) for _ in b] for b in blocks]
    pslot = heapq.heappop(hst["free"]) if priv else None
    st["held"] += total
    ids = list(request.all_token_ids)[:c] if hasattr(request, "all_token_ids") else list(request._all_token_ids)[:c]
    rec = {"key": key, "src": rid, "ids": ids, "c": c, "acc": acc, "blocks": blocks, "slots": slots,
           "priv_slot": pslot, "uses": uses, "capped": capped, "pins": 0,
           "t": time.monotonic(), "inflight": inflight}
    old = st["saves"].pop(key, None)
    if old is not None:
        _retire(st, hst, old, now=False)
    st["saves"][key] = rec
    op = {"kind": "out", "req": "save:" + rid, "pairs": [(b, s) for bl, sl in zip(blocks, slots) for b, s in zip(bl, sl)]}
    if v2:
        op["v2"] = {"acc": acc, "mamba": cols, "priv": priv, "priv_slot": pslot}
    hst["ops"].append(op)
    _count(st, "saves")
    if capped:
        _count(st, "capped_saves")
    st["stats"]["save_blocks"] = st["stats"].get("save_blocks", 0) + total
    ht.record({"event": "save", "req": rid, "key": key, "tokens": n, "c": c, "acc": acc, "inflight": inflight, "capped": capped,
               "blocks": total, "uses": rec["uses"], "held": st["held"], "host_free": len(hst["free"]),
               "saves": len(st["saves"]), "dp": st["dp"]})


def _first_diff(a, b) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def sweep_loads(sched, st, hst) -> None:
    """Before the stock schedule(): expire old saves, drop stale loads, commit waiting continuations."""
    from vllm.v1.request import RequestStatus

    now = time.monotonic()
    for key in [k for k, r in st["saves"].items() if r["pins"] == 0 and now - r["t"] > _CFG["ttl"]]:
        rec = st["saves"].pop(key)
        _retire(st, hst, rec, now=False)
        _count(st, "expire")
        ht.record({"event": "expire", "key": key, "dp": st["dp"]})
    for rid, rec in list(st["loading"].items()):  # committed but gone before admission
        req = sched.requests.get(rid)
        if req is None or req.is_finished():
            st["loading"].pop(rid)
            rec["pins"] -= 1
            if rec.get("dead"):
                _retire(st, hst, rec, now=False)
            _count(st, "load_gone")
    for rid, key in list(st["pending"].items()):
        st["pending"].pop(rid)
        req = sched.requests.get(rid)
        if req is None or req.is_finished():
            continue

        def miss(why, **kw):
            _count(st, "load_miss", why)
            ht.record({"event": "load_miss", "req": rid, "key": key, "why": why, "dp": st["dp"], **kw})

        if req.status != RequestStatus.WAITING or int(req.num_computed_tokens) != 0 or req.num_output_tokens:
            miss(f"status {req.status}, computed {req.num_computed_tokens}")
            continue
        rec = st["saves"].get(key)
        if rec is None:
            miss("no save")
            continue
        prompt = req.prompt_token_ids or []
        c = rec["c"]
        if len(prompt) <= c:
            miss("prompt not longer than the save", prompt=len(prompt), c=c)
            continue
        if list(prompt[:c]) != rec["ids"]:
            miss("prefix differs", at=_first_diff(prompt, rec["ids"]), prompt=len(prompt), c=c)
            continue
        req.num_computed_tokens = c
        ps = getattr(req, "prefill_stats", None)
        if ps is not None:
            try:
                ps.set(num_prompt_tokens=len(prompt), num_local_cached_tokens=c, num_external_cached_tokens=0)
            except Exception:  # noqa: BLE001 - stats only
                pass
        rec["pins"] += 1
        rec["uses"] -= 1
        if rec["uses"] <= 0:
            st["saves"].pop(key, None)
            rec["dead"] = True
        st["loading"][rid] = rec
        _count(st, "commits")
        ht.record({"event": "load", "req": rid, "key": key, "c": c, "prompt": len(prompt), "dp": st["dp"],
                   "age_s": round(now - rec["t"], 2)})


def emit_loads(sched, st, hst, out) -> None:
    """After the stock schedule(): an "in" op for every committed continuation it admitted."""
    ops = []
    for nrd in getattr(out, "scheduled_new_reqs", None) or ():
        rid = nrd.req_id
        rec = st["loading"].pop(rid, None)
        if rec is None:
            continue
        rec["pins"] -= 1
        nct, c = int(nrd.num_computed_tokens), rec["c"]
        new = [list(b) for b in nrd.block_ids]
        pairs, mamba, why = [], {}, None
        v2 = bool(ht._STATE.get("v2"))
        gdn, priv = {}, {}  # V2: GDN groups' new (column 0, column 1) to empty; private groups' new slot ids
        if nct != c:
            why = f"admitted at {nct} computed, committed {c}"
        for gid, (g, old, sl) in enumerate(zip(hst["groups"], rec["blocks"], rec["slots"])):
            if why:
                break
            nb = new[gid] if gid < len(new) else []
            if g["kind"] == "token":
                k = ht._cdiv(c, g["block"])
                if k > len(old) or k > len(nb):
                    why = f"group {gid}: {k} blocks to restore, {len(old)} saved, {len(nb)} new"
            elif v2 and g["kind"] in ("mamba", "private"):
                k = len(old)  # mamba: column 0's pool block; private: none (its rows ride the extra slot)
                if len(nb) != g["per_req"]:
                    why = f"group {gid}: {len(nb)} new state ids, {g['per_req']} expected"
                elif g["kind"] == "private":
                    priv[gid] = [int(b) for b in nb]
                elif g.get("gdn") and ht._STATE.get("replay"):
                    gdn[gid] = [int(nb[0]), int(nb[1])]
            else:
                k = len(old)
                if len(nb) != k:
                    why = f"group {gid}: {len(nb)} new state blocks, {k} saved"
                elif g["kind"] == "mamba":
                    mamba[gid] = [int(b) for b in nb]
            pairs += [(int(s), int(b)) for s, b in zip(sl[:k], nb[:k])]
        if why:
            # the request now runs with computed tokens it does not have: loud, and counted
            log.error("arc2_fnx_plugins: state reload of %s refused after commit: %s", rid, why)
            ht.record({"event": "in_error", "req": rid, "key": rec["key"], "why": why, "dp": st["dp"]})
            _count(st, "in_errors")
        else:
            op = {"kind": "in", "req": "save:" + rec["src"], "pairs": pairs, "acc": rec["acc"], "mamba": mamba}
            if v2:  # canonical since the save: no column moves here
                op.update(acc=1, mamba={}, v2={"gdn": gdn, "priv": priv, "priv_slot": rec.get("priv_slot")})
            ops.append(op)
            _count(st, "loads")
            st["stats"]["load_tokens"] = st["stats"].get("load_tokens", 0) + c
            ht.record({"event": "load_in", "req": rid, "key": rec["key"], "c": c, "blocks": len(pairs),
                       "acc": rec["acc"], "dp": st["dp"]})
        if rec.get("dead"):
            _retire(st, hst, rec, now=False)
    if ops:
        cur = getattr(out, ht.OP_ATTR, None) or []
        setattr(out, ht.OP_ATTR, list(cur) + ops)


def summary(sched, st, hst) -> None:
    now = time.monotonic()
    if now - st["last_summary"] < SUMMARY_EVERY_S:
        return
    st["last_summary"] = now
    ht.record({"event": "reload_summary", "dp": st["dp"], "saves_now": len(st["saves"]), "held": st["held"],
               "host_free": len(hst["free"]), "host_cap": hst["cap"], **st["stats"]})
    s = st["stats"]
    log.warning("arc2_fnx_plugins: state reload dp%d: saves %d (now %d, %d blocks), loads %d (%d tokens not "
                "prefilled), misses %s, skips %s", st["dp"], s.get("saves", 0), len(st["saves"]), st["held"],
                s.get("loads", 0), s.get("load_tokens", 0), s.get("load_miss", {}), s.get("save_skip", {}))


def install_scheduler() -> str:
    from vllm.v1.core.sched import scheduler as sched_mod

    cls = sched_mod.Scheduler
    if getattr(cls._free_request, "_arc2_sr", False):
        return "on"
    if not getattr(cls._preempt_request, "_arc2_ht", False):
        return "host tier not installed"
    stock_init, stock_add, stock_ufo = cls.__init__, cls.add_request, cls.update_from_output
    stock_upd, stock_free, stock_schedule = cls._update_request_with_output, cls._free_request, cls.schedule

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        hst = self.__dict__.get("_arc2_ht")
        if hst is None:
            self._arc2_sr = None
            ht.record({"event": "reload_install", "error": "no host tier on this engine"})
            return
        self._arc2_sr = {"dp": hst["dp"], "saves": collections.OrderedDict(), "pending": {}, "loading": {},
                         "kept": {}, "cur": None, "last_out": None, "held": 0, "stats": {},
                         "last_summary": time.monotonic()}
        ht.record({"event": "reload_install", "dp": hst["dp"], "enabled": hst["enabled"], "host_slots": hst["cap"],
                   "frac": _CFG["frac"], "ttl": _CFG["ttl"]})

    def add_request(self, request, *args, **kwargs):
        out = stock_add(self, request, *args, **kwargs)
        st = self.__dict__.get("_arc2_sr")
        if st is not None:
            key = _xarg(request, "arc2_load")
            if key:
                st["pending"][request.request_id] = key
        return out

    def update_from_output(self, scheduler_output, *args, **kwargs):
        st = self.__dict__.get("_arc2_sr")
        if st is None:
            return stock_ufo(self, scheduler_output, *args, **kwargs)
        st["cur"] = scheduler_output
        try:
            return stock_ufo(self, scheduler_output, *args, **kwargs)
        finally:
            st["cur"] = None

    def _update_request_with_output(self, request, new_token_ids, *args, **kwargs):
        pre = len(new_token_ids)
        out = stock_upd(self, request, new_token_ids, *args, **kwargs)
        st = self.__dict__.get("_arc2_sr")
        if st is not None and _xarg(request, "arc2_save"):
            try:
                st["kept"][request.request_id] = (pre, len(out[0]))
            except Exception:  # noqa: BLE001
                pass
        return out

    def _free_request(self, request, *args, **kwargs):
        st = self.__dict__.get("_arc2_sr")
        if st is not None:
            try:
                plan_save(self, st, self._arc2_ht, request)
            except Exception as exc:  # noqa: BLE001 - a planning bug must not take the engine down
                log.error("arc2_fnx_plugins: state reload save failed: %r", exc)
                ht.record({"event": "save_skip", "req": request.request_id, "why": "error " + repr(exc)[:200]})
            st["kept"].pop(request.request_id, None)
        return stock_free(self, request, *args, **kwargs)

    def schedule(self, *args, **kwargs):
        st = self.__dict__.get("_arc2_sr")
        hst = self.__dict__.get("_arc2_ht")
        if st is not None and hst is not None:
            try:
                sweep_loads(self, st, hst)
            except Exception as exc:  # noqa: BLE001
                log.error("arc2_fnx_plugins: state reload sweep failed: %r", exc)
        out = stock_schedule(self, *args, **kwargs)
        if st is not None and hst is not None:
            try:
                emit_loads(self, st, hst, out)
                summary(self, st, hst)
            except Exception as exc:  # noqa: BLE001
                log.error("arc2_fnx_plugins: state reload emit failed: %r", exc)
            st["last_out"] = out
        return out

    for fn, orig in ((__init__, stock_init), (add_request, stock_add), (update_from_output, stock_ufo),
                     (_update_request_with_output, stock_upd), (_free_request, stock_free), (schedule, stock_schedule)):
        fn.__wrapped_original__ = orig
        fn.__qualname__ = getattr(orig, "__qualname__", fn.__qualname__)
    _free_request._arc2_sr = True
    cls.__init__, cls.add_request, cls.update_from_output = __init__, add_request, update_from_output
    cls._update_request_with_output, cls._free_request, cls.schedule = _update_request_with_output, _free_request, schedule
    return "on"


def install_no_stop_draft(ids: list[int]) -> str:
    """ARC2_FNX_NO_STOP_DRAFT=<id>[,<id>...] (e.g. 248046,248044): the greedy MTP drafter never proposes these
    tokens (their draft logits set to -inf before the argmax). v1reload-1031 refused 56 of its saves because an
    accepted draft was the stop token, so the step in flight fed the token after it. Exact: a greedy draft is verified
    as a one-hot proposal (accepted with the target's probability of that token, else the residual is sampled), so any
    draft choice leaves the output distribution unchanged; a stop token then comes as the step's last sampled token.
    Costs a rejected draft where the target stops. Probabilistic drafting and local-argmax drafters run stock."""
    from vllm.v1.worker.gpu.spec_decode import speculator as sp

    cls = sp.DraftModelSpeculator
    if getattr(cls.sample_draft, "_arc2_nsd", False):
        return "on"
    stock = cls.sample_draft

    def sample_draft(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step,
                     draft_logits, *args, **kwargs):
        if draft_logits is not None or getattr(self, "use_local_argmax_reduction", False) or args or kwargs:
            return stock(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step,
                         draft_logits, *args, **kwargs)
        logits = self.model.compute_logits(hidden_states)  # the stock greedy branch, plus the mask
        for t in ids:
            if t < logits.shape[-1]:
                logits[:, t] = float("-inf")
        sampled = logits.argmax(dim=-1)
        self._maybe_predict_acceptance(logits, idx_mapping, draft_step)
        return sampled

    sample_draft._arc2_nsd = True
    sample_draft.__wrapped_original__ = stock
    cls.sample_draft = sample_draft
    return "on"


def install() -> None:
    if _CFG["on"]:
        return
    if not ht._STATE["on"]:
        log.warning("arc2_fnx_plugins: state reload NOT installed: needs ARC2_FNX_HOST_TIER (host_tier.py)")
        return
    _CFG.update(on=True, frac=float(os.environ.get("ARC2_FNX_STATE_RELOAD_FRAC", "0.75")),
                ttl=float(os.environ.get("ARC2_FNX_STATE_RELOAD_TTL", "900")))
    sched = install_scheduler()
    ht.record({"event": "reload_install_process", "scheduler": sched, "frac": _CFG["frac"], "ttl": _CFG["ttl"]})
    log.warning("arc2_fnx_plugins: state reload %s (pid %d)", sched, os.getpid())
