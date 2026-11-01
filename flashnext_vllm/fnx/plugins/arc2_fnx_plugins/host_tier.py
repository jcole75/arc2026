"""Host-RAM swap tier for preempted requests (ARC2_FNX_HOST_TIER=<GiB per engine>): a running request that loses its KV
blocks to a preemption keeps its KV and recurrent state in page-locked host memory and resumes from there, instead of
vLLM recomputing its prompt and generated tokens.

Stock vLLM 0.30 (V1 scheduler) preempts running[-1] when allocate_slots fails for a running request: _preempt_request
frees every block and sets num_computed_tokens = 0, so the resume prefills the whole sequence again (up to ~98k tokens
on FN; eval60: 21 preemptions of 60-98k-token requests, most of FN's prefill under load).

Anchors (method wrappers, no source patching, so they compose with pause_in_place.py and preempt_log.py):
  swap-out  Scheduler._preempt_request, i.e. every preemption (the running pass's victim, pause_in_place's stall
            fallback). Before the stock free, a decode-phase victim's blocks in every KV cache group get host slots and
            an "out" op rides on this step's SchedulerOutput (attribute arc2_host_tier). The stock body then runs
            unchanged (blocks back to the pool, num_computed_tokens = 0, PREEMPTED, waiting.prepend_request,
            reset_preempted_req_ids), so until the resume commits the request is an ordinary recompute victim.
  copy out  the worker's GPUModelRunner.update_requests wrapper copies those blocks to host BEFORE the stock body (whose
            KV-block zeroer may already clear them for their next owner) and before this step's forward, on the
            forward's stream: the copy sees everything the in-flight step wrote (async scheduling) and none of the next
            owner's writes. No host sync.
  commit    Scheduler.schedule wrapper, before the stock body: once the victim's in-flight output has been delivered
            (num_stale_output_tokens == 0; the stock waiting pass holds such a request back anyway), num_computed_tokens
            is set to num_tokens - 1, the never-preempted value (KV and state cover every token but the last sampled
            one). The stock WAITING pass then takes its `num_computed_tokens > 0` branch (the KV-connector resume path):
            allocate_slots allocates every block for the full length, and the V2 runner re-adds the request as
            NewRequestData(prefill_token_ids = all tokens, block_ids, num_computed_tokens) with one token to prefill.
            Anything unexpected at this point (block counts, delivered tokens) -> not committed: stock recompute.
  copy in   after the stock body, every committed request admitted this step gets an "in" op: host -> its new blocks
            (worker: AFTER the stock update_requests, i.e. after the zeroing of new blocks, before the forward), then
            the MTP state columns are canonicalised (below). Its host slots are released one schedule() later.
What moves: FN's pool is one allocation packed block-outermost (kv_cache_utils: every group aliases from byte 0 and
block b is bytes [b*B, (b+1)*B), B = pool bytes / num_blocks, ~4.9 MB per TP rank at block 1,248). A block id belongs
to one group at a time, so whole B-byte blocks carry every group's pages: the 12 QSA INT4 KV + 12 indexer
compressed-key pages of each 1,248-token block (312 compressed rows per block), the MTP drafter's KV, the 6 GDN groups'
conv + SSM states in both MTP columns, the PLE short-conv state (2 columns) and the indexer raw-key ring block. Token
blocks past ceil(num_computed / block) (lookahead) are not copied. Refused (warning, tier off) unless the pool is one
block-outermost allocation.
MTP columns: after a verify step the valid SSM state is column num_accepted - 1 and the conv windows start at offset
num_accepted - 1 (vLLM's get_temporal_copy_spec / get_conv_copy_spec); a re-added request reads column 0 at offset 0
(MambaHybridModelState.add_request resets num_accepted to 1), so after the copy-in the worker moves them there, as
kv_roll.py does at a roll. num_accepted is the token count of the request's last output (len(new_token_ids)).
Lossless: the restored bytes are the computed bytes (ARC2_FNX_HOST_TIER_CHECK=1 compares per-block checksums taken at
copy-out and copy-in) and the request continues exactly as if it had kept its blocks: the next step reads the same KV
and state. Stock recompute is not bit-identical to that either way (its re-prefill runs prefill kernels over tokens
first computed by decode kernels).
Falls back to stock recompute when: the host tier is full, the victim is still prefilling (num_computed < num_tokens -
1), drop_stale_output, block counts are unexpected, or the in-flight output is not what the swap expected. Refused with
ARC2_FNX_ROLL (kv_roll moves tokens and blocks of PREEMPTED requests itself) and ARC2_FNX_GDN_STATE (int8 state +
scale views). V2 model runner only.
V2 layouts (ARC2_FNX_STATE_SLOTS, ARC2_FNX_GDN_SPEC_PRIVATE, ARC2_FNX_GDN_REPLAY; 1-Nov): the tier serves
state_reload.py's saves only (needs ARC2_FNX_STATE_RELOAD=1; preemptions stay stock). Those layouts keep state outside
the pool or give column 1 another meaning, so a save is canonicalised in place on the worker before its copy-out
(the request has finished; its blocks are about to be freed): per GDN layer under replay, the acc-counted buffer
entries are flushed into column 0 (gdn_replay's / gdn_spec_private's flush, fresh=0: the buffer is emptied) and the conv
window shifted by acc - 1; other state groups (and the PLE's private slots) as canonicalize below. Then only column 0
travels: its pool block, plus the private rows (state_slots' PLE column 0 and indexer ring) in one extra host slot per
save. At the load the rows go into the continuation's new private slots and every GDN layer's new column-1 buffer is
emptied (flush, fresh=1), so its first step reads column 0 as a fresh request's does.
Env: ARC2_FNX_HOST_TIER=<GiB per engine>, page-locked at its exact size (mmap + cudaHostRegister) and split over the
engine's TP ranks; ARC2_FNX_HOST_TIER_ENGINES=<dp ranks> (e.g. 0: only engine 0 swaps, an in-server A/B; every engine
logs the same counters); ARC2_FNX_HOST_TIER_LOG=<file>: JSON lines (install, out, commit, in, stock, fallback, gone,
finish, summary every 60 s, worker copy timings); ARC2_FNX_HOST_TIER_CHECK=1: checksums (syncs; diagnosis);
ARC2_FNX_HOST_TIER_TEXT=1: decoded text around each resume point when a swapped request finishes (diagnosis).
"""
from __future__ import annotations

import heapq
import json
import logging
import os
import time

log = logging.getLogger("vllm.arc2_fnx_plugins")

SUMMARY_EVERY_S = 60.0
TEXT_BEFORE, TEXT_AFTER, TEXT_MAX = 160, 320, 12
OP_ATTR = "arc2_host_tier"
# kv_roll rewrites PREEMPTED requests' tokens and blocks itself; int8 GDN state adds scale views per layer
REFUSED_WITH = ("ARC2_FNX_ROLL", "ARC2_FNX_GDN_STATE")
# state_slots / gdn_spec_private keep state columns outside the pool; GDN replay gives column 1 another meaning: with
# any of them the tier serves state reload saves only ("V2 layouts" above)
V2_WITH = ("ARC2_FNX_STATE_SLOTS", "ARC2_FNX_GDN_SPEC_PRIVATE", "ARC2_FNX_GDN_REPLAY")
_STATE = {"on": False, "gib": 0.0, "engines": None, "path": None, "check": False, "text": False, "v2": False,
          "slots": False, "replay": 0, "replay_flush": None}
PRIV_ALIGN = 256  # bytes: each private row's offset in a save's extra host slot
_TOK: dict = {}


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


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _dp_index(vllm_config) -> int:
    pc = vllm_config.parallel_config
    v = getattr(pc, "data_parallel_index", None)
    return int(v if v is not None else getattr(pc, "data_parallel_rank", 0) or 0)


def engine_enabled(vllm_config) -> bool:
    engines = _STATE["engines"]
    return engines is None or _dp_index(vllm_config) in engines


def pool_layout(kv_cache_config) -> tuple[int, int]:
    """(num_blocks, bytes per block) of a pool that is one allocation packed block-outermost; raises otherwise."""
    tensors = list(getattr(kv_cache_config, "kv_cache_tensors", None) or [])
    nb = int(kv_cache_config.num_blocks)
    sizes = {int(t.size) for t in tensors}
    if len(sizes) != 1:
        raise ValueError(f"KV cache tensors of sizes {sorted(sizes)}: not one backing allocation")
    raw = sizes.pop()
    if nb <= 0 or raw % nb:
        raise ValueError(f"{raw} pool bytes do not split into {nb} blocks")
    bpb = raw // nb
    if any(getattr(t, "host_resident", False) for t in tensors):
        raise ValueError("host-resident KV tensors")
    strides = {int(t.block_stride) for t in tensors if getattr(t, "block_stride", None) is not None}
    if strides - {bpb}:
        raise ValueError(f"block strides {sorted(strides)} B, pool block {bpb} B: not block-outermost")
    return nb, bpb


def capacity(kv_cache_config, tp: int, gib: float) -> tuple[int, int]:
    """(host slots, bytes per slot) for one TP rank: GiB per engine / TP ranks / bytes per pool block."""
    _, bpb = pool_layout(kv_cache_config)
    return int(gib * (1 << 30) / max(1, int(tp))) // bpb, bpb


# ----------------------------------------------------------------------------------------------- scheduler side
def type_name(t) -> str:
    """MambaType.GDN_ATTN / "GDN_ATTN" / None -> "GDN_ATTN" / "" (enum names and their reprs alike)."""
    return str(getattr(t, "name", t) if t is not None else "").rsplit(".", 1)[-1].upper()


def _classify(sched) -> tuple[list[dict], int]:
    """Per KV cache group: kind (token / mamba / ring, and with V2 layouts private) and its block counts; raises for
    groups the tier cannot move."""
    from vllm.v1.kv_cache_interface import MambaSpec

    groups = []
    num_spec = int(getattr(sched, "num_spec_tokens", 0) or 0)
    for gid, mgr in enumerate(sched.kv_cache_manager.coordinator.single_type_managers):
        spec = layer_spec(mgr.kv_cache_spec)
        name = type(spec).__name__
        private = getattr(mgr, "_arc2_private", None) or ("slots" if hasattr(mgr, "arc2_take") else None)
        if private:
            if not _STATE["v2"]:
                raise ValueError(f"group {gid} holds private state slots (state_slots.py)")
            # state_slots' PLE (one slot per MTP column) or indexer ring (one slot): slot ids, not pool blocks
            groups.append({"kind": "private", "sub": str(private), "per_req": 1 + num_spec if private == "ple" else 1,
                           "type": str(getattr(spec, "mamba_type", "") or "")})
            continue
        if isinstance(spec, MambaSpec):
            mode = str(getattr(spec, "mamba_cache_mode", "none") or "none")
            if mode != "none":
                raise ValueError(f"group {gid}: mamba_cache_mode {mode}")
            # gdn_spec_private's managers keep the spec's 1 + n columns, column 1 a private slot id
            groups.append({"kind": "mamba", "per_req": 1 + int(getattr(spec, "num_speculative_blocks", 0) or 0),
                           "type": str(getattr(spec, "mamba_type", "")),
                           "gdn": type_name(getattr(spec, "mamba_type", None)) == "GDN_ATTN",
                           "col1_private": bool(getattr(mgr, "_arc2_gdn_spec_mgr", False))})
        elif "CircularBuffer" in name or "KpoolTail" in name:
            groups.append({"kind": "ring", "per_req": 1})
        elif any(k in name for k in ("SlidingWindow", "ChunkedLocal", "HiSparse", "CrossAttention", "Sink")):
            raise ValueError(f"group {gid} is {name}: blocks are skipped or shared")
        else:
            groups.append({"kind": "token", "block": int(mgr.block_size)})
    return groups, len(groups)


def _stats(st) -> dict:
    return st["stats"]


def _release(st, slots) -> None:
    for s in slots:
        heapq.heappush(st["free"], int(s))


def _all_slots(rec) -> list:
    return [s for ss in rec["slots"] for s in ss]


def plan_out(sched, st, request, drop_stale_output: bool):
    """Reserve host slots for a preemption victim (its blocks are still allocated). (op, rec) or (None, reason)."""
    if not st["enabled"]:
        return None, "engine off"
    if _STATE["v2"]:
        return None, "v2 layout: reload saves only"
    if drop_stale_output:
        return None, "drop_stale_output"
    rid = request.request_id
    n, nc = int(request.num_tokens), int(request.num_computed_tokens)
    if nc < n - 1:
        return None, "prefilling"
    mgrs = sched.kv_cache_manager.coordinator.single_type_managers
    blocks = []
    for gid, g in enumerate(st["groups"]):
        bl = list(mgrs[gid].req_to_blocks.get(rid) or ())
        if any(getattr(b, "is_null", False) for b in bl):
            return None, f"null block in group {gid}"
        if g["kind"] == "token":
            need = _cdiv(nc, g["block"])  # the blocks holding computed (incl. in-flight) tokens
            if len(bl) < need:
                return None, f"group {gid}: {len(bl)} blocks for {nc} tokens"
            bl = bl[:need]
        elif len(bl) != g["per_req"]:
            return None, f"group {gid}: {len(bl)} state blocks, expected {g['per_req']}"
        blocks.append([int(b.block_id) for b in bl])
    total = sum(len(b) for b in blocks)
    if total > len(st["free"]):
        return None, f"host full ({total} blocks, {len(st['free'])} free)"
    slots = [[heapq.heappop(st["free"]) for _ in b] for b in blocks]
    inflight = int(getattr(request, "num_output_placeholders", 0) or 0) > 0 or \
        int(getattr(request, "num_in_flight_tokens", 0) or 0) > 0
    rec = {"blocks": blocks, "slots": slots, "tokens": n, "computed": nc, "inflight": inflight,
           "acc_before": int(getattr(request, "_arc2_ht_acc", 1) or 1), "t": time.monotonic(), "armed": False}
    op = {"kind": "out", "req": rid, "pairs": [(b, s) for bl, sl in zip(blocks, slots) for b, s in zip(bl, sl)]}
    return op, rec


def preempt_hook(sched, stock, request, timestamp, drop_stale_output=False):
    st = sched.__dict__.get("_arc2_ht")
    if st is None:
        return stock(sched, request, timestamp, drop_stale_output)
    rid = request.request_id
    try:
        op, rec = plan_out(sched, st, request, drop_stale_output)
    except Exception as exc:  # noqa: BLE001 - a planning bug must not take the engine down: stock recompute
        op, rec = None, "error " + repr(exc)[:200]
    n, nc = int(request.num_tokens), int(request.num_computed_tokens)
    stock(sched, request, timestamp, drop_stale_output)  # stock free + PREEMPTED + waiting.prepend_request
    s = _stats(st)
    s["preempt"] += 1
    if op is None:
        s["stock"] += 1
        s["stock_tokens"] += n
        request._arc2_ht_acc = 1  # a recompute rewrites every state column from its prefill
        record({"event": "stock", "req": rid, "tokens": n, "computed": nc, "why": rec, "dp": st["dp"]})
        return None
    st["ops"].append(op)
    st["swapped"][rid] = rec
    s["swap_out"] += 1
    s["swap_out_blocks"] += len(op["pairs"])
    used = st["cap"] - len(st["free"])
    s["host_peak_blocks"] = max(s["host_peak_blocks"], used)
    record({"event": "out", "req": rid, "tokens": n, "computed": nc, "inflight": rec["inflight"],
            "blocks": len(op["pairs"]), "host_used": used, "host_cap": st["cap"], "dp": st["dp"],
            "running": len(sched.running), "waiting": len(sched.waiting)})
    return None


def _fallback(st, rid, rec, why) -> None:
    st["swapped"].pop(rid, None)
    _release(st, _all_slots(rec))
    _stats(st)["fallback"] += 1
    record({"event": "fallback", "req": rid, "why": why, "dp": st["dp"]})


def commit(sched, st, request, rec) -> None:
    """The in-flight output is delivered: resume at num_tokens - 1 computed tokens, or fall back to recompute."""
    rid = request.request_id
    n = int(request.num_tokens)
    delivered = n - rec["tokens"]
    acc = int(getattr(request, "_arc2_ht_acc", 1) or 1)
    target = n - 1
    why = None
    if delivered < 0 or delivered > 1 + st["num_spec"]:
        why = f"{delivered} tokens delivered since the swap"
    elif rec["inflight"] and delivered == 0:
        why = "in-flight step delivered nothing"
    elif rec["inflight"] and acc != delivered:
        why = f"last output {acc} tokens, {delivered} delivered"
    elif target > rec["computed"] or target < 1:
        why = f"resume at {target}, {rec['computed']} computed at the swap"
    elif acc > st["num_spec"] + 1:
        why = f"acc {acc}"
    if why is None:
        for g, bl in zip(st["groups"], rec["blocks"]):
            if g["kind"] == "token" and len(bl) * g["block"] < target:
                why = f"{len(bl)} blocks of {g['block']} for {target} tokens"
                break
    if why is not None or int(request.num_computed_tokens) != 0:
        _fallback(st, rid, rec, why or f"num_computed_tokens {request.num_computed_tokens}")
        return
    request.num_computed_tokens = target
    request._arc2_ht_acc = 1  # canonical after the copy-in
    rec.update(armed=True, target=target, acc=acc)
    s = _stats(st)
    s["commits"] += 1
    s["saved_tokens"] += target
    record({"event": "commit", "req": rid, "tokens": n, "target": target, "acc": acc, "delivered": delivered,
            "waited_s": round(time.monotonic() - rec["t"], 3), "dp": st["dp"]})


def sweep(sched, st) -> None:
    """Before the stock schedule(): release last step's swap-in slots, drop finished victims, commit drained ones."""
    from vllm.v1.request import RequestStatus

    if st["release_next"]:
        _release(st, st["release_next"])
        st["release_next"] = []
    for rid, rec in list(st["swapped"].items()):
        req = sched.requests.get(rid)
        if req is None or req.is_finished():
            st["swapped"].pop(rid)
            _release(st, _all_slots(rec))
            _stats(st)["gone"] += 1
            record({"event": "gone", "req": rid, "armed": rec["armed"], "dp": st["dp"]})
        elif not rec["armed"] and req.status == RequestStatus.PREEMPTED and \
                int(getattr(req, "num_stale_output_tokens", 0) or 0) == 0:
            commit(sched, st, req, rec)


def emit_swap_ins(sched, st, out) -> None:
    """After the stock schedule(): an "in" op for every committed request it admitted."""
    for nrd in getattr(out, "scheduled_new_reqs", None) or ():
        rid = nrd.req_id
        rec = st["swapped"].get(rid)
        if rec is None:
            continue
        if not rec["armed"]:  # admitted before the commit: an ordinary recompute
            _fallback(st, rid, rec, "admitted uncommitted")
            continue
        nct = int(nrd.num_computed_tokens)
        new = [list(b) for b in nrd.block_ids]
        pairs, mamba, why = [], {}, None
        if nct != rec["target"]:
            why = f"admitted at {nct} computed, committed {rec['target']}"
        for gid, (g, old, sl) in enumerate(zip(st["groups"], rec["blocks"], rec["slots"])):
            if why:
                break
            nb = new[gid] if gid < len(new) else []
            if g["kind"] == "token":
                k = _cdiv(rec["target"], g["block"])
                if k > len(old) or k > len(nb):
                    why = f"group {gid}: {k} blocks to restore, {len(old)} saved, {len(nb)} new"
            else:
                k = len(old)
                if len(nb) != k:
                    why = f"group {gid}: {len(nb)} new state blocks, {k} saved"
                elif g["kind"] == "mamba":
                    mamba[gid] = [int(b) for b in nb]
            pairs += [(int(s), int(b)) for s, b in zip(sl[:k], nb[:k])]
        if why:
            # the request now runs with computed tokens it does not have: loud, and counted (never seen in the stubs)
            log.error("arc2_fnx_plugins: host tier swap-in of %s refused: %s", rid, why)
            record({"event": "in_error", "req": rid, "why": why, "dp": st["dp"]})
            st["swapped"].pop(rid)
            _release(st, _all_slots(rec))
            _stats(st)["in_errors"] += 1
            continue
        st["ops"].append({"kind": "in", "req": rid, "pairs": pairs, "acc": rec["acc"], "mamba": mamba})
        st["swapped"].pop(rid)
        st["release_next"] += _all_slots(rec)
        s = _stats(st)
        s["swap_in"] += 1
        s["swap_in_blocks"] += len(pairs)
        st["history"].setdefault(rid, []).append(rec["target"])
        record({"event": "in", "req": rid, "computed": nct, "blocks": len(pairs), "acc": rec["acc"],
                "swapped_s": round(time.monotonic() - rec["t"], 3), "dp": st["dp"]})


def step_stats(st, out) -> None:
    s = _stats(st)
    s["steps"] += 1
    nst = getattr(out, "num_scheduled_tokens", None) or {}
    spec = getattr(out, "scheduled_spec_decode_tokens", None) or {}
    s["sched_tokens"] += int(getattr(out, "total_num_scheduled_tokens", 0) or 0)
    s["prefill_tokens"] += sum(int(k) for r, k in nst.items() if int(k) > 1 + len(spec.get(r, ())))


def summary(sched, st, force: bool = False) -> None:
    now = time.monotonic()
    if not force and now - st["last_summary"] < SUMMARY_EVERY_S:
        return
    st["last_summary"] = now
    s = dict(_stats(st))
    s.update(event="summary", dp=st["dp"], enabled=st["enabled"], swapped_now=len(st["swapped"]),
             host_used=st["cap"] - len(st["free"]), host_cap=st["cap"], running=len(sched.running),
             waiting=len(sched.waiting))
    record(s)
    log.warning("arc2_fnx_plugins: host tier dp%d %s: preempt %d (swap %d, stock %d), in %d, fallback %d, saved %d "
                "tokens, stock recompute %d tokens, gen %d, prefill %d, host %d/%d", st["dp"],
                "on" if st["enabled"] else "off", s["preempt"], s["swap_out"], s["stock"], s["swap_in"],
                s["fallback"], s["saved_tokens"], s["stock_tokens"], s["gen_tokens"], s["prefill_tokens"],
                s["host_used"], st["cap"])


def _tokenizer(sched):
    if "t" not in _TOK:
        _TOK["t"] = None
        try:
            from transformers import AutoTokenizer

            mc = sched.vllm_config.model_config
            _TOK["t"] = AutoTokenizer.from_pretrained(mc.tokenizer, trust_remote_code=bool(
                getattr(mc, "trust_remote_code", False)))
        except Exception as exc:  # noqa: BLE001 - diagnosis only
            _TOK["error"] = repr(exc)[:200]
    return _TOK["t"]


def finish_hook(sched, request) -> None:
    st = sched.__dict__.get("_arc2_ht")
    if st is None:
        return
    rid = request.request_id
    rec = st["swapped"].pop(rid, None)
    if rec is not None:
        _release(st, _all_slots(rec))
        _stats(st)["gone"] += 1
        record({"event": "gone", "req": rid, "armed": rec["armed"], "dp": st["dp"]})
    points = st["history"].pop(rid, None)
    if not points:
        return
    info = {"event": "finish", "req": rid, "tokens": int(request.num_tokens), "prompt": int(request.num_prompt_tokens),
            "output": int(request.num_output_tokens), "resumes": points, "status": str(request.status),
            "dp": st["dp"]}
    if _STATE["text"] and st["texts"] < TEXT_MAX:
        st["texts"] += 1
        tok, ids = _tokenizer(sched), list(request._all_token_ids)
        info["windows"] = []
        for p in points:
            before, after = ids[max(0, p - TEXT_BEFORE):p + 1], ids[p + 1:p + 1 + TEXT_AFTER]
            if tok is not None:
                info["windows"].append({"at": p, "before": tok.decode(before), "after": tok.decode(after)})
            else:
                info["windows"].append({"at": p, "before_ids": before, "after_ids": after,
                                        "tokenizer": _TOK.get("error")})
    record(info)


def install_scheduler() -> str:
    from vllm.v1.core.sched import scheduler as sched_mod

    cls = sched_mod.Scheduler
    if getattr(cls._preempt_request, "_arc2_ht", False):
        return "on"
    stock_init, stock_preempt = cls.__init__, cls._preempt_request
    stock_schedule, stock_update = cls.schedule, cls._update_request_with_output
    stock_free = cls._free_request

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        info = {"event": "install", "gib": _STATE["gib"], "v2": _STATE["v2"]}
        try:
            info["dp"] = dp = _dp_index(self.vllm_config)
            if not getattr(self, "use_v2_model_runner", False):
                raise ValueError("V1 model runner")
            groups, _ = _classify(self)
            tp = int(self.vllm_config.parallel_config.tensor_parallel_size)
            enabled = engine_enabled(self.vllm_config)
            cap, bpb = capacity(self.kv_cache_config, tp, _STATE["gib"])
            if enabled and cap <= 0:
                raise ValueError(f"{_STATE['gib']} GiB holds no {bpb}-byte block per TP rank")
            st = {"enabled": enabled, "dp": dp, "groups": groups, "cap": cap if enabled else 0, "bpb": bpb,
                  "free": list(range(cap)) if enabled else [], "num_spec": int(getattr(self, "num_spec_tokens", 0)),
                  "swapped": {}, "ops": [], "release_next": [], "history": {}, "texts": 0,
                  "last_summary": time.monotonic(),
                  "stats": dict.fromkeys(("preempt", "swap_out", "swap_out_blocks", "commits", "swap_in",
                                          "swap_in_blocks", "stock", "stock_tokens", "fallback", "gone", "in_errors",
                                          "saved_tokens", "steps", "sched_tokens", "prefill_tokens", "gen_tokens",
                                          "host_peak_blocks"), 0)}
            self._arc2_ht = st
            info.update(enabled=enabled, tp=tp, host_slots=st["cap"], block_bytes=bpb,
                        host_gib_per_rank=round(st["cap"] * bpb / (1 << 30), 3), num_blocks=int(self.kv_cache_config.num_blocks),
                        groups=[g["kind"] for g in groups], num_spec=st["num_spec"])
        except Exception as exc:  # noqa: BLE001 - no tier on this engine: stock preemption
            self._arc2_ht = None
            info["error"] = repr(exc)[:300]
        record(info)
        log.warning("arc2_fnx_plugins: host tier %s (pid %d)", info, os.getpid())

    def _preempt_request(self, request, timestamp, drop_stale_output=False):
        return preempt_hook(self, stock_preempt, request, timestamp, drop_stale_output)

    def schedule(self, *args, **kwargs):
        st = self.__dict__.get("_arc2_ht")
        if st is not None:
            try:
                sweep(self, st)
            except Exception as exc:  # noqa: BLE001
                log.error("arc2_fnx_plugins: host tier sweep failed: %r", exc)
        out = stock_schedule(self, *args, **kwargs)
        if st is not None:
            try:
                emit_swap_ins(self, st, out)
                step_stats(st, out)
                summary(self, st)
            except Exception as exc:  # noqa: BLE001
                log.error("arc2_fnx_plugins: host tier emit failed: %r", exc)
            if st["ops"]:  # the "out" ops of this step's preemptions and the "in" ops of its resumes
                setattr(out, OP_ATTR, st["ops"])
                st["ops"] = []
        return out

    def _update_request_with_output(self, request, new_token_ids, *args, **kwargs):
        if new_token_ids:  # tokens of the step just finished: 1 + accepted drafts (the GDN column now valid)
            request._arc2_ht_acc = len(new_token_ids)
        out = stock_update(self, request, new_token_ids, *args, **kwargs)
        st = self.__dict__.get("_arc2_ht")
        if st is not None:
            try:
                st["stats"]["gen_tokens"] += len(out[0])
            except Exception:  # noqa: BLE001
                pass
        return out

    def _free_request(self, request, *args, **kwargs):
        try:
            finish_hook(self, request)
        except Exception as exc:  # noqa: BLE001
            log.error("arc2_fnx_plugins: host tier finish hook failed: %r", exc)
        return stock_free(self, request, *args, **kwargs)

    for fn, orig in ((__init__, stock_init), (_preempt_request, stock_preempt), (schedule, stock_schedule),
                     (_update_request_with_output, stock_update), (_free_request, stock_free)):
        fn.__wrapped_original__ = orig
        fn.__qualname__ = getattr(orig, "__qualname__", fn.__qualname__)
    _preempt_request._arc2_ht = True
    cls.__init__, cls._preempt_request, cls.schedule = __init__, _preempt_request, schedule
    cls._update_request_with_output, cls._free_request = _update_request_with_output, _free_request
    return "on"


# -------------------------------------------------------------------------------------------------- worker side
def _runs(pairs) -> list:
    """[(a, b), ...] -> [[a0, b0, k], ...]: runs where both sides are consecutive (one copy each)."""
    out: list = []
    for a, b in pairs:
        a, b = int(a), int(b)
        if out and out[-1][0] + out[-1][2] == a and out[-1][1] + out[-1][2] == b:
            out[-1][2] += 1
        else:
            out.append([a, b, 1])
    return out


def alloc_host(rows: int, cols: int, pin: bool):
    """A [rows, cols] uint8 host tensor, page-locked at its exact size when pin (torch's pinned allocator would round
    it up to a power of two); (tensor, how)."""
    import mmap

    import numpy as np
    import torch

    nbytes = rows * cols
    owner = np.frombuffer(mmap.mmap(-1, nbytes), dtype=np.uint8)  # the array keeps the mapping alive
    t = torch.from_numpy(owner).view(rows, cols)
    if not pin:
        return t, "pageable"
    rc = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), nbytes, 0)
    if getattr(rc, "value", rc) == 0 and t.is_pinned():
        return t, "registered"
    log.warning("arc2_fnx_plugins: host tier cudaHostRegister of %.2f GB failed (%s); torch pinned allocator",
                nbytes / 1e9, rc)
    del t, owner
    return torch.empty((rows, cols), dtype=torch.uint8, pin_memory=True), "torch-pinned"


_KNOWN_KINDS = {"GDN_ATTN": ("conv", "temporal"), "SHORT_CONV": ("conv",)}


def layer_spec(spec, layer_name=None):
    """A group's spec for one layer: the worker's groups may carry UniformTypeKVCacheSpecs (a dict of per-layer specs)
    where the scheduler's managers hold the plain spec (box, 29-Oct: the worker saw no MambaSpec group at all)."""
    specs = getattr(spec, "kv_cache_specs", None)
    if isinstance(specs, dict) and specs:
        return specs.get(layer_name) or next(iter(specs.values()))
    return spec


def mamba_type_of(spec, layer_name=None):
    """The layer's mamba_type if its spec is a Mamba-type state spec, else None."""
    from vllm.v1.kv_cache_interface import MambaSpec

    s = layer_spec(spec, layer_name)
    return s.mamba_type if isinstance(s, MambaSpec) or getattr(s, "mamba_type", None) is not None else None


def _state_kinds(runner, groups) -> dict:
    """mamba_type -> ('conv' | 'temporal', ...) in the layer's state order, from the model's copy funcs."""
    from vllm.model_executor.layers.mamba import mamba_utils as mu

    types = {mamba_type_of(g.kv_cache_spec, n) for g in groups for n in g.layer_names} - {None}
    funcs = None
    for owner in (getattr(getattr(runner, "model_state", None), "model", None), getattr(runner, "model", None)):
        fn = getattr(owner, "get_mamba_state_copy_funcs", None)
        if fn is not None:
            try:
                funcs = fn(types)
                break
            except Exception:  # noqa: BLE001
                continue
    kinds = {}
    for t in types:
        if funcs is not None and t in funcs:
            ks = []
            for f in funcs[t]:
                if f is mu.get_temporal_copy_spec:
                    ks.append("temporal")
                elif f is mu.get_conv_copy_spec:
                    ks.append("conv")
                else:
                    raise ValueError(f"{t}: state copy func {getattr(f, '__name__', f)}")
            kinds[t] = tuple(ks)
        else:
            name = str(getattr(t, "name", t)).rsplit(".", 1)[-1]
            if name not in _KNOWN_KINDS:
                raise ValueError(f"no state copy funcs for {t}")
            kinds[t] = _KNOWN_KINDS[name]
    return kinds


def _private_kind(spec):
    """With ARC2_FNX_STATE_SLOTS: "ple" / "ring" for the groups state_slots.py moves out of the pool (its
    _is_private_spec), else None."""
    if not _STATE["slots"]:
        return None
    s = layer_spec(spec)
    name = type(s).__name__
    if "CircularBuffer" in name:
        return "ring"
    if name == "MambaSpec" and type_name(getattr(s, "mamba_type", None)) == "SHORT_CONV":
        return "ple"
    return None


def _layer_tensors(layer) -> list:
    cache = getattr(layer, "kv_cache", None)
    return [t for t in (cache if isinstance(cache, (list, tuple)) else [cache]) if getattr(t, "ndim", 0)]


def _replay_flush():
    """gdn_replay.replay_flush(ssm, slot0, slot1, acc, fresh, B), looked up at call time: gdn_spec_private swaps its
    own (column 1 in the private buffer) into that module global."""
    fn = _STATE["replay_flush"]
    if fn is None:
        from . import gdn_replay as gr

        def fn(*args):
            return gr.replay_flush(*args)

        _STATE["replay_flush"] = fn
    return fn


class WorkerTier:
    """One TP rank's host slots and the pool's [num_blocks, bytes] view."""

    def __init__(self, runner, cap: int, bpb: int):
        import torch

        from vllm.model_executor.layers.mamba import mamba_utils as mu

        caches = [c for c in (getattr(runner, "kv_caches", None) or []) if isinstance(c, torch.Tensor)]
        if not caches:
            raise ValueError("no KV caches")
        storage = caches[0].untyped_storage()
        ptrs = {c.untyped_storage().data_ptr() for c in caches}
        if _STATE["v2"] and len(ptrs) > 1:  # private state tensors (state_slots) beside the pool: the pool is the largest
            storage = max((c.untyped_storage() for c in caches), key=lambda s: s.nbytes())
        elif ptrs != {storage.data_ptr()}:
            raise ValueError(f"KV caches in {len(ptrs)} allocations")
        nb = int(runner.kv_cache_config.num_blocks)
        if storage.nbytes() != nb * bpb:
            raise ValueError(f"KV allocation {storage.nbytes()} B, expected {nb} x {bpb}")
        dev = caches[0].device
        self.blocks = torch.empty(0, dtype=torch.uint8, device=dev).set_(storage).view(nb, bpb)
        self.cuda = dev.type == "cuda"
        t0 = time.time()
        self.host, self.host_kind = alloc_host(cap, bpb, self.cuda)
        self.alloc_s = round(time.time() - t0, 2)
        self.cap, self.bpb = cap, bpb
        # MTP canonicalisation plan: per Mamba group, the state kinds and every layer's state views
        groups = runner.kv_cache_config.kv_cache_groups
        kinds = _state_kinds(runner, groups)
        ctx = runner.compilation_config.static_forward_context
        self.group_specs = [type(g.kv_cache_spec).__name__ for g in groups]
        self.plan = {}  # gid -> [(state kinds, state views) per layer]
        for gid, g in enumerate(groups):
            layers = []
            for name in g.layer_names:
                mt = mamba_type_of(g.kv_cache_spec, name)
                if mt is None:
                    continue
                ks = kinds[mt]
                states = getattr(ctx[name], "kv_cache", None)
                if not isinstance(states, (list, tuple)) or len(states) != len(ks):
                    raise ValueError(f"{name}: {type(states).__name__} state views, expected {len(ks)}")
                layers.append((ks, tuple(states)))
            if layers:
                if len(layers) != len(g.layer_names):
                    raise ValueError(f"group {gid}: {len(layers)} of {len(g.layer_names)} layers are Mamba-type")
                self.plan[gid] = layers
        self.dim_first = bool(mu.is_conv_state_dim_first())
        self.pending: list = []
        self.sums: dict = {}
        self.gdn: dict = {}  # V2: gid -> each layer's SSM view, for groups whose column 1 is replay's buffer
        self.priv: dict = {}  # V2: gid -> [(private [S, ...] tensor, offset, bytes)] of a save's row slot
        self.priv_bytes = 0
        if _STATE["v2"]:
            self._init_v2(groups, ctx)
        try:
            from vllm.distributed import get_tensor_model_parallel_rank

            self.tp_rank = int(get_tensor_model_parallel_rank())
        except Exception:  # noqa: BLE001
            self.tp_rank = 0

    def _init_v2(self, groups, ctx) -> None:
        """V2 layouts: the SSM views of GDN groups under replay, and where each private group's column-0 rows go in a
        save's extra host slot (raises if they do not fit one slot)."""
        off = 0
        for gid, g in enumerate(groups):
            if _private_kind(g.kv_cache_spec):
                rows = []
                for name in g.layer_names:
                    for t in _layer_tensors(ctx[name]):
                        n = t[0].numel() * t.element_size()
                        rows.append((t, off, n))
                        off += -(-n // PRIV_ALIGN) * PRIV_ALIGN
                self.priv[gid] = rows
            elif gid in self.plan and _STATE["replay"] and \
                    type_name(mamba_type_of(g.kv_cache_spec, g.layer_names[0])) == "GDN_ATTN":
                self.gdn[gid] = [states[kinds.index("temporal")] for kinds, states in self.plan[gid]]
        if off > self.bpb:
            raise ValueError(f"private state rows take {off} B, more than one {self.bpb}-byte host slot")
        self.priv_bytes = off

    def _flush(self, gid: int, s0: int, s1: int, acc: int, fresh: int) -> int:
        """Replay flush of one request's rows in every layer of a GDN group (fresh=0: buffer -> column 0, then empty;
        fresh=1: empty only)."""
        import torch

        layers = self.gdn[gid]
        dev = layers[0].device
        args = [torch.tensor([int(v)], dtype=torch.int32).to(dev, non_blocking=self.cuda) for v in (s0, s1, acc, fresh)]
        fn = _replay_flush()
        for ssm in layers:
            fn(ssm, *args, int(_STATE["replay"]))
        return len(layers)

    def canon_v2(self, v2: dict) -> int:
        """In place, before a save's copy-out: each state group's valid column into column 0 (GDN under replay: its
        buffer flushed into the checkpoint), conv windows to offset 0. v2: {"acc", "mamba": {gid: ids}, "priv":
        {gid: slot ids}} (every column's id; the PLE's private slots canonicalise like a pool group's blocks)."""
        acc = int(v2["acc"])
        o, n = acc - 1, 0
        cols = {int(g): list(ids) for g, ids in (v2.get("mamba") or {}).items()}
        cols.update({int(g): list(ids) for g, ids in (v2.get("priv") or {}).items() if int(g) in self.plan})
        for gid, ids in cols.items():
            if gid not in self.plan:
                raise RuntimeError(f"state group {gid} unknown to this worker (its Mamba groups: {sorted(self.plan)})")
            if acc > len(ids):
                raise RuntimeError(f"group {gid}: {len(ids)} state columns, {acc} accepted")
            b0 = ids[0]
            if gid in self.gdn:
                n += self._flush(gid, b0, ids[1], acc, 0)
            for kinds, states in self.plan[gid]:
                for state, kind in zip(states, kinds):
                    if kind == "temporal":
                        if gid in self.gdn or acc <= 1:
                            continue
                        state[b0].copy_(state[ids[acc - 1]])
                    elif acc <= 1:
                        continue
                    elif self.dim_first:
                        w = state.shape[2]
                        state[b0, :, :w - o].copy_(state[b0, :, o:].clone())
                    else:
                        w = state.shape[1]
                        state[b0, :w - o].copy_(state[b0, o:].clone())
                    n += 1
        return n

    def priv_out(self, priv: dict, slot: int) -> int:
        """Each private group's column-0 row (slot ids[0]) into host slot `slot`."""
        import torch

        n = 0
        for gid, ids in priv.items():
            for t, off, nb in self.priv[int(gid)]:  # (a state view may be strided: its row is gathered first)
                self.host[slot, off:off + nb].copy_(t[int(ids[0])].contiguous().view(-1).view(torch.uint8),
                                                    non_blocking=True)
                n += 1
        return n

    def priv_in(self, priv: dict, slot: int) -> int:
        """Host slot `slot` into each private group's new column-0 row."""
        import torch

        n = 0
        for gid, ids in priv.items():
            for t, off, nb in self.priv[int(gid)]:
                row = t[int(ids[0])]
                row.copy_(self.host[slot, off:off + nb].view(t.dtype).view(row.shape), non_blocking=True)
                n += 1
        return n

    def close(self) -> None:
        import torch

        if self.host_kind == "registered":
            try:
                torch.cuda.cudart().cudaHostUnregister(self.host.data_ptr())
            except Exception:  # noqa: BLE001
                pass
        self.host = None

    # -- copies (current stream: the forward's) ---------------------------------------------------------------
    def copy_out(self, pairs) -> None:
        for g, s, k in _runs(pairs):
            self.host[s:s + k].copy_(self.blocks[g:g + k], non_blocking=True)

    def copy_in(self, pairs) -> None:
        for s, g, k in _runs(pairs):
            self.blocks[g:g + k].copy_(self.host[s:s + k], non_blocking=True)

    def canonicalize(self, mamba: dict, acc: int) -> int:
        """Column acc - 1's SSM state to column 0, conv windows from offset acc - 1 to 0, in the new blocks."""
        if acc <= 1:
            return 0
        o, n = acc - 1, 0
        missing = [g for g in mamba if int(g) not in self.plan]
        if missing:
            raise RuntimeError(f"state groups {missing} unknown to this worker (its Mamba groups: {sorted(self.plan)})")
        for gid, ids in mamba.items():
            if acc > len(ids):
                raise RuntimeError(f"group {gid}: {len(ids)} state blocks, {acc} accepted")
            b0, bsrc = ids[0], ids[acc - 1]
            for kinds, states in self.plan[int(gid)]:
                for state, kind in zip(states, kinds):
                    if kind == "temporal":
                        state[b0].copy_(state[bsrc])
                    elif self.dim_first:
                        w = state.shape[2]
                        state[b0, :, :w - o].copy_(state[b0, :, o:].clone())
                    else:
                        w = state.shape[1]
                        state[b0, :w - o].copy_(state[b0, o:].clone())
                    n += 1
        return n

    def _sums(self, ids: list):
        """Per-block sums of 32-bit words, in the order of ids; contiguous runs, never a gathered copy of the blocks."""
        import torch

        parts = []
        for g, _, k in _runs([(b, i) for i, b in enumerate(ids)]):
            rows = self.blocks[g:g + k]
            rows = rows.view(torch.int32) if self.bpb % 4 == 0 else rows
            parts.append(rows.sum(dim=1, dtype=torch.int64))
        return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.int64, device=self.blocks.device)

    def _events(self):
        if not self.cuda:
            return None
        import torch

        e = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        e[0].record()
        return e

    def run(self, ops, phase: str) -> None:
        for op in ops:
            if op.get("kind") != phase:
                continue
            info = {"event": "copy_" + phase, "req": op["req"], "blocks": len(op["pairs"])}
            v2 = op.get("v2")
            try:
                ev = self._events()
                if phase == "out":
                    if v2:  # a reload save: canonical in place first (the request has finished)
                        info["states"] = self.canon_v2(v2)
                    self.copy_out(op["pairs"])
                    if v2 and v2.get("priv_slot") is not None:
                        info["priv"] = self.priv_out(v2.get("priv") or {}, int(v2["priv_slot"]))
                    if _STATE["check"]:
                        self.sums[op["req"]] = ({s: i for i, (_, s) in enumerate(op["pairs"])},
                                                self._sums([g for g, _ in op["pairs"]]))
                        while len(self.sums) > 512:
                            self.sums.pop(next(iter(self.sums)))
                else:
                    self.copy_in(op["pairs"])
                    if _STATE["check"]:
                        info["check"] = self.check(op)
                    if v2:
                        if v2.get("priv_slot") is not None:
                            info["priv"] = self.priv_in(v2.get("priv") or {}, int(v2["priv_slot"]))
                        info["emptied"] = sum(self._flush(int(g), c[0], c[1], 1, 1)
                                              for g, c in (v2.get("gdn") or {}).items())
                    info["states"] = self.canonicalize(op.get("mamba") or {}, int(op.get("acc", 1)))
                    info["acc"] = int(op.get("acc", 1))
                if ev is not None:
                    ev[1].record()
                    self.pending.append((ev, info))
                elif self.tp_rank == 0:
                    record(info)
            except Exception as exc:  # noqa: BLE001 - loud; the request continues with whatever its blocks hold
                info["error"] = repr(exc)[:300]
                log.error("arc2_fnx_plugins: host tier %s failed for %s: %r", phase, op.get("req"), exc)
                record(info)

    def check(self, op) -> str:
        saved = self.sums.pop(op["req"], None)
        if saved is None:
            return "no checksum"
        pos, src = saved
        idx = [pos[s] for s, _ in op["pairs"]]
        dst = self._sums([g for _, g in op["pairs"]])
        a, b = src[idx].cpu(), dst.cpu()
        bad = [i for i in range(len(idx)) if int(a[i]) != int(b[i])]
        return "ok" if not bad else f"mismatch in {len(bad)} of {len(idx)} blocks (first pair {op['pairs'][bad[0]]})"

    def poll(self) -> None:
        keep = []
        for ev, info in self.pending:
            if not ev[1].query():
                keep.append((ev, info))
                continue
            ms = ev[0].elapsed_time(ev[1])
            info.update(ms=round(ms, 3), gb=round(info["blocks"] * self.bpb / 1e9, 4),
                        gb_s=round(info["blocks"] * self.bpb / 1e6 / ms, 2) if ms > 0 else None)
            if self.tp_rank == 0 or "error" in info or str(info.get("check", "ok")) != "ok":
                record(info)
        self.pending = keep[-256:]


def install_worker() -> str:
    try:
        from vllm.v1.worker.gpu import model_runner as mr
    except Exception as exc:  # noqa: BLE001
        return f"no V2 runner: {exc!r}"[:200]
    cls = mr.GPUModelRunner
    if getattr(cls.update_requests, "_arc2_ht", False):
        return "on"
    stock_init_kv, stock_update = cls.initialize_kv_cache, cls.update_requests

    def initialize_kv_cache(self, kv_cache_config, *args, **kwargs):
        out = stock_init_kv(self, kv_cache_config, *args, **kwargs)
        profiling = kwargs.get("is_profiling", args[0] if args else False)
        if profiling or not engine_enabled(self.vllm_config):
            return out
        old = self.__dict__.get("_arc2_ht")
        if old is not None:
            old.close()
        tp = int(self.vllm_config.parallel_config.tensor_parallel_size)
        cap, bpb = capacity(self.kv_cache_config, tp, _STATE["gib"])
        # raises (the server does not start) rather than serve swap ops it cannot hold
        wt = WorkerTier(self, cap, bpb)
        self._arc2_ht = wt
        info = {"event": "worker_install", "dp": _dp_index(self.vllm_config), "tp_rank": wt.tp_rank, "host_slots": cap,
                "block_bytes": bpb, "host_gb": round(cap * bpb / 1e9, 3), "host": wt.host_kind,
                "alloc_s": wt.alloc_s, "mamba_groups": sorted(wt.plan), "conv_dim_first": wt.dim_first,
                "group_specs": wt.group_specs, "v2": _STATE["v2"], "replay_groups": sorted(wt.gdn),
                "private_groups": sorted(wt.priv), "private_row_bytes": wt.priv_bytes}
        record(info)
        log.warning("arc2_fnx_plugins: host tier worker %s (pid %d)", info, os.getpid())
        return out

    def update_requests(self, scheduler_output, *args, **kwargs):
        ops = getattr(scheduler_output, OP_ATTR, None)
        wt = self.__dict__.get("_arc2_ht")
        if ops and wt is None:
            log.error("arc2_fnx_plugins: host tier ops for a worker without a tier (%d ops)", len(ops))
        if ops and wt is not None:
            wt.run(ops, "out")  # before the stock body: its zeroer may clear these blocks for their next owner
        out = stock_update(self, scheduler_output, *args, **kwargs)
        if wt is not None:
            if ops:
                wt.run(ops, "in")  # after the zeroing of the new blocks, before the forward
            if wt.pending:
                wt.poll()
        return out

    initialize_kv_cache.__wrapped_original__ = stock_init_kv
    update_requests.__wrapped_original__ = stock_update
    update_requests._arc2_ht = True
    cls.initialize_kv_cache, cls.update_requests = initialize_kv_cache, update_requests
    return "on"


def install() -> None:
    if _STATE["on"]:
        return
    gib = float(os.environ.get("ARC2_FNX_HOST_TIER", "0") or 0)
    if gib <= 0:
        raise ValueError("ARC2_FNX_HOST_TIER=<GiB of page-locked host memory per engine>, e.g. 16")
    for other in REFUSED_WITH:
        if os.environ.get(other):
            log.warning("arc2_fnx_plugins: host tier NOT installed: not with %s", other)
            return
    v2 = [k for k in V2_WITH if os.environ.get(k)]
    if v2 and os.environ.get("ARC2_FNX_STATE_RELOAD") != "1":
        log.warning("arc2_fnx_plugins: host tier NOT installed: with %s it serves state reload saves only "
                    "(ARC2_FNX_STATE_RELOAD=1)", v2)
        return
    eng = os.environ.get("ARC2_FNX_HOST_TIER_ENGINES", "").strip()
    _STATE.update(on=True, gib=gib, engines={int(x) for x in eng.split(",") if x.strip()} if eng else None,
                  path=os.environ.get("ARC2_FNX_HOST_TIER_LOG") or None,
                  check=os.environ.get("ARC2_FNX_HOST_TIER_CHECK") == "1",
                  text=os.environ.get("ARC2_FNX_HOST_TIER_TEXT") == "1", v2=bool(v2),
                  slots=bool(os.environ.get("ARC2_FNX_STATE_SLOTS")),
                  replay=int(os.environ.get("ARC2_FNX_GDN_REPLAY", "0") or 0))
    sched = install_scheduler()
    worker = install_worker()
    record({"event": "install_process", "scheduler": sched, "worker": worker, "gib": gib, "v2": _STATE["v2"],
            "engines": sorted(_STATE["engines"]) if _STATE["engines"] is not None else "all"})
    if sched != "on" or worker != "on":
        log.warning("arc2_fnx_plugins: host tier: scheduler %s, worker %s", sched, worker)
