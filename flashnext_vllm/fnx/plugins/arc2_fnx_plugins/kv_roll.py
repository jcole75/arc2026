"""Roll at the context window inside the server (ARC2_FNX_ROLL=<keep>,<head>[,<roll_at>[,<refresh>]]): a request that
reaches the window keeps its prompt + first reasoning + latest reasoning and goes on thinking, reusing the KV it already
holds.

Son's design (28-Oct): "keep 40k and put them in using splicing ... and keep going. This way, there will never be long
puzzles". The client's text roll (rolling_window_test.py --arms fullroll) re-reads the kept tokens; here nothing kept
is recomputed. <refresh> 0 (stage A): the last sampled token is the only new prefill. <refresh> R > 0 (stage B, Son:
"prefill the last 2k tokens"): R tokens before the roll point the lane is held one step and its canonical GDN / PLE
states and indexer ring are copied to spare blocks; at the roll they come back and the last ~R kept tokens are
prefilled again against the shortened context, so the newest attention memory no longer saw the dropped middle.

When a running request's tokens reach <roll_at> (default max_model_len - 64), the scheduler holds it out of one step
(async scheduling: nothing may be in flight), then at the next schedule():
  tokens   [0, H) + [t0, N) are kept: H = the prompt + <head> rounded up to the attention block (1,248 on r64), t0 a block
           edge so that about <keep> tokens stay. The request leaves `running` as PREEMPTED with its blocks and
           num_computed_tokens = K - 1; vLLM's own resume path (V2 model runner: re-added as a new request with these
           tokens and blocks) prefills the one unprocessed token.
  KV       head and tail blocks of every token-indexed group stay as they are (no copy, no requant); the middle blocks
           are freed one schedule later, after the worker step that moved rows out of them.
  QSA      the indexer's compressed keys sit at slot (token index // ratio) of the same block table, so the tail's
           rows move to their new slots (worker, torch copies; GPU stream order). The raw-key ring is keyed by
           index % ratio and both cuts are ratio multiples, so it stays.
  state    GDN / PLE states stay in their blocks. Under MTP the valid state of the last step sits in column
           num_accepted - 1 (SSM) and the conv windows start at offset num_accepted - 1; a resumed request reads column 0
           at offset 0, so the worker moves them there first (the semantics of vLLM's get_temporal_copy_spec /
           get_conv_copy_spec, done with clones because source and destination overlap).
  RoPE     the tail keeps its original positions (a gap after the head): every later token gets position
           index + offset, added at the model's forward entry (target and MTP drafter), never in the runner, whose
           slot mapping and QSA logical positions are token indices. RoPE tables reach max_position_embeddings
           (ARC2_FNX_ROLL_MAXPOS, 262,144); max_tokens is lowered so no position passes it.
  budget   max_tokens drops by the tokens rolled away, so it still counts every generated token; the frontend's
           max_tokens clamp uses ARC2_FNX_ROLL_MAXPOS instead of the window.
Lossy where the text roll is (attention no longer sees the middle); the GDN/PLE states and the kept KV are exactly
what the model computed. V2 model runner only (FN's); refused, with a warning, on V1.
ARC2_FNX_ROLL_LOG=<file>: JSON lines ("install", "hold", "roll", "skip", worker "ops").
"""
from __future__ import annotations

import __future__
import inspect
import json
import logging
import os
import sys
import textwrap
import time

log = logging.getLogger("vllm.arc2_fnx_plugins")

DEFAULT_MAXPOS = 262144
POS_MARGIN = 64        # positions kept free below MAXPOS (MTP drafts read position + 1)
ROLL_MARGIN = 64       # default roll point: this many tokens below max_model_len
MIN_LEFT = 1024        # a request with less max_tokens budget than this just finishes at the window
_STATE = {"on": False, "keep": 0, "head": 0, "roll_at": 0, "refresh": 0, "maxpos": DEFAULT_MAXPOS, "path": None}

GATE_ANCHOR = """\
        request = self.running[req_index]
        if input_budget <= draft_slots:
            break
"""
GATE_PATCH = """\
        request = self.running[req_index]
        _arc2_act = _arc2_fnx_roll_gate(self, request)
        if _arc2_act == 1:
            req_index += 1
            continue
        if _arc2_act == 2:
            continue
        if input_budget <= draft_slots:
            break
"""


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
    n = src.count(GATE_ANCHOR)
    if n != 1:
        raise ValueError(f"roll gate anchor found {n} times, expected 1")
    return src.replace(GATE_ANCHOR, GATE_PATCH)


def plan(n_tokens: int, n_prompt: int, block: int, keep: int, head: int) -> tuple[int, int] | None:
    """(H, t0) for a request of n_tokens: keep [0, H) + [t0, n_tokens); H and t0 block multiples, at least one block
    dropped. None if the window cannot be rolled with these sizes."""
    h = -(-(n_prompt + head) // block) * block
    tail = keep - h
    if tail < 2 * block:
        return None
    t0 = (n_tokens - tail) // block * block
    if t0 < h + block:
        return None
    return h, t0


# ----------------------------------------------------------------------------------------------- scheduler side
def _groups(sched):
    """(token-indexed manager ids, Mamba manager ids, ring manager ids, block size of the token groups) or raises."""
    from vllm.v1.kv_cache_interface import MambaSpec

    token, mamba, ring, sizes = [], [], [], set()
    for gid, mgr in enumerate(sched.kv_cache_manager.coordinator.single_type_managers):
        name = type(mgr.kv_cache_spec).__name__
        if isinstance(mgr.kv_cache_spec, MambaSpec):
            mamba.append(gid)
        elif "CircularBuffer" in name:
            ring.append(gid)
        elif "SlidingWindow" in name or "ChunkedLocal" in name:
            raise ValueError(f"group {gid} is {name}: not rollable")
        else:
            token.append(gid)
            sizes.add(int(mgr.block_size))
    if len(sizes) != 1:
        raise ValueError(f"token groups have block sizes {sorted(sizes)}")
    return token, mamba, ring, sizes.pop()


def roll_gate(sched, request) -> int:
    """0: schedule as usual; 1: hold this step (skip it); 2: rolled (left `running`, the loop index stays)."""
    st = sched.__dict__.get("_arc2_roll")
    if st is None or getattr(request, "_arc2_noroll", False):
        return 0
    # a lane at the window needs room for this step's tokens and drafts
    need = request.num_tokens + request.num_output_placeholders + 1 + sched.num_spec_tokens
    refresh = _STATE["refresh"]
    snap_due = refresh and getattr(request, "_arc2_snap", None) is None and need >= st["roll_at"] - refresh
    if need < st["roll_at"] and not snap_due:
        return 0
    if request.num_computed_tokens < request.num_tokens - 1:  # still prefilling (e.g. after a stock preemption)
        return 0
    if request.max_tokens - request.num_output_tokens < MIN_LEFT:
        request._arc2_noroll = True
        return 0
    if request.num_output_placeholders > 0:  # async: a step is in flight; hold the lane out of this one
        if not getattr(request, "_arc2_held", False):
            request._arc2_held = True
            record({"event": "hold", "req": request.request_id, "tokens": int(request.num_tokens)})
        return 1
    if need < st["roll_at"]:  # the refresh snapshot, then this step as usual
        try:
            snapshot(sched, st, request)
        except Exception as exc:  # noqa: BLE001 - no snapshot: this lane rolls without the refresh
            request._arc2_snap = False
            record({"event": "skip", "req": request.request_id, "why": "snapshot " + repr(exc)[:280]})
        request._arc2_held = False
        return 0
    try:
        return 2 if roll(sched, st, request) else 0
    except Exception as exc:  # noqa: BLE001 - a failed roll must not take the engine down; the lane finishes as stock
        request._arc2_noroll = True
        record({"event": "skip", "req": request.request_id, "why": repr(exc)[:300]})
        log.warning("arc2_fnx_plugins: roll failed for %s: %r", request.request_id, exc)
        return 0


def roll(sched, st, request) -> bool:
    from vllm.v1.request import RequestStatus

    rid = request.request_id
    n, p = int(request.num_tokens), int(request.num_prompt_tokens)
    # the head the roll keeps: the client's chat prompt (vllm_xargs arc2_roll_head) when the request's prompt also
    # carries earlier reasoning (a resume sent as one raw completion, smoke 3, 28-Oct), else the whole prompt
    xa = getattr(getattr(request, "sampling_params", None), "extra_args", None) or {}
    head_len = max(1, min(int(xa.get("arc2_roll_head") or p), p))
    cut = plan(n, head_len, st["block"], _STATE["keep"], _STATE["head"])
    off_old = int(getattr(request, "_arc2_off", 0))
    pos_left = _STATE["maxpos"] - POS_MARGIN - (n + off_old)  # positions continue from n - 1 + off_old
    if cut is None or pos_left < MIN_LEFT:
        request._arc2_noroll = True
        record({"event": "skip", "req": rid, "tokens": n, "why": "no cut" if cut is None else "positions",
                "pos_left": pos_left})
        return False
    h, t0 = cut
    block = st["block"]
    mgrs = sched.kv_cache_manager.coordinator.single_type_managers
    snap = getattr(request, "_arc2_snap", None) or None
    if snap:
        s_proc = snap["n"] - 1  # tokens the snapshot's states have seen; the refresh prefills [s_proc, n)
        t0 = min(t0, s_proc // block * block)
        if t0 < h + block or n - s_proc > 4 * _STATE["refresh"] + 4096:
            _drop_snapshot(st, request)
            snap = None
            h, t0 = cut
    tok_ops, dropped = {}, []
    for gid in st["token"]:
        blocks = mgrs[gid].req_to_blocks[rid]
        old = [b.block_id for b in blocks]
        if len(blocks) * block < n:
            raise RuntimeError(f"group {gid}: {len(blocks)} blocks for {n} tokens")
        dropped += blocks[h // block:t0 // block]
        del blocks[h // block:t0 // block]
        tok_ops[gid] = (old, [b.block_id for b in blocks])
    mamba = {gid: [b.block_id for b in mgrs[gid].req_to_blocks[rid]] for gid in st["mamba"]}
    all_ids = request._all_token_ids
    kept = all_ids[:h] + all_ids[t0:n]
    if h >= p:  # the prompt stays whole; only generated tokens go
        new_p, dropped_out = p, t0 - h
    else:  # the prompt carried reasoning: its middle goes too, and only generated tokens past t0 count as dropped
        new_p, dropped_out = h + max(0, p - t0), max(0, t0 - p)
        request.prompt_token_ids = kept[:new_p]
        request.num_prompt_tokens = new_p
    all_ids[:] = kept
    request._output_token_ids[:] = kept[new_p:]
    k = len(kept)
    request.max_tokens = min(request.max_tokens - dropped_out, (k - new_p) + pos_left)
    sp = getattr(request, "sampling_params", None)
    if sp is not None and getattr(sp, "thinking_token_budget", None):
        # the worker's thinking-budget state is rebuilt from the kept tokens when the lane is re-added; the budget
        # drops by what was rolled away, so the forced answer still comes after the same number of thinking tokens
        sp.thinking_token_budget = max(1, int(sp.thinking_token_budget) - (t0 - h))
    request.num_computed_tokens = k - 1 if snap is None else h + (snap["n"] - 1 - t0)
    request.spec_token_ids = []
    off = off_old + (t0 - h)
    request._arc2_off = off
    request._arc2_held = False
    acc = int(getattr(request, "_arc2_acc", 1))
    restore = None
    if snap:
        restore = {gid: (b.block_id, mgrs[gid].req_to_blocks[rid][0].block_id) for gid, b in snap["stash"].items()}
        st["free_next"].extend(st["stash"].pop(rid, []))
        request._arc2_snap = None
        acc = 1  # the snapshot is canonical already
    sched.running.remove(request)
    inflight = getattr(sched, "_inflight_prefills", None)
    if inflight is not None:
        inflight.discard(request)
    request.status = RequestStatus.PREEMPTED
    sched.waiting.prepend_request(request)
    sched.reset_preempted_req_ids.add(rid)  # V2: the worker drops the old row; the resume re-adds it
    st["free_next"].extend(dropped)
    st["ops"].append({"kind": "roll", "req": rid, "h": h, "t0": t0, "n": n, "off": off, "acc": acc, "tok": tok_ops,
                      "mamba": mamba, "restore": restore,
                      "n_valid": n if snap is None else snap["n"]})  # compressed groups complete before this
    st["rolls"] += 1
    record({"event": "roll", "req": rid, "tokens": n, "prompt": p, "h": h, "t0": t0, "kept": k, "dropped": t0 - h,
            "off": off, "acc": acc, "max_tokens": int(request.max_tokens), "rolls": st["rolls"],
            "refresh": k - int(request.num_computed_tokens),
            "free_blocks": int(sched.kv_cache_manager.block_pool.get_num_free_blocks())})
    return True


def snapshot(sched, st, request) -> None:
    """Stage B: spare blocks for this lane's canonical GDN / PLE states and indexer ring (worker op "snap")."""
    rid = request.request_id
    gids = st["mamba"] + st["ring"]
    mgrs = sched.kv_cache_manager.coordinator.single_type_managers
    pool_gids = [g for g in gids if not hasattr(mgrs[g], "arc2_take")]  # state_slots.py groups have private slots
    pool_blocks = iter(sched.kv_cache_manager.block_pool.get_new_blocks(len(pool_gids)))
    stash = {g: next(pool_blocks) if g in pool_gids else mgrs[g].arc2_take() for g in gids}
    blocks = list(stash.values())
    request._arc2_snap = {"n": int(request.num_tokens), "stash": stash}
    st["stash"][rid] = list(blocks)
    acc = int(getattr(request, "_arc2_acc", 1))
    st["ops"].append({"kind": "snap", "req": rid, "acc": acc,
                      "src": {gid: [b.block_id for b in mgrs[gid].req_to_blocks[rid]] for gid in gids},
                      "stash": {gid: b.block_id for gid, b in stash.items()}})
    record({"event": "snap", "req": rid, "tokens": int(request.num_tokens), "acc": acc})


def _drop_snapshot(st, request) -> None:
    st["free_next"].extend(st["stash"].pop(request.request_id, []))
    request._arc2_snap = None


def _free(sched, blocks) -> None:
    """Pool blocks back to the pool, private state slots (state_slots.py) back to their manager."""
    pool = [b for b in blocks if getattr(b, "_arc2_slot_mgr", None) is None]
    for b in blocks:
        if getattr(b, "_arc2_slot_mgr", None) is not None:
            b._arc2_slot_mgr.arc2_release([b])
    if pool:
        sched.kv_cache_manager.block_pool.free_blocks(pool)


def install_scheduler() -> str:
    from vllm.v1.core.sched import scheduler as sched_mod

    cls = sched_mod.Scheduler
    fn = cls.schedule
    try:
        lines, first = inspect.getsourcelines(fn)
        src = patch_source(textwrap.dedent("".join(lines)))
    except (OSError, TypeError, ValueError) as exc:
        return f"not patched: {exc!r}"[:200]
    sched_mod._arc2_fnx_roll_gate = roll_gate
    ns: dict = {}
    code = compile("\n" * (first - 1) + src, inspect.getsourcefile(fn), "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, sched_mod.__dict__, ns)  # noqa: S102 - the module's own globals, as the stock method
    patched = ns["schedule"]

    def schedule(self, *args, **kwargs):
        st = self.__dict__.get("_arc2_roll")
        if st is not None and st["free_next"]:  # rows were moved out of these by the last step's worker
            _free(self, st["free_next"])
            st["free_next"] = []
        if st is not None and st["stash"]:  # snapshots of lanes that finished before their roll
            for rid in [r for r in st["stash"] if r not in self.requests]:
                _free(self, st["stash"].pop(rid))
        out = patched(self, *args, **kwargs)
        if st is not None and st["ops"]:
            out.arc2_roll = st["ops"]
            st["ops"] = []
        return out

    schedule.__wrapped_original__ = fn
    schedule.__qualname__ = fn.__qualname__
    cls.schedule = schedule

    stock_update = cls._update_request_with_output

    def _update_request_with_output(self, request, new_token_ids, *args, **kwargs):
        if new_token_ids:  # tokens of the step just finished: 1 + accepted drafts (the GDN column in use)
            request._arc2_acc = len(new_token_ids)
        return stock_update(self, request, new_token_ids, *args, **kwargs)

    _update_request_with_output.__wrapped_original__ = stock_update
    cls._update_request_with_output = _update_request_with_output

    stock_init = cls.__init__

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        info = {"event": "install", "keep": _STATE["keep"], "head": _STATE["head"], "maxpos": _STATE["maxpos"]}
        try:
            if not getattr(self, "use_v2_model_runner", False):
                raise ValueError("V1 model runner")
            token, mamba, ring, block = _groups(self)
            roll_at = _STATE["roll_at"] or int(self.max_model_len) - ROLL_MARGIN
            self._arc2_roll = {"token": token, "mamba": mamba, "ring": ring, "block": block, "roll_at": roll_at,
                               "free_next": [], "ops": [], "rolls": 0, "stash": {}}
            info.update(token_groups=token, mamba_groups=mamba, ring_groups=ring, block=block, roll_at=roll_at,
                        refresh=_STATE["refresh"],
                        max_model_len=int(self.max_model_len), spec_tokens=int(self.num_spec_tokens))
        except Exception as exc:  # noqa: BLE001 - no roll on this engine, stock behaviour
            info["error"] = repr(exc)[:300]
        record(info)
        log.warning("arc2_fnx_plugins: roll at the window %s (pid %d)", info, os.getpid())

    __init__.__wrapped_original__ = stock_init
    cls.__init__ = __init__
    return "on"


def install_frontend() -> None:
    """The OpenAI server clamps max_tokens to max_model_len - prompt; with rolls the bound is the RoPE table."""
    try:
        from vllm.entrypoints.serve.utils import api_utils
    except Exception:  # noqa: BLE001 - not every process has the frontend
        return
    stock = api_utils.get_max_tokens
    if getattr(stock, "__wrapped_original__", None):
        return

    def get_max_tokens(max_model_len, *args, **kwargs):
        return stock(max(int(max_model_len), _STATE["maxpos"] - POS_MARGIN), *args, **kwargs)

    get_max_tokens.__wrapped_original__ = stock
    api_utils.get_max_tokens = get_max_tokens
    for name, mod in list(sys.modules.items()):  # modules that imported it by name before the plugin loaded
        if name.startswith("vllm.entrypoints") and getattr(mod, "get_max_tokens", None) is stock:
            mod.get_max_tokens = get_max_tokens
    # the renderer refuses prompt + max_tokens > TokenizeParams.max_total_tokens (= max_model_len) with a 400 before
    # get_max_tokens runs (smoke 2, 28-Oct); the engine still refuses a prompt longer than the window
    import dataclasses

    for mod_name, cls_name in (("vllm.entrypoints.openai.completion.protocol", "CompletionRequest"),
                               ("vllm.entrypoints.openai.chat_completion.protocol", "ChatCompletionRequest")):
        try:
            cls = getattr(__import__(mod_name, fromlist=[cls_name]), cls_name)
        except Exception:  # noqa: BLE001
            continue
        stock_tok = cls.build_tok_params
        if getattr(stock_tok, "__wrapped_original__", None):
            continue

        def build_tok_params(self, model_config, _stock=stock_tok):
            params = _stock(self, model_config)
            if params.max_total_tokens is not None:
                params = dataclasses.replace(params, max_total_tokens=max(params.max_total_tokens,
                                                                          _STATE["maxpos"] - POS_MARGIN))
            return params

        build_tok_params.__wrapped_original__ = stock_tok
        cls.build_tok_params = build_tok_params


# -------------------------------------------------------------------------------------------------- worker side
_OFF: dict[str, tuple[int, int]] = {}  # request id -> (position offset, head length): tokens at index >= head move
_BUF: dict = {"t": None, "dirty": False}


def _offset_add(positions):
    import torch

    if positions.dim() != 1:
        return positions
    buf = _BUF["t"]
    if buf is None or buf.device != positions.device:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return positions  # never allocate inside a capture; the warm-up runs before it
        buf = torch.zeros(max(16384, 2 * positions.numel()), dtype=positions.dtype, device=positions.device)
        _BUF["t"] = buf
    n = positions.shape[0]
    if n > buf.shape[0]:
        return positions
    return positions + buf[:n]


def _wrap_forward(cls) -> None:
    stock = cls.forward
    if getattr(stock, "__wrapped_original__", None):
        return

    def forward(self, input_ids, positions, *args, **kwargs):
        return stock(self, input_ids, _offset_add(positions), *args, **kwargs)

    forward.__wrapped_original__ = stock
    cls.forward = forward


def _fill_offsets(input_batch) -> None:
    import numpy as np
    import torch

    buf = _BUF["t"]
    if buf is None:
        return
    rows = [(i, *_OFF[r]) for i, r in enumerate(input_batch.req_ids) if r in _OFF]
    if not rows and not _BUF["dirty"]:
        return
    if rows:
        qsl = input_batch.query_start_loc_np
        computed = input_batch.num_computed_tokens_np  # per batch row
        n = int(input_batch.num_tokens_after_padding)
        host = np.zeros(n, dtype=np.int64)
        for i, off, head in rows:
            lo, hi = int(qsl[i]), int(qsl[i + 1])
            # token indices of this row; only the head keeps its positions (a recompute after a stock preemption
            # prefills the head too)
            idx = int(computed[i]) + np.arange(hi - lo)
            host[lo:hi] = np.where(idx >= head, off, 0)
        buf.zero_()
        buf[:n].copy_(torch.from_numpy(host).pin_memory(), non_blocking=True)
    else:
        buf.zero_()
    _BUF["dirty"] = bool(rows)


def _layer_caches(runner):
    ctx = runner.compilation_config.static_forward_context
    return {name: getattr(layer, "kv_cache", None) for name, layer in ctx.items()}


def _layer_spec(group, name):
    """Layer `name`'s own spec: the worker can see a group as vLLM's UniformTypeKVCacheSpecs (several layers of one
    kind under one spec, layer -> spec in kv_cache_specs) where the scheduler's manager sees a plain MambaSpec
    (29-Oct L4 eval60: "'UniformTypeKVCacheSpecs' object has no attribute 'mamba_type'" on every roll with 2 accepted)."""
    inner = getattr(group.kv_cache_spec, "kv_cache_specs", None)
    return inner.get(name, next(iter(inner.values()))) if isinstance(inner, dict) and inner else group.kv_cache_spec


def _is_mamba_group(group) -> bool:
    from vllm.v1.kv_cache_interface import MambaSpec

    return bool(group.layer_names) and all(isinstance(_layer_spec(group, n), MambaSpec) for n in group.layer_names)


def _mamba_types(groups) -> set:
    return {_layer_spec(g, n).mamba_type for g in groups if _is_mamba_group(g) for n in g.layer_names}


def _canon_mamba(runner, op, caches) -> int:
    """Move the last step's valid GDN / PLE state to column 0, conv windows to offset 0 (see the module doc)."""
    from vllm.model_executor.layers.mamba import mamba_utils as mu
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForCausalLM

    acc = op["acc"]
    if acc <= 1:
        return 0
    groups = runner.kv_cache_config.kv_cache_groups
    funcs = Qwen4ExpForCausalLM.get_mamba_state_copy_funcs(_mamba_types(groups))
    dim_first = mu.is_conv_state_dim_first()
    n = 0
    for gid, ids in op["mamba"].items():
        if not _is_mamba_group(groups[int(gid)]):
            raise RuntimeError(f"group {gid} is not a state group on the worker")
        if acc > len(ids):
            raise RuntimeError(f"group {gid}: {len(ids)} state blocks, {acc} accepted")
        b0, bsrc, o = ids[0], ids[acc - 1], acc - 1
        for name in groups[int(gid)].layer_names:
            states = caches.get(name)
            if not isinstance(states, (list, tuple)):
                raise RuntimeError(f"{name}: no state list")
            for state, fn in zip(states, funcs[_layer_spec(groups[int(gid)], name).mamba_type]):
                if fn is mu.get_temporal_copy_spec:
                    state[b0].copy_(state[bsrc])
                elif fn is mu.get_conv_copy_spec:
                    if dim_first:
                        width = state.shape[2]
                        state[b0, :, :width - o].copy_(state[b0, :, o:].clone())
                    else:
                        width = state.shape[1]
                        state[b0, :width - o].copy_(state[b0, o:].clone())
                else:
                    raise RuntimeError(f"{name}: unknown state copy func {getattr(fn, '__name__', fn)}")
                n += 1
    return n


def _ring_rows(t, num_blocks):
    if isinstance(t, (list, tuple)):
        t = t[0]
    if t is None:
        raise RuntimeError("no ring cache")
    if t.shape[0] < num_blocks:  # state_slots.py: a private [slots, ...] tensor, one row block per slot
        return t, 1
    if t.shape[0] % num_blocks:
        raise RuntimeError(f"ring cache shape {tuple(t.shape)}")
    return t, t.shape[0] // num_blocks


def _snap_states(runner, op, caches) -> int:
    """Stage B snapshot: each state group's canonical state (column num_accepted - 1, conv window at offset
    num_accepted - 1) and the indexer ring into the op's spare blocks."""
    from vllm.model_executor.layers.mamba import mamba_utils as mu
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForCausalLM

    groups = runner.kv_cache_config.kv_cache_groups
    num_blocks = int(runner.kv_cache_config.num_blocks)
    funcs = Qwen4ExpForCausalLM.get_mamba_state_copy_funcs(_mamba_types(groups))
    dim_first = mu.is_conv_state_dim_first()
    acc, n = op["acc"], 0
    for gid, ids in op["src"].items():
        group, dst = groups[int(gid)], op["stash"][gid]
        if not _is_mamba_group(group):  # the indexer ring: one block per lane
            for name in group.layer_names:
                t, per = _ring_rows(caches.get(name), num_blocks)
                t[dst * per:(dst + 1) * per].copy_(t[ids[0] * per:(ids[0] + 1) * per])
                n += 1
            continue
        if acc > len(ids):
            raise RuntimeError(f"group {gid}: {len(ids)} state blocks, {acc} accepted")
        o = acc - 1
        for name in group.layer_names:
            for state, fn in zip(caches[name], funcs[_layer_spec(group, name).mamba_type]):
                if fn is mu.get_temporal_copy_spec:
                    state[dst].copy_(state[ids[acc - 1]])
                elif fn is mu.get_conv_copy_spec:
                    if dim_first:
                        state[dst, :, :state.shape[2] - o].copy_(state[ids[0], :, o:])
                    else:
                        state[dst, :state.shape[1] - o].copy_(state[ids[0], o:])
                else:
                    raise RuntimeError(f"{name}: unknown state copy func {getattr(fn, '__name__', fn)}")
                n += 1
    return n


def _restore_states(runner, op, caches) -> int:
    """Stage B roll: the snapshot back into the lane's column-0 state blocks and its ring block."""
    groups = runner.kv_cache_config.kv_cache_groups
    num_blocks = int(runner.kv_cache_config.num_blocks)
    n = 0
    for gid, (src, dst) in op["restore"].items():
        group = groups[int(gid)]
        for name in group.layer_names:
            if _is_mamba_group(group):
                for state in caches[name]:
                    state[dst].copy_(state[src])
                    n += 1
            else:
                t, per = _ring_rows(caches.get(name), num_blocks)
                t[dst * per:(dst + 1) * per].copy_(t[src * per:(src + 1) * per])
                n += 1
    return n


def _move_compressed(runner, op, caches) -> int:
    """Tail rows of every QSA compressed-key cache to their slots in the rolled block table.

    The cache holds S rows per block (vLLM's QSA storage_block_size = the spec's num_states; 312 for 1,248-token
    blocks at compress ratio 4): group g lives in block_table[g // S], row g % S. With block-aligned cuts the
    shift is a whole number of blocks, so every tail row already sits where the rolled table looks for it and
    nothing moves (smoke 4, 28-Oct: the old check assumed one row per token and raised on every roll)."""
    import torch

    groups = runner.kv_cache_config.kv_cache_groups
    num_blocks = int(runner.kv_cache_config.num_blocks)
    cfg = runner.model_config.hf_text_config
    ratio = int(getattr(cfg, "indexer_compress_ratio", 0) or 0)
    if ratio <= 0:
        return 0
    h, t0, n = op["h"], op["t0"], op.get("n_valid", op["n"])
    if h % ratio or t0 % ratio:
        raise RuntimeError(f"cuts {h}, {t0} not multiples of the compress ratio {ratio}")
    g_lo, g_hi = t0 // ratio, (n - 1) // ratio  # complete groups among the n - 1 processed tokens
    if g_hi <= g_lo:
        return 0
    shift = (t0 - h) // ratio
    moved = 0
    for gid, (old, new) in op["tok"].items():
        group = groups[int(gid)]
        block = int(group.kv_cache_spec.block_size)
        names = [x for x in group.layer_names if "compressed_key_cache" in x]
        if not names:
            continue
        dev = None
        for name in names:
            t = caches.get(name)
            if isinstance(t, (list, tuple)):
                t = t[0]
            if t is None or t.dim() < 2 or t.shape[0] % num_blocks:
                raise RuntimeError(f"{name}: unexpected cache shape {None if t is None else tuple(t.shape)}")
            per = t.shape[0] // num_blocks
            kbs = t.shape[1]
            rows_per_block = per * kbs
            if block % rows_per_block or rows_per_block * ratio < block:
                raise RuntimeError(f"{name}: {per} x {kbs} kernel rows per {block}-token block")
            if dev != t.device:
                dev = t.device
                src = torch.arange(g_lo, g_hi, dtype=torch.long)
                dst = src - shift
                old_t = torch.tensor(old, dtype=torch.long)
                new_t = torch.tensor(new, dtype=torch.long)
                sb, so = old_t[src // rows_per_block], src % rows_per_block
                db, do = new_t[dst // rows_per_block], dst % rows_per_block
                same = bool(torch.equal(sb, db) and torch.equal(so, do))
                idx = [x.to(dev) for x in (sb * per + so // kbs, so % kbs, db * per + do // kbs, do % kbs)]
            if same:
                continue
            rows = t[idx[0], idx[1]].clone()
            t[idx[2], idx[3]] = rows
            moved += 1
    return moved


def install_worker() -> str:
    try:
        from vllm.v1.worker.gpu import model_runner as mr
    except Exception as exc:  # noqa: BLE001
        return f"no V2 runner: {exc!r}"[:200]
    cls = mr.GPUModelRunner
    if getattr(cls.update_requests, "__wrapped_original__", None):
        return "on"
    stock_update, stock_prepare = cls.update_requests, cls.prepare_inputs

    def update_requests(self, scheduler_output, *args, **kwargs):
        out = stock_update(self, scheduler_output, *args, **kwargs)
        for rid in scheduler_output.finished_req_ids:
            _OFF.pop(rid, None)
        ops = getattr(scheduler_output, "arc2_roll", None)
        if ops:
            caches = _layer_caches(self)
            for op in ops:
                info = {"event": "ops", "kind": op.get("kind", "roll"), "req": op["req"], "acc": op["acc"]}
                try:
                    if op.get("kind") == "snap":
                        info["states"] = _snap_states(self, op, caches)
                        record(info)
                        continue
                    _OFF[op["req"]] = (int(op["off"]), int(op["h"]))
                    if op.get("restore"):
                        info["restored"] = _restore_states(self, op, caches)
                    else:
                        info["states"] = _canon_mamba(self, op, caches)
                    info["compressed_layers"] = _move_compressed(self, op, caches)
                except Exception as exc:  # noqa: BLE001 - logged loudly; the lane goes on with what it has
                    info["error"] = repr(exc)[:300]
                    log.error("arc2_fnx_plugins: roll ops failed for %s: %r", op["req"], exc)
                record(info)
        return out

    def prepare_inputs(self, *args, **kwargs):
        input_batch = stock_prepare(self, *args, **kwargs)
        if _OFF or _BUF["dirty"]:
            _fill_offsets(input_batch)
        return input_batch

    update_requests.__wrapped_original__ = stock_update
    prepare_inputs.__wrapped_original__ = stock_prepare
    cls.update_requests = update_requests
    cls.prepare_inputs = prepare_inputs
    try:
        from vllm.models.qwen4_exp.nvidia import model as qm
        from vllm.models.qwen4_exp.nvidia import mtp as qmtp
    except Exception as exc:  # noqa: BLE001
        return f"no Qwen4Exp: {exc!r}"[:200]
    for c in (qm.Qwen4ExpForCausalLM, qm.Qwen4ExpForConditionalGeneration, qmtp.Qwen4ExpMTP):
        _wrap_forward(c)
    return "on"


def install() -> None:
    if _STATE["on"]:
        return
    parts = [int(x) for x in os.environ.get("ARC2_FNX_ROLL", "").split(",") if x.strip()]
    if len(parts) not in (2, 3, 4) or parts[0] <= parts[1] or parts[1] < 0 or (len(parts) == 4 and parts[3] < 0):
        raise ValueError("ARC2_FNX_ROLL=<keep>,<head>[,<roll_at>[,<refresh>]] with keep > head >= 0, e.g. "
                         "40960,8192 or 40960,8192,0,2048")
    _STATE.update(on=True, keep=parts[0], head=parts[1], roll_at=parts[2] if len(parts) >= 3 else 0,
                  refresh=parts[3] if len(parts) == 4 else 0,
                  maxpos=int(os.environ.get("ARC2_FNX_ROLL_MAXPOS", str(DEFAULT_MAXPOS))),
                  path=os.environ.get("ARC2_FNX_ROLL_LOG") or None)
    sched = install_scheduler()
    worker = install_worker()
    install_frontend()
    record({"event": "install_process", "scheduler": sched, "worker": worker})
    if sched != "on" or worker != "on":
        log.warning("arc2_fnx_plugins: roll at the window: scheduler %s, worker %s", sched, worker)
