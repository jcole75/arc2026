#!/usr/bin/env python3
"""Quality and speed of one Flash-Next prune level on one 4x L4 box, or the keep-512 reference.

KL probe: the full model's own reasoning on 20+ held-out ARC-2 training tasks (fnx_capture traces; the masks were
ranked on the other 96 tasks) is teacher-forced through the server with prompt_logprobs=20. Per scored position
the job stores the actual token's logprob and the top-20 ids and logprobs; kl_report.py (run locally) turns a level
and the reference into Monte-Carlo KL (mean log p_ref - log p_level over the reference's own samples), top-20 KL and
argmax agreement.
  FNX_Q_MODE=ref    keep-512: BF16 dense + BF16 KV (the model as shipped) and the INT4 stack (INT4 dense + HC up +
                    K4V4 KV + FP8 indexer), so pruning and quantization losses separate.
  FNX_Q_MODE=level  keep FNX_Q_KEEP with mask FNX_Q_MASK on the INT4 stack: KL pass, then 30 dev puzzles (Jack's
                    direct_arm with his dev40 flags on the first 30 dev40 targets; scored locally with
                    score_dev40.py), whose whole-run generation tok/s is the real-workload speed, then one 59k-depth
                    decode level at the resident fit if the budget allows.
  FNX_Q_MODE=batch  batch invariance on keep-512, stock BF16 and the INT4 stack: one server per stack (up to 4
                    requests, 256-token chunks per request via --long-prefill-token-threshold, budget 1024) scores
                    the corpus one request at a time, again one at a time (same-server floor), then 4 at once.
                    Every request is cut at the same 256-token boundaries either way, so only the batch
                    composition of each forward pass differs.
  FNX_Q_MODE=dense8 the INT8-dense stack (W8A16 GDN / QSA / HC-up, K4V4 KV, FP8 indexer): keep-512 through the
                    batch-invariance harness (its 1-at-a-time pass is the KL pass), then Jack's keep-384 cut.
  FNX_Q_MODE=batchiso  which component makes the stack drift when 4 requests share a forward (INT8-dense stack 4 at
                    once vs 1 at a time: top-20 KL 0.102, stock BF16 0.0017): 1-at-a-time and 4-at-once passes with
                    one component on at a time (K4V4 QSA KV, FP8 indexer, INT8 dense + HC up).
  FNX_Q_MODE=batchpair  pin down the 4-at-once drift: the full INT8-dense stack with 4 identical copies of each of
                    5 traces sent together (do copies disagree with each other?) and with --no-async-scheduling (does
                    mixing a 1-token step into others' prefill chunks matter?), then each pair of K4V4 KV / FP8
                    indexer / INT8 dense, 1 at a time vs 4 at once.
  FNX_Q_MODE=blocksweep  the same full stack (K4V4 KV + FP8 indexer, which corrupts some requests 4 at once) at the
                    derived 1552-token block (control), then --block-size 2048 and 1600: 4 at once and 4 identical
                    copies each, plus 1 at a time at 2048, with ARC2_FNX_OWNER_CHECK logging any KV block ID held by
                    two live requests. Clean at 2048/1600 means the 1552 geometry triggers it (and the flag is the fix).
  FNX_Q_MODE=probe  where a corrupted row first diverges: the full stack 4 at once then 1 at a time with per-layer row
                    fingerprints (ARC2_FNX_LAYER_DUMP, packed per pass into <pass>/layer_dump.npz), on the FP8 and the
                    BF16 indexer cache; side arms FP8 KV + FP8 indexer, and K4V4 + FP8 indexer without the fused INT4
                    paths (ARC2_FNX_INT4_FUSED_RHT=0, ARC2_FNX_INT4_FOLD=0).
  FNX_Q_MODE=kl   KL pass only, for each mask in FNX_Q_MASKS (comma list; uniform or uneven per-layer cuts).
                    FNX_Q_FLOOR=1 first repeats the reference's keep-512 INT4 pass with identical flags: the
                    run-to-run floor under every KL number (EP all-reduce order, Marlin MoE atomics).
                    FNX_Q_DECOMP=1 then splits the INT4 stack's cost on keep-512, one component at a time: FP8
                    indexer cache alone, K4V4 QSA KV + FP8 indexer, INT4 dense (+ HC up) alone.
                    FNX_Q_TOPK=8,6,4 with FNX_Q_TOPK_MASK=<one of the masks>: right after that mask's top-10 pass,
                    the same model routing k experts per token (lossy speed arms), same flags and chunks.
Every KL pass prefills in TF_BATCHED-token chunks (GDN state and QSA numerics depend on chunk boundaries).
Env: FNX_Q_MODE, FNX_Q_KEEP, FNX_Q_MASK, FNX_Q_MASKS, FNX_Q_FLOOR, FNX_Q_DECOMP, FNX_Q_TOPK, FNX_Q_TOPK_MASK,
FNX_Q_MINUTES (puzzle client deadline,
default 100), FNX_Q_BENCH (1).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import fnx_boot as fb
import fnx_lanes as fl
import vllm_metrics

MODE = os.environ.get("FNX_Q_MODE", "level")
KEEP = int(os.environ.get("FNX_Q_KEEP", "100"))
MASK = os.environ.get("FNX_Q_MASK", "")
TOPN = 20
TRACES = fb.JOB / "traces_heldout.json.gz"
TARGETS = fb.JOB / "dev30_eval120_armE.json"
# Jack's entry plan: a 64k token cap (keeps ~84% of the 27B's solves for ~80% of the tokens, fits more streams);
# his Flash-Next prune25 accuracy (64 vs 53 of 172) is at this cap too
MAX_TOKENS = int(os.environ.get("FNX_Q_MAX_TOKENS", "65536"))
CONTEXT = int(os.environ.get("FNX_Q_CONTEXT", "81920"))
PORT = 8043
BASE = f"http://127.0.0.1:{PORT}"
ATTN_FP8_INDEXER = ["--attention-config", json.dumps({"indexer_kv_dtype": "fp8"})]
SERVER_ENV = {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4"}
TF_BATCHED = 256  # the same prefill chunking in every KL pass, reference included


def is_uneven(mask: str) -> bool:
    keep = json.loads((fb.JOB / mask).read_text())["keep"]
    return len({len(v) for v in keep.values()}) > 1


def prune(keep: int, mask: str) -> str:
    """Physical prune of the hybrid to `mask` (uneven per-layer masks need the per-layer-experts plugin)."""
    if keep >= 512:
        return "hybrid"
    name = "q_" + Path(mask).stem
    if not (fb.MODELS / name / "PRUNE_RECEIPT.json").exists():
        t = time.time()
        rc = fb.run([sys.executable, fb.JOB / "prune_experts.py", fb.MODELS / "hybrid", fb.JOB / mask, fb.MODELS / name]
                    + (["--allow-uneven"] if is_uneven(mask) else []), log=fb.OUT / f"prune_{name}.log", check=False)
        fb.event("prune", keep=keep, mask=mask, uneven=is_uneven(mask), rc=rc, seconds=round(time.time() - t))
    return name


def level_model(keep: int, mask: str, bits: int = 4):
    """Pruned + INT4 (bits=8: INT8-dense) stack for a mask: (model dir name, server env), or (None, None)."""
    pruned = prune(keep, mask)
    if not (fb.MODELS / pruned / "PRUNE_RECEIPT.json").exists():
        fb.event("phase_error", phase="prune", mask=mask, error="no pruned model")
        return None, None
    model, env = fl.config_args(Path(mask).stem, pruned, "full", True, True, "int4_per_token_head", bits=bits)
    if model is None:
        fb.event("phase_error", phase="requant", mask=mask, error="requant failed")
        return None, None
    if is_uneven(mask):
        env["ARC2_FNX_PER_LAYER_EXPERTS"] = "1"
    return model, env


def ref_int4_pass(name: str) -> bool:
    """The unpruned model on the INT4 stack (INT4 dense + HC up, K4V4 KV, FP8 indexer), as the reference job runs it."""
    quant = fl.requant(512, "hybrid", hc=True)
    return bool(quant) and tf_pass(name, quant, "int4_per_token_head",
                                   {"ARC2_FNX_QSA_FP8KV": "1", "ARC2_FNX_QUANT_HC": "1", **fl.DIAG}, 0.92, TF_BATCHED,
                                   extra_args=ATTN_FP8_INDEXER)


def parse_prompt_logprobs(pl, ids, p0):
    n = len(ids) - p0
    actual = np.full(n, np.nan, np.float32)
    top_ids = np.full((n, TOPN), -1, np.int32)
    top_lp = np.full((n, TOPN), -np.inf, np.float32)
    for j in range(n):
        pos = pl[p0 + j] or {}
        got = pos.get(str(ids[p0 + j]))
        if got is not None:
            actual[j] = got["logprob"]
        ranked = sorted((v.get("rank") or 10**9, int(k), v["logprob"]) for k, v in pos.items())
        ranked = [r for r in ranked if r[0] <= TOPN][:TOPN]
        for c, (_, tid, lp) in enumerate(ranked):
            top_ids[j, c] = tid
            top_lp[j, c] = lp
    return actual, top_ids, top_lp.astype(np.float16)


def load_corpus(model: str, d: Path):
    """The held-out traces tokenized for teacher forcing (built once per box), or None."""
    corpus = fb.TMP / "tf_corpus.json"
    if not corpus.exists():
        fb.run([fb.PY, fb.JOB / "tf_corpus.py", TRACES, fb.MODELS / model, corpus], log=d / "corpus.log", check=False)
    return json.loads(corpus.read_text()) if corpus.exists() else None


def score_items(d: Path, name: str, items, conc: int = 1):
    """prompt_logprobs for every item against the running server, `conc` requests in flight; one npz per item.
    Returns (scored positions, errors)."""
    def one(it):
        try:
            r = fb.post_json(BASE + "/v1/completions", {"model": "fnx", "prompt": it["ids"], "max_tokens": 1,
                                                         "temperature": 0, "prompt_logprobs": TOPN}, timeout=1800)
            actual, top_ids, top_lp = parse_prompt_logprobs(r["choices"][0]["prompt_logprobs"], it["ids"],
                                                             it["prompt_len"])
            np.savez_compressed(d / f"{it['key']}.npz", actual=actual, top_ids=top_ids, top_lp=top_lp,
                                ids=np.asarray(it["ids"][it["prompt_len"]:], np.int32))
            return len(actual), 0
        except Exception as exc:  # noqa: BLE001
            fb.event("tf_item_error", name=name, key=it["key"], error=repr(exc)[:300])
            return 0, 1

    with ThreadPoolExecutor(max_workers=conc) as pool:
        res = list(pool.map(one, items))
    return sum(r[0] for r in res), sum(r[1] for r in res)


def tf_pass(name: str, model: str, kv: str, env: dict, util: float, batched: int, extra_args=None) -> bool:
    """Teacher-forced prompt_logprobs over the held-out corpus on an eager server with room for the logits."""
    d = fb.OUT / name
    d.mkdir(parents=True, exist_ok=True)
    if fb.done(name):
        return True
    items = load_corpus(model, d)
    if items is None:
        fb.event("tf_error", name=name, error="corpus")
        return False
    argv = fb.fnx_server_argv(fb.MODELS / model, PORT, 2, batched, util, [1, 2], kv, extra_args=extra_args,
                              max_len=32768, eager=True, max_logprobs=TOPN)
    ready = fb.start_server(argv, d / "server.log", port=PORT, env_extra={**SERVER_ENV, **env})
    facts = fb.server_facts(d / "server.log", d / "server_facts.txt")
    if not ready:
        fb.stop_server()
        fb.event("tf_error", name=name, error="server")
        return False
    t = time.time()
    scored, errors = score_items(d, name, items)
    fb.stop_server()
    fb.event("tf_done", name=name, items=len(items), errors=errors, scored=scored, seconds=round(time.time() - t),
             kv_tokens=(facts.get("kv_tokens") or [None])[:1])
    fb.mark(name, items=len(items), errors=errors, scored=scored)
    return errors < len(items)


def pack_dump(dump: Path, out: Path) -> None:
    """Concatenate ARC2_FNX_LAYER_DUMP's per-step files (one pass) into one npz and delete them: every site's per-row
    arrays end to end, `step` per row, and each step's query_start_loc (`qsl`, offsets in `qsl_off`)."""
    files = sorted(dump.glob("step_*.npz"))
    if not files:
        fb.event("dump_empty", out=str(out))
        return
    cols, steps, qsl, qsl_off = {}, [], [], [0]
    for i, f in enumerate(files):
        with np.load(f) as z:  # closed before the files are deleted
            n = len(z["positions"])
            steps.append(np.full(n, i, dtype=np.int32))
            q = z["query_start_loc"].astype(np.int64)
            qsl.append(q)
            qsl_off.append(qsl_off[-1] + len(q))
            for k in z.files:
                if k != "query_start_loc":
                    cols.setdefault(k, []).append(z[k])
    np.savez(out, step=np.concatenate(steps), qsl=np.concatenate(qsl), qsl_off=np.array(qsl_off),
             **{k: np.concatenate(v) for k, v in cols.items()})
    for f in files:
        f.unlink()
    fb.event("dump_packed", out=str(out), steps=len(files), rows=int(sum(len(s) for s in steps)))


def batch_check(stack: str, model: str, kv: str, env: dict, util: float, extra_args=None,
                tags=(("c1", 1), ("c1r", 1), ("c4", 4)), after_pass=None) -> None:
    """One server, three passes over the corpus: 1 request at a time, again 1 at a time, then 4 at once. Each
    request is prefilled in TF_BATCHED-token chunks in every pass (per-request cap), so only which requests share a
    forward pass changes."""
    passes = [(f"tf_bi_{stack}_{tag}", conc) for tag, conc in tags]
    if all(fb.done(n) for n, _ in passes):
        return
    d0 = fb.OUT / passes[0][0]
    d0.mkdir(parents=True, exist_ok=True)
    items = load_corpus(model, d0)
    if items is None:
        fb.event("tf_error", name=stack, error="corpus")
        return
    argv = fb.fnx_server_argv(fb.MODELS / model, PORT, 4, 4 * TF_BATCHED, util, [1, 2, 4], kv,
                              extra_args=(extra_args or []) + ["--long-prefill-token-threshold", str(TF_BATCHED)],
                              max_len=32768, eager=True, max_logprobs=TOPN)
    ready = fb.start_server(argv, d0 / "server.log", port=PORT, env_extra={**SERVER_ENV, **env})
    facts = fb.server_facts(d0 / "server.log", d0 / "server_facts.txt")
    if not ready:
        fb.stop_server()
        fb.event("tf_error", name=stack, error="server")
        return
    for name, conc in passes:
        if fb.done(name):
            continue
        d = fb.OUT / name
        d.mkdir(parents=True, exist_ok=True)
        t = time.time()
        use = items
        if name.endswith("_dup4"):  # 4 identical copies of each of 5 traces, sent together (keys <key>__r0..r3)
            use = [dict(it, key=f"{it['key']}__r{j}") for it in items[:5] for j in range(4)]
        scored, errors = score_items(d, name, use, conc)
        fb.event("tf_done", name=name, items=len(items), errors=errors, scored=scored, conc=conc,
                 seconds=round(time.time() - t), kv_tokens=(facts.get("kv_tokens") or [None])[:1])
        if after_pass:
            after_pass(name)
        fb.mark(name, items=len(items), errors=errors, scored=scored)
    fb.stop_server()


def puzzles(label: str, model: str, env: dict, kv: str, dp: int) -> None:
    """30 dev puzzles with Jack's dev40 flags; the run's generation tok/s is the real-workload speed."""
    name = f"puzzles_{label}"
    d = fb.OUT / name
    d.mkdir(parents=True, exist_ok=True)
    if fb.done(name):
        return
    seqs = 32
    argv = fb.fnx_server_argv(fb.MODELS / model, PORT, seqs, 8192, 0.96, [1, 2, 4, 8, 12, 16, 20, 24, 28, 30, 32],
                              kv, extra_args=ATTN_FP8_INDEXER, dp=dp, max_len=CONTEXT)
    ready = fb.start_server(argv, d / "server.log", port=PORT, env_extra={**SERVER_ENV, **env})
    facts = fb.server_facts(d / "server.log", d / "server_facts.txt")
    if not ready:
        fb.stop_server()
        fb.event("puzzles_error", name=name, error="server")
        return
    fb.smoke(BASE, d / "smoke.json")
    try:
        pools = [int(str(x).replace(",", "")) for x in facts.get("kv_tokens") or []]
        pool = sum(pools[:dp]) if dp > 1 else pools[0]
    except (ValueError, IndexError):
        pool = 0
    # KV fit rule (over-admission makes vLLM preempt and recompute): lanes x (cap + prompt) <= 0.9 x pool
    conc = max(8, min(30, int(0.9 * pool / (MAX_TOKENS + 8192)))) if pool else 16
    # Jack's adaptive admission: over-provision streams, admit above the strict fit only while KV < 0.85, nothing
    # waits and no recent preemption (lanes grow from the prompt to the cap, so most are far from full)
    admission = os.environ.get("FNX_Q_ADMISSION", "1") == "1"
    floor, conc = conc, (min(30, max(conc, int(conc * 1.8))) if admission else conc)
    minutes = float(os.environ.get("FNX_Q_MINUTES", "100"))
    minutes = min(minutes, max(20.0, (fb.left() - 2400) / 60))
    cmd = [sys.executable, "-u", fb.JOB / "direct_arm.py", "--challenges", fb.JOB / "arc-agi-2_evaluation_challenges.json",
           "--out", d / "client", "--base-url", BASE, "--model", "fnx", "--effort", "xhigh", "--max-tokens",
           str(MAX_TOKENS), "--attempts", "1", "--concurrency", str(conc), "--context-tokens", str(CONTEXT),
           "--template", fb.JOB / "arcprize_system_prompt.txt", "--deadline-seconds", str(int(minutes * 60)),
           "--hard-deadline-seconds", str(int(minutes * 60) + 600), "--save-traces", "--seed-base", "20260910",
           "--targets", TARGETS, "--chain-tests"]
    if admission:
        cmd += ["--admission-kv-high", "0.85", "--admission-floor", str(floor)]
    sampler = vllm_metrics.Sampler(BASE, d / "metrics.jsonl")
    sampler.start()
    t0 = time.time()
    with open(d / "client.log", "w") as fh:
        rc = fb.subprocess.run(list(map(str, cmd)), stdout=fh, stderr=fb.subprocess.STDOUT, env=fb.ENV_BASE).returncode
    t1 = time.time()
    sampler.stop()
    fb.stop_server()
    w = vllm_metrics.window(sampler.samples, t0, t1)
    recs = d / "client" / "records.jsonl"
    rows = [json.loads(x) for x in recs.read_text().splitlines() if x.strip()] if recs.exists() else []
    summary = {"label": label, "keep": KEEP, "dp": dp, "kv_tokens": facts.get("kv_tokens"), "concurrency": conc,
               "admission_floor": floor if admission else None,
               "minutes": round((t1 - t0) / 60, 1), "records": len(rows), "rc": rc, "whole_run": w,
               "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in rows)}
    (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    fb.event("puzzles_done", name=name, records=len(rows), gen_tok_s=w.get("gen_tok_s"), conc=conc,
             minutes=summary["minutes"], preempt=w.get("preemptions"))
    fb.mark(name)


def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_quality", mode=MODE, keep=KEEP, mask=MASK)
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl)):
            if not fb.done(name):
                fb.event("phase_start", phase=name)
                fn()
                fb.event("phase_end", phase=name)
        if MODE == "batchpair":
            two = (("c1", 1), ("c4", 4))
            kv4, hc = {"ARC2_FNX_QSA_FP8KV": "1"}, {"ARC2_FNX_QUANT_HC": "1", **fl.DIAG}
            int8d = fl.requant(512, "hybrid", hc=True, bits=8)
            if int8d:
                batch_check("full", int8d, "int4_per_token_head", {**kv4, **hc}, 0.86, extra_args=ATTN_FP8_INDEXER,
                            tags=(("c1", 1), ("dup4", 4)))
                batch_check("fullnoasync", int8d, "int4_per_token_head", {**kv4, **hc}, 0.86,
                            extra_args=ATTN_FP8_INDEXER + ["--no-async-scheduling"], tags=two)
                batch_check("int8kv4", int8d, "int4_per_token_head", {**kv4, **hc}, 0.86, tags=two)
                batch_check("int8idx8", int8d, "bfloat16", hc, 0.86, extra_args=ATTN_FP8_INDEXER, tags=two)
            batch_check("kv4idx8", "hybrid", "int4_per_token_head", kv4, 0.86, extra_args=ATTN_FP8_INDEXER, tags=two)
            return
        if MODE == "probe":
            # where does a corrupted row first diverge? Same full stack and corpus order as batchpair/blocksweep (which
            # reproduce the corruption deterministically): per-layer row fingerprints (ARC2_FNX_LAYER_DUMP) for 4 at once
            # then 1 at a time on one server, K4V4 + FP8 indexer and the clean K4V4 + BF16 indexer control; side arms
            # without dumps: FP8 KV + FP8 indexer (INT4-specific?), K4V4 + FP8 indexer without our fused INT4 paths
            kv4, hc = {"ARC2_FNX_QSA_FP8KV": "1"}, {"ARC2_FNX_QUANT_HC": "1", **fl.DIAG}
            int8d = fl.requant(512, "hybrid", hc=True, bits=8)
            if int8d:
                c4c1 = (("c4", 4), ("c1", 1))
                for stack, extra in (("probe_fp8idx", ATTN_FP8_INDEXER), ("probe_bf16idx", [])):
                    dump = fb.TMP / f"dump_{stack}"
                    batch_check(stack, int8d, "int4_per_token_head", {**kv4, **hc, "ARC2_FNX_LAYER_DUMP": str(dump)},
                                0.86, extra_args=extra, tags=c4c1,
                                after_pass=lambda name, d=dump: pack_dump(d, fb.OUT / name / "layer_dump.npz"))
                batch_check("side_fp8kv", int8d, "fp8_e4m3", {**kv4, **hc}, 0.86, extra_args=ATTN_FP8_INDEXER,
                            tags=(("c1", 1), ("c4", 4)))
                batch_check("side_nofuse", int8d, "int4_per_token_head",
                            {**kv4, **hc, "ARC2_FNX_INT4_FUSED_RHT": "0", "ARC2_FNX_INT4_FOLD": "0"}, 0.86,
                            extra_args=ATTN_FP8_INDEXER, tags=(("c4", 4),))
            return
        if MODE == "blocksweep":
            # the 4-at-once corruption needs K4V4 KV and the FP8 indexer together, at vLLM's derived 1552-token block
            # (indexer page 388 rows); does another block geometry avoid it? 2048 -> 512 rows, 1600 -> 400 rows.
            # Every server logs KV block-ownership violations (two live owners of one block ID) to owner_<stack>.jsonl;
            # the default-block control goes first so the bug reproduces under the check.
            kv4, hc = {"ARC2_FNX_QSA_FP8KV": "1"}, {"ARC2_FNX_QUANT_HC": "1", **fl.DIAG}
            int8d = fl.requant(512, "hybrid", hc=True, bits=8)
            if int8d:
                four = (("c4", 4), ("dup4", 4))
                for bs, tags in ((None, four), (2048, (("c1", 1),) + four), (1600, four)):
                    stack = f"full_bs{bs or 'auto'}"
                    owner = {"ARC2_FNX_OWNER_CHECK": str(fb.OUT / f"owner_{stack}.jsonl")}
                    batch_check(stack, int8d, "int4_per_token_head", {**kv4, **hc, **owner}, 0.86,
                                extra_args=ATTN_FP8_INDEXER + (["--block-size", str(bs)] if bs else []), tags=tags)
            return
        if MODE == "batchiso":
            two = (("c1", 1), ("c4", 4))
            batch_check("kv4", "hybrid", "int4_per_token_head", {"ARC2_FNX_QSA_FP8KV": "1"}, 0.86, tags=two)
            batch_check("idx8", "hybrid", "bfloat16", {}, 0.92, extra_args=ATTN_FP8_INDEXER, tags=two)  # BF16 KV: 0.86 leaves < 32k
            int8d = fl.requant(512, "hybrid", hc=True, bits=8)
            if int8d:
                batch_check("int8donly", int8d, "bfloat16", {"ARC2_FNX_QUANT_HC": "1", **fl.DIAG}, 0.86, tags=two)
            return
        if MODE == "dense8":
            # util 0.86: prompt_logprobs materializes full-vocab logits for all 4 x 256 rows at once (486 MiB),
            # which the startup memory profile does not reserve; at 0.92 the INT4 stack's 4-at-once pass OOMed
            int8d = fl.requant(512, "hybrid", hc=True, bits=8)
            if int8d:
                batch_check("int8d", int8d, "int4_per_token_head",
                            {"ARC2_FNX_QSA_FP8KV": "1", "ARC2_FNX_QUANT_HC": "1", **fl.DIAG}, 0.86,
                            extra_args=ATTN_FP8_INDEXER)
                fb.shutil.rmtree(fb.MODELS / int8d, ignore_errors=True)  # disk
            model, env = level_model(384, "keep384_jack.json", bits=8)
            if model:
                tf_pass("tf_keep384_jack_int8d", model, "int4_per_token_head", env, 0.90, TF_BATCHED,
                        extra_args=ATTN_FP8_INDEXER)
            int4 = fl.requant(512, "hybrid", hc=True)  # the INT4 stack's batch drift, redone with room for logits
            if int4:
                batch_check("int4r", int4, "int4_per_token_head",
                            {"ARC2_FNX_QSA_FP8KV": "1", "ARC2_FNX_QUANT_HC": "1", **fl.DIAG}, 0.86,
                            extra_args=ATTN_FP8_INDEXER)
            return
        if MODE == "batch":
            batch_check("bf16", "hybrid", "bfloat16", {}, 0.92)
            quant = fl.requant(512, "hybrid", hc=True)
            if quant:
                batch_check("int4", quant, "int4_per_token_head",
                            {"ARC2_FNX_QSA_FP8KV": "1", "ARC2_FNX_QUANT_HC": "1", **fl.DIAG}, 0.92,
                            extra_args=ATTN_FP8_INDEXER)
            return
        if MODE == "ref":
            # the model as shipped: BF16 dense, BF16 KV, BF16 indexer cache (no logits room needed beyond 256 rows)
            tf_pass("tf_keep512_bf16", "hybrid", "bfloat16", {}, 0.92, TF_BATCHED)
            ref_int4_pass("tf_keep512_int4")
            return
        int4_ok = fl.kernel_check()
        fb.event("int4_kernel_ok", ok=int4_ok)
        if MODE == "kl":  # KL only, for each mask in turn (one box sweeps several cuts)
            if os.environ.get("FNX_Q_FLOOR") == "1":
                ref_int4_pass("tf_keep512_int4_repeat")
            if os.environ.get("FNX_Q_DECOMP") == "1":
                tf_pass("tf_keep512_bf16_idx8", "hybrid", "bfloat16", {}, 0.92, TF_BATCHED, extra_args=ATTN_FP8_INDEXER)
                tf_pass("tf_keep512_bf16_kv4_idx8", "hybrid", "int4_per_token_head", {"ARC2_FNX_QSA_FP8KV": "1"}, 0.92,
                        TF_BATCHED, extra_args=ATTN_FP8_INDEXER)
                quant = fl.requant(512, "hybrid", hc=True)
                if quant:
                    tf_pass("tf_keep512_int4dense_bf16kv", quant, "bfloat16", {"ARC2_FNX_QUANT_HC": "1", **fl.DIAG}, 0.92,
                            TF_BATCHED)
            fb.shutil.rmtree(fb.MODELS / "lanes_keep512_q4", ignore_errors=True)  # disk: one cut at a time
            for mask in [m for m in os.environ.get("FNX_Q_MASKS", "").split(",") if m]:
                if fb.left() < 1500:
                    fb.event("skip_budget", mask=mask, left=round(fb.left()))
                    break
                keep = round(sum(len(v) for v in json.loads((fb.JOB / mask).read_text())["keep"].values()) / 48)
                model, env = level_model(keep, mask)
                if model:
                    tf_pass(f"tf_{Path(mask).stem}_int4", model, "int4_per_token_head", env, 0.90, TF_BATCHED,
                            extra_args=ATTN_FP8_INDEXER)
                    if mask == os.environ.get("FNX_Q_TOPK_MASK"):
                        for k in [int(x) for x in os.environ.get("FNX_Q_TOPK", "").split(",") if x]:
                            if fb.left() < 1200:
                                fb.event("skip_budget", mask=mask, topk=k, left=round(fb.left()))
                                break
                            view = fl.topk_view(model, k)
                            tf_pass(f"tf_{Path(mask).stem}_top{k}_int4", view, "int4_per_token_head", env, 0.90,
                                    TF_BATCHED, extra_args=ATTN_FP8_INDEXER)
                            fb.shutil.rmtree(fb.MODELS / view, ignore_errors=True)
                for n in (f"q_{Path(mask).stem}", f"lanes_keep{Path(mask).stem}_q4"):  # disk: one cut at a time
                    fb.shutil.rmtree(fb.MODELS / n, ignore_errors=True)
            return
        model, env = level_model(KEEP, MASK)
        if model is None:
            return
        tf_pass(f"tf_keep{KEEP}_int4", model, "int4_per_token_head", env, 0.90, TF_BATCHED, extra_args=ATTN_FP8_INDEXER)
        puzzles(f"keep{KEEP}", model, env, "int4_per_token_head", 1)
        if os.environ.get("FNX_Q_BENCH", "1") == "1" and fb.left() > 2700:
            fb.phase_fnx(f"bench_keep{KEEP}", MASK, "auto_fit", 64, 8192, 0.96, fl.graphs(64), model=model,
                         kv="int4_per_token_head", env_extra=env, extra_args=ATTN_FP8_INDEXER)
    finally:
        fb.stop_server()
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
