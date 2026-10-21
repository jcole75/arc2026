#!/usr/bin/env python3
"""Idle host RAM for Flash-Next lanes on 4x L4 (keep-384, INT4 stack: INT4 dense + HC up, K4V4 QSA KV, FP8 indexer,
TP4 + EP, util 0.96).

Piece 1, ARC2_FNX_EMBED_HOST=1 (embed_tokens in pinned host memory, read through UVA): KV pool before / after,
bitwise exactness (teacher-forced and CUDA-graph greedy), decode tok/s at the new resident fit.
Piece 2 sizing: how often vLLM preempts (by recompute) under Jack's KV-aware admission at the 64k cap, with every
preemption logged (ARC2_FNX_PREEMPT_LOG): the work a host KV tier could save.

Phases (results under /kaggle/working/<phase>/, resume-safe markers):
  env, dl          shared with fnx_boot
  embed_check      check_embed_host.py on one GPU: UVA lookups == GPU lookups bitwise (eager + CUDA graph), offload()
                   frees the table and keeps a tied one; gather timings
  probe_plain      graph server (graph sizes as the lanes probes): KV pool, smoke, greedy-graph pass
  probe_host       same with ARC2_FNX_EMBED_HOST=1; its greedy-graph pass is compared bitwise to probe_plain
  tf_plain/tf_host teacher-forced held-out corpus (prompt_logprobs top-20, eager), compared bitwise, plus an
                   in-server repeat of the first items (the run-to-run floor)
  fit_host         decode tok/s at the host config's resident fit (fnx_boot.phase_fnx "auto_fit", exact graph sizes)
  puzzles_host384  30 dev puzzles at the 64k cap, Jack's admission (fnx_quality.puzzles), preemptions logged
  fit_plain        (budget permitting) decode tok/s at the plain resident fit
(No DP4 here: each DP engine pins its own 47.7 GB PLE table, more than the box's RAM.)
Env: FNX_HK_MASK (keep384_jack.json), FNX_HK_SKIP (comma list of phases), FNX_Q_MINUTES (puzzle deadline, 60).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

import fnx_boot as fb
import fnx_lanes as fl

os.environ.setdefault("FNX_Q_MINUTES", "60")
import fnx_quality as fq  # noqa: E402

fq.KEEP = 384
MASK = os.environ.get("FNX_HK_MASK", "keep384_jack.json")
KV = "int4_per_token_head"
ATTN = ["--attention-config", json.dumps({"indexer_kv_dtype": "fp8"})]
SERVER_ENV = {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4"}
HOST = {"ARC2_FNX_EMBED_HOST": "1"}
PORT = 8043
BASE = f"http://127.0.0.1:{PORT}"
SKIP = {x for x in os.environ.get("FNX_HK_SKIP", "").split(",") if x}
GREEDY_GEN = 256


def prepare():
    """keep-384 prune + INT4 requant (gdn, qsa, hc_up): (model dir name, server env)."""
    pruned = fq.prune(384, MASK)
    model, env = fl.config_args(384, pruned, "full", True, True, KV)
    if model is None:
        raise RuntimeError("requant failed")
    return model, env


def post(body, timeout=1800):
    return fb.post_json(BASE + "/v1/completions", {"model": "fnx", **body}, timeout=timeout)


def greedy_pass(d, model) -> dict:
    """Greedy decode under CUDA graphs with logprobs: one request at a time (batch 1), one n=8 request (batch 8),
    and the first prompt again (in-server repeat). Bitwise comparable across servers with the same graph sizes."""
    prompts = fb.replay_prompts(fb.MODELS / model)  # 4 each at ~1.5k / 6k / 20k tokens
    out = {}
    for k, i in (("p1500", 0), ("p6000", 4), ("p20000", 8), ("p1500_n8", 1), ("p1500_again", 0)):
        n = 8 if k.endswith("n8") else 1
        try:
            r = post({"prompt": prompts[i], "max_tokens": GREEDY_GEN if n == 1 else 128, "temperature": 0, "n": n,
                      "logprobs": 5, "return_token_ids": True})
            out[k] = [{"ids": c.get("token_ids"), "lp": (c.get("logprobs") or {}).get("token_logprobs"),
                       "top": (c.get("logprobs") or {}).get("top_logprobs")} for c in r["choices"]]
        except Exception as exc:  # noqa: BLE001
            out[k] = {"error": repr(exc)[:300]}
    (d / "greedy.json").write_text(json.dumps(out))
    same = out.get("p1500") == out.get("p1500_again")
    fb.event("greedy_pass", dir=d.name, repeat_equal=same, errors=sum(1 for v in out.values() if isinstance(v, dict)))
    return out


def probe(name, model, env, dp=1) -> dict:
    """Boot (lanes probe settings), KV pool facts, smoke, greedy-graph pass (dp == 1), stop."""
    d = fb.OUT / name
    d.mkdir(parents=True, exist_ok=True)
    if fb.done(name):
        return json.loads((d / "summary.json").read_text())
    argv = fb.fnx_server_argv(fb.MODELS / model, PORT, 64, 8192, 0.96, fl.graphs(64), KV, extra_args=ATTN, dp=dp)
    fb.facts(d, "before")
    ready = fb.start_server(argv, d / "server.log", port=PORT, env_extra={**SERVER_ENV, **env})
    summary = {"ready_seconds": ready, "dp": dp, "env": env, **fb.server_facts(d / "server.log", d / "server_facts.txt")}
    fb.facts(d, "after_load")
    if ready:
        fb.smoke(BASE, d / "smoke.json")
        if dp == 1:
            greedy_pass(d, model)
    fb.stop_server()
    (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    fb.event("kv_pool", name=name, **{k: v[:4] for k, v in summary.items() if k in fb.KV_RE})
    fb.mark(name, ok=bool(ready))
    return summary


def tf_run(name, model, env, repeat=2) -> bool:
    """Teacher-forced corpus (as fnx_quality.tf_pass: eager, util 0.90, prompt_logprobs top-20), then the first
    `repeat` items again on the same server."""
    d = fb.OUT / name
    d.mkdir(parents=True, exist_ok=True)
    if fb.done(name):
        return True
    corpus = fb.TMP / "tf_corpus.json"
    if not corpus.exists():
        fb.run([fb.PY, fb.JOB / "tf_corpus.py", fq.TRACES, fb.MODELS / model, corpus], log=d / "corpus.log", check=False)
    items = json.loads(corpus.read_text())
    argv = fb.fnx_server_argv(fb.MODELS / model, PORT, 2, 512, 0.90, [1, 2], KV, extra_args=ATTN, max_len=32768,
                              eager=True, max_logprobs=fq.TOPN)
    ready = fb.start_server(argv, d / "server.log", port=PORT, env_extra={**SERVER_ENV, **env})
    fb.server_facts(d / "server.log", d / "server_facts.txt")
    if not ready:
        fb.stop_server()
        fb.event("tf_error", name=name, error="server")
        return False
    t, errors = time.time(), 0
    for k, it in enumerate(items + items[:repeat]):
        key = it["key"] + ("__again" if k >= len(items) else "")
        try:
            r = post({"prompt": it["ids"], "max_tokens": 1, "temperature": 0, "prompt_logprobs": fq.TOPN})
            actual, top_ids, top_lp = fq.parse_prompt_logprobs(r["choices"][0]["prompt_logprobs"], it["ids"],
                                                               it["prompt_len"])
            np.savez_compressed(d / f"{key}.npz", actual=actual, top_ids=top_ids, top_lp=top_lp)
        except Exception as exc:  # noqa: BLE001
            errors += 1
            fb.event("tf_item_error", name=name, key=key, error=repr(exc)[:300])
    fb.stop_server()
    fb.event("tf_done", name=name, items=len(items), errors=errors, seconds=round(time.time() - t))
    fb.mark(name, items=len(items), errors=errors)
    return errors < len(items)


def same_npz(a, b) -> dict:
    x, y = np.load(a), np.load(b)
    res = {k: x[k].tobytes() == y[k].tobytes() for k in ("actual", "top_ids", "top_lp")}
    if not res["actual"]:
        diff = np.abs(np.nan_to_num(x["actual"]) - np.nan_to_num(y["actual"]))
        res["actual_max_abs"] = float(diff.max())
    return res


def compare_tf() -> dict:
    p, h = fb.OUT / "tf_plain", fb.OUT / "tf_host"
    keys = sorted(f.stem for f in p.glob("*.npz") if not f.stem.endswith("__again"))
    per = {k: same_npz(p / f"{k}.npz", h / f"{k}.npz") for k in keys if (h / f"{k}.npz").exists()}
    rep = {}
    for side in (p, h):
        for f in side.glob("*__again.npz"):
            rep[f"{side.name}/{f.stem}"] = same_npz(side / f"{f.stem.removesuffix('__again')}.npz", f)
    res = {"items": len(per), "bitwise_items": sum(all(v[x] for x in ("actual", "top_ids", "top_lp")) for v in per.values()),
           "positions": int(sum(np.load(p / f"{k}.npz")["actual"].size for k in per)),
           "in_server_repeat_bitwise": all(all(v[x] for x in ("actual", "top_ids", "top_lp")) for v in rep.values()),
           "per_item": per, "repeat": rep}
    (fb.OUT / "tf_compare.json").write_text(json.dumps(res, indent=1) + "\n")
    fb.event("tf_compare", **{k: v for k, v in res.items() if k not in ("per_item", "repeat")})
    return res


def compare_greedy() -> dict:
    try:
        a = json.loads((fb.OUT / "probe_plain" / "greedy.json").read_text())
        b = json.loads((fb.OUT / "probe_host" / "greedy.json").read_text())
    except OSError:
        return {}
    res = {k: a.get(k) == b.get(k) and not isinstance(a.get(k), dict) for k in a}
    fb.event("greedy_compare", **res)
    return res


def pool_of(summary) -> int:
    try:
        return int(str(summary["kv_tokens"][0]).replace(",", ""))
    except (KeyError, IndexError, ValueError, TypeError):
        return 0


def step(name, fn, need=0):
    """Run one phase unless skipped, done or out of budget; a failed phase is logged and the job goes on."""
    if name in SKIP or fb.done(name):
        return None
    if fb.left() < need:
        fb.event("skip_budget", phase=name, left=round(fb.left()))
        return None
    fb.event("phase_start", phase=name)
    t = time.time()
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        fb.event("phase_error", phase=name, error=repr(exc)[:500])
        fb.stop_server()
        return None
    finally:
        fb.event("phase_end", phase=name, seconds=round(time.time() - t))


def embed_check():
    d = fb.OUT / "embed_check"
    d.mkdir(exist_ok=True)
    rc = fb.run([fb.PY, fb.JOB / "check_embed_host.py", d / "check.json"], log=d / "check.log", check=False,
                timeout=900)
    fb.event("embed_check", rc=rc, summary=[l for l in fb.tail(d / "check.log", 5) if l.startswith("SUMMARY")])
    fb.mark("embed_check", rc=rc)


def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_hostkv", mask=MASK)
    results = {}
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl)):
            if not fb.done(name):
                fb.event("phase_start", phase=name)
                fn()
                fb.event("phase_end", phase=name)
        step("embed_check", embed_check)
        model, env = prepare()
        host_env = {**env, **HOST}
        step("probe_plain", lambda: probe("probe_plain", model, env))
        step("probe_host", lambda: probe("probe_host", model, host_env))
        pools = {}
        for name in ("probe_plain", "probe_host"):
            f = fb.OUT / name / "summary.json"
            pools[name] = pool_of(json.loads(f.read_text())) if f.exists() else 0
        results["pool_plain"], results["pool_host"] = pools["probe_plain"], pools["probe_host"]
        if results["pool_plain"]:
            results["pool_gain"] = round(results["pool_host"] / results["pool_plain"] - 1, 4)
        results["greedy_bitwise"] = compare_greedy()
        fb.event("pool_compare", **{k: results.get(k) for k in ("pool_plain", "pool_host", "pool_gain")})
        step("tf_plain", lambda: tf_run("tf_plain", model, env), need=1800)
        step("tf_host", lambda: tf_run("tf_host", model, host_env), need=1800)
        if fb.done("tf_plain") and fb.done("tf_host"):
            results["tf"] = {k: v for k, v in compare_tf().items() if k not in ("per_item", "repeat")}
        if results["pool_host"]:
            sizes = sorted(set(fl.graphs(64)) | set(fl.exact_sizes([results["pool_host"]], 1, 64)))
            step("fit_host", lambda: fb.phase_fnx("fit_host", MASK, "auto_fit", 64, 8192, 0.96, sizes, model=model,
                                                  kv=KV, env_extra=host_env, extra_args=ATTN), need=3600)
        # the preemption measurement runs on the host-embedding config, or on the plain one if that did not boot
        label, penv = ("host384", host_env) if results["pool_host"] else ("plain384", env)
        path = fb.OUT / f"puzzles_{label}" / "preempt.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        step(f"puzzles_{label}", lambda: fq.puzzles(label, model, {**penv, "ARC2_FNX_PREEMPT_LOG": str(path)}, KV, 1),
             need=3000)
        if results["pool_plain"]:
            sizes = sorted(set(fl.graphs(64)) | set(fl.exact_sizes([results["pool_plain"]], 1, 64)))
            step("fit_plain", lambda: fb.phase_fnx("fit_plain", MASK, "auto_fit", 64, 8192, 0.96, sizes, model=model,
                                                   kv=KV, env_extra=env, extra_args=ATTN), need=3000)
    finally:
        fb.stop_server()
        (fb.OUT / "hostkv_results.json").write_text(json.dumps(results, indent=1) + "\n")
        fb.event("end", seconds=round(time.time() - fb.T_START), **{k: v for k, v in results.items() if k != "tf"})


if __name__ == "__main__":
    main()
