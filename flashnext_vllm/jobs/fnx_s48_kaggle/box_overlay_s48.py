#!/usr/bin/env python3
"""Build the stack48 Flash-Next overlay for Kaggle and prove it lossless on the config the notebook serves.

The same flow as Jack's box_overlay.py (keep-384, TP4), for our measured config (s48_config.py):
  1  prune the public hybrid with keep340_tau (uneven), requant_dense --bits 8 --clip of GDN / QSA / HC-up / lm_head /
     HC down: the checkpoint the eval120 arm served (lanes_keep340_keep340_tau_q8lmhcd)
  2  build_overlay.py -> OUT/overlay: fnx_overlay.json (byte ranges of the public hybrid, sha256-checked) +
     overlay-*.safetensors (the requantized tensors) + config / tokenizer
  3  boots of the stack48 server from one model path (kaggle_fast.MODEL_DIR, the path the notebook uses):
       A  stock loader on the materialized checkpoint, parameter hashes, greedy prompts
       B  fnx_overlay loader (hybrid + overlay), parameter hashes, greedy prompts, then a 48-lane workload (every
          lazily compiled kernel of the served shapes) with a decode-rate sample
     A vs B: every parameter hash of every rank must match, and the greedy token ids -> OUT/overlay_verify.json
  4  every compile cache as OUT/cache/boot_cache_pack.tar + cache_manifest.json (what kaggle_fast restores)
Run on Kaggle by kaggle_build_s48.py. FNX_OV_BOOTS (default "AB").
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path

import fnx_boot as fb
import s48_config as s48

# work dirs and overlay name from the stack config (r64: REAP-256); stack48 / 56 / 56k / 56h keep keep340_tau's
PRUNED, QUANT = getattr(s48, "PRUNED", "k340tau"), getattr(s48, "QUANT", "k340tau_q8lmhcd")
OVERLAY_NAME = getattr(s48, "OVERLAY_NAME", "k340tau-q8lmhcd")
PORT = 8043
BASE = f"http://127.0.0.1:{PORT}"
PROMPTS = ["The capital of France is", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
           "Grid puzzle. Input:\n0 0 1\n0 1 0\n1 0 0\nOutput (mirror left-right):\n",
           "List the first ten prime numbers:"]


def link_dir() -> Path:
    import kaggle_fast as kf

    return kf.MODEL_DIR


def greedy(tag: str) -> dict:
    out = {}
    for i, p in enumerate(PROMPTS):
        try:
            r = fb.post_json(BASE + "/v1/completions", {"model": "fnx", "prompt": p, "max_tokens": 48, "temperature": 0,
                                                       "return_token_ids": True}, timeout=600)
            c = r["choices"][0]
            out[str(i)] = {"ids": c.get("token_ids"), "text": c["text"]}
        except Exception as exc:  # noqa: BLE001
            out[str(i)] = {"error": repr(exc)[:300]}
    (fb.OUT / f"greedy_{tag}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def workload(d: Path) -> dict:
    """48 lanes of 6k-token prompts decoding 384 tokens: the served shapes, plus a decode-rate sample."""
    import depth_load

    t = time.time()
    fb.run([fb.PY, "-c", "import json, sys, pathlib; sys.path.insert(0, %r); import depth_load; "
            "json.dump(depth_load.build_prompts(pathlib.Path(%r), pathlib.Path(%r), %d, 6000), open(%r, 'w'))"
            % (str(fb.JOB), str(fb.JOB / "arc-agi-2_training_challenges.json"), str(link_dir()), s48.LANES,
               str(fb.TMP / "jit_prompts.json"))], log=d / "jit_prompts.log", check=False)
    sampler = fb.vllm_metrics.Sampler(BASE, d / "metrics.jsonl")
    sampler.start()
    stats = depth_load.run_level(BASE, "fnx", json.loads((fb.TMP / "jit_prompts.json").read_text()), s48.LANES, 900,
                                 384, d / "jit_workload.jsonl", once=True)
    sampler.stop()
    w = fb.vllm_metrics.window(sampler.samples, t + 240, time.time())
    return {"seconds": round(time.time() - t), "load": stats, "gen_tok_s": w.get("gen_tok_s"),
            "running_mean": w.get("running_mean")}


def boot(tag: str, overlay: bool) -> dict:
    d = fb.OUT / f"boot_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    link = link_dir()
    if link.is_symlink() or link.is_file():
        link.unlink()
    elif link.exists():
        shutil.rmtree(link)
    link.parent.mkdir(parents=True, exist_ok=True)
    if overlay:  # a real dir: small files + manifest + roots, as the Kaggle notebook builds it
        link.mkdir()
        for f in (fb.OUT / "overlay").iterdir():
            if not f.name.endswith(".safetensors"):
                shutil.copy2(f, link / f.name)
        (link / "fnx_overlay_roots.json").write_text(json.dumps(
            {"hybrid": str(fb.MODELS / "hybrid"), "overlay": str(fb.OUT / "overlay")}))
    else:
        link.symlink_to(fb.MODELS / QUANT, target_is_directory=True)
    argv = s48.server_argv(str(fb.PY), link, PORT, overlay=overlay)
    env = {**s48.server_env(fb.JOB), "ARC2_FNX_PARAM_HASHES": str(d / "hashes")}
    t = time.time()
    ready = fb.start_server(argv, d / "server.log", port=PORT, env_extra=env)
    res = {"tag": tag, "overlay": overlay, "ready": bool(ready), "wall_to_ready_s": round(time.time() - t)}
    try:
        import fnx_bootlab

        res.update(fnx_bootlab.log_phases(d / "server.log"))
    except Exception as exc:  # noqa: BLE001
        res["log_phases_error"] = repr(exc)[:200]
    res.update(fb.server_facts(d / "server.log", d / "server_facts.txt"))
    if ready:
        fb.smoke(BASE, d / "smoke.json")
        res["greedy"] = greedy(tag)
        if overlay:
            try:
                res["workload"] = workload(d)
            except Exception as exc:  # noqa: BLE001
                res["workload_error"] = repr(exc)[:300]
    else:
        res["log_tail"] = fb.tail(d / "server.log", 60)
    fb.stop_server()
    fb.event("ov_boot", **{k: v for k, v in res.items() if k not in ("greedy", "log_tail")})
    return res


# run-time scratch buffers the hash plugin also sees (named_buffers): their bytes are whatever the allocator handed
# out, not weights (r64, 25-Oct: QSA's top-k index buffer differed between boots A and B, every weight matched)
SCRATCH = re.compile(r"\.topk_indices_buffer$")


def compare_hashes(a: Path, b: Path) -> dict:
    out = {"ranks": 0, "params": 0, "equal": 0, "differ": [], "only_a": [], "only_b": [], "scratch_differ": []}
    for fa in sorted(a.glob("params_rank*.json")):
        fbb = b / fa.name
        if not fbb.exists():
            out["only_a"].append(fa.name)
            continue
        pa, pb = json.loads(fa.read_text())["params"], json.loads(fbb.read_text())["params"]
        out["ranks"] += 1
        for n in sorted(set(pa) | set(pb)):
            if n not in pb:
                out["only_a"].append(n)
            elif n not in pa:
                out["only_b"].append(n)
            elif SCRATCH.search(n):
                if pa[n] != pb[n]:
                    out["scratch_differ"].append([fa.name, n])
            else:
                out["params"] += 1
                if pa[n] == pb[n]:
                    out["equal"] += 1
                else:
                    out["differ"].append([fa.name, n])
    for k in ("differ", "only_a", "only_b", "scratch_differ"):
        out[k + "_count"] = len(out[k])
        out[k] = out[k][:40]
    return out


def main(pre_boot=None):
    fb.event("start", budget=fb.BUDGET, job="fnx_s48_kaggle/box_overlay_s48", mask=s48.MASK)
    results = {}
    try:
        if not (fb.MODELS / PRUNED / "PRUNE_RECEIPT.json").exists():
            t = time.time()
            fb.run([sys.executable, fb.JOB / "prune_experts.py", fb.MODELS / "hybrid", fb.JOB / s48.MASK,
                    fb.MODELS / PRUNED, "--allow-uneven"], log=fb.OUT / "prune.log")
            fb.event("prune", seconds=round(time.time() - t))
        if not (fb.MODELS / QUANT / "REQUANT_RECEIPT.json").exists():
            t = time.time()
            fb.run([fb.PY, fb.JOB / "requant_dense.py", fb.MODELS / PRUNED, fb.MODELS / QUANT, "--bits", 8,
                    "--modules", s48.REQUANT_MODULES, "--clip"], log=fb.OUT / "requant.log", timeout=3600)
            fb.event("requant", seconds=round(time.time() - t))
        if not (fb.OUT / "overlay" / "fnx_overlay.json").exists():
            t = time.time()
            fb.run([sys.executable, fb.JOB / "build_overlay.py", fb.MODELS / "hybrid", fb.MODELS / QUANT,
                    fb.JOB / s48.MASK, fb.OUT / "overlay", "--name", OVERLAY_NAME], log=fb.OUT / "build_overlay.log")
            fb.event("overlay_built", seconds=round(time.time() - t), summary=fb.tail(fb.OUT / "build_overlay.log", 1))
        if pre_boot:
            pre_boot()
        for tag in os.environ.get("FNX_OV_BOOTS", "AB"):
            if fb.left() < 900:
                fb.event("skip_budget", boot=tag, left=round(fb.left()))
                break
            # A stock, B fnx_overlay; C / D repeat them (FNX_OV_BOOTS=ABCD: is greedy repeatable on one path?)
            results[tag] = boot(tag, overlay=(tag in "BD"))
        verdict = {"config": {"argv": s48.server_argv("PY", link_dir()), "env": s48.server_env(fb.JOB)}}
        if "A" in results and "B" in results:
            verdict["hashes_A_vs_B"] = compare_hashes(fb.OUT / "boot_A" / "hashes", fb.OUT / "boot_B" / "hashes")
            ga, gb = results["A"].get("greedy"), results["B"].get("greedy")
            verdict["greedy_equal"] = bool(ga) and ga == gb
        for x, y in (("A", "C"), ("B", "D"), ("C", "D")):
            if x in results and y in results:
                gx, gy = results[x].get("greedy") or {}, results[y].get("greedy") or {}
                verdict[f"greedy_{x}_vs_{y}"] = {k: gx.get(k) == gy.get(k) for k in sorted(set(gx) | set(gy))}
        h = verdict.get("hashes_A_vs_B") or {}
        verdict["lossless"] = bool(h.get("params")) and h.get("equal") == h.get("params") and not h.get(
            "only_a_count") and not h.get("only_b_count")
        verdict["boots"] = {t: {k: v for k, v in r.items() if k != "greedy"} for t, r in results.items()}
        (fb.OUT / "overlay_verify.json").write_text(json.dumps(verdict, indent=1) + "\n")
        fb.event("verdict", lossless=verdict["lossless"], hashes=h.get("equal"), params=h.get("params"),
                 differ=h.get("differ_count"), greedy_equal=verdict.get("greedy_equal"))
        if (results.get("B") or {}).get("ready"):
            pack_dir = fb.OUT / "cache"
            pack_dir.mkdir(parents=True, exist_ok=True)
            pack = pack_dir / "boot_cache_pack.tar"  # kaggle_fast finds it by cache_manifest.json
            subs = ("vllm", "triton", "inductor", "flashinfer", "nv", "xdg", "humming")
            with tarfile.open(pack, "w") as tf:
                for sub in subs:
                    if (fb.TMP / "cache" / sub).exists():
                        tf.add(fb.TMP / "cache" / sub, arcname=sub)
            sizes = {sub: round(sum(f.stat().st_size for f in (fb.TMP / "cache" / sub).rglob("*") if f.is_file()) / 1e6, 1)
                     for sub in subs if (fb.TMP / "cache" / sub).exists()}
            (pack_dir / "cache_manifest.json").write_text(json.dumps(
                {"dirs_mb": sizes, "model_dir": str(link_dir()), "config": "stack48", "boots": list(results)},
                indent=1) + "\n")
            fb.event("cache_pack", mb=round(pack.stat().st_size / 1e6, 1), dirs_mb=sizes)
    finally:
        fb.stop_server()
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
