#!/usr/bin/env python3
"""Boot lab: where Flash-Next's ~7-minute cold load goes on 4x L4, and how much a shipped compile-cache pack saves.

One prune level on the INT4 stack (TP4 full config), booted three times:
  A  cold: empty compile caches (vLLM/torch.compile, inductor, Triton, FlashInfer JIT, CUDA), cold page cache;
     then a short workload (16k-token prompts, decode) so lazily compiled Triton kernels land in the cache too,
     and every cache is packed into OUT/boot_cache_pack.tar.gz (what a Kaggle dataset would ship).
  B  the pack restored into fresh cache dirs, model files evicted from the page cache (cold disk).
  C  same caches, page cache warm (the best case).
Per boot: wall time to ready, and the server log's phases (weights, model load, engine init, graph capture).
Env: FNX_BOOT_KEEP (default 384), FNX_BOOT_MASK (bundle mask file).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import fnx_boot as fb
import fnx_lanes as fl
import depth_load

KEEP = int(os.environ.get("FNX_BOOT_KEEP", "384"))
MASK = os.environ.get("FNX_BOOT_MASK", "keep384_speedonly.json")
CACHE = fb.TMP / "cache"
CACHE_DIRS = ("vllm", "triton", "inductor", "flashinfer", "nv")
PORT = 8043
BASE = f"http://127.0.0.1:{PORT}"
STAMP = re.compile(r"(\d\d-\d\d \d\d:\d\d:\d\d)")


def log_phases(log: Path) -> dict:
    text = log.read_text(errors="replace")

    def first(pattern):
        m = re.search(pattern, text)
        return float(m.group(1)) if m else None

    stamps = [m.group(1) for m in STAMP.finditer(text)]
    to_s = lambda x: time.mktime(time.strptime("2026-" + x, "%Y-%m-%d %H:%M:%S"))  # noqa: E731
    ready = re.search(r"(\d\d-\d\d \d\d:\d\d:\d\d) \[entry\.py:\d+\] Starting vLLM server", text)
    return {"loading_weights_s": first(r"Loading weights took ([\d.]+) seconds"),
            "model_loading_s": first(r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds"),
            "init_engine_s": first(r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+) s"),
            "graph_capture_s": [float(x) for x in re.findall(r"Graph capturing finished in (\d+) secs", text)][-2:],
            "log_span_s": round(to_s(ready.group(1)) - to_s(stamps[0])) if ready and stamps else None,
            "triton_jit_during_inference": len(re.findall(r"Triton kernel JIT compilation during inference", text))}


def evict(paths) -> int:
    """Drop files from the page cache without root (posix_fadvise DONTNEED); returns bytes advised."""
    total = 0
    if not hasattr(os, "posix_fadvise"):  # local tests on Windows
        return 0
    for root in paths:
        for p in Path(root).rglob("*"):
            try:
                q = p.resolve()
                if not q.is_file():
                    continue
                with open(q, "rb") as fh:
                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                total += q.stat().st_size
            except OSError:
                continue
    return total


def workload(model_dir: Path) -> None:
    """A few deep prefills and decodes, so lazily compiled Triton kernels (prefill, conv, gating) get built."""
    prompts = depth_load.build_prompts(fb.JOB / "arc-agi-2_training_challenges.json", model_dir, 6, 16000)
    depth_load.run_level(BASE, "fnx", prompts, 6, 420, 256, fb.OUT / "bootlab_workload.jsonl", once=True)


def boot(tag: str, model: str, env: dict) -> dict:
    d = fb.OUT / f"boot_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    argv = fb.fnx_server_argv(fb.MODELS / model, PORT, 64, 8192, 0.96, fl.graphs(64), "int4_per_token_head",
                              extra_args=["--attention-config", json.dumps({"indexer_kv_dtype": "fp8"})])
    t = time.time()
    ready = fb.start_server(argv, d / "server.log", port=PORT, env_extra={"VLLM_PLE_CPU_OFFLOAD": "1",
                                                                       "OMP_NUM_THREADS": "4", **env})
    res = {"tag": tag, "ready": bool(ready), "wall_to_ready_s": round(time.time() - t), **log_phases(d / "server.log")}
    if ready and tag == "A":
        fb.smoke(BASE, d / "smoke.json")
        t2 = time.time()
        workload(fb.MODELS / model)
        res["workload_s"] = round(time.time() - t2)
        res.update({"triton_jit_during_inference": log_phases(d / "server.log")["triton_jit_during_inference"]})
    fb.stop_server()
    fb.event("boot", **res)
    return res


def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_bootlab", keep=KEEP, mask=MASK)
    results = []
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl)):
            if not fb.done(name):
                fb.event("phase_start", phase=name)
                fn()
                fb.event("phase_end", phase=name)
        pruned = f"boot_keep{KEEP}"
        if not (fb.MODELS / pruned / "PRUNE_RECEIPT.json").exists():
            fb.run([sys.executable, fb.JOB / "prune_experts.py", fb.MODELS / "hybrid", fb.JOB / MASK, fb.MODELS / pruned],
                   log=fb.OUT / "prune.log", check=False)
        model, env = fl.config_args(KEEP, pruned, "full", True, True, "int4_per_token_head")
        sizes = {"model_gb": round(sum(p.resolve().stat().st_size for p in (fb.MODELS / model).glob("*.safetensors")) / 1e9, 1)}
        fb.event("bootlab_model", model=model, **sizes)
        for sub in CACHE_DIRS:  # A: empty compile caches, cold page cache
            shutil.rmtree(CACHE / sub, ignore_errors=True)
        fb.event("evict", bytes=evict([fb.MODELS / model, fb.MODELS / "hybrid"]))
        results.append(boot("A", model, env))
        pack = fb.OUT / "boot_cache_pack.tar.gz"
        with tarfile.open(pack, "w:gz") as tf:
            for sub in CACHE_DIRS:
                if (CACHE / sub).exists():
                    tf.add(CACHE / sub, arcname=sub)
        fb.event("cache_pack", mb=round(pack.stat().st_size / 1e6, 1),
                 dirs={s: round(sum(f.stat().st_size for f in (CACHE / s).rglob("*") if f.is_file()) / 1e6, 1)
                       for s in CACHE_DIRS if (CACHE / s).exists()})
        for sub in CACHE_DIRS:  # B: restore the pack into fresh dirs, cold page cache
            shutil.rmtree(CACHE / sub, ignore_errors=True)
        with tarfile.open(pack) as tf:
            tf.extractall(CACHE)
        fb.event("evict", bytes=evict([fb.MODELS / model, fb.MODELS / "hybrid"]))
        results.append(boot("B", model, env))
        results.append(boot("C", model, env))  # C: same caches, page cache warm from B
    finally:
        fb.stop_server()
        (fb.OUT / "bootlab_summary.json").write_text(json.dumps(results, indent=1) + "\n")
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
