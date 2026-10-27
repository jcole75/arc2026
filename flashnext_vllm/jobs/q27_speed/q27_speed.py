#!/usr/bin/env python3
"""Qwen3.8-27B NVFP4 serving speed (Q27_PANEL=targets30: accuracy on the 30-output panel, run to completion via Q27_MINUTES) on one 4x L4 box (Kaggle GPU image, network on), stock vLLM 0.30 from PyPI.

Goal (Jack 10-24): the most tokens per second from any 27B variant; short speed runs first, accuracy after.
Each arm boots the server with one change against the entry's recipe, then runs Jack's client on the public eval set
(all 172 outputs, xhigh, 65,536 cap, chain-tests) at LANES + 1 requests in flight for Q27_MINUTES, and reports steady
generation tok/s (vLLM's generation_tokens_total, minute Q27_WARM to the end), running/waiting lanes, KV use and
preemptions. Accuracy is not judged here (the window is too short); the fastest arms go on to a full panel.

Arms (Q27_ARMS, comma list; "+"-joined modifiers on a lane count, e.g. "n32,n32+mtp3,n32+car,n32+pp2"):
  nN        Jack's entry recipe at N lanes: TP4, NVFP4 (compressed-tensors), FP8 KV from the checkpoint (auto), MTP-2,
            prefix caching, 32 GB native host KV tier, --disable-custom-all-reduce, 8192 batched tokens, and Son's
            lossless pool (util 0.94 + cumem allocator + expandable segments instead of a fixed KV byte count)
  +mtp3     3 draft tokens          +mtp1     1 draft token          +nomtp   no speculative decoding
  +car      custom all-reduce on (drop --disable-custom-all-reduce)
  +pp2      pipeline 2 x tensor 2 (all-reduce over 2 GPUs instead of 4)
  +int4kv   --kv-cache-dtype int4_per_token_head (lossy; Son: fades at depth with Triton attention)
  +nohost   no host KV tier         +b4k      4096 batched tokens   +b2k  2048 batched tokens
  +u975     --gpu-memory-utilization 0.975 (Son's M4: +5.7 % pool on Flash-Next)
  +fp8w     Qwen/Qwen3.8-27B-FP8 weights (block-128 W8A8 FP8) instead of NVFP4
  +ll128    NCCL_PROTO=LL,LL128 NCCL_ALGO=Ring for the all-reduces
  +u90      --gpu-memory-utilization 0.90 (PP2: the last stage holds lm_head + MTP and OOMed at 0.94)
  +nvq      nvidia/Qwen3.8-27B-NVFP4 (ModelOpt; FP4 MLPs + lm_head) instead of unsloth's
  +dp2      data parallel 2 x tensor parallel 2 (pair with +car: custom all-reduce works on 2 PCIe GPUs)
  +fipc     FlashInfer PCIe-IPC all-reduce (env Q27_FLASHINFER=0.7.2.post1 upgrades flashinfer at env time)
  +hum      --linear-backend humming for the NVFP4 MLPs
  +simple   NCCL_PROTO=Simple        +tree     NCCL_ALGO=Tree        +p2psys  NCCL_P2P_LEVEL=SYS
  +p2poff   NCCL_P2P_DISABLE=1       +ch8/ch16 NCCL_MIN_NCHANNELS=8/16   +shmcpy  NCCL_SHM_USE_CUDA_MEMCPY=1
  +dual     two TP4 servers on the four GPUs under CUDA MPS, half the lanes each (overlap probe); +nomps: without MPS
  +nanb     Nanbeige/Nanbeige4.3-33B, online FP8 weights, FP8 KV, no MTP     +tp1  --tensor-parallel-size 1
  +ncdbg    NCCL_DEBUG=INFO, NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING (did NCCL see NCCL_PROTO / NCCL_ALGO?)
  +ltk      ARC2_FNX_LOGITS_TOPK=20 (top-k logits gather instead of the full-vocab all-gather)
  +fp8o     Qwen/Qwen3.8-27B BF16 quantized online by vLLM (--quantization fp8: per-tensor W8A8, CUTLASS FP8 GEMMs on
            sm89 instead of the block-128 path of the Qwen FP8 checkpoint), FP8 KV
  +fp8c     AzatAI/Qwen3.8-27B-FP8-dynamic (compressed-tensors FP8: per-channel weights, dynamic per-token activations)
  +i8       Freaksterz/Qwen3.8-27B-SmoothQuant-W8A8-INT8 (CUTLASS INT8 W8A8; down/out proj W8A16)
  +w4       RedHatAI/Qwen3.8-27B-INT4 (W4A16 g128 on every Linear incl. attention: Marlin everywhere, no FP8 GEMMs)
  env Q27_VLLM=0.32.0 installs that vLLM over 0.30 at env time (newer GDN / MTP / kernel code, same flags)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("BUDGET_SECONDS", str(4 * 3600))
import fnx_boot as fb  # noqa: E402  (venv, server helpers, events; its Flash-Next phases are not run)

MODELS = {"nvfp4": ("unsloth/Qwen3.8-27B-NVFP4", "f0b7c9e722f5565102fff8481c99e4d86ae099c7", fb.MODELS / "q27nvfp4"),
          # Qwen's own block-128 FP8 (W8A8 dynamic, FP8 tensor cores on sm89), 30.9 GB, with its MTP head
          "fp8": ("Qwen/Qwen3.8-27B-FP8", "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a", fb.MODELS / "q27fp8"),
          # NVIDIA ModelOpt NVFP4: every MLP and lm_head in FP4 (unsloth keeps lm_head + last 8 MLPs in FP8), 21.9 GB
          "nvq": ("nvidia/Qwen3.8-27B-NVFP4", "482ca0f3832238542f8f5295dde86b5f22711d80", fb.MODELS / "q27nvq"),
          # BF16 original (~54 GB) for vLLM's online FP8 (+fp8o)
          "bf16": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0", fb.MODELS / "q27bf16"),
          # community compressed-tensors checkpoints with MTP heads (found 10-24)
          "fp8c": ("AzatAI/Qwen3.8-27B-FP8-dynamic", "10c68ff4bfcfa1580bac4624f2592d4b7808a7d1", fb.MODELS / "q27fp8c"),
          "i8": ("Freaksterz/Qwen3.8-27B-SmoothQuant-W8A8-INT8", "2df4e3b00d4b865d59a7de0dc286fb18fd455a1e", fb.MODELS / "q27i8"),
          "w4": ("RedHatAI/Qwen3.8-27B-INT4", "91bd022d5b49442a868bc35008f6c21e1860edfa", fb.MODELS / "q27w4"),
          # Jack 10-25: Nanbeige4.3-33B (Llama arch, BF16 66 GB, 524k ctx, thinking by default) on the 30-output panel
          "nanb": ("Nanbeige/Nanbeige4.3-33B", "c1093c501cc6460427c0ac634db7223d0450c0ee", fb.MODELS / "nanb33")}
CT = {"nvfp4", "fp8c", "i8", "w4"}  # served with --quantization compressed-tensors
MODEL = MODELS["nvfp4"][2]
ARMS = [a for a in os.environ.get("Q27_ARMS", "n32").split(",") if a]
MINUTES = float(os.environ.get("Q27_MINUTES", "22"))
WARM = float(os.environ.get("Q27_WARM", "6"))  # minutes ignored at the start (prefill burst, ramp)
PANEL = os.environ.get("Q27_PANEL", "eval120")
# Q27_PROFILE=1: torch profiler on the server (--profiler-config, traces under <arm>/profile); at minute WARM + 2 of
# the window one /start_profile ... /stop_profile capturing Q27_PROFILE_ITERS steady-state engine steps
# (research loop 10-24 21:13: the 220 ms step is 40 ms fixed + 3.25 ms per lane, ~4x the per-lane roofline; only a
# kernel trace says which class carries the slope)
PROFILE = os.environ.get("Q27_PROFILE") == "1"
PROFILE_SECONDS = float(os.environ.get("Q27_PROFILE_SECONDS", "12"))  # wall time before /stop_profile
PROFILE_ITERS = int(os.environ.get("Q27_PROFILE_ITERS", "30"))  # engine steps captured (max_iterations); ~7 s at 220 ms  # eval120 = speed window; targets30 = accuracy (Jack's 30-output panel)
PORT = 8043
BASE = f"http://127.0.0.1:{PORT}"


def download(kind="nvfp4"):
    repo, rev, model = MODELS[kind]
    if (model / "config.json").exists():
        return
    d = fb.OUT / f"q27dl_{kind}"
    d.mkdir(exist_ok=True)
    code = ("from huggingface_hub import snapshot_download\n"
            f"snapshot_download({repo!r}, revision={rev!r}, local_dir={str(model)!r}, max_workers=16)\n"
            "print('DOWNLOAD_OK', flush=True)\n")
    t = time.time()
    fb.run([fb.PY, "-c", code], log=d / "download.log", env=dict(fb.ENV_BASE, HF_HUB_ENABLE_HF_TRANSFER="1"))
    size = sum(f.stat().st_size for f in model.rglob("*") if f.is_file())
    fb.event("download", model=kind, gb=round(size / 1e9, 1), seconds=round(time.time() - t))


def nvrtc_env() -> dict:
    """Humming JIT-compiles with NVRTC; libnvrtc dlopens libnvrtc-builtins by name, so its directory goes on
    LD_LIBRARY_PATH (else 'NVRTCCompiler run failed' at init, 10-24; same fix as jobs/fnx_int3)."""
    dirs = sorted({str(q.parent) for q in fb.VENV.rglob("libnvrtc-builtins.so*")})
    return {"LD_LIBRARY_PATH": ":".join(dirs + [x for x in os.environ.get("LD_LIBRARY_PATH", "").split(":") if x])}


def kind_of(mods) -> str:
    for k in ("fp8c", "i8", "w4", "nanb"):
        if k in mods:
            return k
    return "fp8" if "fp8w" in mods else "nvq" if "nvq" in mods else "bf16" if "fp8o" in mods else "nvfp4"


def argv(spec: str, port: int = PORT, dual: bool = False) -> tuple[list, dict, int]:
    """dual: one of two servers sharing the four GPUs (research loop 10-25 02:56: two TP4 servers under CUDA MPS overlap
    one server's all-reduce with the other's compute): half the lanes, Q27_DUAL_UTIL of the memory, stock allocator,
    no host KV tier."""
    head, *mods = spec.split("+")
    if "fcar" in mods:  # custom all-reduce forced on at TP4 over PCIe (Son's arc2_fnx_plugins force_car)
        mods = mods + ["car"]
    lanes = int(head.lstrip("n"))
    bad = set(mods) - {"mtp3", "mtp1", "nomtp", "car", "pp2", "int4kv", "nohost", "b4k", "b2k", "u975", "u90", "fp8w", "ll128", "nvq", "dp2", "fipc", "hum", "fcar", "fp8o", "fp8c", "i8", "w4", "simple", "tree", "p2psys", "ltk", "ncdbg", "p2poff", "ch8", "ch16", "shmcpy", "dual", "nomps", "nanb", "tp1", "entry", "kv12g5", "hada", "adm"}
    if not head.startswith("n") or bad:
        raise ValueError(f"arm {spec!r}")
    mtp = 3 if "mtp3" in mods else 1 if "mtp1" in mods else 0 if "nomtp" in mods or "nanb" in mods else 2
    batch = 2048 if "b2k" in mods else 4096 if "b4k" in mods else 8192
    kind = kind_of(mods)
    model = MODELS[kind][2]
    seqs = max(1, lanes // 2) if dual else lanes
    a = [fb.PY, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--host", "127.0.0.1", "--port", port,
         "--served-model-name", "fnx", "--distributed-executor-backend", "mp",
         *(["--quantization", "compressed-tensors"] if kind in CT else ["--quantization", "fp8"] if kind in ("bf16", "nanb") else []),
         # +entry: the 27B entry notebook's context (262,144) and cap (102,400, set in the client); +kv12g5: its fixed
         # 12.5 GiB KV pool per GPU (build_notebook --kv-cache-gib 12.5) instead of a utilization fraction
         "--max-model-len", 262144 if "entry" in mods else 81920, "--max-num-seqs", seqs, "--max-num-batched-tokens", batch,
         *(["--kv-cache-memory-bytes", 13421772800] if "kv12g5" in mods else
           ["--gpu-memory-utilization", os.environ.get("Q27_DUAL_UTIL", "0.45") if dual else "0.975" if "u975" in mods else "0.90" if "u90" in mods else "0.94"]),
         # cumem (VMM) buffers cannot be shared over CUDA IPC: custom / FlashInfer all-reduce failed graph capture with
         # custom_all_reduce.cuh:164 'invalid argument' (10-24), so those arms keep the stock allocator
         *([] if {"car", "fipc"} & set(mods) or dual else ["--enable-cumem-allocator"]),
         "--kv-cache-dtype", "int4_per_token_head" if "int4kv" in mods else "fp8" if kind in {"bf16", "fp8c", "i8", "w4", "nanb"} else "auto",
         "--reasoning-parser", "qwen3", "--language-model-only", "--no-enable-log-requests", "--enable-prefix-caching"]
    if "tp1" in mods:  # one big GPU (rtx6000x1). FlashInfer's JIT finds no target arch on the Blackwell box in this env
        # ("FlashInfer requires GPUs with sm75 or higher": TARGET_CUDA_ARCHS empty, 10-25 nanb33-panel), so Triton attention
        a += ["--tensor-parallel-size", 1, "--attention-backend", "TRITON_ATTN"]
    elif "pp2" in mods:
        a += ["--tensor-parallel-size", 2, "--pipeline-parallel-size", 2]
    elif "dp2" in mods:  # two engines of TP2: vLLM's custom / FlashInfer all-reduce only run on <= 2 PCIe-only GPUs
        a += ["--tensor-parallel-size", 2, "--data-parallel-size", 2]
    else:
        a += ["--tensor-parallel-size", 4]
    if "car" not in mods and "fipc" not in mods:
        a += ["--disable-custom-all-reduce"]
    if "hum" in mods:  # Humming W4A16 instead of Marlin for the NVFP4 MLPs (never auto-picked on CUDA in 0.30)
        # only for the NVFP4 W4A16 MLPs: a global --linear-backend humming also hits the FP8 lm_head (ParallelLMHead has
        # no input_size -> AttributeError at load, 10-24)
        a += ["--kernel-config", json.dumps({"linear_backend_per_quant": {"nvfp4_w4a16": "humming"}})]
    if mtp:
        a += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": mtp})]
    if "nohost" not in mods and not dual:
        a += ["--kv-offloading-size", "32", "--kv-offloading-backend", "native"]
    # expandable segments only with cumem: vLLM refuses the host KV tier (OffloadingConnector) with expandable
    # segments unless cumem is on, and the IPC all-reduce arms run without cumem
    env = {} if {"car", "fipc"} & set(mods) or dual else {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    if "hum" in mods:
        env.update(nvrtc_env())
    if "fcar" in mods:
        env["ARC2_FNX_FORCE_CAR"] = "1"
    if "fipc" in mods:  # FlashInfer PCIe-IPC all-reduce (vLLM PR 53576); needs flashinfer >= 0.7 (Q27_FLASHINFER)
        env["VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC"] = "1"
    if "ll128" in mods:  # decode all-reduces are small: NCCL's low-latency protocols, ring algorithm
        env.update(NCCL_PROTO="LL,LL128", NCCL_ALGO="Ring")
    # profile 10-25 00:18 (n56+int4kv, 30 steps): NCCL = 99 of 211 ms per step (AllReduce RING_LL 75 + AllGather RING_LL
    # 24). LL is NCCL's small-message protocol; our all-reduces are ~1.7 MB, so Simple should move them faster.
    if "simple" in mods:
        env["NCCL_PROTO"] = "Simple"
    if "tree" in mods:  # all-reduce only: NCCL has no Tree all-gather (the lm_head gather errored with a global Tree, 10-25)
        env["NCCL_ALGO"] = "allreduce:tree"
    if "p2psys" in mods:  # let NCCL use PCIe P2P through the host bridge instead of staging in host memory
        env["NCCL_P2P_LEVEL"] = "SYS"
    if "p2poff" in mods:  # force the host-staged (SHM) transport if NCCL picked P2P through the host bridge
        env["NCCL_P2P_DISABLE"] = "1"
    if "ch8" in mods:  # more channels = more SMs on the copies (helps a host-staged transport)
        env["NCCL_MIN_NCHANNELS"] = "8"
    if "ch16" in mods:
        env["NCCL_MIN_NCHANNELS"] = "16"
    # debug box 10-25 02:30: every pair connects "via SHM/direct/direct" with 2 coll channels; NCCL_PROTO=Simple is
    # read at init but the step does not move. Host-staged copies: more channels and the copy-engine path are the knobs.
    if "shmcpy" in mods:
        env.update(NCCL_SHM_USE_CUDA_MEMCPY="1")
    if "ncdbg" in mods:  # NCCL prints the env it read and the protocol/algorithm table it enabled (server.log)
        env.update(NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,ENV,TUNING")
    if "ltk" in mods:  # Son's top-k logits gather (arc2_fnx_plugins): the 24 ms AllGather is the full-vocab lm_head gather
        env["ARC2_FNX_LOGITS_TOPK"] = "20"
    if "hada" in mods:  # the 27B entry's plugin env (build_notebook --fnx-plugins): INT4 KV row padding + preemption log
        env.update(ARC2_FNX_HADA_PAD="128", ARC2_FNX_PREEMPT_LOG=str(fb.OUT / "preempt_log.jsonl"))
    return a, env, lanes


def post_json(path: str, body: dict | None = None, timeout: float = 120) -> tuple[int, str]:
    import urllib.error
    import urllib.request
    req = urllib.request.Request(BASE + path, data=json.dumps(body or {}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")[:4000]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:4000]
    except Exception as exc:  # noqa: BLE001
        return -1, repr(exc)[:400]


def logprobs_probe(d: Path):
    """Does this server return top-20 logprobs under its speculative config (research loop 0bk)? One short chat
    request; the answer gates the entropy / </think>-rank stop signals of the G2 dive."""
    code, body = post_json("/v1/chat/completions", {"model": "fnx", "messages": [{"role": "user", "content": "2+2="}],
                                                    "max_tokens": 16, "logprobs": True, "top_logprobs": 20,
                                                    "chat_template_kwargs": {"enable_thinking": False}}, 300)
    n = None
    try:
        lp = (json.loads(body)["choices"][0].get("logprobs") or {}).get("content") or []
        n = len(lp[0].get("top_logprobs") or []) if lp else 0
    except Exception:  # noqa: BLE001
        pass
    (d / "logprobs_probe.json").write_text(json.dumps({"status": code, "top_logprobs_returned": n, "body": body[:1500]}, indent=1))
    fb.event("logprobs_probe", status=code, top_logprobs=n)


def profile_once(d: Path, after_s: float):
    time.sleep(after_s)
    t = time.time()
    c1, b1 = post_json("/start_profile")
    time.sleep(PROFILE_SECONDS)
    c2, b2 = post_json("/stop_profile", timeout=1800)
    files = sorted(str(p.relative_to(d)) for p in (d / "profile").rglob("*")) if (d / "profile").exists() else []
    fb.event("profile", start=c1, stop=c2, seconds=round(time.time() - t, 1), files=len(files),
             mb=round(sum((d / f).stat().st_size for f in files) / 1e6, 1) if files else 0, note=(b1 + " | " + b2)[:200])


def steady(rows: list[dict], warm_s: float) -> dict:
    rows = [r for r in rows if "error" not in r]
    if len(rows) < 3:
        return {}
    t0 = rows[0]["t"]
    w = [r for r in rows if r["t"] - t0 >= warm_s] or rows
    g = lambda r: r.get("vllm:generation_tokens_total", 0.0)  # noqa: E731
    span = w[-1]["t"] - w[0]["t"]
    mean = lambda k: round(sum(r.get(k, 0.0) for r in w) / len(w), 1)  # noqa: E731
    return {"steady_tok_s": round((g(w[-1]) - g(w[0])) / max(span, 1), 1),
            "whole_tok_s": round((g(rows[-1]) - g(rows[0])) / max(rows[-1]["t"] - t0, 1), 1),
            "running": mean("vllm:num_requests_running"), "waiting": mean("vllm:num_requests_waiting"),
            "kv_max": round(max(r.get("vllm:kv_cache_usage_perc", 0.0) for r in w), 3),
            "preemptions": w[-1].get("vllm:num_preemptions_total"), "steady_minutes": round(span / 60, 1)}


def arm(spec: str):
    tag = spec.replace("+", "_")
    if (fb.OUT / "phases" / f"q27_{tag}.done").exists():
        return
    d = fb.OUT / f"q27_{tag}"
    d.mkdir(exist_ok=True)
    a, env, lanes = argv(spec)
    if PROFILE:  # vLLM 0.30: --profiler-config (the VLLM_TORCH_PROFILER_DIR env is gone); endpoints /start_profile, /stop_profile
        a += ["--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": str(d / "profile"),
                                               "torch_profiler_with_stack": False, "ignore_frontend": True,
                                               "max_iterations": PROFILE_ITERS})]
    m = spec.split("+")
    download(kind_of(m))
    ready = fb.start_server(a, d / "server.log", env_extra=env, port=PORT, ready_timeout=2400)
    if not ready:
        fb.mark(f"q27_{tag}", ok=False, reason="server")
        fb.stop_server()
        return
    fb.smoke(BASE, d / "smoke.json")
    logprobs_probe(d)
    ch = json.loads((fb.JOB / "arc-agi-2_evaluation_challenges.json").read_text())
    tg = (json.loads((fb.JOB / "targets30.json").read_text()) if PANEL == "targets30"
          else [[t, i] for t in sorted(ch) for i in range(len(ch[t]["test"]))])
    (d / "targets.json").write_text(json.dumps(tg))
    secs = int(min(MINUTES * 60, fb.left() - 600))
    cmd = [sys.executable, "-u", fb.JOB / "direct_arm.py", "--challenges", fb.JOB / "arc-agi-2_evaluation_challenges.json",
           "--out", d / "client", "--targets", d / "targets.json", "--base-url", BASE, "--model", "fnx",
           "--effort", "xhigh", "--max-tokens", 102400 if "entry" in spec else 65536, "--attempts", 1,
           "--concurrency", lanes if "adm" in spec else lanes + 1,
           "--seed-base", 20261024, "--template", fb.JOB / "arcprize_system_prompt.txt", "--deadline-seconds", secs,
           "--chain-tests", "--context-tokens", 262144 if "entry" in spec else 81920, "--min-useful-tokens", 1024,
           # +adm: the entry's KV-aware admission (build_notebook --admission-kv-high 0.85 --admission-floor 32)
           *(["--admission-kv-high", os.environ.get("Q27_ADM_KV", "0.85"), "--admission-floor", os.environ.get("Q27_ADM_FLOOR", "32"),
              "--admission-cooldown", 90] if "adm" in spec else [])]
    sampler = fb.vllm_metrics.Sampler(BASE, d / "metrics.jsonl")
    sampler.start()
    fb.event("client_start", arm=spec, lanes=lanes, seconds=secs)
    with open(d / "client.log", "a") as fh:
        client = subprocess.Popen(list(map(str, cmd)), stdout=fh, stderr=subprocess.STDOUT, env=fb.ENV_BASE)
        if PROFILE:
            profile_once(d, (WARM + 2) * 60)
        try:
            client.wait(timeout=secs + 60)
        except subprocess.TimeoutExpired:
            client.kill()  # speed run: the window is the measurement, unfinished requests are dropped
    sampler.stop()
    s = {"arm": spec, "lanes": lanes, "server_ready_seconds": ready, **steady(sampler.samples, WARM * 60),
         **fb.server_facts(d / "server.log", d / "server_facts.txt")}
    (d / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    fb.event("score", **{k: s[k] for k in s if k in ("arm", "steady_tok_s", "whole_tok_s", "running", "waiting",
                                                     "kv_max", "preemptions")})
    fb.stop_server()
    fb.mark(f"q27_{tag}", ok=True)


MPS_ENV = {"CUDA_MPS_PIPE_DIRECTORY": str(fb.OUT / "mps" / "pipe"), "CUDA_MPS_LOG_DIRECTORY": str(fb.OUT / "mps" / "log")}


def start_mps() -> bool:
    for v in MPS_ENV.values():
        Path(v).mkdir(parents=True, exist_ok=True)
    try:
        r = subprocess.run(["nvidia-cuda-mps-control", "-d"], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, **MPS_ENV))
        ok, note = r.returncode == 0, (r.stdout + r.stderr)[:200]
    except Exception as exc:  # noqa: BLE001
        ok, note = False, repr(exc)[:200]
    fb.event("mps_start", ok=ok, note=note)
    return ok


def stop_mps():
    subprocess.run("echo quit | nvidia-cuda-mps-control", shell=True, timeout=60, check=False,
                   env=dict(os.environ, **MPS_ENV))


def arm_dual(spec: str):
    """Two TP4 servers on the same four GPUs (ports PORT, PORT+1), each with half the lanes, under CUDA MPS unless
    +nomps; two clients on disjoint halves of the panel; the score is the sum of both servers' steady tok/s."""
    tag = spec.replace("+", "_")
    if (fb.OUT / "phases" / f"q27_{tag}.done").exists():
        return
    d = fb.OUT / f"q27_{tag}"
    d.mkdir(exist_ok=True)
    m = spec.split("+")
    download(kind_of(m))
    mps = "nomps" not in m and start_mps()
    bases, procs, ready = [], [], []
    for i in range(2):
        a, env, lanes = argv(spec, port=PORT + i, dual=True)
        if mps:
            env = {**env, **MPS_ENV}
        r = fb.start_server(a, d / f"server_{'ab'[i]}.log", env_extra=env, port=PORT + i, ready_timeout=2400)
        procs.append(fb.SERVER["p"])
        ready.append(r)
        bases.append(f"http://127.0.0.1:{PORT + i}")
        if not r:
            break
    if not all(ready) or len(ready) < 2:
        fb.mark(f"q27_{tag}", ok=False, reason="server")
        for p in procs:
            fb.SERVER["p"] = p
            fb.stop_server()
        if mps:
            stop_mps()
        return
    for i, b in enumerate(bases):
        fb.smoke(b, d / f"smoke_{'ab'[i]}.json")
    ch = json.loads((fb.JOB / "arc-agi-2_evaluation_challenges.json").read_text())
    tg = (json.loads((fb.JOB / "targets30.json").read_text()) if PANEL == "targets30"
          else [[t, i] for t in sorted(ch) for i in range(len(ch[t]["test"]))])
    secs = int(min(MINUTES * 60, fb.left() - 600))
    clients, samplers = [], []
    for i, b in enumerate(bases):
        (d / f"targets_{'ab'[i]}.json").write_text(json.dumps(tg[i::2]))
        cmd = [sys.executable, "-u", fb.JOB / "direct_arm.py", "--challenges", fb.JOB / "arc-agi-2_evaluation_challenges.json",
               "--out", d / f"client_{'ab'[i]}", "--targets", d / f"targets_{'ab'[i]}.json", "--base-url", b, "--model", "fnx",
               "--effort", "xhigh", "--max-tokens", 65536, "--attempts", 1, "--concurrency", lanes // 2 + 1,
               "--seed-base", 20261024, "--template", fb.JOB / "arcprize_system_prompt.txt", "--deadline-seconds", secs,
               "--chain-tests", "--context-tokens", 81920, "--min-useful-tokens", 1024]
        sm = fb.vllm_metrics.Sampler(b, d / f"metrics_{'ab'[i]}.jsonl")
        sm.start()
        samplers.append(sm)
        clients.append(subprocess.Popen(list(map(str, cmd)), stdout=open(d / f"client_{'ab'[i]}.log", "a"),
                                        stderr=subprocess.STDOUT, env=fb.ENV_BASE))
    fb.event("client_start", arm=spec, lanes=lanes, seconds=secs, servers=2, mps=bool(mps))
    t0 = time.time()
    for c in clients:
        try:
            c.wait(timeout=max(1, secs + 60 - (time.time() - t0)))
        except subprocess.TimeoutExpired:
            c.kill()
    for sm in samplers:
        sm.stop()
    parts = [steady(sm.samples, WARM * 60) for sm in samplers]
    s = {"arm": spec, "lanes": lanes, "servers": 2, "mps": bool(mps), "server_ready_seconds": ready, "parts": parts}
    for k in ("steady_tok_s", "whole_tok_s", "running", "waiting"):
        s[k] = round(sum(p.get(k, 0) or 0 for p in parts), 1)
    s["kv_max"] = max(p.get("kv_max", 0) or 0 for p in parts)
    s["preemptions"] = sum(p.get("preemptions", 0) or 0 for p in parts)
    (d / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    fb.event("score", **{k: s[k] for k in ("arm", "steady_tok_s", "whole_tok_s", "running", "waiting", "kv_max", "preemptions", "mps")})
    for p in procs:
        fb.SERVER["p"] = p
        fb.stop_server()
    if mps:
        stop_mps()
    fb.mark(f"q27_{tag}", ok=True)


def main():
    fb.event("start", job="q27_speed", arms=ARMS, minutes=MINUTES, budget=fb.BUDGET)
    if not fb.PY.exists():  # /tmp is wiped on a Spot restart while /kaggle/working (and its .done marks) is restored
        fb.phase_env()
        ver = os.environ.get("Q27_VLLM")  # e.g. 0.32.0 over the 0.30 env
        if ver:
            fb.run([sys.executable, "-m", "uv", "pip", "install", "--python", fb.PY, f"vllm=={ver}"],
                   log=fb.OUT / "env" / "vllm_upgrade.log", timeout=2400)
        fi = os.environ.get("Q27_FLASHINFER")  # e.g. 0.7.2.post1: the PCIe-IPC all-reduce workspace arrived in 0.7.0
        if fi:
            fb.run([sys.executable, "-m", "uv", "pip", "install", "--python", fb.PY, f"flashinfer-python=={fi}"],
                   log=fb.OUT / "env" / "flashinfer.log", timeout=1800)
            fb.run([fb.PY, "-c", "import flashinfer, flashinfer.comm as c; print(flashinfer.__version__, "
                    "hasattr(c, 'PcieIpcAllReduceWorkspace'))"], log=fb.OUT / "env" / "flashinfer_probe.txt", check=False)
    download()
    fb.run([fb.PY, "-c", "import vllm, torch; print(vllm.__version__, torch.__version__)"],
           log=fb.OUT / "env" / "versions.txt", check=False)
    for spec in ARMS:
        if fb.left() < (MINUTES + 15) * 60:
            fb.event("skip", arm=spec, reason="budget")
            continue
        try:
            (arm_dual if "dual" in spec.split("+") else arm)(spec)
        except Exception as exc:  # noqa: BLE001 - one failed arm must not stop the rest
            fb.event("arm_failed", arm=spec, error=repr(exc)[:300])
            fb.stop_server()
    fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
