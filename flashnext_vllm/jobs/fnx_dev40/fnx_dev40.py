#!/usr/bin/env python3
"""Flash-Next dev40 accuracy + L4 throughput on one 4x L4 box, comparable with Jack's dev40 numbers.

Client: Jack's direct_arm.py (unchanged) with his C19 dev40 flags: eval challenges, xhigh, --max-tokens 102400,
--attempts 1, --chain-tests, --save-traces, --seed-base 20260910, --targets dev40 (his frozen 40-output panel).
Model: the W4A16 hybrid pruned with FNX_MASK (a bundle file; uneven masks use --allow-uneven and the per-layer
plugin), FP8 QSA main KV (plugin), TP4 + EP, Marlin, 139,264-token context, FNX_STREAMS concurrent (default 16).
No solutions go to the box: score locally with score_dev40.py after download. Reuses fnx_boot.py's helpers.
Env: FNX_MASK (required), FNX_STREAMS, FNX_KV (fp8_e4m3 | bfloat16), FNX_MINUTES (client deadline).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import fnx_boot as fb
import vllm_metrics


def phase_dev40():
    d = fb.OUT / "dev40"
    d.mkdir(parents=True, exist_ok=True)
    mask = fb.JOB / os.environ["FNX_MASK"]
    streams = int(os.environ.get("FNX_STREAMS", "16"))
    kv = os.environ.get("FNX_KV", "fp8_e4m3")
    keep = json.loads(mask.read_text())["keep"]
    uneven = len({len(v) for v in keep.values()}) > 1
    pruned = fb.MODELS / "dev40_model"
    if not (pruned / "PRUNE_RECEIPT.json").exists():
        cmd = [sys.executable, fb.JOB / "prune_experts.py", fb.MODELS / "hybrid", mask, pruned] + (
            ["--allow-uneven"] if uneven else [])
        if fb.run(cmd, log=d / "prune.log", check=False):
            fb.mark("dev40", ok=False, reason="prune")
            return
    (d / "PRUNE_RECEIPT.json").write_text((pruned / "PRUNE_RECEIPT.json").read_text())
    graphs = sorted({1, 2, 4, 8, 12, 16, 20, 24, 28, 32} & set(range(1, streams + 1)) | {streams})
    port = 8043
    argv = [fb.PY, "-m", "vllm.entrypoints.openai.api_server", "--model", pruned, "--tokenizer", pruned,
            "--served-model-name", "fnx", "--host", "127.0.0.1", "--port", port, "--dtype", "bfloat16",
            "--tensor-parallel-size", 4, "--enable-expert-parallel", "--distributed-executor-backend", "mp",
            "--language-model-only", "--max-model-len", 139264, "--max-num-seqs", streams,
            "--max-num-batched-tokens", 8192, "--gpu-memory-utilization", 0.94, "--kv-cache-dtype", kv,
            "--mamba-ssm-cache-dtype", "bfloat16", "--moe-backend", "marlin", "--reasoning-parser", "qwen3",
            "--enable-chunked-prefill", "--no-enable-prefix-caching", "--cpu-offload-gb", 0,
            "--engram-config", json.dumps({"cpu_offload": True}),
            "--compilation-config", json.dumps({"cudagraph_capture_sizes": graphs})]
    env = {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4"}
    if kv.startswith("fp8"):
        env["ARC2_FNX_QSA_FP8KV"] = "1"
    if uneven:
        env["ARC2_FNX_PER_LAYER_EXPERTS"] = "1"
    ready = fb.start_server(argv, d / "server.log", port=port, env_extra=env)
    summary = {"mask": mask.name, "uneven": uneven, "streams": streams, "kv": kv, "server_ready_seconds": ready}
    summary.update(fb.server_facts(d / "server.log", d / "server_facts.txt"))
    if not ready:
        fb.stop_server()
        (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        fb.mark("dev40", ok=False, reason="server")
        return
    base = f"http://127.0.0.1:{port}"
    fb.smoke(base, d / "smoke.json")
    minutes = float(os.environ.get("FNX_MINUTES", str(max(30, (fb.left() - 900) / 60))))
    cmd = [sys.executable, "-u", fb.JOB / "direct_arm.py", "--challenges", fb.JOB / "arc-agi-2_evaluation_challenges.json",
           "--out", d / "client", "--base-url", base, "--model", "fnx", "--effort", "xhigh", "--max-tokens", "102400",
           "--attempts", "1", "--concurrency", str(streams), "--context-tokens", "139264",
           "--template", fb.JOB / "arcprize_system_prompt.txt", "--deadline-seconds", str(int(minutes * 60)),
           "--hard-deadline-seconds", str(int(minutes * 60) + 600), "--save-traces", "--seed-base", "20260910",
           "--targets", fb.JOB / "dev40_eval120_armE_20261013.json", "--chain-tests"]
    sampler = vllm_metrics.Sampler(base, d / "metrics.jsonl")
    sampler.start()
    t0 = time.time()
    with open(d / "client.log", "w") as fh:
        rc = subprocess.run(list(map(str, cmd)), stdout=fh, stderr=subprocess.STDOUT, env=fb.ENV_BASE).returncode
    t1 = time.time()
    sampler.stop()
    fb.stop_server()
    s = sampler.samples
    summary["client_rc"], summary["client_seconds"] = rc, round(t1 - t0)
    summary["whole_run"] = vllm_metrics.window(s, t0 + 60, t1)
    summary["slices"] = {f"{k * 10:03d}_{k * 10 + 10:03d}min": vllm_metrics.window(s, t0 + 600 * k, t0 + 600 * (k + 1))
                         for k in range(int((t1 - t0) // 600))}
    recs = d / "client" / "records.jsonl"
    rows = [json.loads(l) for l in recs.read_text().splitlines() if l.strip()] if recs.exists() else []
    summary["records"] = len(rows)
    summary["completion_tokens"] = sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in rows)
    summary["finish_counts"] = {k: sum(1 for r in rows if r.get("finish") == k) for k in ("stop", "length")}
    (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    fb.event("dev40_done", records=len(rows), gen_tok_s=summary["whole_run"].get("gen_tok_s"), rc=rc)
    fb.mark("dev40", ok=True)


def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_dev40")
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl), ("dev40", phase_dev40)):
            if fb.done(name):
                fb.event("skip_done", phase=name)
                continue
            t = time.time()
            fb.event("phase_start", phase=name)
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                fb.event("phase_error", phase=name, error=repr(exc)[:500])
                fb.stop_server()
                raise
            fb.event("phase_end", phase=name, seconds=round(time.time() - t))
    finally:
        fb.stop_server()
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
