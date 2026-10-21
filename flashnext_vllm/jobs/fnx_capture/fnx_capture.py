#!/usr/bin/env python3
"""ARC-2 routing capture for Flash-Next on one 4x L4 box: the data behind per-layer (uneven) keep masks.

Our own protocol, the same one ARC-3 used: rank experts by summed top-10 routing weight ("wsum") on the model's own
reasoning over ARC-2 *training* tasks, and judge cuts on held-out tasks. Panel fnx/capture/capture_panel_arc2_v1.json:
120 training tasks chosen by our own hash (none in the eval set), test input 0, the first 24 held out.
Served by stock vLLM 0.30 with our plugins:
  - unpruned W4A16 hybrid (all 512 experts are ranked), TP4 + EP, --enforce-eager (the hook needs real batches),
  - FP8 QSA main KV (ARC2_FNX_QSA_FP8KV) so 10 streams fit without weight offload (offload retried if it must),
  - ARC2_FNX_ROUTING_CAPTURE: per-layer top-10 weight mass and counts, split by <dir>/split.txt.
Requests: direct_arm.py client (unchanged, --save-traces: the reasoning traces feed the keep-104 fidelity stage),
xhigh, 24,576-token cap, 10 concurrent, heldout first, then usage until the deadline. Output:
capture/routing_arc2_w4a16.json ({"splits": {"usage"|"heldout": {layer: {mass, counts, tokens}}}}) and capture/masks/
(keep 100 / 104 / 128 / 192 / 256, uniform and equal-tau). Reuses fnx_boot.py's env / download / server helpers.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import fnx_boot as fb

ROUTING = fb.OUT / "capture" / "routing"
SPLITS = fb.JOB / "capture_panel_arc2_v1.json"  # our own panel: 120 ARC-2 training tasks, 24 held out


def set_split(name: str, base: str):
    ROUTING.mkdir(parents=True, exist_ok=True)
    (ROUTING / "split.txt").write_text(name + "\n")
    time.sleep(1)
    try:  # one forward after the switch flushes the previous split to disk
        fb.post_json(base + "/v1/completions", {"model": "fnx", "prompt": "Hello", "max_tokens": 1, "temperature": 0},
                     timeout=600)
    except Exception as exc:  # noqa: BLE001
        fb.event("split_flush_error", split=name, error=repr(exc)[:200])
    fb.event("split", name=name)


def run_client(d: Path, name: str, targets, base: str, deadline: int):
    tfile = d / f"targets_{name}.json"
    tfile.write_text(json.dumps(targets))
    cmd = [sys.executable, "-u", fb.JOB / "direct_arm.py", "--challenges", fb.JOB / "arc-agi-2_training_challenges.json",
           "--out", d / f"client_{name}", "--base-url", base, "--model", "fnx", "--effort", "xhigh",
           "--max-tokens", "24576", "--attempts", "1", "--concurrency", "10", "--targets", tfile,
           "--template", fb.JOB / "arcprize_system_prompt.txt", "--context-tokens", "32768",
           "--min-useful-tokens", "4096", "--save-traces", "--deadline-seconds", str(deadline),
           "--hard-deadline-seconds", str(deadline + 600)]
    t = time.time()
    with open(d / f"client_{name}.log", "w") as fh:
        rc = subprocess.run(list(map(str, cmd)), stdout=fh, stderr=subprocess.STDOUT, env=fb.ENV_BASE).returncode
    recs = d / f"client_{name}" / "records.jsonl"
    rows = [json.loads(l) for l in recs.read_text().splitlines() if l.strip()] if recs.exists() else []
    fb.event("client_done", split=name, rc=rc, seconds=round(time.time() - t), records=len(rows),
             completion_tokens=sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in rows))


def merge(d: Path) -> Path | None:
    splits = {}
    for name in ("heldout", "usage"):
        p = ROUTING / f"routing_{name}_rank0.json"
        if not p.exists():
            continue
        snap = json.loads(p.read_text())
        splits[name] = {l: {"mass": snap["mass"][l], "counts": snap["counts"][l], "tokens": snap["tokens"][l]}
                        for l in snap["mass"]}
    if "usage" not in splits:
        return None
    out = d / "routing_arc2_w4a16.json"
    out.write_text(json.dumps({"format": "arc2-routing-splits-v1", "source": "fnx_capture (vLLM 0.30, W4A16 hybrid)",
                               "panel": SPLITS.name, "splits": splits}) + "\n")
    return out


def phase_capture():
    d = fb.OUT / "capture"
    d.mkdir(parents=True, exist_ok=True)
    ROUTING.mkdir(parents=True, exist_ok=True)
    (ROUTING / "split.txt").write_text("startup\n")
    port = 8043
    base = f"http://127.0.0.1:{port}"
    ready = False
    for offload in [int(x) for x in os.environ.get("FNX_CAPTURE_OFFLOAD", "0,2,4").split(",")]:
        argv = [fb.PY, "-m", "vllm.entrypoints.openai.api_server", "--model", fb.MODELS / "hybrid",
                "--tokenizer", fb.MODELS / "hybrid", "--served-model-name", "fnx", "--host", "127.0.0.1",
                "--port", port, "--dtype", "bfloat16", "--tensor-parallel-size", 4, "--enable-expert-parallel",
                "--distributed-executor-backend", "mp", "--language-model-only", "--max-model-len", 32768,
                "--max-num-seqs", 10, "--max-num-batched-tokens", 4096, "--gpu-memory-utilization", 0.95,
                "--kv-cache-dtype", "fp8_e4m3", "--mamba-ssm-cache-dtype", "bfloat16", "--moe-backend", "marlin",
                "--reasoning-parser", "qwen3", "--enable-chunked-prefill", "--no-enable-prefix-caching",
                "--cpu-offload-gb", offload, "--engram-config", json.dumps({"cpu_offload": True}), "--enforce-eager",
                # the deployment's FP8 indexer cache (also more room for 10 streams next to all 512 experts)
                "--attention-config", json.dumps({"indexer_kv_dtype": "fp8"})]
        ready = fb.start_server(argv, d / f"server_off{offload}.log", port=port, env_extra={
            "VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4", "ARC2_FNX_QSA_FP8KV": "1",
            "ARC2_FNX_ROUTING_CAPTURE": str(ROUTING), "ARC2_FNX_ROUTING_SPLIT": "startup"})
        fb.server_facts(d / f"server_off{offload}.log", d / f"server_facts_off{offload}.txt")
        if ready:
            fb.event("capture_server", offload=offload, ready_seconds=ready)
            break
        fb.stop_server()
    if not ready:
        fb.mark("capture", ok=False, reason="server")
        return
    fb.smoke(base, d / "smoke.json")
    panel = json.loads(SPLITS.read_text())["splits"]
    set_split("heldout", base)
    run_client(d, "heldout", panel["heldout"], base, deadline=int(max(900, min(5400, fb.left() - 3600))))
    set_split("usage", base)
    run_client(d, "usage", panel["usage"], base, deadline=int(max(900, fb.left() - 1500)))
    set_split("end", base)
    fb.stop_server()
    merged = merge(d)
    if merged:
        for keep in (100, 104, 128, 192, 256):
            fb.run([sys.executable, fb.JOB / "make_uneven_masks.py", merged, "--keep", keep, "--front", "0,0.5,1",
                    "--out", d / "masks"], log=d / "masks.log", check=False)
    fb.mark("capture", ok=bool(merged))


def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_capture")
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl), ("capture", phase_capture)):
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
