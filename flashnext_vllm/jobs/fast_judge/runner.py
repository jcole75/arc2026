#!/usr/bin/env python3
"""One fixed x3 holdout28 arm on Son's pinned r64v2 runtime; score only at home."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.request


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def client_argv(job, out, py, seed):
    variant, = json.loads((job / "variant.json").read_text())
    args = list(variant["args"])
    # A request logit_bias disables compact rejection. Apply it once in logits_topk.
    for flag in ("--logit-bias-ids", "--logit-bias"):
        i = args.index(flag)
        del args[i:i + 2]
    return [str(py), "-u", str(job / "direct_arm_ens.py"),
            "--challenges", str(job / "challenges.json"), "--targets", str(job / "targets.json"),
            "--out", str(out), "--base-url", "http://127.0.0.1:8043", "--model", "fnx",
            "--concurrency", "47", "--seed-base", str(seed), "--template", str(job / "h_r64_base.txt"),
            "--deadline-seconds", "14400", *args]


def server_config(stack, fb, cfg, out):
    env = stack.server_env(fb.JOB)
    if any(k.startswith("ARC2_FNX_SKIP_") for k in env):
        raise RuntimeError("v2 must never enable skip-4")
    env["ARC2_FNX_PREEMPT_LOG"] = str(out / "preempt.jsonl")
    argv = stack.server_argv(fb.PY, fb.MODELS / "judge_q8", overlay=False)
    argv += ["--override-generation-config", json.dumps({"temperature": 0.6, "top_p": 1.0})]
    if cfg["machine"] == "rtx6000x1":
        # Son fnx_acc_k340.single_gpu at d23e8147; SM120 sampler workaround.
        argv[argv.index("--tensor-parallel-size") + 1] = "1"
        i = argv.index("--data-parallel-size")
        del argv[i:i + 2]
        argv.remove("--enable-expert-parallel")
        argv[argv.index("--max-num-seqs") + 1] = "64"
        argv[argv.index("--compilation-config") + 1] = json.dumps({
            "cudagraph_capture_sizes": [8, 16, 32, 48, 64, 96, 128],
            "cudagraph_mode": "FULL_DECODE_ONLY"})
        for k in ("ARC2_FNX_P2P", "ARC2_FNX_P2P_CHECK", "ARC2_FNX_P2P_CTAS", "ARC2_FNX_DPTP_MOE",
                  "ARC2_FNX_W8A16", "ARC2_FNX_W8A16_CONFIG", "ARC2_FNX_QSA_SPARSE"):
            env.pop(k, None)
        env.update(TORCH_CUDA_ARCH_LIST="12.0", VLLM_USE_FLASHINFER_SAMPLER="0")
    return argv, env


def fetch_adapter(fb, cfg):
    signed = json.loads((fb.JOB / "adapter_signed.json").read_text())
    dest = fb.TMP / "adapter"
    dest.mkdir(exist_ok=True)
    receipts = {}
    for name, info in signed.items():
        path = dest / name
        md5, sha = hashlib.md5(), hashlib.sha256()
        with urllib.request.urlopen(info["url"], timeout=300) as src, path.open("wb") as dst:
            while data := src.read(4 * 1024 * 1024):
                dst.write(data)
                md5.update(data)
                sha.update(data)
        if path.stat().st_size != int(info["size"]) or base64.b64encode(md5.digest()).decode() != info["md5Hash"]:
            raise RuntimeError(f"adapter checksum mismatch: {name}")
        receipts[name] = {k: v for k, v in info.items() if k != "url"}
        receipts[name]["sha256"] = sha.hexdigest()
    acfg = json.loads((dest / "adapter.json").read_text())
    if (acfg.get("step") != cfg["step"] or acfg.get("r") != 32 or len(acfg.get("modules", [])) != 156
            or Path(acfg.get("mask", "")).name != "keep256_reap.json"):
        raise RuntimeError("adapter step/rank/module count/mask mismatch")
    write_json(fb.OUT / "adapter_receipt.json", receipts)
    return dest


def main():
    # These switches are enforced before either the stack or boot module is imported.
    for k in list(os.environ):
        if k.startswith("ARC2_FNX_"):
            del os.environ[k]
    os.environ.update(FNX_STACK_SKIP="0", FNX_STACK_LOGIT_BIAS="248046:-3;248044:-3", FNX_DL_MTP="1")
    import fnx_boot as fb
    import r64v2_config as stack

    cfg = json.loads((fb.JOB / "config.json").read_text())
    out = fb.OUT / "fast_judge"
    out.mkdir(exist_ok=True)
    summary = {"config": cfg, "complete": False}
    client = None
    sampler = None
    try:
        # Never mix a restarted partial audit with a fresh seed run.
        marker = fb.OUT / "FAST_JUDGE_STARTED.json"
        if marker.exists():
            raise RuntimeError("refusing automatic rerun of this audit after a box restart")
        write_json(marker, {"started_unix": time.time()})
        for name, fn in (("env", fb.phase_env), ("download", fb.phase_dl)):
            fb.event("phase_start", phase=name)
            fn()
            fb.event("phase_end", phase=name)
        pruned, quant = fb.MODELS / "judge_pruned", fb.MODELS / "judge_q8"
        fb.run([fb.PY, fb.JOB / "prune_experts.py", fb.MODELS / "hybrid",
                fb.JOB / "keep256_reap.json", pruned, "--allow-uneven"], log=out / "prune.log")
        shutil.copy2(pruned / "PRUNE_RECEIPT.json", out)
        summary["prep_order"] = ["prune"]
        if cfg["step"] is not None:
            adapter = fetch_adapter(fb, cfg)
            merged = fb.TMP / "merged.safetensors"
            fb.run([fb.PY, fb.JOB / "merge_lora_overlay.py", pruned, adapter, merged], log=out / "merge.log")
            fb.run([fb.PY, fb.JOB / "apply_dense_overlay.py", pruned, merged], log=out / "apply.log")
            receipt = json.loads((pruned / "OVERLAY_RECEIPT.json").read_text())
            if receipt.get("tensors") != 156 or receipt.get("metadata", {}).get("rl_step") != str(cfg["step"]):
                raise RuntimeError("overlay receipt is not this step's 156 tensors")
            summary["overlay"] = receipt
            shutil.copy2(pruned / "OVERLAY_RECEIPT.json", out)
            merged.unlink()
            summary["prep_order"].append("merge_apply_156")
        fb.run([fb.PY, fb.JOB / "requant_dense.py", pruned, quant, "--bits", "8",
                "--modules", stack.REQUANT_MODULES, "--clip"], log=out / "requant.log", timeout=3600)
        shutil.copy2(quant / "REQUANT_RECEIPT.json", out)
        summary["prep_order"].append("requant_int8")
        generation = json.loads((quant / "generation_config.json").read_text())
        if generation.get("top_k") != 20:
            raise RuntimeError("top-64 gather requires the pinned checkpoint's top_k=20")
        argv, env = server_config(stack, fb, cfg, out)
        summary.update(server_argv=argv, server_env=env)
        write_json(out / "summary.json", summary)
        ready = fb.start_server(argv, out / "server.log", env_extra=env, ready_timeout=1800)
        if not ready:
            raise RuntimeError("v2 server did not become ready")
        summary["server_ready_seconds"] = ready
        summary["server_facts"] = fb.server_facts(out / "server.log", out / "server_facts.txt")
        smoke = fb.post_json("http://127.0.0.1:8043/v1/chat/completions", {
            "model": "fnx", "messages": [{"role": "user", "content": "What is 2 + 2? Answer briefly."}],
            "max_tokens": 32, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
        write_json(out / "smoke.json", smoke)
        if not smoke.get("choices"):
            raise RuntimeError("v2 smoke did not return a completion")
        direct = out / "direct" / "v_A"
        direct.mkdir(parents=True)
        cmd = client_argv(fb.JOB, direct, sys.executable, cfg["seed"])
        summary["client_argv"] = cmd
        summary["setup_seconds"] = round(time.time() - fb.T_START, 2)
        sampler = fb.vllm_metrics.Sampler("http://127.0.0.1:8043", out / "metrics.jsonl")
        sampler.start()
        t0 = time.time()
        summary["client_started_unix"] = t0
        write_json(out / "summary.json", summary)
        limit = min(14520, int(fb.left()) - 180)
        if limit < 600:
            raise RuntimeError("insufficient box time left after setup")
        fb.event("client_start", seed=cfg["seed"], step=cfg["step"], seconds_left=limit)
        with (out / "client.log").open("w") as log:
            client = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=fb.ENV_BASE, start_new_session=True)
            deadline = time.monotonic() + limit
            while client.poll() is None and time.monotonic() < deadline:
                if fb.SERVER["p"].poll() is not None:
                    raise RuntimeError("v2 server died during the audit")
                time.sleep(5)
            if client.poll() is None:
                raise RuntimeError("audit hit the box budget before natural completion")
        t1 = time.time()
        sampler.stop()
        summary.update(client_rc=client.returncode, client_seconds=round(t1 - t0, 2),
                       whole_run=fb.vllm_metrics.window(sampler.samples, t0 + 60, t1),
                       steady=fb.vllm_metrics.window(sampler.samples, t0 + 1200, t1),
                       all_metrics=fb.vllm_metrics.window(sampler.samples, t0, t1))
        if client.returncode:
            raise RuntimeError(f"audit client exited {client.returncode}")
        summary["complete"] = True
    except Exception as exc:
        summary["error"] = str(exc)
        raise
    finally:
        if client is not None and client.poll() is None:
            os.killpg(client.pid, signal.SIGTERM)
            try:
                client.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(client.pid, signal.SIGKILL)
                client.wait()
        if sampler is not None and sampler.is_alive():
            sampler.stop()
        summary["wall_seconds"] = round(time.time() - fb.T_START, 2)
        write_json(out / "summary.json", summary)
        fb.stop_server()
        fb.event("fast_judge_end", complete=summary["complete"], wall_seconds=summary["wall_seconds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
