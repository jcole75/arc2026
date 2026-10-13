#!/usr/bin/env python3
"""Credential-free C10 workload/metrics controller on the dedicated rented host."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path("/root/task_c10")
PORT = 8042
MODEL = "qwen38-l4-tp4-context262144-v2"


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def http(path, method="GET", timeout=20, body=None):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}" + path,
                                     method=method,
                                     data=json.dumps(body).encode() if body is not None else b"" if method == "POST" else None,
                                     headers={"Content-Type": "application/json"} if body is not None else {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


METRIC = re.compile(r"^(vllm:[^\s{]+)(?:\{([^}]*)\})?\s+([0-9.eE+\-]+)$")


def parse_metrics(raw):
    sums, gauges, positions = {}, {}, {}
    for line in raw.splitlines():
        match = METRIC.match(line)
        if not match:
            continue
        name, labels, value = match.groups()
        value = float(value)
        if "accepted_tokens_per_pos_total" in name:
            positions[labels or ""] = value
        if "kv_cache_usage_perc" in name or "gpu_cache_usage_perc" in name:
            gauges.setdefault(name, []).append({"labels": labels, "value": value})
        elif not name.endswith(("_bucket", "_created")):
            sums[name] = sums.get(name, 0) + value
    return {"counters_and_counts": sums, "kv_per_engine": gauges, "accepted_per_position": positions}


def server_argv(cfg):
    n = int(cfg.get("max_num_seqs", 24))
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
           "--model", str(ROOT / "model"), "--host", "127.0.0.1", "--port", str(PORT),
           "--served-model-name", MODEL, "--quantization", "compressed-tensors",
           "--tensor-parallel-size", str(cfg.get("tensor_parallel_size", 4)),
           "--distributed-executor-backend", "mp", "--max-model-len", "262144",
           "--max-num-seqs", str(n), "--max-num-batched-tokens", str(cfg.get("max_batched_tokens", 8192)),
           "--kv-cache-memory-bytes", str(cfg.get("kv_cache_bytes", 11811160064)),
           "--kv-cache-dtype", cfg.get("kv_cache_dtype", "fp8")]
    if not cfg.get("custom_all_reduce", False):
        cmd += ["--disable-custom-all-reduce"]
    speculative = cfg.get("speculative", {"method": "mtp", "num_speculative_tokens": 2, "attention_backend": "TRITON_ATTN"})
    cmd += ["--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
            "--speculative-config", json.dumps(speculative), "--language-model-only",
            "--no-enable-log-requests", "--enable-prefix-caching", "--kv-offloading-size", "32",
            "--kv-offloading-backend", "native"]
    if cfg.get("attention_backend", "TRITON_ATTN"):
        cmd += ["--attention-backend", cfg.get("attention_backend", "TRITON_ATTN")]
    cmd += ["--attention-config", json.dumps({"use_trtllm_attention": False})]
    if cfg.get("data_parallel_size"):
        cmd += ["--data-parallel-size", str(cfg["data_parallel_size"])]
    if cfg.get("profiler", True):
        cmd += ["--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": str(ROOT / "profiles" / cfg["name"]),
                "torch_profiler_with_stack": False, "torch_profiler_with_memory": False,
                "torch_profiler_record_shapes": False, "torch_profiler_use_gzip": True})]
    if cfg.get("compilation_config"):
        cmd += ["--compilation-config", json.dumps(cfg["compilation_config"])]
    cmd += cfg.get("extra_args", [])
    return cmd


def clean_env(cfg):
    env = dict(os.environ)
    for name in list(env):
        if any(x in name.upper() for x in ("TOKEN", "API_KEY", "KAGGLE", "CREDENTIAL")):
            env.pop(name, None)
    env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HOME=str(ROOT / "cache"), PYTHONNOUSERSITE="1", PYTHONSAFEPATH="1", PYTHONUNBUFFERED="1")
    if cfg.get("attention_backend", "TRITON_ATTN"):
        env["VLLM_FORCE_ATTN_BACKEND"] = cfg.get("attention_backend", "TRITON_ATTN")
    env.update(cfg.get("env", {}))
    return env


def terminate(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
    except ProcessLookupError:
        pass


def summarize(samples, run_start, end):
    usable = [x for x in samples if "counters_and_counts" in x and end - 1800 <= x["unix"] <= end]
    if len(usable) < 2:
        return {"status": "insufficient_metrics"}
    first, last = usable[0], usable[-1]
    duration = last["unix"] - first["unix"]
    keys = set(first["counters_and_counts"]) | set(last["counters_and_counts"])
    delta = {k: last["counters_and_counts"].get(k, 0) - first["counters_and_counts"].get(k, 0) for k in keys}
    drafts = delta.get("vllm:spec_decode_num_drafts_total", 0)
    draft_tokens = delta.get("vllm:spec_decode_num_draft_tokens_total", 0)
    accepted = delta.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    per_position = {}
    for labels, value in last.get("accepted_per_position", {}).items():
        position = re.search(r'position="([^"]+)"', labels)
        name = position.group(1) if position else labels
        per_position[name] = per_position.get(name, 0) + value - first.get("accepted_per_position", {}).get(labels, 0)
    kv = [v["value"] for x in usable for a in x.get("kv_per_engine", {}).values() for v in a]
    gauges = {}
    for key in ["vllm:num_requests_running", "vllm:num_requests_waiting"]:
        vals = [x["counters_and_counts"].get(key, 0) for x in usable]
        gauges[key] = {"mean": sum(vals) / len(vals), "max": max(vals)}
    return {"status": "measured", "window_start_seconds": first["unix"] - run_start,
            "window_end_seconds": last["unix"] - run_start, "window_seconds": duration,
            "generated_tok_s": delta.get("vllm:generation_tokens_total", 0) / duration,
            "mtp_acceptance": accepted / draft_tokens if draft_tokens > 0 else None,
            "mtp_accepted_per_step": accepted / drafts if drafts > 0 else None,
            "mtp_per_position_acceptance": {k: v / drafts for k, v in per_position.items()} if drafts > 0 else {},
            "counter_deltas": {k: v for k, v in delta.items() if any(s in k for s in ("token", "preempt", "draft", "accept"))},
            "kv_mean_fraction": sum(kv) / len(kv) if kv else None,
            "kv_max_fraction": max(kv) if kv else None, "requests": gauges}


def run(cfg, minutes):
    directory = ROOT / "runs" / cfg["name"]
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "raw_metrics").mkdir()
    (ROOT / "profiles" / cfg["name"]).mkdir(parents=True, exist_ok=True)
    argv = server_argv(cfg)
    env = clean_env(cfg)
    save(directory / "config.json", cfg)
    sources = (ROOT / "task_c10_remote_20261012.py", ROOT / "audit/task_c10b_vllm_audit_20261012.py",
               ROOT / "task_c10b_probe_20261012.py", ROOT / "direct_arm.py")
    save(directory / "server_command.json", {"argv": argv,
         "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sources if p.exists()},
         "environment_changes": {k: env[k] for k in env if k.startswith(("ARC_", "VLLM_", "HF_", "TRANSFORMERS_", "C10B_"))}})
    server = workload = None
    samples = []
    status = {"config": cfg, "started_unix": time.time(), "controller_pid": os.getpid(), "status": "starting"}
    save(directory / "status.json", status)
    try:
        with (directory / "server.log").open("w") as log:
            server = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        status["server_pid"] = server.pid
        save(directory / "status.json", status)
        until = time.time() + cfg.get("startup_timeout_seconds", 900)
        while time.time() < until:
            if server.poll() is not None:
                raise RuntimeError(f"server exited during startup: {server.returncode}")
            try:
                http("/health", timeout=3)
                break
            except Exception:
                time.sleep(5)
        else:
            raise TimeoutError("server startup exceeded 15-minute bounded gate")
        models = json.loads(http("/v1/models"))
        if [x.get("id") for x in models.get("data", [])] != [MODEL]:
            raise RuntimeError("unexpected model identity")
        save(directory / "models.json", models)
        if cfg.get("sanity_canary"):
            body = {"model": MODEL, "messages": [{"role": "user", "content": "Return only the number 65, with no other text."}],
                    "temperature": 0, "top_p": 1, "max_tokens": 64, "seed": 0,
                    "chat_template_kwargs": {"enable_thinking": False}}
            response = json.loads(http("/v1/chat/completions", "POST", timeout=120, body=body))
            content = response["choices"][0]["message"].get("content") or ""
            passed = content.strip() == "65"
            save(directory / "sanity_canary.json", {"request": body, "response": response, "passed": passed})
            if not passed:
                raise RuntimeError("synthetic BF16 calibration canary failed; do not run ARC throughput window")
        if cfg.get("pre_probes"):
            from task_c10b_probe_20261012 import run_suite
            run_suite(cfg["pre_probes"], directory)
        start = time.time()
        duration = int(minutes * 60)
        direct = [sys.executable, "-u", str(ROOT / "direct_arm.py"), "--challenges", str(ROOT / "challenges.json"),
                  "--out", str(directory / "direct"), "--base-url", f"http://127.0.0.1:{PORT}", "--model", MODEL,
                  "--effort", "xhigh", "--max-tokens", "102400", "--chain-max-tokens", "102400", "--attempts", "1",
                  "--concurrency", str(cfg.get("total_streams", cfg.get("max_num_seqs", 24))),
                  "--template", str(ROOT / "arcprize_system_prompt.txt"), "--chain-tests", "--context-tokens", "262144",
                  # The experiment's phase clock bounds execution, not the
                  # per-request cap. The default 30 tok/s estimate would shrink
                  # the first 45-minute request to 76,950 rather than 102,400.
                  "--stream-tokens-per-second", "0",
                  "--deadline-seconds", str(duration), "--hard-deadline-seconds", str(duration), "--save-traces"]
        save(directory / "workload_command.json", {"argv": direct})
        if duration > 0:
            with (directory / "direct.log").open("w") as log:
                workload = subprocess.Popen(direct, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        status.update(ready_unix=start, deadline_unix=start + duration, status="running", workload_pid=workload.pid if workload else None)
        save(directory / "status.json", status)
        while time.time() < start + duration:
            if server.poll() is not None:
                raise RuntimeError("server exited during workload")
            now = time.time()
            try:
                raw = http("/metrics").decode()
                (directory / "raw_metrics" / f"{int(now * 1000)}.prom").write_text(raw)
                row = {"unix": now, "elapsed_seconds": now - start, **parse_metrics(raw)}
                samples.append(row)
            except Exception as exc:
                row = {"unix": now, "elapsed_seconds": now - start, "error": type(exc).__name__}
            with (directory / "metrics.jsonl").open("a") as log:
                log.write(json.dumps(row, sort_keys=True) + "\n")
            summary = summarize(samples, start, now)
            save(directory / "rolling_summary.json", summary)
            if workload.poll() is not None:
                status["workload_finished_unix"] = now
                break
            time.sleep(min(15, max(0, start + duration - time.time())))
        status.update(status="completed_bounded_window", finished_unix=time.time())
        save(directory / "summary.json", summarize(samples, start, time.time()))
        terminate(workload)
        workload = None
        if cfg.get("post_probes"):
            from task_c10b_probe_20261012 import run_suite
            run_suite(cfg["post_probes"], directory)
    except BaseException as exc:
        status.update(status="error", error=f"{type(exc).__name__}: {exc}", finished_unix=time.time())
        raise
    finally:
        terminate(workload)
        terminate(server)
        save(directory / "status.json", status)


def profile(seconds, name):
    path = ROOT / "profiles" / name
    path.mkdir(parents=True, exist_ok=True)
    result = {"started_unix": time.time(), "seconds_requested": seconds}
    try:
        result["start_response"] = http("/start_profile", "POST", timeout=180).decode()
        time.sleep(seconds)
        result["stop_response"] = http("/stop_profile", "POST", timeout=900).decode()
    finally:
        result["finished_unix"] = time.time()
        save(path / "profile_control.json", result)


def download():
    # Explicit False prevents huggingface_hub from using a token from any source.
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        os.environ.pop(name, None)
    from huggingface_hub import HfApi, snapshot_download
    repo = "unsloth/Qwen3.8-27B-NVFP4"
    revision = "f0b7c9e722f5565102fff8481c99e4d86ae099c7"
    info = HfApi().model_info(repo, revision=revision, files_metadata=True, token=False)
    receipt = {"repo": repo, "revision": info.sha, "token": False,
               "started_unix": time.time(), "files": [{"name": x.rfilename, "size": x.size,
               "lfs": {"size": x.lfs.size, "sha256": x.lfs.sha256} if x.lfs else None} for x in info.siblings]}
    save(ROOT / "download_receipt.json", receipt)
    snapshot_download(repo, revision=revision, token=False, local_dir=ROOT / "model",
                      cache_dir=ROOT / "cache", max_workers=8,
                      allow_patterns=["*.json", "*.jinja", "*.safetensors"])
    config = ROOT / "model/config.json"
    digest = hashlib.sha256(config.read_bytes()).hexdigest()
    expected = "1b3c71868d1299e52df6fc907deb202d5132b1ef0f72aae0ef6d15185dd53a5c"
    if digest != expected:
        raise RuntimeError("model config does not match the frozen notebook")
    receipt.update(finished_unix=time.time(), config_sha256=digest,
                   files_downloaded=[{"name": p.name, "bytes": p.stat().st_size}
                                     for p in (ROOT / "model").iterdir() if p.is_file()])
    save(ROOT / "download_receipt.json", receipt)
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("run")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--minutes", type=float, default=45)
    p = sub.add_parser("profile")
    p.add_argument("--seconds", type=int, default=120)
    p.add_argument("--name", required=True)
    sub.add_parser("download")
    args = parser.parse_args()
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    if args.action == "run":
        run(json.loads(args.config.read_text()), args.minutes)
    elif args.action == "profile":
        profile(args.seconds, args.name)
    else:
        download()


if __name__ == "__main__":
    main()
