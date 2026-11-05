#!/usr/bin/env python3
"""Astra's verified program search (arcsolver) on Son's pinned r64v2 stack: keep384, xhigh, eval120."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def server_config(stack, fb, cfg, out):
    env = stack.server_env(fb.JOB)
    if any(k.startswith("ARC2_FNX_SKIP_") for k in env):
        raise RuntimeError("v2 must never enable skip-4")
    if "ARC2_FNX_LOGIT_BIAS" in env:
        raise RuntimeError("tool turns must run without the direct harness's stop bias")
    env["ARC2_FNX_PREEMPT_LOG"] = str(out / "preempt.jsonl")
    argv = stack.server_argv(fb.PY, fb.MODELS / "astra_q8", overlay=False)
    argv[argv.index("--max-num-seqs") + 1] = str(cfg["server_lanes"] // 2)
    return argv, env


def main():
    for k in list(os.environ):
        if k.startswith("ARC2_FNX_"):
            del os.environ[k]
    os.environ.pop("FNX_STACK_LOGIT_BIAS", None)
    os.environ.update(FNX_STACK_SKIP="0", FNX_DL_MTP="1", FNX_STACK_UTIL="0.95")
    import fnx_boot as fb
    import r64v2_config as stack

    cfg = json.loads((fb.JOB / "config.json").read_text())
    out = fb.OUT / "astra_fast"
    out.mkdir(exist_ok=True)
    summary = {"config": cfg, "complete": False}
    client = sampler = None
    try:
        marker = fb.OUT / "ASTRA_FAST_STARTED.json"
        if marker.exists():
            raise RuntimeError("refusing automatic rerun of this audit after a box restart")
        write_json(marker, {"started_unix": time.time()})
        for name, fn in (("env", fb.phase_env), ("download", fb.phase_dl)):
            fb.event("phase_start", phase=name)
            fn()
            fb.event("phase_end", phase=name)
        pruned, quant = fb.MODELS / "astra_pruned", fb.MODELS / "astra_q8"
        fb.run([fb.PY, fb.JOB / "prune_experts.py", fb.MODELS / "hybrid",
                fb.JOB / cfg["mask"], pruned, "--allow-uneven"], log=out / "prune.log")
        shutil.copy2(pruned / "PRUNE_RECEIPT.json", out)
        fb.run([fb.PY, fb.JOB / "requant_dense.py", pruned, quant, "--bits", "8",
                "--modules", stack.REQUANT_MODULES, "--clip"], log=out / "requant.log", timeout=3600)
        shutil.copy2(quant / "REQUANT_RECEIPT.json", out)
        argv, env = server_config(stack, fb, cfg, out)
        summary.update(server_argv=argv, server_env=env)
        write_json(out / "summary.json", summary)
        ready = fb.start_server(argv, out / "server.log", env_extra=env, ready_timeout=1800)
        if not ready:
            raise RuntimeError("v2 server did not become ready")
        summary["server_ready_seconds"] = ready
        summary["server_facts"] = fb.server_facts(out / "server.log", out / "server_facts.txt")
        # The bundle is flat; rebuild the arcsolver package in scratch space.
        pkg_root = fb.TMP / "astra_pkg"
        (pkg_root / "arcsolver").mkdir(parents=True, exist_ok=True)
        for src in fb.JOB.glob("arcsolver__*.py"):
            shutil.copy2(src, pkg_root / "arcsolver" / src.name.removeprefix("arcsolver__"))
        sys.path.insert(0, str(pkg_root))
        # Tool protocol probe: tools rendered by the chat template, call parsed from the reply text.
        from arcsolver.agent import TOOLS
        from arcsolver.client import ChatClient
        probe = ChatClient("http://127.0.0.1:8043/v1", "fnx", temperature=0, effort="low", thinking_budget=0,
                           engine="vllm_text").chat(
            [{"role": "user", "content": "Call submit with a complete standalone Python function named "
              "transform(grid) that reverses every row of its input."}],
            max_tokens=512, seed=1702, tools=TOOLS, force="submit", thinking=False, timeout=300)
        write_json(out / "tool_probe.json", probe)
        if not any(c.get("function", {}).get("name") == "submit" for c in probe["calls"]):
            raise RuntimeError("tool probe produced no submit call")
        solver = dict(cfg["solver"], challenges=str(fb.JOB / "challenges.json"), output=str(out / "solver"),
                      base_urls=["http://127.0.0.1:8043/v1"], model="fnx", engine="vllm_text",
                      tokenizer_json=str(quant / "tokenizer.json"))
        limit = min(cfg["client_seconds"], int(fb.left()) - 240)
        if limit < 600:
            raise RuntimeError("insufficient box time left after setup")
        solver["deadline_epoch"] = time.time() + limit
        write_json(out / "solver_config.json", solver)
        summary["setup_seconds"] = round(time.time() - fb.T_START, 2)
        sampler = fb.vllm_metrics.Sampler("http://127.0.0.1:8043", out / "metrics.jsonl")
        sampler.start()
        t0 = time.time()
        summary["client_started_unix"] = t0
        write_json(out / "summary.json", summary)
        fb.event("client_start", seconds_left=limit)
        cmd = [sys.executable, "-u", "-m", "arcsolver.run", str(out / "solver_config.json")]
        with (out / "client.log").open("w") as log:
            client = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(pkg_root),
                                      env=dict(fb.ENV_BASE, PYTHONPATH=str(pkg_root)), start_new_session=True)
            deadline = time.monotonic() + limit + 300
            while client.poll() is None and time.monotonic() < deadline:
                if fb.SERVER["p"].poll() is not None:
                    raise RuntimeError("v2 server died during the run")
                time.sleep(5)
            if client.poll() is None:
                raise RuntimeError("solver overran its deadline")
        t1 = time.time()
        sampler.stop()
        summary.update(client_rc=client.returncode, client_seconds=round(t1 - t0, 2),
                       whole_run=fb.vllm_metrics.window(sampler.samples, t0 + 60, t1),
                       steady=fb.vllm_metrics.window(sampler.samples, t0 + 1200, t1))
        if client.returncode:
            raise RuntimeError(f"solver exited {client.returncode}")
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
        fb.event("astra_fast_end", complete=summary["complete"], wall_seconds=summary["wall_seconds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
