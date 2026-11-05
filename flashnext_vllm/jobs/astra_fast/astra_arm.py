#!/usr/bin/env python3
"""Astra's verified program search (arcsolver) as a drop-in for direct_arm.py on the Flash-Next entry stack.

Takes direct_arm.py's command line unchanged (it reads only --challenges, --out, --base-url, --model, --concurrency,
--deadline-seconds and --hard-deadline-seconds) plus --astra-fallback <direct_arm.py>. Flow:
1. pick an interpreter that imports numpy + scipy for the program sandbox (the vLLM venv may lack scipy);
2. probe the tool protocol once: the server has no tool-call parser, so tools ride tool_choice=none and the model's
   native <tool_call> text is parsed from the reply;
3. run arcsolver until the deadline: every task gets an xhigh search, then fresh independent searches keep coming
   (unverified tasks first) until the clock ends; identical grids vote once per search, verified programs first;
4. CPU symmetry pass for second guesses, then exit.
If the probe fails, or arcsolver crashes before writing any answer, it execs the direct client with the same argv,
so the entry never ends up worse than empty. Writes <out>/submission.json in the direct client's format.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ATTEMPTS = 64  # Jack 11-04: keep pulling fresh searches while time remains; the deadline stops new starts
SOLVER = {
    "profile": "fnx-r64v2", "attempts": ATTEMPTS, "skip_verified": False, "only_verified_retries": False,
    "prioritize_unverified": True, "trajectory_tokens": 80000, "turn_tokens": 20480, "thinking_budget": 16384,
    "max_turns": 40, "effort": "xhigh", "temperature": 0.8, "min_start_seconds": 90, "commit_on_cut": True,
    # Jack 11-04 (speed): earlier thinking is not re-sent (half of what each turn re-read) and history is capped at
    # 16k tokens, so each turn re-reads far less.
    "vision": False, "compact_grid": True, "keep_reasoning": False, "context_tokens": 16000,
    "explore_turns": 5, "warm_start": False, "max_model_len": 98304,
    # Searches after the first are shorter (Astra's second-search budget), still xhigh (Jack 11-04).
    "attempt_configs": [{}] + [{"trajectory_tokens": 40000, "effort": "xhigh", "explore_turns": 3, "max_turns": 30}]
    * (ATTEMPTS - 1),
}


def log(msg, **kw):
    print(f"[astra_arm {time.strftime('%H:%M:%S')}] {msg} " + (json.dumps(kw) if kw else ""), flush=True)


def sandbox_python():
    clean = {"PATH": "/usr/local/bin:/usr/bin:/bin:/opt/conda/bin"}
    for py in (sys.executable, "/usr/bin/python3", "/usr/local/bin/python3", "/opt/conda/bin/python3"):
        if py and Path(py).is_file():
            r = subprocess.run([py, "-c", "import numpy, scipy.ndimage"], env=clean, capture_output=True, timeout=120)
            if r.returncode == 0:
                return py
    raise RuntimeError("no interpreter with numpy + scipy for the program sandbox")


def probe(url, model, deadline):
    from arcsolver.agent import TOOLS
    from arcsolver.client import ChatClient
    from arcsolver.sandbox import Sandbox
    client = ChatClient(url, model, temperature=0, effort="low", thinking_budget=0, engine="vllm_text")
    task = {"train": [{"input": [[1, 2], [3, 4]], "output": [[2, 1], [4, 3]]}], "test": [{"input": [[5, 6, 7]]}]}
    for i in range(2):
        r = client.chat([{"role": "user", "content": "Call submit with a complete standalone Python function named "
                          "transform(grid) that reverses every row of its input."}],
                        max_tokens=512, seed=1702 + i, tools=TOOLS, force="submit", thinking=False,
                        timeout=max(30, min(300, deadline - time.time() - 30)))
        for call in r["calls"]:
            fn = call.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    continue
            if fn.get("name") == "submit" and isinstance(args, dict) and isinstance(args.get("code"), str):
                sb = Sandbox(task, "/tmp")
                try:
                    cand, _ = sb.verify(args["code"])
                finally:
                    sb.close()
                if cand["n_ok"] == 1 and cand["test"] == [[[7, 6, 5]]]:
                    return {"passed": True, "tries": i + 1, "usage": r["usage"]}
        log("probe reply without a working submit", content=r["content"][:400])
    return {"passed": False}


def main():
    ap = argparse.ArgumentParser()
    for flag in ("--challenges", "--out", "--base-url", "--model", "--astra-fallback"):
        ap.add_argument(flag, required=True)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--deadline-seconds", type=float, required=True)
    ap.add_argument("--hard-deadline-seconds", type=float, required=True)
    a, _ = ap.parse_known_args()
    t0 = time.time()
    deadline, hard = t0 + a.deadline_seconds, t0 + a.hard_deadline_seconds
    # direct_arm stops early to leave room for its tail; searches here may run to 5 min before the hard stop.
    deadline = max(deadline, hard - 300)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    url = a.base_url.rstrip("/") + ("" if a.base_url.rstrip("/").endswith("/v1") else "/v1")

    def fallback(reason):
        argv = list(sys.argv)
        i = argv.index("--astra-fallback")
        script = argv[i + 1]
        del argv[i:i + 2]
        argv[0] = script
        left = deadline - time.time()
        log("falling back to the direct client", reason=reason, seconds_left=round(left))
        for flag, end in (("--deadline-seconds", deadline), ("--hard-deadline-seconds", hard)):
            if flag in argv:
                argv[argv.index(flag) + 1] = str(max(1, int(end - time.time())))
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable, "-u"] + argv)

    try:
        os.environ["ARCSOLVER_PY"] = sandbox_python()
        log("sandbox interpreter", py=os.environ["ARCSOLVER_PY"])
        result = probe(url, a.model, deadline)
        (out / "astra_probe.json").write_text(json.dumps(result) + "\n")
        log("tool probe", **result)
        if not result["passed"]:
            fallback("tool probe failed")
    except Exception:
        log("setup failed", error=traceback.format_exc()[-1500:])
        fallback("setup exception")
    from arcsolver.run import run
    cfg = dict(SOLVER, challenges=a.challenges, output=str(out), base_urls=[url], model=a.model, engine="vllm_text",
               concurrency=a.concurrency, deadline_epoch=deadline)
    try:
        summary = run(cfg)
        log("solver finished", seconds=round(time.time() - t0), verified=summary.get("verified_tasks"),
            attempts=summary.get("attempts"), tok_s=round(summary.get("aggregate_tokens_per_second", 0), 1))
    except Exception:
        log("solver failed", error=traceback.format_exc()[-1500:])
        if not any((out / "records").glob("*.json")) and deadline - time.time() > 600:
            fallback("solver crashed before any answer")
        return 1
    try:
        from arcsolver.equivariance import postprocess
        tasks = json.loads(Path(a.challenges).read_text())
        post = postprocess(tasks, out, min(time.time() + 180, hard - 30))
        log("symmetry pass", **{k: post.get(k) for k in ("checked", "accepted", "changed_guesses", "seconds")})
    except Exception:
        log("symmetry pass failed (answers kept)", error=traceback.format_exc()[-800:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
