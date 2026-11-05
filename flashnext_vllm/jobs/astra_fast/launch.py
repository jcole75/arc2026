#!/usr/bin/env python3
"""Build/submit/collect one box run of Astra's arcsolver on Son's pinned r64v2 stack (keep384, xhigh, eval120)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SON = "d23e814746dd8afedf1204162d1113926dd5e3c8"
API = "https://arc2-jobs-api-rjpdrh53ia-uc.a.run.app"
KEY_PREFIX = "astrafast-1104-"
MASK = "flashnext_vllm/masks/reap_arc2/keep384_reapsum_tau.json"

# Astra's text xhigh policy (configs/flash.json) minus its SGLang serving keys. Jack 11-04: xhigh for every
# search. Unverified tasks get the second search too (only_verified_retries False): coverage is the limit.
SOLVER = {
    "profile": "fnx-r64v2", "attempts": 2, "skip_verified": False, "only_verified_retries": False,
    "prioritize_unverified": True, "trajectory_tokens": 80000, "turn_tokens": 20480, "thinking_budget": 16384,
    "max_turns": 40, "effort": "xhigh", "temperature": 0.8, "min_start_seconds": 90, "commit_on_cut": True,
    "vision": False, "compact_grid": True, "keep_reasoning": True, "context_tokens": 28000,
    "explore_turns": 5, "warm_start": False, "max_model_len": 98304,
    "attempt_configs": [{}, {"trajectory_tokens": 40000, "effort": "xhigh", "explore_turns": 3, "max_turns": 30}],
}


def git_bytes(ref, path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=REPO)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def build(out, lanes, concurrency, client_seconds):
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"bundle output must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    sources = {}

    def put(name, data, origin):
        (out / name).write_bytes(data)
        sources[name] = {**origin, "sha256": hashlib.sha256(data).hexdigest()}

    def copy(name, ref, path):
        put(name, git_bytes(ref, path), {"commit": ref, "path": path})

    copy("fnx_boot.py", SON, "flashnext_vllm/jobs/fnx_boot/fnx_boot.py")
    copy("r64v2_config.py", SON, "flashnext_vllm/jobs/fnx_s48_kaggle/r64v2_config.py")
    for name in ("vllm_metrics.py", "depth_load.py", "profile_families.py", "prune_experts.py",
                 "requant_dense.py", "safetensors_raw.py"):
        copy(name, SON, "flashnext_vllm/arc2vllm/" + name)
    copy("w8a16_configs.json", SON, "flashnext_vllm/jobs/fnx_s48_kaggle/w8a16_configs.json")
    put(Path(MASK).name, (REPO / MASK).read_bytes(), {"path": MASK})
    # Public challenge inputs and training examples only; solutions stay local.
    put("challenges.json", (REPO / "data/arc-agi-2_evaluation_challenges.json").read_bytes(),
        {"path": "data/arc-agi-2_evaluation_challenges.json"})
    for src in sorted((HERE / "arcsolver").glob("*.py")):
        put("arcsolver__" + src.name, src.read_bytes(), {"path": str(src.relative_to(REPO))})
    with tempfile.TemporaryDirectory(prefix="astra-fast-wheel-") as tmp:
        root = Path(tmp)
        prefix = "flashnext_vllm/fnx/plugins/"
        names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", SON, prefix], cwd=REPO, text=True).splitlines()
        for name in names:
            rel = name.removeprefix(prefix)
            if rel == "pyproject.toml" or (rel.startswith("arc2_fnx_plugins/") and rel.endswith(".py")):
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(git_bytes(SON, name))
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--no-cache-dir",
                        "-w", str(out), str(root)], check=True, stdout=subprocess.DEVNULL)
    (out / "runner.py").write_bytes((HERE / "runner.py").read_bytes())
    (out / "run.sh").write_text('#!/bin/bash\nset -euo pipefail\nexec timeout --signal=TERM --kill-after=60 "${BUDGET_SECONDS}s" python3 -u /kaggle/input/job/runner.py\n')
    cfg = {"son_commit": SON, "mask": Path(MASK).name, "skip4": False, "server_stop_bias": None,
           "server_lanes": lanes, "client_seconds": client_seconds,
           "solver": dict(SOLVER, concurrency=concurrency), "sources": sources}
    write_json(out / "config.json", cfg)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())
             if p.is_file() and p.name != "BUNDLE_MANIFEST.json"}
    if any("solution" in n.lower() for n in files):
        raise ValueError("solutions must not travel to the box")
    write_json(out / "BUNDLE_MANIFEST.json", files)
    return cfg


def api():
    sys.path.insert(0, str(REPO / "tools/arc2jobs"))
    from boxjobs import Client
    return Client(API)


def score(out):
    """Score the solver's submission against the local public-eval solutions (correct outputs, either attempt)."""
    subs = sorted(out.rglob("solver/submission.json"), key=lambda p: p.stat().st_mtime)
    if not subs:
        print("no solver submission found")
        return
    sub = json.loads(subs[-1].read_text())
    sol = json.loads((REPO / "data/arc-agi-2_evaluation_solutions.json").read_text())
    total = correct = 0
    for tid, rows in sol.items():
        for j, grid in enumerate(rows):
            total += 1
            got = sub.get(tid, [])
            if j < len(got) and grid in (got[j].get("attempt_1"), got[j].get("attempt_2")):
                correct += 1
    result = {"submission": str(subs[-1]), "correct_outputs": correct, "total_outputs": total}
    write_json(out / "score.json", result)
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "submit"):
        p = sub.add_parser(command)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--lanes", type=int, default=48)
        p.add_argument("--concurrency", type=int, default=48)
        p.add_argument("--client-seconds", type=int, default=11400)
        if command == "submit":
            p.add_argument("--key", required=True, help=f"must start {KEY_PREFIX}")
            p.add_argument("--hours", type=float, default=4.0)
    p = sub.add_parser("collect")
    p.add_argument("key")
    p.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.command == "collect":
        if not a.key.startswith(KEY_PREFIX):
            parser.error("only this job's own keys may be collected")
        c = api()
        status = c.job(a.key)
        a.out.mkdir(parents=True, exist_ok=True)
        write_json(a.out / "box_status.json", status)
        c.download(a.key, a.out, partial=True, gunzip=True)
        score(a.out)
        return
    if a.command == "submit":
        if not re.fullmatch(KEY_PREFIX + r"[a-z0-9-]+", a.key) or not 0.5 <= a.hours <= 4.5:
            parser.error("use this job's key prefix and 0.5 <= hours <= 4.5")
        c = api()
        existing = c.find(a.key)
        if existing:
            print(json.dumps({"existing_job": existing, "key": a.key}))
            return
        me = c.get("/v1/me")
        reserve = round((a.hours + 0.25) * me["machines"]["l4x4"]["price_per_vm_hour_usd"], 2)
        print(json.dumps({"spend_today_usd": me["spend_today_usd"], "estimated_job_usd": reserve, "hours": a.hours}))
        if me["spend_today_usd"] + reserve > me["daily_cap_usd"]:
            raise SystemExit("account budget cannot fit this run")
    a.out = a.out.resolve()
    cfg = build(a.out, a.lanes, a.concurrency, a.client_seconds)
    print(json.dumps({"bundle": str(a.out), "lanes": a.lanes, "files": len(list(a.out.iterdir()))}))
    if a.command == "submit":
        env = {"BUDGET_SECONDS": str(int(a.hours * 3600) - 300), "FNX_STACK_SKIP": "0", "FNX_DL_MTP": "1",
               "OMP_NUM_THREADS": "8"}
        jid = c.submit_box(a.key, a.out, "run.sh", hours=a.hours, network=True, resume=True, env=env,
                           machine="l4x4", prefer_us=True,
                           note="Astra arcsolver on r64v2 keep384, xhigh, eval120 (Jack 11-04: make it fast)")
        write_json(a.out.parent / (a.key + ".json"), {"job": jid, "key": a.key, "submitted_unix": time.time(),
                                                   "bundle": str(a.out), "hours": a.hours})
        print(json.dumps({"job": jid, "key": a.key}))


if __name__ == "__main__":
    main()
