#!/usr/bin/env python3
"""Build/submit one x3 holdout28 arm; pinned Son runtime, frozen slow-audit client."""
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
from urllib.parse import quote

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SON = "d23e814746dd8afedf1204162d1113926dd5e3c8"
CLIENT = "98d360b102f7e3f97dc2be6b48bb0db45657c345"
AUDIT = "17fb88ec"
API = "https://arc2-jobs-api-rjpdrh53ia-uc.a.run.app"
SA = "fnx-cache-rw@arc-challenge-research-409722.iam.gserviceaccount.com"
BUCKET = "arc2026-fnx-cache"
PREFIX = "b300_async_20261101/runs/D0/rl"
KEY_PREFIX = "fastx3h28-1101-"


def git_bytes(ref, path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=REPO)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def build(out, step, seed, machine):
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"bundle output must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    sources = {}

    def copy(name, ref, path):
        data = git_bytes(ref, path)
        (out / name).write_bytes(data)
        sources[name] = {"commit": subprocess.check_output(["git", "rev-parse", ref], cwd=REPO, text=True).strip(),
                         "path": path, "sha256": hashlib.sha256(data).hexdigest()}

    copy("fnx_boot.py", SON, "flashnext_vllm/jobs/fnx_boot/fnx_boot.py")
    copy("r64v2_config.py", SON, "flashnext_vllm/jobs/fnx_s48_kaggle/r64v2_config.py")
    for name in ("vllm_metrics.py", "depth_load.py", "profile_families.py", "prune_experts.py",
                 "requant_dense.py", "safetensors_raw.py"):
        copy(name, SON, "flashnext_vllm/arc2vllm/" + name)
    for name in ("merge_lora_overlay.py", "apply_dense_overlay.py"):
        copy(name, AUDIT, "flashnext_vllm/arc2vllm/" + name)
    copy("keep256_reap.json", SON, "flashnext_vllm/masks/repair/keep256_reap.json")
    copy("w8a16_configs.json", SON, "flashnext_vllm/jobs/fnx_s48_kaggle/w8a16_configs.json")
    copy("direct_arm_ens.py", CLIENT, "flashnext_vllm/jobs/fnx_acc/farm/direct_arm_ens.py")
    copy("h_r64_base.txt", AUDIT, "flashnext_vllm/jobs/fnx_acc/farm/h_r64_base.txt")
    copy("targets.json", AUDIT, "flashnext_vllm/jobs/fnx_acc_k340/harness/targets_holdout28.json")
    copy("variant.json", AUDIT, "flashnext_vllm/jobs/fnx_acc/_job_h2h/h_variants_h2h_a_eos3.json")
    # Public challenge inputs and training examples only; held-out solutions stay local.
    copy("challenges.json", AUDIT, "data/arc-agi-2_evaluation_challenges.json")
    expected = {"direct_arm_ens.py": "b6d4a6e85416223f53de0d9533a8a3312baf774f238dea0d96d89c59f547115a",
                "targets.json": "89d843ac02aa067847893ab66859e4df778d3970c92d394a01cade384940b55e",
                "keep256_reap.json": "70d22fc5491830637b42c94d9db16ac604bedd896520031ea3cdf689cd9d257f"}
    for name, sha in expected.items():
        if sources[name]["sha256"] != sha:
            raise ValueError(f"frozen input hash mismatch: {name}")
    with tempfile.TemporaryDirectory(prefix="fast-judge-wheel-") as tmp:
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
    cfg = {"step": step, "seed": seed, "machine": machine, "son_commit": SON, "client_commit": CLIENT,
           "skip4": False, "server_stop_bias": "248046:-3;248044:-3", "temperature": 0.6, "top_p": 1.0,
           "server_lanes": 64, "client_concurrency": 47, "outputs": 47, "tasks": 28,
           "sources": sources, "adapter_prefix": f"gs://{BUCKET}/{PREFIX}/adapter_step{step}/" if step is not None else None}
    write_json(out / "config.json", cfg)
    manifest(out)
    return cfg


def manifest(out):
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())
             if p.is_file() and p.name != "BUNDLE_MANIFEST.json"}
    if any("solution" in n.lower() for n in files):
        raise ValueError("solutions must not travel to the box")
    write_json(out / "BUNDLE_MANIFEST.json", files)


def sign_adapter(out, step):
    import requests
    token = subprocess.run(["gcloud", "auth", "print-access-token", f"--impersonate-service-account={SA}"],
                           text=True, capture_output=True, check=True).stdout.strip()
    session = requests.Session()
    session.headers["Authorization"] = "Bearer " + token
    signed = {}
    resources = [f"gs://{BUCKET}/{PREFIX}/adapter_step{step}/{name}" for name in ("adapter.json", "adapter.safetensors")]
    # Twelve-hour GET URLs survive a queue delay; no bearer token enters the bundle.
    raw = subprocess.run(["gcloud", "storage", "sign-url", f"--impersonate-service-account={SA}",
                          "--duration=12h", "--region=us", "--format=json", *resources],
                         text=True, capture_output=True, check=True).stdout
    for row in json.loads(raw):
        name = row["resource"].rsplit("/", 1)[-1]
        obj = f"{PREFIX}/adapter_step{step}/{name}"
        response = session.get(f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/{quote(obj, safe='')}", timeout=30)
        response.raise_for_status()
        meta = response.json()
        signed[name] = {"url": row["signed_url"], **{k: meta[k] for k in ("size", "md5Hash", "generation")},
                        "resource": f"gs://{BUCKET}/{obj}"}
    if set(signed) != {"adapter.json", "adapter.safetensors"}:
        raise ValueError("GCS signing did not return both adapter files")
    write_json(out / "adapter_signed.json", signed)
    (out / "adapter_signed.json").chmod(0o600)
    manifest(out)


def api():
    sys.path.insert(0, str(REPO / "tools/arc2jobs"))
    from boxjobs import Client
    return Client(API)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "submit"):
        p = sub.add_parser(command)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--step", type=int, help="omit for base; otherwise merge GCS RL step N")
        p.add_argument("--seed", type=int, default=20261030)
        p.add_argument("--machine", choices=["l4x4", "rtx6000x1"], default="l4x4")
        if command == "submit":
            p.add_argument("--key", required=True, help=f"must start {KEY_PREFIX}")
            p.add_argument("--hours", type=float, default=3.5)
    p = sub.add_parser("collect")
    p.add_argument("key")
    p.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.command == "collect":
        if not a.key.startswith(KEY_PREFIX):
            parser.error("only this port's own keys may be collected")
        c = api()
        status = c.job(a.key)
        if status["state"]["status"] not in ("done", "failed", "cancelled"):
            raise SystemExit("job is still active")
        a.out.mkdir(parents=True, exist_ok=True)
        write_json(a.out / "box_status.json", status)
        c.download(a.key, a.out, partial=True, gunzip=True)
        subprocess.run([sys.executable, str(HERE / "score.py"), str(a.out), "--job", a.key], check=True)
        return
    if a.step is not None and a.step < 0:
        parser.error("step must be nonnegative")
    if a.command == "submit":
        if not re.fullmatch(KEY_PREFIX + r"[a-z0-9-]+", a.key) or not 0.5 <= a.hours <= 3.5:
            parser.error("use this port's key prefix and 0.5 <= hours <= 3.5")
        c = api()
        existing = c.find(a.key)
        if existing:
            print(json.dumps({"existing_job": existing, "key": a.key}))
            return
        previous = c.get("/v1/jobs", params={"prefix": KEY_PREFIX})["jobs"]
        if len(previous) >= 2:
            raise SystemExit("Two-box task limit reached; refusing another submission")
        me = c.get("/v1/me")
        rate = me["machines"][a.machine]["price_per_vm_hour_usd"]
        reserve = round((a.hours + 0.25) * rate, 2)
        print(json.dumps({"spend_today_usd": me["spend_today_usd"], "estimated_job_usd": reserve,
                          "machine": a.machine, "hours": a.hours}))
        if me["spend_today_usd"] + reserve > me["daily_cap_usd"]:
            raise SystemExit("account budget cannot fit this arm")
    a.out = a.out.resolve()
    cfg = build(a.out, a.step, a.seed, a.machine)
    print(json.dumps({"bundle": str(a.out), "step": a.step, "seed": a.seed, "machine": a.machine,
                      "son_commit": cfg["son_commit"], "files": len(list(a.out.iterdir()))}))
    if a.command == "submit":
        if a.step is not None:
            sign_adapter(a.out, a.step)
        env = {"BUDGET_SECONDS": str(int(a.hours * 3600) - 300), "FNX_STACK_SKIP": "0", "FNX_DL_MTP": "1",
               "OMP_NUM_THREADS": "4"}
        if a.machine == "rtx6000x1":
            env.update(TORCH_CUDA_ARCH_LIST="12.0", VLLM_USE_FLASHINFER_SAMPLER="0")
        jid = c.submit_box(a.key, a.out, "run.sh", hours=a.hours, network=True, resume=True, env=env,
                           machine=a.machine, prefer_us=True,
                           note=f"fast x3 holdout28 r64v2 no-skip4; step={a.step}, seed={a.seed}; 11-01 port validation")
        write_json(a.out.parent / (a.key + ".json"), {"job": jid, "key": a.key, "submitted_unix": time.time(),
                                                   "bundle": str(a.out), "hours": a.hours, "machine": a.machine})
        print(json.dumps({"job": jid, "key": a.key}))


if __name__ == "__main__":
    main()
