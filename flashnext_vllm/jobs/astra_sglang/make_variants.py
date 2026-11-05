#!/usr/bin/env python3
"""Short box runs of Astra's original harness (SGLang, Franzen's public W4A16 + MTP drafter) with config variants.

Base: astra-harness experiments/efficient-candidate-03 (crash recovery, symmetry pass) and Astra's box runner
(downloads the public model, drafter and wheels from Kaggle, then executes the notebook cells unchanged). Only the
notebook's CONFIG cell changes. Evaluation solutions never travel; `collect` scores locally on the holdout.

  make_variants.py submit --round r1 --hours 2.25 [--only v12]
  make_variants.py status --round r1
  make_variants.py collect --round r1
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
ASTRA = Path("/media/jcole75/8T/arc2026-cache/astra-harness")
WORK = REPO / "tmp/astra_sglang"
API = "https://arc2-jobs-api-rjpdrh53ia-uc.a.run.app"
KEY_PREFIX = "astrasgl-"
HOLDOUT = "17fb88ec:flashnext_vllm/jobs/fnx_acc_k340/harness/targets_holdout28.json"

# Shared by every variant (Jack 11-04/05: xhigh; the vLLM box runs showed re-sent thinking dominates prompt length).
COMMON = {
    "vision": False, "language_model_only": True, "effort": "xhigh", "trajectory_tokens": 80000,
    "turn_tokens": 20480, "thinking_budget": 16384, "max_turns": 40, "explore_turns": 5,
    "keep_reasoning": False, "context_tokens": 16000, "max_model_len": 40960,
    "attempts": 64, "skip_verified": False, "only_verified_retries": False, "prioritize_unverified": True,
    "attempt_configs": [{}] + [{"trajectory_tokens": 40000, "effort": "xhigh", "explore_turns": 3, "max_turns": 30}] * 63,
}
ROUNDS = {
    # r1: how far concurrency scales once contexts are short (Astra ran 5 requests, 28 cache slots).
    # r2 (5th-place lessons): verbatim reasoning keeps SGLang's prefix cache valid, HiCache host prefix cache, their
    # budgets (<=16 calls, 100k output per task; one call cap ~48k), concurrency 8/12/16 vs r1-c16fast.
    "r2": {f"c{n:02d}": {"max_num_seqs": n, "concurrency": n, "mamba_cache": 6 * n, "keep_reasoning": True,
                         "hicache_gb": 32, "context_tokens": 90000, "max_model_len": 131072, "max_turns": 16,
                         "trajectory_tokens": 100000, "turn_tokens": 49152, "thinking_budget": 45000,
                         "attempt_configs": [{}] + [{"trajectory_tokens": 100000, "effort": "xhigh", "max_turns": 16}] * 63}
           for n in (8, 12, 16)},
    # r3 = r2 resubmitted with the 3,000 s server startup cap (r2 boxes were cancelled before their startup timeout).
    "r3": None,
    "r1": {"c08": {"max_num_seqs": 8, "concurrency": 8, "mamba_cache": 48},
           "c12": {"max_num_seqs": 12, "concurrency": 12, "mamba_cache": 64},
           "c16": {"max_num_seqs": 16, "concurrency": 16, "mamba_cache": 96},
           "c24": {"max_num_seqs": 24, "concurrency": 24, "mamba_cache": 128}},
}


HICACHE_PATCH = ("'--weight-loader-drop-cache-after-load','--enable-metrics']\n",
                 "'--weight-loader-drop-cache-after-load','--enable-metrics']\n"
                 "        if cfg.get('hicache_gb'):\n"
                 "            # 5th-place writeup: host-side prefix cache for multi-turn agents (165 -> 280 tok/s on FN)\n"
                 "            cmd+=['--enable-hierarchical-cache','--hicache-size',str(cfg['hicache_gb'])]\n")


def patch_module(nb, name, old, new):
    """Edit an embedded arcsolver module: decode its write_text literal, replace, re-encode."""
    cell = next(c for c in nb["cells"] if "".join(c["source"]).startswith(f"# Embedded source: arcsolver/{name}"))
    src = "".join(cell["source"])
    tree = ast.parse(src)
    lit = next(n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 1000)
    if lit.value.count(old) != 1:
        raise ValueError(f"{name}: patch anchor not unique")
    code = lit.value.replace(old, new)
    ast.parse(code)
    head = src.split("\n", 1)[0]
    cell["source"] = (head + "\n" + f"(PACKAGE_ROOT/\"arcsolver\"/{name!r}).write_text({code!r})\n").splitlines(keepends=True)

ROUNDS["r3"] = dict(ROUNDS["r2"])
# r4 = r3 without HiCache: SGLang refused it (each of the 4 ranks already holds ~29 GB of host RAM, mostly the
# offloaded n-gram table; "Requesting 13.81 GB but only have 0.25 GB free"). Two arms to stay under Son's $50/day.
ROUNDS["r4"] = {k: dict(v, hicache_gb=0) for k, v in ROUNDS["r2"].items() if k in ("c08", "c16")}


def holdout_ids():
    rows = json.loads(subprocess.check_output(["git", "show", HOLDOUT], cwd=REPO))
    return sorted({r[0] for r in rows})


def patch_config(nb, overrides):
    cell = next(c for c in nb["cells"] if "".join(c["source"]).startswith("CONFIG = {"))
    src = "".join(cell["source"])
    first, rest = src.split("\n", 1)
    cfg = ast.literal_eval(first.split("=", 1)[1].strip())
    cfg.update(overrides)
    cell["source"] = ("CONFIG = " + repr(cfg) + "\n" + rest).splitlines(keepends=True)
    return cfg


def build(round_name, name, hours):
    out = WORK / round_name / name
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    src = ASTRA / "experiments/efficient-candidate-03"
    nb = json.loads((src / "arc_prize_2026.ipynb").read_text())
    cfg = patch_config(nb, dict(COMMON, **ROUNDS[round_name][name], task_ids=holdout_ids()))
    # Box disks load the 38 shards at ~160 MB/s (~23 min); Astra's 1,500 s startup cap killed r1-c16fast at the
    # graph-capture step. Every round gets 3,000 s.
    patch_module(nb, "serving.py", "timeout = min(deadline, time.time() + 1500)", "timeout = min(deadline, time.time() + 3000)")
    if cfg.get("hicache_gb"):
        patch_module(nb, "serving.py", *HICACHE_PATCH)
    (out / "arc_prize_2026.ipynb").write_text(json.dumps(nb))
    box = ASTRA / "experiments/box-full-12"
    for f in ("model-files.json", "draft-files.json"):
        shutil.copy2(box / f, out / f)
    (out / "run.py").write_text(fast_runner((box / "run.py").read_text()))
    shutil.copy2(Path(__file__).with_name("fast_fetch.py"), out / "fast_fetch.py")
    shutil.copy2(REPO / "data/arc-agi-2_evaluation_challenges.json", out / "data/arc-agi-2_evaluation_challenges.json")
    (out / "box-allocation.json").write_text(json.dumps({"hours": hours, "machine": "l4x4"}))
    (out / "variant.json").write_text(json.dumps({"round": round_name, "name": name, "config": cfg}, indent=1))
    if any("solution" in p.name for p in out.rglob("*")):
        raise ValueError("solutions must not travel to the box")
    return out


FAST_MODEL = '''def model():
    """Parallel ranged per-file fetch from Kaggle's signed storage URLs (astra_sglang/fast_fetch.py)."""
    sys.path.insert(0,str(ROOT));import fast_fetch
    dest=INPUT/'models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1'
    files=json.loads((ROOT/'model-files.json').read_text())['files']
    fast_fetch.fetch_model(MODEL,files,dest)
    (WORK/'model-provenance.json').write_text(json.dumps({'kaggle_model':MODEL,'files':files,'fetch':'fast_fetch'},indent=2))
    draft_id='dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1'
    fast_fetch.fetch_model(draft_id,json.loads((ROOT/'draft-files.json').read_text()),INPUT/'models'/draft_id,workers=16)


'''


def fast_runner(src):
    a = src.index("def model():")
    b = src.index("def wheelhouse():")
    return src[:a] + FAST_MODEL + src[b:]


def client():
    sys.path.insert(0, str(REPO / "tools/arc2jobs"))
    from boxjobs import Client
    return Client(API)


def score(path):
    sub = json.loads(path.read_text())
    sol = json.loads((REPO / "data/arc-agi-2_evaluation_solutions.json").read_text())
    ids = holdout_ids()
    total = sum(len(sol[t]) for t in ids)
    correct = sum(1 for t in ids for j, g in enumerate(sol[t])
                  if t in sub and g in (sub[t][j].get("attempt_1"), sub[t][j].get("attempt_2")))
    return correct, total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["submit", "status", "collect"])
    ap.add_argument("--round", required=True, choices=sorted(ROUNDS))
    ap.add_argument("--hours", type=float, default=2.25)
    ap.add_argument("--only")
    a = ap.parse_args()
    names = [a.only] if a.only else list(ROUNDS[a.round])
    c = client()
    if a.command == "submit":
        me = c.get("/v1/me")
        cost = len(names) * (a.hours + 0.25) * me["machines"]["l4x4"]["price_per_vm_hour_usd"]
        print(json.dumps({"spend_today_usd": me["spend_today_usd"], "this_round_max_usd": round(cost, 2)}))
        if me["spend_today_usd"] + cost > 50:
            raise SystemExit("Son's $50/day cap would be exceeded")
        for n in names:
            out = build(a.round, n, a.hours)
            key = f"{KEY_PREFIX}{a.round}-{n}"
            if c.find(key):
                print("exists", key)
                continue
            jid = c.submit_box(key, out, "run.py", hours=a.hours, machine="l4x4", network=True, resume=False,
                               prefer_us=True, note=f"Astra SGLang harness variant {a.round}/{n} (holdout28)")
            print(json.dumps({"key": key, "job": jid}))
        return
    for n in names:
        key = f"{KEY_PREFIX}{a.round}-{n}"
        st = c.job(key)
        line = f"{key}: {st['state']['status']} ${st['state'].get('cost_usd', 0):.2f}"
        if a.command == "collect" and st["state"]["status"] in ("done", "failed", "cancelled"):
            dest = WORK / a.round / (n + "_out")
            c.download(key, dest, partial=True, gunzip=True)
            subs = sorted(dest.rglob("submission.json"), key=lambda p: p.stat().st_mtime)
            if subs:
                k, t = score(subs[-1])
                line += f" | holdout {k}/{t}"
        print(line)


if __name__ == "__main__":
    main()
