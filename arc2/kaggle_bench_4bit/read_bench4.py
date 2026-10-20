#!/usr/bin/env python3
"""
Author: Claude Opus 5.5 (autoresearch-arena session)
Date: 12-October-2026
PURPOSE: Fetch and read one finished bench4/bench5 run: downloads the kernel's output (bench4.json, the kernel log,
    the per-setting vLLM logs) to the SSD and prints one line per setting and lane stage - start time, the engine's
    KV capacity, decode tokens/s overall and per lane, MTP acceptance, ms per step - and flags a stage whose window
    was not clean (requests still waiting, or prompts still being read, when it was measured), since such a number
    is not a pure decode rate.
    Usage: read_bench4.py markbarney/arc2-tps-bench4 [--out DIR]
SRP/DRY check: Pass - reading only; running is bench4_cell.py.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

OUT = Path("/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/tps-bench")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel")
    ap.add_argument("--out")
    a = ap.parse_args()
    d = Path(a.out) if a.out else OUT / ("output-" + a.kernel.split("/")[1])
    d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, KAGGLE_API_TOKEN=str(Path.home() / ".kaggle/access_token"))
    subprocess.run(["kaggle", "kernels", "output", a.kernel, "-p", str(d), "--file-pattern",
                    r"bench4\.json|ar_bench\.json|.*\.log|.*profiler_out_.*\.txt"], env=env, capture_output=True)
    f = d / "bench4.json"
    if not f.exists():
        log = sorted(d.glob("*.log"))
        print(f"no bench4.json in {d}; log tail:")
        if log:
            txt = log[0].read_text(errors="ignore")
            print(txt[-4000:])
        return
    ar = d / "ar_bench.json"                 # bench10+: the setup's NCCL sweep (us per all-reduce, 4 cards and card pairs)
    if ar.exists():
        for label, res in json.loads(ar.read_text()).items():
            print(f"NCCL {label:<12}", {k: v for k, v in res.items() if k.startswith(("us_", "pairs_us_", "pair_alone"))})
    r = json.loads(f.read_text())
    print(f"run started {r.get('started_utc')}, cap {r.get('cap_min')} min, output in {d}")
    for c in r["configs"]:
        head = (f"{c['name']:<22} kv {c['kv']:<20} drafter {c.get('spec', 'mtp'):<7} start "
                f"{c.get('startup_s')} s  KV pool {c.get('kv_cache_size_tokens')}  {c.get('max_concurrency')}")
        print(head)
        for k in ("skipped", "error"):
            if c.get(k):
                print(f"    {k}: {c[k]}")
        for line in c.get("log_tail", [])[-6:]:
            print("    | " + line)
        for s in c.get("stages", []):
            if s.get("skipped"):
                print(f"    {s['lanes']:>3} lanes: skipped ({s['skipped']})")
                continue
            dirty = []
            if (s.get("at_start") or {}).get("waiting"):
                dirty.append(f"{s['at_start']['waiting']:.0f} waiting")
            if s.get("prompt_tokens_in_window"):
                dirty.append(f"{s['prompt_tokens_in_window']:.0f} prompt tokens read in window")
            print(f"    {s['lanes']:>3} lanes: {s.get('decode_tok_s')} tok/s ({s.get('decode_tok_s_per_lane')} per lane), "
                  f"MTP {s.get('mtp_accept_len')}, {s.get('ms_per_step')} ms/step, KV max {s.get('kv_usage_max')}, "
                  f"filled in {s.get('fill_s')} s" + (f"  NOT CLEAN: {', '.join(dirty)}" if dirty else ""))
            if s.get("lane_errors"):
                print(f"        lane errors: {s['lane_errors']}")
        if c.get("log_errors"):
            print(f"    server log errors: {c['log_errors'][:3]}")
        if c.get("profile"):
            print(f"    profile: {c['profile']}")


if __name__ == "__main__":
    main()
