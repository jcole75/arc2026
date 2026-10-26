#!/usr/bin/env python3
"""Decode speed at depth for a served model (10-26, dots3 prune speed test): for each lane count, LANES streams each holding a
~DEPTH-token prompt (depth_load.build_prompts: training tasks as text, no shared prefixes) generating GEN tokens with ignore_eos in a
loop for SECONDS; decode tok/s = /metrics generation_tokens delta over the last 60 % of the window (prefill excluded as far as the
window allows), plus requests / errors.  usage: speed_dots3.py BASE MODEL TOKENIZER_DIR TRAIN_JSON OUT.json [--lanes 8,16,32]"""
import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_load as dl  # noqa: E402


def metrics(base):
    """generation tokens total, KV cache usage (fraction), running requests: summed over engines (KV: max)."""
    txt = urllib.request.urlopen(base + "/metrics", timeout=10).read().decode()
    g = kv = run = 0.0
    for l in txt.splitlines():
        if l.startswith("#"):
            continue
        name, val = l.split("{", 1)[0].split(" ", 1)[0], l.rsplit(" ", 1)[-1]
        if name == "vllm:generation_tokens_total":
            g += float(val)
        elif name in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"):
            kv = max(kv, float(val))
        elif name == "vllm:num_requests_running":
            run += float(val)
    return g, kv, run


ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("model"); ap.add_argument("tok", type=Path); ap.add_argument("train", type=Path); ap.add_argument("out", type=Path)
ap.add_argument("--lanes", default="8,16,32"); ap.add_argument("--depth", type=int, default=40000)
ap.add_argument("--gen", type=int, default=2048); ap.add_argument("--seconds", type=int, default=420)
a = ap.parse_args()
res = {"depth": a.depth, "gen": a.gen, "seconds": a.seconds, "levels": []}
prompts = dl.build_prompts(a.train, a.tok, max(int(x) for x in a.lanes.split(",")), a.depth)
for lanes in (int(x) for x in a.lanes.split(",")):
    samples = []
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            try:
                samples.append((time.time(), *metrics(a.base)))
            except Exception:  # noqa: BLE001
                pass
            stop.wait(10)

    th = threading.Thread(target=sampler, daemon=True); th.start()
    t0 = time.time()
    st = dl.run_level(a.base, a.model, prompts, lanes, a.seconds, a.gen, a.out.with_suffix(f".l{lanes}.jsonl"))
    stop.set(); th.join()
    cut = t0 + 0.4 * a.seconds
    tail = [s for s in samples if s[0] >= cut]
    tps = (tail[-1][1] - tail[0][1]) / (tail[-1][0] - tail[0][0]) if len(tail) >= 2 and tail[-1][0] > tail[0][0] else None
    kv = [x[2] for x in tail]
    run = [x[3] for x in tail]
    # KV per resident token: usage x pool / (running x (depth + ~half the generation)); the pool size comes from the server log
    lvl = {"lanes": lanes, "decode_tok_s": tps, "per_lane_tok_s": tps / lanes if tps else None,
           "kv_usage_mean": sum(kv) / len(kv) if kv else None, "kv_usage_max": max(kv) if kv else None,
           "running_mean": sum(run) / len(run) if run else None, "approx_tokens_per_seq": a.depth + a.gen // 2, **st}
    res["levels"].append(lvl)
    print(json.dumps(lvl), flush=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
