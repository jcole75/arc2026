#!/usr/bin/env python3
"""Long-context concurrent decode benchmark for the 27B on one GPU (3090 speed study, 2026-10-04).

Workload = the ARC-2 direct phase: ARC Prize system prompt for a holdout30 task, xhigh reasoning, vLLM default
sampling (temperature 1.0, as direct_arm.py sends). Each stream starts at a context depth taken from a real
xhigh reasoning trace of that task (prompt + first L tokens of the trace, sent as a raw completion so the model
continues its own thinking), then decodes --gen tokens with ignore_eos.

Throughput is read from the server's Prometheus counters (vllm:generation_tokens_total) at 2 Hz, so MTP chunks
are counted as tokens, not as stream events. The reported number is the aggregate decode rate over the window in
which every stream has finished prefill and none has finished decoding ("steady"), plus the whole-run rate.

usage: bench_longctx.py --traces traces.jsonl --depths 16000,32000,48000,64000 --gen 1536 --out result.json
"""
import argparse
import json
import re
import threading
import time
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer


def metrics(base):
    txt = urllib.request.urlopen(base + "/metrics", timeout=10).read().decode()
    out = {}
    for name in ("vllm:generation_tokens_total", "vllm:prompt_tokens_total", "vllm:num_requests_running",
                 "vllm:num_requests_waiting", "vllm:num_preemptions_total", "vllm:kv_cache_usage_perc",
                 "vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_drafts_total"):
        vals = [float(m.group(1)) for m in re.finditer(r"^" + re.escape(name) + r"(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", txt, re.M)]
        out[name] = sum(vals) if vals else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18090")
    ap.add_argument("--model", default="q27")
    ap.add_argument("--tokenizer", default="/home/jcole75/models/qwen38-27b-nvfp4-hf-snapshot-v2")
    ap.add_argument("--traces", required=True, help="jsonl: {task, test_index, prompt_text, reasoning}")
    ap.add_argument("--depths", required=True, help="comma list of context depths (tokens), one stream each")
    ap.add_argument("--gen", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--natural", action="store_true",
                    help="start every stream from the bare ARC prompt (depth = prompt length) and report decode rate by "
                         "generated-depth bucket; needed for R-SWA, which keeps any resumed prefix globally visible")
    ap.add_argument("--bucket", type=int, default=8192)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    traces = [json.loads(l) for l in open(args.traces) if l.strip()]
    depths = [int(x) for x in args.depths.split(",")]
    # Stream i uses trace i mod n; the prefix is truncated to the requested depth (prompt + reasoning tokens).
    reqs = []
    for i, d in enumerate(depths):
        tr = traces[i % len(traces)]
        p_ids = tok(tr["prompt_text"], add_special_tokens=False)["input_ids"]
        r_ids = tok(tr["reasoning"], add_special_tokens=False)["input_ids"]
        need = 0 if args.natural else d - len(p_ids)
        if not args.natural and need > len(r_ids):  # trace too short: pick the longest trace instead
            tr = max(traces, key=lambda t: len(t["reasoning"]))
            p_ids = tok(tr["prompt_text"], add_special_tokens=False)["input_ids"]
            r_ids = tok(tr["reasoning"], add_special_tokens=False)["input_ids"]
            need = min(d - len(p_ids), len(r_ids))
        ids = p_ids + r_ids[:max(0, need)]
        reqs.append({"depth": len(ids), "task": tr["task"], "ids": ids})
    base = args.base_url
    samples, stop = [], threading.Event()

    def poll():
        while not stop.is_set():
            try:
                samples.append((time.time(), metrics(base)))
            except Exception as e:  # noqa: BLE001
                samples.append((time.time(), {"error": str(e)}))
            time.sleep(0.5)

    res = [None] * len(reqs)

    def run(i):
        r = reqs[i]
        body = {"model": args.model, "prompt": r["ids"], "max_tokens": args.gen, "min_tokens": args.gen,
                "ignore_eos": True, "temperature": args.temperature, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "seed": args.seed + i, "stream": True,
                "stream_options": {"include_usage": True}, "skip_special_tokens": False}
        t0 = time.time(); first = None; usage = None; err = None; marks = []; nchar = 0
        try:
            rq = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                        headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(rq, timeout=7200) as resp:
                for line in resp:
                    line = line.decode().strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    ev = json.loads(line[5:])
                    if ev.get("choices") and ev["choices"][0].get("text"):
                        nchar += len(ev["choices"][0]["text"]); marks.append((time.time(), nchar))
                        if first is None:
                            first = time.time()
                    if ev.get("usage"):
                        usage = ev["usage"]
        except Exception as e:  # noqa: BLE001
            err = str(e)
        res[i] = {"depth": r["depth"], "task": r["task"], "t_start": t0, "t_first": first, "t_end": time.time(),
                  "usage": usage, "error": err, "marks": marks, "nchar": nchar}

    th = threading.Thread(target=poll, daemon=True); th.start()
    time.sleep(1.0)
    T0 = time.time()
    workers = [threading.Thread(target=run, args=(i,)) for i in range(len(reqs))]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    time.sleep(1.0); stop.set(); th.join()
    ok = [r for r in res if r and not r["error"] and r["t_first"]]
    steady = None
    if len(ok) == len(res):
        ts, te = max(r["t_first"] for r in ok), min(r["t_end"] for r in ok)
        win = [(t, m) for t, m in samples if ts <= t <= te and "error" not in m and m.get("vllm:generation_tokens_total") is not None]
        if len(win) >= 3 and win[-1][0] - win[0][0] > 5:
            dt = win[-1][0] - win[0][0]
            g = win[-1][1]["vllm:generation_tokens_total"] - win[0][1]["vllm:generation_tokens_total"]
            acc = drafts = None
            if win[0][1].get("vllm:spec_decode_num_drafts_total") is not None:
                drafts = win[-1][1]["vllm:spec_decode_num_drafts_total"] - win[0][1]["vllm:spec_decode_num_drafts_total"]
                acc = win[-1][1]["vllm:spec_decode_num_accepted_tokens_total"] - win[0][1]["vllm:spec_decode_num_accepted_tokens_total"]
            steady = {"seconds": round(dt, 2), "gen_tokens": g, "tok_per_s": round(g / dt, 2),
                      "per_stream_tok_per_s": round(g / dt / len(ok), 2),
                      "accept_len": round(1 + acc / drafts, 3) if drafts else None,
                      "max_running": max(m.get("vllm:num_requests_running") or 0 for _, m in win),
                      "min_running": min(m.get("vllm:num_requests_running") or 0 for _, m in win),
                      "max_kv_usage": max(m.get("vllm:kv_cache_usage_perc") or 0 for _, m in win)}
    client = None
    if len(ok) == len(res):
        ts, te = max(r["t_first"] for r in ok), min(r["t_end"] for r in ok)
        tot = 0.0
        for r in ok:
            ct = (r["usage"] or {}).get("completion_tokens") or args.gen
            inwin = [c for t, c in r["marks"] if ts <= t <= te]
            if len(inwin) >= 2 and r["nchar"]:
                tot += (inwin[-1] - inwin[0]) / r["nchar"] * ct
        if te - ts > 5:
            client = {"seconds": round(te - ts, 2), "tok_per_s": round(tot / (te - ts), 2),
                      "per_stream_tok_per_s": round(tot / (te - ts) / len(ok), 2),
                      "whole_run_tok_per_s": round(sum(((r["usage"] or {}).get("completion_tokens") or 0) for r in ok)
                                                   / (max(r["t_end"] for r in ok) - min(r["t_first"] for r in ok)), 2)}
    by_depth = None
    if args.natural and ok:
        # aggregate decode rate while the streams' generated length is within each bucket (chars -> tokens per stream)
        edges = {}
        for r in ok:
            ct = (r["usage"] or {}).get("completion_tokens") or args.gen
            for t, c in r["marks"]:
                b = int(c / max(1, r["nchar"]) * ct) // args.bucket * args.bucket
                lo, hi = edges.get((id(r), b), (t, t)); edges[(id(r), b)] = (min(lo, t), max(hi, t))
        rows = {}
        for (rid, b), (lo, hi) in edges.items():
            rows.setdefault(b, []).append(hi - lo)
        by_depth = {b: round(args.bucket * len(v) / max(v), 1) for b, v in sorted(rows.items()) if max(v) > 0}
    good = [s for s in samples if "error" not in s[1]]
    pre = (good[-1][1].get("vllm:num_preemptions_total") or 0) - (good[0][1].get("vllm:num_preemptions_total") or 0) if good else None
    out = {"label": args.label, "depths": [r["depth"] for r in reqs], "gen": args.gen, "n": len(reqs),
           "wall_s": round(time.time() - T0, 1), "steady": steady, "client": client, "by_depth_agg_tok_s": by_depth, "preemptions": pre,
           "ttft_s": [round(r["t_first"] - r["t_start"], 1) if r and r["t_first"] else None for r in res],
           "errors": [r["error"] for r in res if r and r["error"]],
           "completion_tokens": [r["usage"]["completion_tokens"] if r and r["usage"] else None for r in res]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
