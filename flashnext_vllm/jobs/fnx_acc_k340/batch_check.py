#!/usr/bin/env python3
"""Batch-consistency and exactness check for a served FN stack (28-Oct, KV-pool levers: block size, utilisation, FP8
indexer). The 20-Oct batchpair bug (K4V4 QSA KV + FP8 indexer: requests sharing a forward got slot-dependent
corruption, top-20 KL up to 0.57 between identical copies against a 0.005 floor) shows up only under concurrency with
mixed prompt lengths, so this runs the same greedy requests two ways:
  solo   each puzzle prompt alone, one after another
  batch  every prompt x --copies sent at once (mixed lengths share prefill and decode steps)
Each request: greedy, --tokens new tokens, top-5 logprobs. Written to OUT.json: per prompt the solo tokens/logprobs and
every batch copy's, plus per copy the first token where it leaves solo and the mean / max top-1 logprob gap over the
shared prefix. A clean stack: copies agree with solo for a long prefix (batch-composition noise only); the bug: copies
leave early with large gaps. Cross-server exactness (another block size, utilisation) is compared offline from the
solo records of two OUT files.
  batch_check.py BASE_URL TRACES.json OUT.json [--model fnx] [--effort xhigh] [--prompts 8] [--copies 4]
                 [--tokens 384] [--workers 64]
Prompts are the first --prompts traces' chat messages (puzzle prompts only, no reasoning). stdlib only.
"""
import argparse
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def post(base, path, body, timeout=3600):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def run(args, prompt):
    c = post(args.base_url, "/v1/completions", {"model": args.model, "prompt": prompt, "max_tokens": args.tokens,
                                                "temperature": 0, "logprobs": 5, "skip_special_tokens": False,
                                                "return_token_ids": True})
    ch = c["choices"][0]
    lp = ch.get("logprobs") or {}
    return {"ids": ch.get("token_ids"), "top1": lp.get("token_logprobs"), "finish": ch.get("finish_reason")}


def compare(a, b):
    ia, ib = a["ids"] or [], b["ids"] or []
    n = next((i for i, (x, y) in enumerate(zip(ia, ib)) if x != y), min(len(ia), len(ib)))
    gaps = [abs((x or 0) - (y or 0)) for x, y in zip((a["top1"] or [])[:n], (b["top1"] or [])[:n])]
    return {"same_prefix": n, "len": min(len(ia), len(ib)),
            "mean_gap": round(sum(gaps) / len(gaps), 5) if gaps else None, "max_gap": round(max(gaps), 4) if gaps else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_url")
    ap.add_argument("traces")
    ap.add_argument("out")
    ap.add_argument("--model", default="fnx")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--copies", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=384)
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    traces = json.loads(Path(args.traces).read_text(encoding="utf-8"))[:args.prompts]
    prompts = [post(args.base_url, "/tokenize", {"model": args.model, "messages": t["messages"],
                                                 "add_generation_prompt": True,
                                                 "chat_template_kwargs": {"reasoning_effort": args.effort}})["tokens"]
               for t in traces]
    t0 = time.time()
    solo = [run(args, p) for p in prompts]
    t1 = time.time()
    jobs = [(i, k) for k in range(args.copies) for i in range(len(prompts))]
    kv_peak, done = {}, threading.Event()

    def sample_kv():  # peak KV usage per engine while the batch runs: the same load on every server compared
        while not done.is_set():
            try:
                with urllib.request.urlopen(args.base_url + "/metrics", timeout=10) as r:
                    for line in r.read().decode().splitlines():
                        if line.startswith("vllm:kv_cache_usage_perc"):
                            label, _, val = line.rpartition(" ")
                            kv_peak[label] = max(kv_peak.get(label, 0.0), float(val))
            except Exception:  # noqa: BLE001 - metrics are a side reading
                pass
            done.wait(0.5)

    sampler = threading.Thread(target=sample_kv, daemon=True)
    sampler.start()
    with ThreadPoolExecutor(args.workers) as ex:
        batch = list(ex.map(lambda j: run(args, prompts[j[0]]), jobs))
    done.set()
    t2 = time.time()
    rows = []
    for i, p in enumerate(prompts):
        copies = [batch[n] for n, (pi, _) in enumerate(jobs) if pi == i]
        rows.append({"task": traces[i]["task"], "test_index": traces[i]["test_index"], "prompt_tokens": len(p),
                     "solo": solo[i], "copies": copies, "vs_solo": [compare(solo[i], c) for c in copies]})
    worst = min((v["same_prefix"] for r in rows for v in r["vs_solo"]), default=None)
    gap = max((v["max_gap"] or 0 for r in rows for v in r["vs_solo"]), default=None)
    summary = {"prompts": len(prompts), "copies": args.copies, "tokens": args.tokens, "solo_seconds": round(t1 - t0, 1),
               "batch_seconds": round(t2 - t1, 1), "worst_same_prefix": worst, "max_top1_gap": gap,
               "prompt_tokens": [len(p) for p in prompts], "kv_usage_peak": kv_peak}
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
