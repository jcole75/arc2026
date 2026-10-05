#!/usr/bin/env python3
"""Quality proxy for lossy serving changes (3090 speed study, 2026-10-04): teacher-forced NLL of real xhigh ARC
reasoning traces under the served model, via vLLM prompt_logprobs. Reports mean NLL per token over the reasoning
part (prompt tokens excluded) in context-depth buckets, so a change that only hurts late in long contexts (KV
quantization, dropped attention layers) shows up in the deep buckets.

usage: ppl_check.py --traces traces.jsonl --max-len 49152 --out ppl.jsonl --label NAME
"""
import argparse
import json
import math
import urllib.request

from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18090")
    ap.add_argument("--model", default="q27")
    ap.add_argument("--tokenizer", default="/home/jcole75/models/qwen38-27b-nvfp4-hf-snapshot-v2")
    ap.add_argument("--traces", required=True)
    ap.add_argument("--max-len", type=int, default=49152)
    ap.add_argument("--bucket", type=int, default=8192)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rows = []
    for tr in (json.loads(l) for l in open(a.traces) if l.strip()):
        p = tok(tr["prompt_text"], add_special_tokens=False)["input_ids"]
        r = tok(tr["reasoning"], add_special_tokens=False)["input_ids"]
        ids = (p + r)[: a.max_len]
        body = {"model": a.model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0}
        rq = urllib.request.Request(a.base_url + "/v1/completions", data=json.dumps(body).encode(),
                                    headers={"Content-Type": "application/json"})
        res = json.loads(urllib.request.urlopen(rq, timeout=7200).read())
        plp = res["choices"][0]["prompt_logprobs"]
        buckets = {}
        for pos in range(len(p), len(ids)):
            d = plp[pos]
            lp = d.get(str(ids[pos]), {}).get("logprob") if d else None
            if lp is None or math.isinf(lp):
                continue
            b = pos // a.bucket * a.bucket
            s = buckets.setdefault(b, [0.0, 0])
            s[0] -= lp; s[1] += 1
        tot = sum(v[0] for v in buckets.values()); n = sum(v[1] for v in buckets.values())
        row = {"label": a.label, "task": tr["task"], "tokens": n, "nll": round(tot / n, 5),
               "by_depth": {k: round(v[0] / v[1], 5) for k, v in sorted(buckets.items())}}
        rows.append(row); print(json.dumps(row), flush=True)
    with open(a.out, "a") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    n = sum(r["tokens"] for r in rows)
    print("MEAN_NLL", a.label, round(sum(r["nll"] * r["tokens"] for r in rows) / n, 5), "tokens", n)


if __name__ == "__main__":
    main()
