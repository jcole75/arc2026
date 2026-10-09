#!/usr/bin/env python3
"""Teacher-forced logprob A/B between two vLLM servers: score the same fixed token sequence on both and compare the
per-token logprobs. Used to check that the R-SWA kernel path is numerically equal to full attention when the window covers
everything (any systematic difference = kernel/numerics bug, not the memory hole).

The sequence is the rendered chat prompt + the reasoning of a saved lab/batch run (truncated to --max-tokens). Each server
must serve the same weights (model name from /v1/models).

usage: logprob_ab.py --a http://127.0.0.1:18081 --b http://127.0.0.1:18082 --record run.json.gz [--max-tokens 20000]
       [--tokenizer DIR]
"""
import argparse, gzip, json, statistics as st

import requests


def score(url, ids):
    model = requests.get(f"{url}/v1/models", timeout=30).json()["data"][0]["id"]
    r = requests.post(f"{url}/v1/completions", json={"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0,
                                                     "prompt_logprobs": 0}, timeout=3600).json()
    pl = r["choices"][0].get("prompt_logprobs") or r.get("prompt_logprobs")
    out = []
    for i, d in enumerate(pl):
        if d is None:
            out.append(None); continue
        tok = str(ids[i]); e = d.get(tok) or next(iter(d.values()))
        out.append(e["logprob"] if isinstance(e, dict) else float(e))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--record", required=True)
    ap.add_argument("--max-tokens", type=int, default=20000)
    ap.add_argument("--tokenizer", default="/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rec = json.load(gzip.open(a.record, "rt")) if a.record.endswith(".gz") else json.load(open(a.record))
    prefix = tok.apply_chat_template([{"role": "user", "content": rec["prompt"]}], tokenize=False, add_generation_prompt=True,
                                     reasoning_effort=rec.get("effort", "xhigh"))
    ids = tok(prefix + rec["reasoning"], add_special_tokens=False)["input_ids"][:a.max_tokens]
    n_prompt = len(tok(prefix, add_special_tokens=False)["input_ids"])
    la, lb = score(a.a, ids), score(a.b, ids)
    pairs = [(x, y, i) for i, (x, y) in enumerate(zip(la, lb)) if x is not None and y is not None]
    d = [abs(x - y) for x, y, _ in pairs]
    gen = [abs(x - y) for x, y, i in pairs if i >= n_prompt]
    print(json.dumps({"tokens": len(ids), "prompt_tokens": n_prompt,
                      "mean_abs_diff": round(st.mean(d), 6), "max_abs_diff": round(max(d), 4),
                      "mean_abs_diff_generated": round(st.mean(gen), 6) if gen else None,
                      "share_diff_gt_0.05": round(sum(x > 0.05 for x in d) / len(d), 4),
                      "sum_logprob_a": round(sum(x for x, _, _ in pairs), 2), "sum_logprob_b": round(sum(y for _, y, _ in pairs), 2),
                      "first_divergence_gt_0.1": next((i for x, y, i in pairs if abs(x - y) > 0.1), None)}, indent=1))


if __name__ == "__main__":
    main()
