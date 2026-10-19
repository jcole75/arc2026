#!/usr/bin/env python3
"""Decode-vs-prefill self-consistency with Kaggle sampling instead of greedy (greedy 27B decodes fall into
repetition loops by 16-24k on the 3090, which makes the post-eviction buckets trivially consistent).

Decode: /v1/completions from the trace's prompt, temp 1.0 / top_k 20 / top_p 0.95 / fixed seed, N tokens with
token ids + per-token logprobs (the server default logprobs_mode=raw_logprobs, i.e. the model's own distribution,
not the sampling-processed one). Prefill: teacher-force prompt + those ids with prompt_logprobs. For R-SWA servers set
ARC_RSWA_PREFIX_MAX = the prompt length (scripts/lab/patch_rswa_prefix_max.py) so the re-score masks as decode did.
usage: selfcheck_sampled.py --trace T.json.gz --out DIR --tag X [--tokens 40000]
       selfcheck_sampled.py --out DIR --compare X [Y ...]
"""
import argparse, gzip, json, os, statistics as st, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--trace"); ap.add_argument("--out", required=True); ap.add_argument("--tag")
ap.add_argument("--base-url", default="http://127.0.0.1:18090"); ap.add_argument("--model", default="q27")
ap.add_argument("--tokens", type=int, default=40000); ap.add_argument("--seed", type=int, default=20260910)
ap.add_argument("--compare", nargs="+")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

if a.compare:
    for t in a.compare:
        r = json.load(open(os.path.join(a.out, t + "_sampled.json")))
        dec, pre = r["decode_lp"], r["prefill_lp"]
        n = min(len(dec), len(pre))
        print(f"{t}: {n} generated tokens (finish {r['finish']}), decode vs prefill:")
        for lo, hi in ((0, 8192), (8192, 16384), (16384, 24576), (24576, 32768), (32768, 49152), (49152, 10**9)):
            pairs = [(x, y) for x, y in zip(dec[lo:min(hi, n)], pre[lo:min(hi, n)]) if x is not None and y is not None]
            if pairs:
                d = sorted(abs(x - y) for x, y in pairs)
                print(f"   gen {lo:6d}-{min(hi, n):6d}: mean|d| {st.mean(d):.4f}  p99 {d[int(.99 * (len(d) - 1))]:.4f}  "
                      f">0.5: {sum(x > 0.5 for x in d)}  sum decode {sum(x for x, _ in pairs):.1f} vs prefill "
                      f"{sum(y for _, y in pairs):.1f}")
    raise SystemExit


def post(path, body):
    req = urllib.request.Request(a.base_url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        return json.loads(r.read())


msgs = json.load(gzip.open(a.trace, "rt"))["messages"]
p_ids = post("/tokenize", {"model": a.model, "messages": msgs, "add_generation_prompt": True,
                           "chat_template_kwargs": {"reasoning_effort": "xhigh"}})["tokens"]
out = post("/v1/completions", {"model": a.model, "prompt": p_ids, "max_tokens": a.tokens, "temperature": 1.0,
                               "top_k": 20, "top_p": 0.95, "seed": a.seed, "logprobs": 0,
                               "return_tokens_as_token_ids": True})
c = out["choices"][0]; L = c.get("logprobs") or {}
gen = [int(x.split(":", 1)[1]) for x in L.get("tokens") or []]
dec = L.get("token_logprobs") or []
out2 = post("/v1/completions", {"model": a.model, "prompt": p_ids + gen, "max_tokens": 1, "temperature": 0,
                                "prompt_logprobs": 1})
pl = out2["choices"][0].get("prompt_logprobs") or []
pre = []
for tok, ent in zip(p_ids + gen, pl):
    e = (ent or {}).get(str(tok)) if ent else None
    pre.append(e["logprob"] if e else None)
json.dump({"tag": a.tag, "finish": c.get("finish_reason"), "n_prompt": len(p_ids), "gen": gen, "decode_lp": dec,
           "prefill_lp": pre[len(p_ids):]}, open(os.path.join(a.out, a.tag + "_sampled.json"), "w"))
print(a.tag, "sampled selfcheck", len(gen), "tokens", c.get("finish_reason"), "prompt", len(p_ids))
