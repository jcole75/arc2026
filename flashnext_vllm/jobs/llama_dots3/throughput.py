#!/usr/bin/env python3
"""Aggregate decode throughput of an OpenAI-compatible server: N concurrent ARC prompts (the N longest eval prompts,
~4-6k tokens), each generating --gen tokens with ignore_eos; reports total generated tokens / wall time."""
import argparse, json, sys, threading, time, urllib.request
sys.path.insert(0, "/kaggle/input/job")
import direct_arm as da
ap = argparse.ArgumentParser(); ap.add_argument("--base"); ap.add_argument("--challenges"); ap.add_argument("--n", type=int)
ap.add_argument("--gen", type=int); ap.add_argument("--out"); a = ap.parse_args()
ch = json.load(open(a.challenges)); tpl = open("/kaggle/input/job/arcprize_system_prompt.txt").read()
prompts = [p for _, p in sorted(((len(p), p) for p in (da.build_prompt(tpl, ch[t], 0) for t in ch)), reverse=True)[:a.n]]
res = []
def one(p):
    body = {"model": "dots3", "messages": [{"role": "user", "content": p}], "max_tokens": a.gen, "temperature": 1.0,
            "ignore_eos": True}
    t = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(),
                                          {"Content-Type": "application/json"}), timeout=7200).read())
    res.append({"prompt_tokens": r["usage"]["prompt_tokens"], "completion_tokens": r["usage"]["completion_tokens"],
                "seconds": round(time.time() - t, 1), "timings": r.get("timings")})
t0 = time.time(); th = [threading.Thread(target=one, args=(p,)) for p in prompts]
[x.start() for x in th]; [x.join() for x in th]; wall = time.time() - t0
out = {"n": len(res), "wall_s": round(wall, 1), "gen_tokens": sum(r["completion_tokens"] for r in res),
       "agg_tok_s": round(sum(r["completion_tokens"] for r in res) / wall, 1),
       "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in res) / max(1, len(res))),
       "per_req_decode_tok_s": [round((r["timings"] or {}).get("predicted_per_second", 0), 1) for r in res]}
json.dump(out, open(a.out, "w")); print(json.dumps(out))
