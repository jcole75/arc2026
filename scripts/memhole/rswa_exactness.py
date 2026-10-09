#!/usr/bin/env python3
"""R-SWA exactness check against one served model (lab suggestion, 2026-10-09).

Two probes on a fixed text (one saved trace: its prompt + the first N tokens of its reasoning):
  prefill: /v1/completions with prompt_logprobs=1, max_tokens=1 -> per-position logprob of the actual token
  greedy:  temperature 0, 4096 new tokens from the trace's prompt, twice -> token sequence + sampled logprobs
Run once per server config with --tag; then --compare TAG_A TAG_B ... prints the differences.
usage: rswa_exactness.py --trace T.json.gz --out DIR --tag A [--prefill-tokens 30000]
       rswa_exactness.py --out DIR --compare A B C
"""
import argparse, gzip, json, os, statistics as st, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--trace"); ap.add_argument("--out", required=True); ap.add_argument("--tag")
ap.add_argument("--base-url", default="http://127.0.0.1:18081"); ap.add_argument("--model", default="qwen38-nvfp4")
ap.add_argument("--prefill-tokens", type=int, default=30000); ap.add_argument("--greedy-tokens", type=int, default=4096)
ap.add_argument("--compare", nargs="+")
ap.add_argument("--selfcheck-tokens", type=int, default=0,
                help="decode/prefill self-consistency past the eviction point: greedy N tokens (token ids + logprobs), then "
                     "teacher-force prompt+those ids with prompt_logprobs and compare per position")
ap.add_argument("--selfcheck-compare", nargs="+")
ap.add_argument("--fillers", type=int, default=0,
                help="selfcheck under load: start N filler chat requests (other traces' prompts, xhigh, model sampling) and "
                     "wait --filler-ramp seconds before the probe, so evicted blocks get reused and batches mix")
ap.add_argument("--filler-ramp", type=int, default=150)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def post(path, body):
    req = urllib.request.Request(a.base_url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        return json.loads(r.read())


if a.selfcheck_compare:
    for t in a.selfcheck_compare:
        r = json.load(open(os.path.join(a.out, t + "_self.json")))
        dec, pre = r["decode_lp"], r["prefill_lp"]
        n = min(len(dec), len(pre))
        print(f"{t}: {n} generated tokens, finish {r.get('finish')}, first-run decode vs prefill:")
        for lo, hi in ((0, 8192), (8192, 16384), (16384, 24576), (24576, 32768), (32768, 49152), (49152, 10**9)):
            d = [abs(x - y) for x, y in zip(dec[lo:min(hi, n)], pre[lo:min(hi, n)]) if x is not None and y is not None]
            if d:
                print(f"   gen tokens {lo:6d}-{min(hi, n):6d}: mean|d| {st.mean(d):.4f}  p99 {sorted(d)[int(.99 * (len(d) - 1))]:.4f}  "
                      f">0.5: {sum(x > 0.5 for x in d)}  sum decode {sum(dec[lo:min(hi, n)]):.1f} vs prefill {sum(pre[lo:min(hi, n)]):.1f}")
    raise SystemExit

if a.compare:
    R = {t: json.load(open(os.path.join(a.out, t + ".json"))) for t in a.compare}
    ref = a.compare[0]
    for t in a.compare:
        g = R[t].get("greedy", [])
        if len(g) == 2:
            s1, s2 = g[0]["tokens"], g[1]["tokens"]
            d = next((i for i, (x, y) in enumerate(zip(s1, s2)) if x != y), min(len(s1), len(s2)))
            print(f"{t}: greedy run1 vs run2 first divergence at token {d} of {min(len(s1), len(s2))}")
    for t in a.compare[1:]:
        pa, pb = R[ref].get("prefill"), R[t].get("prefill")
        if pa and pb and "lp" in pa and "lp" in pb:
            n = min(len(pa["lp"]), len(pb["lp"])); P = pa["n_prompt"]
            diffs = [abs(x - y) for x, y in zip(pa["lp"][:n], pb["lp"][:n]) if x is not None and y is not None]
            gen = [abs(x - y) for x, y in zip(pa["lp"][P:n], pb["lp"][P:n]) if x is not None and y is not None]
            q = lambda v, f: sorted(v)[int(f * (len(v) - 1))] if v else float("nan")
            print(f"{ref} vs {t} prefill: n={n} mean|d|={st.mean(diffs):.4f} p99={q(diffs, .99):.4f} max={max(diffs):.3f} "
                  f">0.05: {sum(x > 0.05 for x in diffs)} | reasoning part mean|d|={st.mean(gen):.4f} "
                  f"(sum lp {sum(pa['lp'][P:n]):.1f} vs {sum(pb['lp'][P:n]):.1f})")
        else:
            print(f"{ref} vs {t} prefill: unavailable ({(pa or {}).get('error', '')[:120]} | {(pb or {}).get('error', '')[:120]})")
        ga, gb = R[ref].get("greedy", []), R[t].get("greedy", [])
        if ga and gb:
            s1, s2 = ga[0]["tokens"], gb[0]["tokens"]
            d = next((i for i, (x, y) in enumerate(zip(s1, s2)) if x != y), min(len(s1), len(s2)))
            m = min(d, len(ga[0]["lp"]), len(gb[0]["lp"]))
            dl = [abs(x - y) for x, y in zip(ga[0]["lp"][:m], gb[0]["lp"][:m])]
            print(f"{ref} vs {t} greedy: first divergence at token {d}; mean|dlogprob| before it {st.mean(dl) if dl else float('nan'):.4f}")
    raise SystemExit

d = json.load(gzip.open(a.trace, "rt"))
msgs = d["messages"]
res = {"tag": a.tag, "trace": a.trace}
# prompt ids with the generation prompt, then the trace's reasoning text
p_ids = post("/tokenize", {"model": a.model, "messages": msgs, "add_generation_prompt": True,
                           "chat_template_kwargs": {"reasoning_effort": "xhigh"}})["tokens"]
if a.selfcheck_tokens and a.fillers:
    import glob, threading
    others = [p for p in sorted(glob.glob(os.path.join(os.path.dirname(a.trace), "*_a1.json.gz"))) if p != a.trace][:a.fillers]

    def filler(p):
        try:
            m = json.load(gzip.open(p, "rt"))["messages"]
            post("/v1/chat/completions", {"model": a.model, "messages": m, "max_tokens": 60000,
                                          "chat_template_kwargs": {"reasoning_effort": "xhigh"}})
        except Exception:  # noqa: BLE001
            pass
    for p in others:
        threading.Thread(target=filler, args=(p,), daemon=True).start()
    import time
    time.sleep(a.filler_ramp)
if a.selfcheck_tokens:
    out = post("/v1/completions", {"model": a.model, "prompt": p_ids, "max_tokens": a.selfcheck_tokens, "temperature": 0,
                                   "logprobs": 0, "return_tokens_as_token_ids": True, "ignore_eos": False})
    c = out["choices"][0]; L = c.get("logprobs") or {}
    gen = [int(x.split(":", 1)[1]) for x in L.get("tokens") or []]
    dec = L.get("token_logprobs") or []
    out2 = post("/v1/completions", {"model": a.model, "prompt": p_ids + gen, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1})
    pl = out2["choices"][0].get("prompt_logprobs") or []
    pre = []
    for tok, ent in zip(p_ids + gen, pl):
        e = (ent or {}).get(str(tok)) if ent else None
        pre.append(e["logprob"] if e else None)
    json.dump({"tag": a.tag, "finish": c.get("finish_reason"), "n_prompt": len(p_ids), "decode_lp": dec,
               "prefill_lp": pre[len(p_ids):]}, open(os.path.join(a.out, a.tag + "_self.json"), "w"))
    print(a.tag, "selfcheck", len(gen), "tokens", c.get("finish_reason"))
    raise SystemExit
r_ids = post("/tokenize", {"model": a.model, "prompt": d["reasoning"], "add_special_tokens": False})["tokens"]
ids = (p_ids + r_ids)[:len(p_ids) + a.prefill_tokens]
res["prefill"] = {"n_prompt": len(p_ids), "n": len(ids)}
try:
    out = post("/v1/completions", {"model": a.model, "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1})
    pl = out["choices"][0].get("prompt_logprobs") or []
    lp = []
    for tok, ent in zip(ids, pl):
        if not ent:
            lp.append(None); continue
        e = ent.get(str(tok)) or ent.get(tok)
        lp.append(e["logprob"] if e else None)
    res["prefill"]["lp"] = lp
except Exception as e:  # noqa: BLE001
    res["prefill"]["error"] = repr(e)[:500]
res["greedy"] = []
for k in range(2):
    try:
        out = post("/v1/completions", {"model": a.model, "prompt": p_ids, "max_tokens": a.greedy_tokens, "temperature": 0,
                                       "logprobs": 0, "seed": 0})
        c = out["choices"][0]; L = c.get("logprobs") or {}
        res["greedy"].append({"tokens": L.get("tokens") or list(c.get("text", "")), "lp": L.get("token_logprobs") or [],
                              "finish": c.get("finish_reason")})
    except Exception as e:  # noqa: BLE001
        res["greedy"].append({"tokens": [], "lp": [], "error": repr(e)[:500]})
json.dump(res, open(os.path.join(a.out, a.tag + ".json"), "w"))
print(a.tag, "prefill", res["prefill"].get("n"), "error" if "error" in res["prefill"] else "ok",
      "| greedy", [len(g["tokens"]) for g in res["greedy"]], [g.get("error", "")[:80] for g in res["greedy"]])
