#!/usr/bin/env python3
"""dots3 prune-ladder quality (10-26): teacher traces + teacher-forced log-probs, then the same log-probs from a pruned student.

gen    BASE MODEL CHALLENGES TEMPLATE TARGETS OUT.json [--n 10] [--max-tokens 16384]
       the teacher server samples one reply per ARC-2 training target (direct_arm's prompt, xhigh, server-default sampling = the
       checkpoint's generation_config) and stores prompt + completion token ids.
score  BASE MODEL SEQS.json OUT.json
       prompt_logprobs=1 on each full sequence (one request at a time): the log-prob of every actual completion token and the
       server's top-1 token there.
kl     TEACHER.json STUDENT.json
       d_nll = mean over completion tokens of (logp_T(x) - logp_S(x)) on the fixed sequences: equals KL(teacher || student) only if
       the sequences were sampled from the teacher; here (coordinator 10-26) they come from the fast keep96 int4 server, so it is the
       student's cross-entropy gap on one fixed text set, comparable across rungs; per-sequence bootstrap CI; top-1 agreement.
"""
import argparse
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def post(base, path, body, timeout=7200):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def gen(a):
    sys.path.insert(0, str(Path(a.template).resolve().parent))
    import direct_arm as da

    ch = json.loads(Path(a.challenges).read_text())
    tgt = json.loads(Path(a.targets).read_text())
    outs = [(t if isinstance(t, str) else t[0]).split(":")[0] for t in tgt][: a.n]
    template = Path(a.template).read_text()

    def one(t):
        r = post(a.base, "/v1/chat/completions", {"model": a.model, "messages": [{"role": "user", "content": da.build_prompt(template, ch[t], 0)}],
                                                   "max_tokens": a.max_tokens, "return_token_ids": True,
                                                   "chat_template_kwargs": {"reasoning_effort": "xhigh"}})
        c = r["choices"][0]
        return {"task": t, "prompt_ids": r["prompt_token_ids"], "ids": c["token_ids"], "finish": c.get("finish_reason")}

    t0 = time.time()
    with ThreadPoolExecutor(len(outs)) as ex:
        seqs = list(ex.map(one, outs))
    Path(a.out).write_text(json.dumps({"seqs": seqs, "seconds": round(time.time() - t0)}))
    print(json.dumps({"seqs": len(seqs), "tokens": sum(len(s["ids"]) for s in seqs), "seconds": round(time.time() - t0),
                      "finish": [s["finish"] for s in seqs]}))


def score(a):
    seqs = json.loads(Path(a.seqs).read_text())["seqs"]
    res = []
    t0 = time.time()
    for s in seqs:
        ids = s["prompt_ids"] + s["ids"]
        r = post(a.base, "/v1/completions", {"model": a.model, "prompt": ids, "max_tokens": 1, "prompt_logprobs": 1, "temperature": 0.0})
        pl = r["choices"][0]["prompt_logprobs"]
        P = len(s["prompt_ids"])
        lp, top = [], []
        for d, tid in zip(pl[P:], s["ids"]):
            e = d.get(str(tid)) or d.get(tid)
            lp.append(e["logprob"])
            best = max(d.items(), key=lambda kv: kv[1]["logprob"])
            top.append(int(best[0]))
        res.append({"task": s["task"], "lp": lp, "top1": top})
    Path(a.out).write_text(json.dumps({"scores": res, "seconds": round(time.time() - t0)}))
    print(json.dumps({"scored": len(res), "tokens": sum(len(x["lp"]) for x in res), "seconds": round(time.time() - t0)}))


def kl(a):
    T = {x["task"]: x for x in json.loads(Path(a.teacher).read_text())["scores"]}
    S = {x["task"]: x for x in json.loads(Path(a.student).read_text())["scores"]}
    per, n, agree, nll_t, nll_s = [], 0, 0, 0.0, 0.0
    for t in T:
        if t not in S:
            continue
        lt, ls = T[t]["lp"], S[t]["lp"]
        d = [x - y for x, y in zip(lt, ls)]
        per.append((sum(d), len(d)))
        n += len(d)
        agree += sum(x == y for x, y in zip(T[t]["top1"], S[t]["top1"]))
        nll_t -= sum(lt)
        nll_s -= sum(ls)
    mean = sum(s for s, _ in per) / n
    rng = random.Random(0)
    boot = sorted(sum(per[i][0] for i in idx) / sum(per[i][1] for i in idx)
                  for idx in ([rng.randrange(len(per)) for _ in per] for _ in range(2000)))
    out = {"d_nll": mean, "d_nll_ci95": [boot[50], boot[1949]], "top1_agree": agree / n, "tokens": n, "sequences": len(per),
           "nll_teacher": nll_t / n, "nll_student": nll_s / n}
    print(json.dumps(out))
    return out


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
g = sub.add_parser("gen")
for x in ("base", "model", "challenges", "template", "targets", "out"):
    g.add_argument(x)
g.add_argument("--n", type=int, default=10)
g.add_argument("--max-tokens", type=int, default=16384)
s = sub.add_parser("score")
for x in ("base", "model", "seqs", "out"):
    s.add_argument(x)
k = sub.add_parser("kl")
k.add_argument("teacher")
k.add_argument("student")
a = ap.parse_args()
{"gen": gen, "score": score, "kl": kl}[a.cmd](a)
