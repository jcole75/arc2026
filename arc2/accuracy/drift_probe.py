"""
Author: Claude Opus 5.5 (autoresearch-arena session)
Date: 12-October-2026
PURPOSE: The drift screen for lossy speed changes to the ARC-2 Qwen3.8-27B server, Son's method from
    arc3-speed (tools/live/kl_compare.py): the model's own recorded long thinking (gen_traces.py) is
    re-read teacher-forced by a server running one setting, and the log-probability it gives every
    recorded token, plus its own top choice there, is stored. Comparing two settings gives the mean
    |delta logprob| per token, the share of tokens moved by more than 0.5, top-1 agreement and the mean
    logprob of the recorded tokens, overall and by depth into the thinking (KV cache error can grow with
    context). The same setting scored twice with different batching gives the noise floor a lossy
    change is judged against.
      python3 -I drift_probe.py score OUT_DIR --traces RUN/traces --label fp8w-fp8kv [--lanes 2]
      python3 -I drift_probe.py compare OUT_DIR/fp8w-fp8kv OUT_DIR/int4w-fp8kv [--json FILE]
SRP/DRY check: Pass - scoring and comparison only; the server is serve_acc.sh, traces are gen_traces.py.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import os
import random
import time
import urllib.request
from pathlib import Path

DEPTHS = ((0, 20000), (20000, 40000), (40000, 60000), (60000, 80000), (80000, 10 ** 9))


def load_trace(path: Path) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def trace_ids(rec: dict) -> tuple[list[int], int]:
    ids = list(rec["prompt_ids"])
    for s in rec["segments"]:
        ids.extend(s["ids"])
    return ids, len(rec["prompt_ids"])


def score_one(base: str, model: str, ids: list[int], start: int) -> dict:
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 1,
            "skip_special_tokens": False}
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        resp = json.load(r)
    plp = resp["choices"][0].get("prompt_logprobs") or resp.get("prompt_logprobs")
    if plp is None or len(plp) != len(ids):
        raise RuntimeError(f"prompt_logprobs missing or wrong length ({None if plp is None else len(plp)} vs {len(ids)})")
    lp, top1 = [], []
    for i in range(start, len(ids)):
        d = plp[i] or {}
        own = d.get(str(ids[i]))
        lp.append(round(own["logprob"], 5) if own else None)
        best = min(d.items(), key=lambda kv: kv[1].get("rank", 10 ** 9))[0] if d else None
        top1.append(int(best) if best is not None else None)
    return {"start": start, "n": len(ids), "lp": lp, "top1": top1, "secs": round(time.time() - t0, 1)}


def cmd_score(a) -> None:
    out = Path(a.out) / a.label
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.traces).glob("*.json.gz"))
    random.Random(a.shuffle_seed).shuffle(files)
    meta = {"label": a.label, "base": a.base, "lanes": a.lanes, "started": time.time(), "note": a.note}
    try:
        with urllib.request.urlopen(a.base + "/v1/models", timeout=10) as r:
            meta["server_models"] = json.load(r)
    except Exception as e:
        meta["server_models"] = repr(e)
    json.dump(meta, open(out / "meta.json", "w"), indent=1)

    def job(f: Path):
        name = f.name.replace(".json.gz", "")
        dst = out / f"{name}.json.gz"
        if dst.exists():
            return name, "kept"
        rec = load_trace(f)
        if a.done_only and rec.get("status") != "done":
            return name, "not finished (skipped)"
        ids, start = trace_ids(rec)
        ids = ids[: a.max_ctx - 2]
        if len(ids) - start < a.min_tokens:
            return name, "short"
        res = score_one(a.base, a.model, ids, start)
        res.update(trace=name, status=rec.get("status"), task=rec.get("task"))
        tmp = dst.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as fh:
            json.dump(res, fh)
        os.replace(tmp, dst)
        return name, f"{res['n'] - start} tokens in {res['secs']} s"

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.lanes) as ex:
        for name, msg in ex.map(job, files):
            print(f"{time.strftime('%H:%M:%S', time.gmtime())}Z [{a.label}] {name}: {msg}", flush=True)
    print(f"[{a.label}] done in {(time.time() - t0) / 60:.1f} min", flush=True)


def load_scores(d: Path) -> dict:
    out = {}
    for f in d.glob("*.json.gz"):
        with gzip.open(f, "rt") as fh:
            r = json.load(fh)
        out[r["trace"]] = r
    return out


def compare(dir_a: Path, dir_b: Path) -> dict:
    a, b = load_scores(dir_a), load_scores(dir_b)
    tot = {"n": 0, "abs": 0.0, "big": 0, "agree": 0, "lp_a": 0.0, "lp_b": 0.0}
    by = {d: dict(tot) for d in DEPTHS}
    traces = 0
    for name in sorted(set(a) & set(b)):
        ra, rb = a[name], b[name]
        if ra["start"] != rb["start"]:
            continue
        traces += 1
        m = min(len(ra["lp"]), len(rb["lp"]))
        for j in range(m):
            x, y = ra["lp"][j], rb["lp"][j]
            if x is None or y is None:
                continue
            depth = ra["start"] + j
            agree = ra["top1"][j] == rb["top1"][j]
            for acc in (tot, next(by[d] for d in DEPTHS if d[0] <= depth < d[1])):
                acc["n"] += 1
                acc["abs"] += abs(x - y)
                acc["big"] += abs(x - y) > 0.5
                acc["agree"] += agree
                acc["lp_a"] += x
                acc["lp_b"] += y

    def summary(acc):
        n = max(acc["n"], 1)
        return {"tokens": acc["n"], "mean_abs_dlogprob": round(acc["abs"] / n, 4),
                "share_moved_gt_0.5": round(acc["big"] / n, 4), "top1_agree": round(acc["agree"] / n, 4),
                "mean_logprob_a": round(acc["lp_a"] / n, 4), "mean_logprob_b": round(acc["lp_b"] / n, 4)}

    return {"a": dir_a.name, "b": dir_b.name, "traces": traces, "all": summary(tot),
            "by_depth": {f"{lo // 1000}-{min(hi, 999999) // 1000}k": summary(acc) for (lo, hi), acc in by.items()
                         if acc["n"]}}


def cmd_compare(a) -> None:
    res = compare(Path(a.a), Path(a.b))
    s = res["all"]
    print(f"{res['a']} vs {res['b']}: {res['traces']} traces, {s['tokens']} response tokens")
    print(f"  mean |delta logprob| {s['mean_abs_dlogprob']:.4f} | moved > 0.5: {s['share_moved_gt_0.5']:.2%} | "
          f"top-1 agreement {s['top1_agree']:.2%} | mean logprob {s['mean_logprob_a']:.4f} vs {s['mean_logprob_b']:.4f}")
    for k, v in res["by_depth"].items():
        print(f"  depth {k:>8}: {v['tokens']:>8} tok | |delta| {v['mean_abs_dlogprob']:.4f} | moved {v['share_moved_gt_0.5']:.2%}"
              f" | top-1 {v['top1_agree']:.2%} | logprob {v['mean_logprob_a']:.4f} vs {v['mean_logprob_b']:.4f}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("score")
    s.add_argument("out")
    s.add_argument("--traces", required=True)
    s.add_argument("--label", required=True)
    s.add_argument("--base", default="http://127.0.0.1:8013")
    s.add_argument("--model", default="qwen3.8-27b")
    s.add_argument("--lanes", type=int, default=2)
    s.add_argument("--max-ctx", type=int, default=131072)
    s.add_argument("--min-tokens", type=int, default=2000)
    s.add_argument("--shuffle-seed", type=int, default=0)
    s.add_argument("--note", default="")
    s.add_argument("--include-partial", dest="done_only", action="store_false",
                   help="also score traces whose sample has not finished (default: finished ones only)")
    c = sp.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--json")
    a = ap.parse_args()
    cmd_score(a) if a.cmd == "score" else cmd_compare(a)


if __name__ == "__main__":
    main()
