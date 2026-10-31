#!/usr/bin/env python3
"""Rollout sizing sweep (Lattice 31-Oct, Jack: measure inference sizing on the real GPU before the lease; never guess lanes).

Keeps L lanes busy on one RL server (L/n requests of n samples, the fn_rl request shape: real pool prompts, max_tokens 65536,
T 1.0, top_p 0.95, top_k 20, effort xhigh) for --window seconds per level. It samples vLLM's /metrics every 15 s and reports the
generation tok/s, KV use, running and waiting counts and preemptions over the second half of the window (after the ramp). At the
end of each level it closes every connection, which aborts the requests in vLLM. The server must be started with
--max-num-seqs >= the largest level.

  python3 lane_sweep.py --server http://127.0.0.1:18100 --challenges C.json --pool pool.json --template T.txt \
      --direct-arm direct_arm.py --levels 64 128 192 256 320 --window 480 --out sweep.json
"""
import argparse
import http.client
import importlib.util
import json
import random
import re
import threading
import time
from urllib.parse import urlparse


def metrics(host, port):
    c = http.client.HTTPConnection(host, port, timeout=30)
    c.request("GET", "/metrics")
    txt = c.getresponse().read().decode()
    c.close()
    out = {}
    for name in ("vllm:generation_tokens_total", "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc",
                 "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:num_preemptions_total"):
        v = [float(m.group(1)) for m in re.finditer(re.escape(name) + r"(?:\{[^}]*\})? ([0-9.eE+-]+)", txt)]
        if v:
            out[name.split(":")[1]] = sum(v)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="http://127.0.0.1:18100")
    p.add_argument("--challenges", required=True)
    p.add_argument("--pool", required=True, help="fn_rl --outputs file: list of 'task:test_index' or task ids")
    p.add_argument("--template", required=True)
    p.add_argument("--direct-arm", required=True)
    p.add_argument("--levels", type=int, nargs="+", default=[64, 128, 192, 256, 320])
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--window", type=int, default=480)
    p.add_argument("--max-tokens", type=int, default=65536)
    p.add_argument("--out", default="lane_sweep.json")
    a = p.parse_args()
    u = urlparse(a.server)
    spec = importlib.util.spec_from_file_location("direct_arm", a.direct_arm)
    da = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(da)
    ch = json.load(open(a.challenges))
    tpl = open(a.template).read()
    pool = []
    raw = json.load(open(a.pool))
    for o in (raw.get("outputs", []) if isinstance(raw, dict) else raw):   # fn_rl pool.json: {"outputs": ["task:i", ...], ...}
        t, _, i = str(o).partition(":")
        if t in ch:
            pool.append((t, int(i or 0)))
    assert pool, f"no pool outputs found in {a.pool} that are in {a.challenges}"
    rng = random.Random(20261031)
    res = []
    for L in a.levels:
        stop, conns, lock = threading.Event(), [], threading.Lock()

        def worker():
            while not stop.is_set():
                t, i = rng.choice(pool)
                body = {"model": "fnx", "messages": [{"role": "user", "content": da.build_prompt(tpl, ch[t], i)}],
                        "max_tokens": a.max_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "n": a.n,
                        "chat_template_kwargs": {"reasoning_effort": "xhigh"}}
                c = http.client.HTTPConnection(u.hostname, u.port, timeout=7200)
                with lock:
                    conns.append(c)
                try:
                    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
                    c.getresponse().read()
                except Exception:  # noqa: BLE001  closed at the end of the level
                    pass
                finally:
                    c.close()

        th = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, L // a.n))]
        [t.start() for t in th]
        t0, samples = time.time(), []
        while time.time() - t0 < a.window:
            time.sleep(15)
            m = metrics(u.hostname, u.port)
            m["t"] = round(time.time() - t0)
            samples.append(m)
            print(json.dumps({"lanes": L, **m}), flush=True)
        stop.set()
        with lock:
            for c in conns:
                try:
                    c.sock and c.sock.close()
                except Exception:  # noqa: BLE001
                    pass
        half = [s for s in samples if s["t"] >= a.window / 2]
        dt = half[-1]["t"] - half[0]["t"]
        kv = [s.get("kv_cache_usage_perc", s.get("gpu_cache_usage_perc", 0)) for s in half]
        row = {"lanes": L, "gen_tok_s": round((half[-1]["generation_tokens_total"] - half[0]["generation_tokens_total"]) / max(dt, 1)),
               "kv_mean": round(sum(kv) / len(kv), 3), "kv_max": round(max(kv), 3),
               "running_mean": round(sum(s.get("num_requests_running", 0) for s in half) / len(half), 1),
               "waiting_max": max(s.get("num_requests_waiting", 0) for s in half),
               "preemptions": half[-1].get("num_preemptions_total", 0) - samples[0].get("num_preemptions_total", 0)}
        res.append(row)
        print("LEVEL", json.dumps(row), flush=True)
        json.dump({"levels": res, "args": vars(a)}, open(a.out, "w"), indent=1)
        time.sleep(30)   # let the aborted requests drain
    print("SWEEP", json.dumps(res))


if __name__ == "__main__":
    main()
