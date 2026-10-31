"""RL pool screen on the GH200 (2026-10-30, Jack: "start screening now on the gh200"): sample outputs from the RL server stack (keep192 +
merged_stepK overlay, served as the RL rollouts are) with the RL prompt template and parser (direct_arm), append one record per sample
to records.jsonl (resumable: outputs already complete are skipped), then summarise into base_rates entries the weighted sampler reads.

  python3 screen_client.py sample --challenges C.json --solutions S1.json [S2.json ...] --targets T.json --out records.jsonl \
      --n 2 --max-tokens 16384 --temperature 0.6 --top-p 1.0 --concurrency 64
  python3 screen_client.py summarize --records r.jsonl [r2.jsonl] --out base_rates_x.json --survivors survivors.json --max-tokens 65536
"""
import argparse
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sample(a):
    sys.path.insert(0, str(a.direct_arm.parent))
    import direct_arm as da  # noqa: PLC0415

    CH = json.loads(a.challenges.read_text())
    SOL = {}
    for p in a.solutions:
        SOL.update(json.loads(p.read_text()))
    targets = [tuple(t) for t in json.loads(a.targets.read_text())]
    template = a.template.read_text()
    bad = set()
    for p in a.exclude:   # eval / holdout ids must never be screened as training material
        x = json.loads(p.read_text())
        bad |= set(x["task_ids"] if isinstance(x, dict) and "task_ids" in x else x)
    clash = sorted({t for t, _ in targets if t in bad})
    if clash:
        raise SystemExit(f"refusing: {len(clash)} targets are eval/holdout tasks, e.g. {clash[:3]}")
    done = {}
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            r = json.loads(line)
            done[(r["task"], r["test"])] = done.get((r["task"], r["test"]), 0) + 1
    todo = [o for o in targets for _ in range(a.n - done.get(o, 0))]   # one request per sample: exact per-sample token counts
    print(f"{len(targets)} targets, {len(todo)} samples to draw (n={a.n}, max_tokens={a.max_tokens})", flush=True)
    lock = threading.Lock()
    fh = a.out.open("a")
    t0, n_done, toks = time.time(), [0], [0]

    def one(o):
        t, i = o
        body = {"model": "fnx", "messages": [{"role": "user", "content": da.build_prompt(template, CH[t], i)}], "max_tokens": a.max_tokens,
                "temperature": a.temperature, "top_p": a.top_p, "n": 1}
        for k in range(3):
            try:
                req = urllib.request.Request(a.server + "/v1/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=a.timeout) as r:
                    res = json.loads(r.read().decode())
                break
            except Exception as e:  # noqa: BLE001
                print("retry", o, e, flush=True)
                time.sleep(15)
        else:
            return
        recs = []
        for c in res["choices"]:
            content = c["message"].get("content") or ""
            fin = c.get("finish_reason")
            grid = da.parse_grid(content) if fin == "stop" else None
            recs.append({"task": t, "test": i, "finish": fin, "has_grid": grid is not None, "correct": grid is not None and grid == SOL[t][i],
                         "grid": grid, "tokens": None})
        ct = res.get("usage", {}).get("completion_tokens", 0)
        recs[0]["tokens"] = ct
        with lock:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            n_done[0] += 1
            toks[0] += ct
            if n_done[0] % 25 == 0:
                el = time.time() - t0
                print(f"{n_done[0]}/{len(todo)} samples, {toks[0] / el:.0f} tok/s, eta {el / n_done[0] * (len(todo) - n_done[0]) / 3600:.1f} h",
                      flush=True)

    with ThreadPoolExecutor(a.concurrency) as ex:
        list(ex.map(one, todo))
    print("sample done", flush=True)


def summarize(a):
    by = {}
    for p in a.records:
        for line in p.read_text().splitlines():
            r = json.loads(line)
            by.setdefault(f"{r['task']}:{r['test']}", []).append(r)
    base, surv = {}, []
    for o, rs in by.items():
        n = len(rs)
        p = sum(r["correct"] for r in rs) / n
        cap = sum(r["finish"] == "length" for r in rs) / n
        nogrid = sum(r["finish"] == "stop" and not r["has_grid"] for r in rs) / n
        ent = {"n": n, "p": p, "cap": cap, "mean_len": round(sum(r["tokens"] for r in rs) / n), "level": "output", "nogrid": nogrid}
        if 0 < p < 1:
            base[o] = ent
        if a.survivors and sum(r["correct"] for r in rs) < n:   # stage 1 -> 2: everything not solved every time
            t, _, i = o.rpartition(":")
            surv.append([t, int(i)])
    a.out.write_text(json.dumps(base, indent=0) + "\n")
    if a.survivors:
        a.survivors.write_text(json.dumps(surv) + "\n")
    solved_all = sum(1 for rs in by.values() if all(r["correct"] for r in rs))
    print(json.dumps({"outputs": len(by), "mixed_0<p<1": len(base), "solved_every_time": solved_all,
                      "never_solved": sum(1 for rs in by.values() if not any(r["correct"] for r in rs)),
                      "survivors": len(surv) if a.survivors else None}))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--challenges", type=Path, required=True)
    s.add_argument("--solutions", type=Path, nargs="+", required=True)
    s.add_argument("--targets", type=Path, required=True)
    s.add_argument("--exclude", type=Path, nargs="*", default=[], help="eval challenges / holdout files whose task ids must not be screened")
    s.add_argument("--template", type=Path, required=True)
    s.add_argument("--direct-arm", type=Path, required=True)
    s.add_argument("--server", default="http://127.0.0.1:18100")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--n", type=int, default=2)
    s.add_argument("--max-tokens", type=int, default=16384)
    s.add_argument("--temperature", type=float, default=0.6)
    s.add_argument("--top-p", type=float, default=1.0)
    s.add_argument("--concurrency", type=int, default=64, help="requests in flight (= samples, n=1 each)")
    s.add_argument("--timeout", type=int, default=14400)
    m = sub.add_parser("summarize")
    m.add_argument("--records", type=Path, nargs="+", required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--survivors", type=Path, default=None)
    a = p.parse_args()
    sample(a) if a.cmd == "sample" else summarize(a)


if __name__ == "__main__":
    main()
