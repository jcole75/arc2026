#!/usr/bin/env python3
"""Sample thinking-mode attempts for a forge panel from an OpenAI-compatible vLLM server; score against solutions.

Prompt = the ARC Prize system prompt with JSON grids (same as the 27B direct runs). Answer = last JSON grid in the
content (falls back to the reasoning if the content has none). Records one JSON line per (task, sample):
  task, sample, prompt_tokens, completion_tokens, finish, reasoning, content, parsed, correct, wall_s
Resumable: finished (task, sample) pairs in --out are skipped.
usage: gen_client.py --challenges C --solutions S --out OUT.jsonl --base-url URL --model NAME
                     [--samples 2] [--max-tokens 16384] [--concurrency 64] [--seed 1] [--limit N]
"""
import argparse, json, os, re, sys, threading, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = open(os.path.join(HERE, "..", "arcprize_system_prompt.txt")).read()
GRID_RE = re.compile(r"\[\s*\[[\d,\s\[\]]*\]\s*\]")


def build_prompt(task):
    ex = "".join(f"--Example {k}-- \n\n INPUT: \n\n{json.dumps(p['input'])}\n\nOUTPUT: \n\n{json.dumps(p['output'])}\n\n"
                 for k, p in enumerate(task["train"]))
    return TEMPLATE.format(training_examples=ex, test_input=json.dumps(task["test"][0]["input"]))


def last_grid(text):
    out = None
    for m in GRID_RE.finditer(text or ""):
        try:
            g = json.loads(m.group(0))
        except ValueError:
            continue
        if g and all(isinstance(r, list) and r and all(isinstance(x, int) for x in r) for r in g) and len({len(r) for r in g}) == 1:
            out = g
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenges", required=True); ap.add_argument("--solutions", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--base-url", default="http://127.0.0.1:18100")
    ap.add_argument("--model", default="q36"); ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=16384); ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tasks", default=None, help="optional JSON list of task ids to run (in order)")
    ap.add_argument("--temperature", type=float, default=1.0)
    a = ap.parse_args()
    CH, SOL = json.load(open(a.challenges)), json.load(open(a.solutions))
    ids = json.load(open(a.tasks)) if a.tasks else sorted(CH)
    if a.limit:
        ids = ids[:a.limit]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line); done.add((r["task"], r["sample"]))
    jobs = [(t, s) for s in range(a.samples) for t in ids if (t, s) not in done]
    print(f"{len(jobs)} jobs ({len(done)} done)", flush=True)
    lock = threading.Lock(); fout = open(a.out, "a"); stats = {"n": 0, "ok": 0, "tok": 0}; T0 = time.time()

    def run(job):
        t, s = job
        body = {"model": a.model, "messages": [{"role": "user", "content": build_prompt(CH[t])}],
                "max_tokens": a.max_tokens, "temperature": a.temperature, "top_p": 0.95, "top_k": 20,
                "seed": a.seed * 100003 + s * 7919 + (zlib.crc32(t.encode()) & 0xffff)}
        t0 = time.time()
        for attempt in range(5):
            try:
                req = urllib.request.Request(a.base_url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                resp = json.load(urllib.request.urlopen(req, timeout=7200))
                break
            except Exception as e:  # noqa: BLE001 - retry transient server errors
                if attempt == 4:
                    print("FAIL", t, s, e, flush=True); return
                time.sleep(10 * (attempt + 1))
        ch = resp["choices"][0]; msg = ch["message"]
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        pred = last_grid(content) or last_grid(reasoning[-4000:])
        rec = {"task": t, "sample": s, "prompt_tokens": resp["usage"]["prompt_tokens"],
               "completion_tokens": resp["usage"]["completion_tokens"], "finish": ch.get("finish_reason"),
               "reasoning": reasoning, "content": content, "parsed": pred is not None,
               "correct": pred == SOL[t][0], "wall_s": round(time.time() - t0, 1)}
        with lock:
            fout.write(json.dumps(rec) + "\n"); fout.flush()
            stats["n"] += 1; stats["ok"] += rec["correct"]; stats["tok"] += rec["completion_tokens"]
            if stats["n"] % 25 == 0:
                el = time.time() - T0
                print(f"{stats['n']}/{len(jobs)} acc {stats['ok']/stats['n']:.3f} mean_tok {stats['tok']/stats['n']:.0f} "
                      f"{stats['tok']/el:.0f} tok/s {el/60:.1f} min", flush=True)

    with ThreadPoolExecutor(a.concurrency) as ex:
        list(ex.map(run, jobs))
    print(f"DONE n={stats['n']} acc={stats['ok']/max(1,stats['n']):.3f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
