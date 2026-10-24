#!/usr/bin/env python3
"""Late-branch second answers (Jack, 10-23): take an answered first attempt, drop the last --drop tokens of its
reasoning (where it commits and writes the grid), and let the model continue from there with a new seed. The prefix
is the first attempt's own prompt + reasoning, so on the server that ran the first pass the prefix cache makes it
cheap; the branch re-derives only the ending, giving a second candidate (slot 2) or an agreement signal (slot 1).

Input: a direct_arm.py --save-traces run dir (records.jsonl, submission.json, traces/<task>_<i>_a1.json.gz).
Output: <out>/records.jsonl, one line per branch: task, test_index, branch, first_grid, grid, same_as_first, finish,
kept_reasoning_tokens, dropped_tokens, new_tokens. Uses /tokenize, /detokenize and /v1/completions (vLLM).

  python branch_resume.py --run RUN --out OUT --base-url http://127.0.0.1:8043 --model fnx --max-model-len 98304 \
      [--drop 8192] [--branches 1] [--max-new 16384] [--concurrency 16]
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import direct_arm

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def post(base: str, path: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def answered_outputs(run: Path) -> list[tuple[dict, dict, list]]:
    """(record, trace, first grid) for every first attempt that stopped with a parsed grid."""
    sub = json.loads((run / "submission.json").read_text())
    last = {}
    for line in (run / "records.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("attempt", 1) == 1 and not r.get("second_guess") and not r.get("tail") \
                    and r.get("augment", "none") == "none":
                last[(r["task"], r["test_index"])] = r
    out = []
    for (t, i), r in sorted(last.items()):
        trace = run / "traces" / f"{t}_{i}_a1.json.gz"
        first = (sub.get(t) or [{}] * (i + 1))[i].get("attempt_1") if i < len(sub.get(t) or []) else None
        if r.get("finish") == "stop" and first not in (None, [[0]]) and trace.exists():
            with gzip.open(trace, "rt", encoding="utf-8") as fh:
                out.append((r, json.load(fh), first))
    return out


def branch(a, rec: dict, trace: dict, first, b: int) -> dict:
    t0 = time.time()
    kw = {"model": a.model}
    row = {"task": rec["task"], "test_index": rec["test_index"], "branch": b, "first_grid": first, "drop": a.drop}
    try:
        prompt = post(a.base_url, "/tokenize", {**kw, "messages": trace["messages"], "add_generation_prompt": True,
                                                "chat_template_kwargs": {"reasoning_effort": a.effort}}, 120)["tokens"]
        tail = post(a.base_url, "/detokenize", {**kw, "tokens": prompt[-8:]}, 60).get("prompt", "")
        text = trace.get("reasoning") or ""
        if THINK_OPEN not in tail:
            text = THINK_OPEN + "\n" + text
        reasoning = post(a.base_url, "/tokenize", {**kw, "prompt": text, "add_special_tokens": False}, 120)["tokens"]
        keep = len(reasoning) - a.drop
        if keep < a.min_keep:
            return {**row, "finish": "too_short", "grid": None, "kept_reasoning_tokens": len(reasoning),
                    "seconds": round(time.time() - t0, 1)}
        room = a.max_model_len - len(prompt) - keep - 64
        body = {**kw, "prompt": prompt + reasoning[:keep], "max_tokens": min(a.max_new, room),
                "skip_special_tokens": False, "seed": int(rec.get("seed") or 0) + 7000 + 101 * b}
        c = post(a.base_url, "/v1/completions", body, a.timeout)
    except Exception as exc:  # noqa: BLE001 - one failed branch must not stop the others
        return {**row, "finish": "error", "error": repr(exc)[:300], "grid": None, "seconds": round(time.time() - t0, 1)}
    out = c["choices"][0].get("text") or ""
    content = out.split(THINK_CLOSE, 1)[1] if THINK_CLOSE in out else ""
    grid = direct_arm.parse_grid(content.split("<|im_end|>", 1)[0])
    return {**row, "finish": c["choices"][0].get("finish_reason"), "grid": grid, "same_as_first": grid == first,
            "kept_reasoning_tokens": keep, "dropped_tokens": a.drop,
            "new_tokens": (c.get("usage") or {}).get("completion_tokens"), "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-model-len", type=int, required=True)
    ap.add_argument("--drop", type=int, default=8192, help="reasoning tokens removed from the end before branching")
    ap.add_argument("--min-keep", type=int, default=4096, help="skip outputs whose kept reasoning would be shorter")
    ap.add_argument("--branches", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=16384)
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=7200)
    ap.add_argument("--limit", type=int, default=0, help="first N answered outputs only (0 = all)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    todo = answered_outputs(a.run)
    if a.limit:
        todo = todo[:a.limit]
    jobs = [(r, tr, g, b) for r, tr, g in todo for b in range(a.branches)]
    print(f"{len(todo)} answered outputs, {len(jobs)} branches (drop {a.drop}, up to {a.max_new} new)", flush=True)
    with ThreadPoolExecutor(max(1, a.concurrency)) as pool, open(a.out / "records.jsonl", "a") as fh:
        for row in pool.map(lambda x: branch(a, *x), jobs):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"{row['task']}_{row['test_index']} b{row['branch']}: {row['finish']}, same {row.get('same_as_first')}",
                  flush=True)


if __name__ == "__main__":
    main()
