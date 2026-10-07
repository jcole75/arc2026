#!/usr/bin/env python3
"""Batch version of the single-item lab: run many (task, test input) items against the lab vLLM server with a given
prompt template / grid format / effort, concurrently, and save one record per item in the notebook's format
(json.gz with prompt, reasoning, content, stats) so notebooks/arc2_single_item_lab.ipynb history() can browse them.

usage: run_lab_batch.py --arm NAME --items items.json [--prompt kaggle] [--grid-format json] [--effort xhigh]
                        [--max-tokens 120000] [--concurrency 6] [--seed 20260910] [--extra-instruction TEXT]
items.json: [[task_id, test_index], ...]
"""
import argparse, gzip, json, re, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

DATA = "/home/jcole75/arc2026/data"; PROMPTS = Path("/home/jcole75/arc2026/notebooks/lab_prompts")
LOG = Path("/media/jcole75/8T/arc2026-runs/lab_single_item"); LETTERS = "abcdefghij"
CH, SOL = {}, {}
for split in ("evaluation", "training"):
    CH.update(json.load(open(f"{DATA}/arc-agi-2_{split}_challenges.json")))
    SOL.update(json.load(open(f"{DATA}/arc-agi-2_{split}_solutions.json")))


def fmt(g, st):
    if st == "json": return json.dumps(g)
    if st == "json_compact": return json.dumps(g, separators=(",", ":"))
    if st == "digits": return "\n".join("".join(map(str, r)) for r in g)
    if st == "letters": return "\n".join("".join(LETTERS[x] for x in r) for r in g)
    raise ValueError(st)


def build(task, i, tmpl, st, extra):
    ex = "".join(f"--Example {k}-- \n\n INPUT: \n\n{fmt(p['input'], st)}\n\nOUTPUT: \n\n{fmt(p['output'], st)}\n\n" for k, p in enumerate(task["train"]))
    p = tmpl.format(training_examples=ex, test_input=fmt(task["test"][i]["input"], st))
    return p.replace("Your response:", extra.strip() + "\n\nYour response:") if extra else p


GRID_RE = re.compile(r"\[\s*\[[\d,\s\[\]]*\]\s*\]")


def json_grids(t):
    out = []
    for m in GRID_RE.finditer(t or ""):
        try:
            g = json.loads(m.group(0))
        except ValueError:
            continue
        if g and all(isinstance(r, list) and r and all(isinstance(x, int) for x in r) for r in g) and len({len(r) for r in g}) == 1:
            out.append((m.start(), g))
    return out


def row_grids(t, alpha):
    out, cur, start, pos = [], [], 0, 0
    for line in (t or "").split("\n") + [""]:
        s = line.strip().strip("`").strip(); ok = bool(s) and all(c in alpha for c in s)
        if ok and (not cur or len(s) == len(cur[0])):
            if not cur: start = pos
            cur.append(s)
        else:
            if cur: out.append((start, [[alpha.index(c) for c in r] for r in cur]))
            cur, start = ([s], pos) if ok else ([], 0)
        pos += len(line) + 1
    return out


def grids(t, st):
    g = json_grids(t)
    if st == "digits": g += row_grids(t, "0123456789")
    if st == "letters": g += row_grids(t, LETTERS)
    return sorted(g, key=lambda x: x[0])


def parse(t, st):
    if st in ("digits", "letters"):
        r = row_grids(t, "0123456789" if st == "digits" else LETTERS)
        if r: return r[-1][1]
    j = json_grids(t)
    return j[-1][1] if j else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--items", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:18090"); ap.add_argument("--prompt", default="kaggle")
    ap.add_argument("--grid-format", default="json"); ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--max-tokens", type=int, default=120000); ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20260910); ap.add_argument("--extra-instruction", default="")
    a = ap.parse_args()
    tmpl = (PROMPTS / f"{a.prompt}.txt").read_text()
    model = requests.get(f"{a.base_url}/v1/models").json()["data"][0]["id"]
    items = json.load(open(a.items)); out = LOG / "batch" / a.arm; out.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def one(item):
        t, i = item[0], int(item[1])
        dst = out / f"{t}_{i}.json.gz"
        if dst.exists():
            return
        user = build(CH[t], i, tmpl, a.grid_format, a.extra_instruction)
        body = {"model": model, "messages": [{"role": "user", "content": user}], "max_tokens": a.max_tokens,
                "chat_template_kwargs": {"reasoning_effort": a.effort}, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                "seed": a.seed}
        t0 = time.time()
        try:
            r = requests.post(f"{a.base_url}/v1/chat/completions", json=body, timeout=36000).json()
            c = r["choices"][0]; R = c["message"].get("reasoning") or c["message"].get("reasoning_content") or ""
            C = c["message"].get("content") or ""; usage = r.get("usage") or {}; finish = c.get("finish_reason")
        except Exception as e:  # noqa: BLE001
            R, C, usage, finish = "", "", {}, f"error: {e!r}"[:200]
        pred = parse(C, a.grid_format); truth = SOL[t][i]
        hits = [p for p, g in grids(R, a.grid_format) if g == truth]
        rec = {"task": t, "test_index": i, "arm": a.arm, "kind": "batch", "finish": finish,
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
               "wall_s": round(time.time() - t0, 1), "parsed": pred is not None, "correct": pred == truth,
               "shape_ok": pred is not None and (len(pred), len(pred[0])) == (len(truth), len(truth[0])),
               "wrong_cells": (sum(x != y for pr, tr in zip(pred, truth) for x, y in zip(pr, tr))
                               if pred is not None and (len(pred), len(pred[0])) == (len(truth), len(truth[0])) else None),
               "truth_seen_in_reasoning": bool(hits), "grid_format": a.grid_format, "prompt_name": a.prompt,
               "effort": a.effort, "seed": a.seed, "max_tokens": a.max_tokens, "note": f"[{a.prompt}] batch {a.arm}",
               "time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "prompt": user, "reasoning": R, "content": C}
        with gzip.open(dst, "wt") as fh:
            json.dump(rec, fh)
        with lock:
            print(json.dumps({k: rec[k] for k in ("task", "test_index", "finish", "completion_tokens", "correct", "wall_s")}), flush=True)

    with ThreadPoolExecutor(a.concurrency) as ex:
        list(ex.map(one, items))
    print("ARM_DONE", a.arm, flush=True)


if __name__ == "__main__":
    main()
