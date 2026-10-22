#!/usr/bin/env python3
"""The continue-capped pass: resume requests that hit the token cap from their partial reasoning, instead of
dropping them (no answer) or forcing an early answer (budget forcing lost 10/50 vs 24/50 on the GH200, 10-05).

A first pass at the 64k cap reaches every puzzle; this pass then gives only the capped ones more room. Each capped
output is resumed where it stopped: its own chat prompt (the server's chat template via /tokenize) followed by the
reasoning it already produced, sent to /v1/completions, so the model keeps thinking and then answers. Budget: up to
--total-tokens of generated tokens per output counted from the start of the original request (default 100,000: about
35k more after a 65,536 cap), never past --max-model-len. On the server that ran the first pass, prefix caching (with
--prefix-cache-retention-interval for hybrid models) makes the resume re-read almost nothing; on a fresh server it
re-prefills the prompt plus the reasoning once.

Input: a direct_arm.py --save-traces run dir (records.jsonl, traces/<task>_<i>_a1.json.gz). Output: <out>/records.jsonl,
one line per resumed output (direct_arm's fields plus continued_tokens and first_pass_tokens) and <out>/traces/.
Answers are parsed with direct_arm.py's own parse_grid (this file sits next to it). stdlib only.

  python continue_capped.py --run OUT/client --out OUT/continued --base-url http://127.0.0.1:8043 --model fnx \
      --max-model-len 131072 [--total-tokens 100000] [--concurrency 16]
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:  # parse_grid: the same answer rule as the first pass (the 27B box ships Jack's current client under this name)
    import direct_arm_jack as direct_arm
except ImportError:
    import direct_arm

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def post(base: str, path: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def capped_outputs(run: Path) -> list[tuple[dict, dict]]:
    """(record, trace) for every first-attempt output whose last record hit the cap without an answer."""
    last = {}
    for line in (run / "records.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("attempt", 1) == 1 and not r.get("second_guess") and r.get("augment", "none") == "none":
                last[(r["task"], r["test_index"])] = r
    out = []
    for (t, i), r in sorted(last.items()):
        trace = run / "traces" / f"{t}_{i}_a1.json.gz"
        if r.get("finish") == "length" and not r.get("grid") and trace.exists():
            with gzip.open(trace, "rt", encoding="utf-8") as fh:
                out.append((r, json.load(fh)))
    return out


def resume(a, rec: dict, trace: dict) -> dict:
    t0 = time.time()
    base, kw = a.base_url, {"model": a.model}
    prompt = post(base, "/tokenize", {**kw, "messages": trace["messages"], "add_generation_prompt": True,
                                      "chat_template_kwargs": {"reasoning_effort": a.effort}}, 120)["tokens"]
    # Qwen's templates open the think block in the generation prompt; if this one doesn't, the model wrote <think>
    # itself and the reasoning parser removed it, so put it back before the reasoning.
    tail = post(base, "/detokenize", {**kw, "tokens": prompt[-8:]}, 60).get("prompt", "")
    text = trace.get("reasoning") or ""
    if THINK_OPEN not in tail:
        text = THINK_OPEN + "\n" + text
    reasoning = post(base, "/tokenize", {**kw, "prompt": text, "add_special_tokens": False}, 120)["tokens"]
    first = (rec.get("usage") or {}).get("completion_tokens") or len(reasoning)
    room = a.max_model_len - len(prompt) - len(reasoning) - 64
    extra = min(a.total_tokens - first, room)
    row = {"task": rec["task"], "test_index": rec["test_index"], "attempt": 1, "continued": True,
           "first_pass_tokens": first, "prompt_tokens": len(prompt) + len(reasoning), "seed": rec.get("seed")}
    if extra < 1024:
        return {**row, "finish": "no_room", "grid": None, "parsed": False, "continued_tokens": 0,
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": first}, "seconds": round(time.time() - t0, 1)}
    body = {**kw, "prompt": prompt + reasoning, "max_tokens": extra, "skip_special_tokens": False}
    if rec.get("seed") is not None:
        body["seed"] = int(rec["seed"]) + 1000
    try:
        c = post(base, "/v1/completions", body, a.timeout)
    except Exception as exc:  # noqa: BLE001 - one failed resume must not stop the others
        return {**row, "finish": "error", "error": repr(exc)[:300], "grid": None, "parsed": False,
                "continued_tokens": 0, "usage": {"prompt_tokens": len(prompt), "completion_tokens": first},
                "seconds": round(time.time() - t0, 1)}
    choice = c["choices"][0]
    out = choice.get("text") or ""
    more, content = out.split(THINK_CLOSE, 1) if THINK_CLOSE in out else (out, "")
    content = content.split("<|im_end|>", 1)[0]
    grid = direct_arm.parse_grid(content)
    n_new = (c.get("usage") or {}).get("completion_tokens") or 0
    row.update(finish=choice.get("finish_reason"), grid=grid, parsed=grid is not None, continued_tokens=n_new,
               usage={"prompt_tokens": len(prompt), "completion_tokens": first + n_new},
               answered_after_think=THINK_CLOSE in out, seconds=round(time.time() - t0, 1))
    tr = {"task": rec["task"], "test_index": rec["test_index"], "attempt": 1, "continued_from": first,
          "messages": trace["messages"], "reasoning": (trace.get("reasoning") or "") + more, "content": content,
          "finish": row["finish"]}
    with gzip.open(a.out / "traces" / f"{rec['task']}_{rec['test_index']}_a1.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(tr, fh)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="a direct_arm.py --save-traces output dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-model-len", type=int, required=True, help="the server's --max-model-len")
    ap.add_argument("--total-tokens", type=int, default=100000, help="generated tokens per output, both passes")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=7200)
    ap.add_argument("--merge", action="store_true",
                    help="also write <out>/submission.json: the run's submission with resumed answers in empty slots")
    ap.add_argument("--merge-only", action="store_true", help="skip resuming; merge an existing <out>/records.jsonl")
    a = ap.parse_args(argv)
    (a.out / "traces").mkdir(parents=True, exist_ok=True)
    if not a.merge_only:
        todo = capped_outputs(a.run)
        print(f"{len(todo)} capped outputs to resume (up to {a.total_tokens} tokens each)", flush=True)
        with ThreadPoolExecutor(max(1, a.concurrency)) as pool, open(a.out / "records.jsonl", "a") as fh:
            for row in pool.map(lambda x: resume(a, *x), todo):
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(f"{row['task']}_{row['test_index']}: {row['finish']}, +{row['continued_tokens']} tokens, "
                      f"parsed {row['parsed']}", flush=True)
    if a.merge or a.merge_only:
        n = merge_submission(a.run, a.out)
        print(f"merged {n} resumed answers into {a.out / 'submission.json'}", flush=True)


def merge_submission(run: Path, out: Path) -> int:
    """The run's submission.json with each resumed answer in that output's first empty slot ([[0]] is direct_arm's
    placeholder); answers the first pass gave are never replaced."""
    sub = json.loads((run / "submission.json").read_text())
    n = 0
    for line in (out / "records.jsonl").read_text().splitlines():
        r = json.loads(line) if line.strip() else {}
        slots = (sub.get(r.get("task")) or [None] * 0)
        if not r.get("grid") or r.get("test_index", 0) >= len(slots):
            continue
        slot = slots[r["test_index"]]
        for key in ("attempt_1", "attempt_2"):
            if slot.get(key) in (None, [[0]]):
                slot[key] = r["grid"]
                n += 1
                break
    (out / "submission.json").write_text(json.dumps(sub))
    return n


if __name__ == "__main__":
    main()
