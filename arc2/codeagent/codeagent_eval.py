"""
Author: Claude Opus 5.5
Date: 06-October-2026
PURPOSE: ARC-2 experiment E1 (arc2/docs/2026-10-06-arc2-direction.md): how well does an UNTRAINED open
    model solve ARC-AGI-2 puzzles by writing a Python transform(grid) that a checker runs on the
    training pairs? Uses NVIDIA's Nemotron-SFT-ARC-AGI-v1 prompt and tool exactly (system prompt,
    user layout, the arc_python_executor tool), so a later fine-tune on that data is measured the
    same way. One conversation per test input; up to --rounds tool calls; a program is ACCEPTED only
    when it reproduces every training output, and only an accepted program's test output counts.
    Talks to any OpenAI-compatible server (here LM Studio on the Mac Mini, model qwen/qwen3.8-27b,
    the size that would fit Kaggle's four L4 cards in fp8).
    Writes one JSON line per test input to --out (resumable: inputs already in the file are skipped).
    Run: python3 arc2/codeagent/codeagent_eval.py --split eval --n 20 --out <file>
SRP/DRY check: Pass - the checker sandbox is local to this file; data are Kaggle's json files.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path("/Volumes/Samsung 9100 SSD/kaggle/arc2")
SANDBOX_PY = str(Path.home() / ".venvs/casmi26/bin/python")       # has numpy and scipy

SYSTEM = ("You are an expert at solving ARC-AGI (Abstraction and Reasoning Corpus) puzzles.\n"
          "Your goal is to analyze the training examples, identify the transformation rule, and "
          "generate the correct output for the test input.\n\n**Response Format:**\nBefore your tool "
          "call, provide your reasoning in approximately 2 sentences.\nYou MUST call one of the "
          "available tools. Pure reasoning without a tool call will be rejected.\n\n**Strategy:**\n"
          "1. Analyze the training examples to understand the transformation pattern\n"
          "2. Use arc_python_executor to generate your solution\n")
TOOL = {"type": "function", "function": {
    "name": "arc_python_executor",
    "description": ("Executes Python code to transform grids. Code is tested on all training examples, "
                    "then applied to test input. Use this for algorithmic solutions involving rotations, "
                    "reflections, color mappings, pattern detection, or complex transformations.\n\n"
                    "AVAILABLE LIBRARIES: numpy, scipy\n\nCRITICAL - Avoid Overfitting:\nFind the "
                    "SIMPLEST general pattern - avoid memorizing training-specific details.\nDo NOT use "
                    "case-by-case logic for each example (switch-case on shapes/patterns).\nDo NOT "
                    "hardcode specific grid dimensions or values from training.\nPrefer concise, general "
                    "transformations over complex conditional logic.\n\nReturns pass/fail for each "
                    "training example with detailed metrics and error tracebacks if failed."),
    "parameters": {"type": "object", "required": ["code"], "properties": {"code": {
        "type": "string",
        "description": ("Python code with transform(grid) function in markdown format. REQUIRED: "
                        "```python\\ndef transform(grid: list[list[int]]) -> list[list[int]]: return "
                        "result\\n```. The grid parameter is a 2D list of integers (0-9).")}}}}}

RUNNER = r'''
import json, sys, traceback
src = open(sys.argv[1]).read()
grids = json.load(open(sys.argv[2]))
ns = {}
try:
    exec(compile(src, "solution.py", "exec"), ns)
    f = ns["transform"]
except Exception:
    print(json.dumps({"error": traceback.format_exc()[-1500:]})); sys.exit()
out = []
for g in grids:
    try:
        r = f([row[:] for row in g])
        if hasattr(r, "tolist"): r = r.tolist()
        r = [[int(v) for v in row] for row in r]
        out.append({"ok": r})
    except Exception:
        out.append({"error": traceback.format_exc()[-800:]})
print(json.dumps({"results": out}))
'''


def grid_text(g) -> str:
    return "\n".join(" ".join(str(v) for v in row) for row in g)


def user_prompt(train, test_input) -> str:
    s = "Please solve this ARC-AGI problem:\n**Allowed Tools:** ['arc_python_executor']\n\n"
    for i, ex in enumerate(train, 1):
        s += f"Train Example {i}:\n\nInput:\n{grid_text(ex['input'])}\n\nOutput:\n{grid_text(ex['output'])}\n\n"
    return s + f"Test Input:\n{grid_text(test_input)}\n\n"


def extract_code(text: str) -> str | None:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", re.S)
    if m:
        return m[-1]
    return text if text and "def transform" in text else None


def run_code(code: str, grids, timeout: float = 15.0):
    with tempfile.TemporaryDirectory() as d:
        Path(d, "s.py").write_text(code)
        Path(d, "g.json").write_text(json.dumps(grids))
        Path(d, "r.py").write_text(RUNNER)
        try:
            p = subprocess.run([SANDBOX_PY, "r.py", "s.py", "g.json"], cwd=d, capture_output=True,
                               text=True, timeout=timeout)
            return json.loads(p.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            return {"error": f"timed out after {timeout:.0f}s"}
        except Exception as e:  # noqa: BLE001 - any sandbox failure is reported to the model
            return {"error": f"runner failed: {e}"}


def check(code: str, train):
    res = run_code(code, [ex["input"] for ex in train])
    if "error" in res:
        return False, "❌ Code failed to run:\n" + res["error"]
    lines, all_ok = [], True
    for i, (ex, r) in enumerate(zip(train, res["results"]), 1):
        want = ex["output"]
        if "error" in r:
            all_ok = False
            lines.append(f"Example {i}: ❌ error\n{r['error']}")
            continue
        got = r["ok"]
        if got == want:
            lines.append(f"Example {i}: ✅ pass")
            continue
        all_ok = False
        if len(got) != len(want) or any(len(a) != len(b) for a, b in zip(got, want)):
            shape = f"{len(got)}x{len(got[0]) if got else 0}"
            lines.append(f"Example {i}: ❌ wrong shape: expected {len(want)}x{len(want[0])}, got {shape}")
        else:
            diff = sum(a != b for ra, rb in zip(got, want) for a, b in zip(ra, rb))
            lines.append(f"Example {i}: ❌ {diff} of {len(want) * len(want[0])} cells differ\n"
                         f"Expected:\n{grid_text(want)}\nGot:\n{grid_text(got)}")
    return all_ok, "\n".join(lines)


def chat(base: str, model: str, messages, max_tokens: int, temperature: float):
    body = {"model": model, "messages": messages, "tools": [TOOL], "max_tokens": max_tokens,
            "temperature": temperature}
    req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        return json.loads(r.read())


def solve(job, a):
    tid, k, train, test_input, answer = job
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(train, test_input)}]
    rec = {"task": tid, "test": k, "rounds": 0, "accepted": False, "correct": False,
           "last_code_correct": False, "tokens": 0, "seconds": 0.0}
    t0 = time.time()
    for rnd in range(1, a.rounds + 1):
        try:
            resp = chat(a.base, a.model, msgs, a.max_tokens, a.temperature)
        except Exception as e:  # noqa: BLE001
            rec["error"] = str(e)[:300]
            break
        rec["rounds"] = rnd
        rec["tokens"] += resp.get("usage", {}).get("completion_tokens", 0)
        m = resp["choices"][0]["message"]
        calls = m.get("tool_calls") or []
        code, call_id = None, None
        if calls:
            call_id = calls[0].get("id", f"call{rnd}")
            try:
                args = calls[0]["function"]["arguments"]
                args = json.loads(args) if isinstance(args, str) else args
                code = extract_code(args.get("code", ""))
            except Exception:  # noqa: BLE001
                code = None
        if code is None:
            code = extract_code(m.get("content") or "")
        msgs.append({k2: v for k2, v in m.items() if k2 in ("role", "content", "tool_calls")})
        if code is None:
            note = "❌ Failed to extract valid content from input"
            ok = False
        else:
            ok, note = check(code, train)
            t = run_code(code, [test_input])
            got = t["results"][0].get("ok") if "results" in t else None
            rec["last_code_correct"] = got == answer
            if ok:
                rec["accepted"], rec["correct"], rec["code"] = True, got == answer, code
                break
        if call_id:
            msgs.append({"role": "tool", "tool_call_id": call_id, "content": note})
        else:
            msgs.append({"role": "user", "content": note})
        msgs.append({"role": "user", "content": f"Round {rnd + 1}/{a.rounds}. Not every training example "
                     "passes yet. Fix the rule and call arc_python_executor again."})
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("eval", "train"), default="eval")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261006)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--base", default="http://localhost:1234/v1")
    ap.add_argument("--model", default="arc2-qwen27")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    name = {"eval": "evaluation", "train": "training"}[a.split]
    ch = json.loads((DATA / f"arc-agi_{name}_challenges.json").read_text())
    so = json.loads((DATA / f"arc-agi_{name}_solutions.json").read_text())
    ids = sorted(ch)
    random.Random(a.seed).shuffle(ids)
    ids = ids[:a.n]
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {(r["task"], r["test"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    jobs = [(t, k, ch[t]["train"], x["input"], so[t][k]) for t in ids
            for k, x in enumerate(ch[t]["test"]) if (t, k) not in done]
    print(f"{len(jobs)} test inputs to run ({len(done)} already done)", flush=True)
    with ThreadPoolExecutor(a.parallel) as pool, out.open("a") as fh:
        for rec in pool.map(lambda j: solve(j, a), jobs):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"{rec['task']}_{rec['test']}: rounds {rec['rounds']} accepted {rec['accepted']} "
                  f"correct {rec['correct']} tokens {rec['tokens']} {rec['seconds']}s", flush=True)
    rows = [json.loads(x) for x in out.read_text().splitlines() if x]
    tasks = {}
    for r in rows:
        tasks.setdefault(r["task"], []).append(r["correct"])
    score = sum(sum(v) / len(v) for v in tasks.values())
    print(json.dumps({"tasks": len(tasks), "score_tasks": round(score, 2),
                      "accepted": sum(r["accepted"] for r in rows), "inputs": len(rows),
                      "precision_of_accepted": round(sum(r["correct"] for r in rows) /
                                                     max(1, sum(r["accepted"] for r in rows)), 3)}))


if __name__ == "__main__":
    sys.exit(main())
