#!/usr/bin/env python3
"""ARC-3-style conversation repair for ARC-2 (2026-10-25, user: "try it on the 3090").

Branches from a finished first turn of the direct arm (a GH200 eval120 run saved with --save-traces) and continues the
SAME conversation:
  turn 2: "write transform(grid) implementing the rule you used"  -> the host executes it on the training inputs
  turn 3: (only if a training pair fails) external feedback as a user message ("Harness check: ... example 2 wrong,
          cells (r,c) expected X got Y ...") -> corrected test grid + corrected transform, executed again.

Arms (identical prompts, caps, sampling and seeds; only history rendering differs):
  P  preserved: every earlier reasoning block stays in the prompt (chat_template_kwargs.preserve_thinking=true), the way
     the ARC-3 harness runs its game conversations.
  S  stripped: earlier reasoning is not rendered (preserve_thinking=false), the way fresh-turn designs carry history.

Generation sees only training pairs and the test input; query solutions are read only by score_repair() after all
generation for the arm has finished.
Usage:
  arc3style_repair.py run   --source RUN_DIR --panel panel.json --arm P --out OUT [--base-url ...]
  arc3style_repair.py score --out OUT_P [OUT_S ...] --source RUN_DIR --solutions SOL.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import importlib.util
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("direct_arm", HERE / "direct_arm.py")
direct_arm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(direct_arm)
sys.path.insert(0, str(HERE.parent / "standalone"))
try:  # bwrap: training/test inputs only, no repo, no network (workstation)
    from arc2_workbench.sandbox import run_program as _bwrap_run  # noqa: E402
except ImportError:  # the arc2-jobs box bundle ships program_sandbox.py (seccomp allowlist) instead
    _bwrap_run = None
import os  # noqa: E402
import subprocess  # noqa: E402
SANDBOX = os.environ.get("ARC3STYLE_SANDBOX", "bwrap" if _bwrap_run else "seccomp")


def _seccomp_run(source, inputs, timeout=20):
    """scripts/program_sandbox.py, one fresh interpreter per input (stdlib allowlist, seccomp, rlimits)."""
    out = []
    for grid in inputs:
        try:
            p = subprocess.run([sys.executable, "-I", str(HERE / "program_sandbox.py")], capture_output=True, text=True,
                               input=json.dumps({"program": source, "input": grid, "timeout": 10, "memory_mb": 768}),
                               timeout=timeout)
            res = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {}
        except subprocess.TimeoutExpired:
            out.append({"ok": False, "error": "TimeoutError: the function did not finish in time"}); continue
        if res.get("error_kind") == "sandbox_unavailable" or not res:
            raise ValueError("sandbox failed: " + (res.get("exception") or p.stderr[-300:] or "no output"))
        out.append({"ok": True, "output": res["grid"]} if "grid" in res else {"ok": False, "error": res.get("exception", "error")[:400]})
    return out


def run_program(source, inputs, timeout=20):
    return _bwrap_run(source, inputs, timeout=timeout) if SANDBOX == "bwrap" else _seccomp_run(source, inputs, timeout)

PROGRAM_REQUEST = (
    "Now write a Python function `transform(grid)` that implements the transformation rule you used. It takes one input "
    "grid (a list of lists of integers 0-9) and returns the output grid as a list of lists. It must reproduce the output "
    "of every training example and produce your answer for the test input. Use only the Python standard library. The "
    "harness will execute your function on every training example and the test input and show you the results, so do "
    "not check it by hand: write it directly. Put the complete function in one ```python code block.")
FEEDBACK_TAIL = (
    "The rule is not right yet. Re-examine the training examples using these results. Then give your final answer for "
    "the test input as a JSON grid (a list of rows), and after it the corrected `transform` function in one ```python "
    "code block; the harness will execute it again.")
CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def _post(base, body, timeout):
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


CONTEXT = int(os.environ.get("ARC3STYLE_CONTEXT", "131072"))


def prompt_tokens(base, body):
    """Exact prompt length from the server's /tokenize (same messages and template settings as the request)."""
    req = urllib.request.Request(base.rstrip("/") + "/tokenize", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"model": body["model"], "messages": body["messages"], "add_generation_prompt": True,
                                                  "chat_template_kwargs": body.get("chat_template_kwargs", {})}).encode())
    with urllib.request.urlopen(req, timeout=300) as r:
        j = json.loads(r.read())
    return int(j["count"]), int(j.get("max_model_len") or CONTEXT)


def post(base, body, timeout=7200):
    """Shrink max_tokens to the room left when prompt + max_tokens would exceed the context (long carried histories:
    a resumed 64k first pass plus the program turn plus the feedback). The server's own 400 message states only a
    character bound, so the exact count comes from /tokenize."""
    try:
        n, limit = prompt_tokens(base, body)
        room = limit - n - 16
        if room < 1024:
            raise RuntimeError(f"no room left for a reply ({n} prompt tokens of {limit})")
        if body["max_tokens"] > room:
            body = dict(body, max_tokens=room)
    except urllib.error.URLError:  # a server without /tokenize: send as is
        pass
    return _post(base, body, timeout)


def last_code(text):
    blocks = [b for b in CODE_RE.findall(text or "") if "def transform" in b]
    return blocks[-1] if blocks else None


def is_grid(g):
    return (isinstance(g, list) and g and all(isinstance(r, list) and r for r in g)
            and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 9 for r in g for v in r)
            and len({len(r) for r in g}) == 1)


def grid_of(text):
    """Answer grid from a reply, ignoring code blocks (their literals are not answers)."""
    return direct_arm.parse_grid(CODE_RE.sub("", text or ""))


def diff_line(k, expected, result):
    if not result.get("ok"):
        return f"Example {k}: error: {result.get('error', '')[:300]}", False
    got = result.get("output")
    if not is_grid(got):
        return f"Example {k}: returned something that is not a grid of integers 0-9 ({str(got)[:80]}).", False
    if got == expected:
        return f"Example {k}: correct.", True
    eh, ew, gh, gw = len(expected), len(expected[0]), len(got), len(got[0])
    if (eh, ew) != (gh, gw):
        return f"Example {k}: WRONG. Expected a {eh}x{ew} grid, got {gh}x{gw}.", False
    cells = [(r, c) for r in range(eh) for c in range(ew) if expected[r][c] != got[r][c]]
    shown = "; ".join(f"(row {r}, col {c}) expected {expected[r][c]} got {got[r][c]}" for r, c in cells[:12])
    more = f"; and {len(cells) - 12} more" if len(cells) > 12 else ""
    return f"Example {k}: WRONG. {len(cells)} of {eh * ew} cells differ: {shown}{more}.", False


def execute(code, task, j):
    train = task["train"]
    inputs = [ex["input"] for ex in train] + [task["test"][j]["input"]]
    try:
        res = run_program(code, inputs, timeout=20)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"sandbox unavailable: {e!r}") from e
    if any("sandbox failed" in (x.get("error") or "") for x in res):
        raise RuntimeError(f"sandbox failed: {res[0].get('error', '')[:200]}")  # never feed infrastructure errors back
    lines, passed = [], 0
    for k, (ex, r) in enumerate(zip(train, res), 1):
        line, ok = diff_line(k, ex["output"], r)
        lines.append(line); passed += ok
    t = res[-1] if len(res) == len(inputs) else {"ok": False}
    test_out = t.get("output") if t.get("ok") and is_grid(t.get("output")) else None
    return {"train_passed": passed, "train_total": len(train), "lines": lines, "test_output": test_out,
            "test_error": None if test_out is not None else (t.get("error") or "not a grid")[:300]}


# Code-turn modes (2026-10-26, research dive 00:50; Flash-Next's no-think code turn was degenerate on fnxrep-001):
#   nothink  enable_thinking=false, 8k (the 27B pilot setting)
#   budget   thinking on at medium effort, thinking_token_budget 6,144 (+3,072 for the answer); the server forces its
#            reasoning_end_str (Qwen's stop sentence + </think> via --reasoning-config) when the budget runs out
#   tool     xhigh with one run_python(code) tool, thinking_token_budget 12,288; the program is the first tool call's code
#   prefill  no-think, assistant prefill "```python\ndef transform(grid):\n", min_tokens 64, <tool_call> banned
# Repair turns: nothink keeps the 27B setting (xhigh, 36,864, no budget); the other modes repair at xhigh with a
# 24,576-token thinking budget (+6,144), tool mode keeping the tool.
CODE_MODES = ("nothink", "budget", "tool", "prefill")
PREFILL = "```python\ndef transform(grid):\n"
RUN_PYTHON = [{"type": "function", "function": {
    "name": "run_python",
    "description": "Execute a Python function transform(grid) on every training example and the test input and report the results.",
    "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "complete Python source defining transform(grid)"}},
                   "required": ["code"]}}}]
TOOL_NOTE = (" Call the run_python tool once with the complete function as its code argument; the harness executes it on "
             "every training example and the test input.")
_TOOL_CALL_ID = {}


def tool_call_token_id(base, model):
    if base not in _TOOL_CALL_ID:
        req = urllib.request.Request(base.rstrip("/") + "/tokenize", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": model, "prompt": "<tool_call>", "add_special_tokens": False}).encode())
        with urllib.request.urlopen(req, timeout=120) as r:
            toks = json.loads(r.read())["tokens"]
        _TOOL_CALL_ID[base] = toks[0] if len(toks) == 1 else None
    return _TOOL_CALL_ID[base]


def program_request(mode):
    return PROGRAM_REQUEST + (TOOL_NOTE if mode == "tool" else "")


def build_body(model, messages, kind, mode, seed, preserve, base, program_cap=8192, repair_cap=36864):
    """Chat request for a code turn (kind='code') or a repair turn (kind='repair') in the given mode."""
    body = {"model": model, "messages": messages, "seed": seed, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
    if kind == "code" and mode == "nothink":
        body.update(max_tokens=program_cap, chat_template_kwargs={"enable_thinking": False, "preserve_thinking": preserve})
    elif kind == "code" and mode == "budget":
        body.update(max_tokens=6144 + 3072, thinking_token_budget=6144,
                    chat_template_kwargs={"reasoning_effort": "medium", "preserve_thinking": preserve})
    elif kind == "code" and mode == "tool":
        body.update(max_tokens=12288 + 4096, thinking_token_budget=12288, tools=RUN_PYTHON, tool_choice="auto",
                    chat_template_kwargs={"reasoning_effort": "xhigh", "preserve_thinking": preserve})
    elif kind == "code" and mode == "prefill":
        body.update(messages=messages + [{"role": "assistant", "content": PREFILL}], max_tokens=program_cap, min_tokens=64,
                    continue_final_message=True, add_generation_prompt=False,
                    chat_template_kwargs={"enable_thinking": False, "preserve_thinking": preserve})
        tid = tool_call_token_id(base, model)
        if tid is not None:
            body["logit_bias"] = {str(tid): -100}
    elif kind == "repair" and mode == "nothink":
        body.update(max_tokens=repair_cap, chat_template_kwargs={"reasoning_effort": "xhigh", "preserve_thinking": preserve})
    else:  # repair in budget / tool / prefill modes
        body.update(max_tokens=24576 + 6144, thinking_token_budget=24576,
                    chat_template_kwargs={"reasoning_effort": "xhigh", "preserve_thinking": preserve})
        if mode == "tool":
            body.update(tools=RUN_PYTHON, tool_choice="auto")
    return body


def call(base, body):
    """POST one turn; returns content, reasoning, the program found, finish, usage, seconds."""
    t0 = time.time()
    try:
        r = post(base, body)
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        if "logit_bias" in text and "logit_bias" in body:  # speculative-decoding servers refuse logit_bias
            r = post(base, {k: v for k, v in body.items() if k != "logit_bias"})
        else:
            raise RuntimeError(f"HTTP {e.code}: {text[:300]}") from None
    c = r["choices"][0]
    msg = c["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    code = None
    for tc in msg.get("tool_calls") or []:
        try:
            code = json.loads(tc["function"]["arguments"]).get("code")
        except Exception:  # noqa: BLE001
            code = None
        if code:
            break
    if not code:
        m = re.search(r"<parameter=code>\s*\n?(.*?)</parameter>", content + reasoning, re.S)
        code = m.group(1) if m and "def transform" in m.group(1) else None
    if not code and body.get("continue_final_message"):
        cont = (content or reasoning)
        code = "def transform(grid):\n" + cont.split("```")[0]
    if not code:
        code = last_code(content)
    return {"content": content, "reasoning": reasoning, "code": code, "finish": c.get("finish_reason"),
            "usage": r.get("usage") or {}, "seconds": round(time.time() - t0, 1),
            "tool_calls": bool(msg.get("tool_calls"))}


def parsable(code):
    import ast
    if not code or "def transform" not in code:
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(isinstance(n, ast.FunctionDef) and n.name == "transform" and n.body for n in ast.walk(tree))


class Runner:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out); (self.out / "conversations").mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.src = Path(a.source)
        self.ch = json.load(open(a.challenges))
        self.done = {(r["task"], r["test_index"]) for r in self._records()}

    def _records(self):
        p = self.out / "records.jsonl"
        return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []

    def one(self, t, j, idx):
        a = self.a
        tr = json.load(gzip.open(self.src / "traces" / f"{t}_{j}_a1.json.gz", "rt"))
        task = self.ch[t]
        g1 = grid_of(tr["content"])
        history = list(tr["messages"]) + [{"role": "assistant", "content": tr["content"], "reasoning_content": tr["reasoning"]}]
        seed = 20261025 + idx * 10
        preserve = a.arm == "P"
        rec = {"task": t, "test_index": j, "arm": a.arm, "code_mode": a.code_mode, "g1": g1, "turns": []}
        msgs = history + [{"role": "user", "content": program_request(a.code_mode)}]
        r2 = call(a.base_url, build_body(a.model, msgs, "code", a.code_mode, seed, preserve, a.base_url, a.program_cap, a.repair_cap))
        code = r2["code"] if parsable(r2["code"]) else (r2["code"] if r2["code"] else None)
        ex2 = execute(code, task, j) if code else None
        rec["turns"].append({"turn": 2, "finish": r2["finish"], "usage": r2["usage"], "seconds": r2["seconds"],
                             "has_code": bool(code), "parsable": parsable(code), "tool_call": r2["tool_calls"],
                             **({k: ex2[k] for k in ("train_passed", "train_total", "test_output", "test_error")} if ex2 else {})})
        reply2 = r2["content"] if not code or code in r2["content"] else (r2["content"] + "\n```python\n" + code + "\n```")
        conv = msgs + [{"role": "assistant", "content": reply2, "reasoning_content": r2["reasoning"]}]
        best = ex2 if ex2 and ex2["train_passed"] == ex2["train_total"] else None
        if ex2 and best is None and a.max_repairs > 0:
            if ex2["test_output"] is None:
                test_line = f"failed ({ex2['test_error']})"
            elif ex2["test_output"] == g1:
                test_line = "returned the same grid as your answer above"
            else:
                test_line = "returned a grid different from your answer above"
            fb = ("Harness check: your `transform` was executed on the training examples.\n" + "\n".join(ex2["lines"])
                  + f"\nOn the test input it {test_line}.\n\n" + FEEDBACK_TAIL)
            msgs3 = conv + [{"role": "user", "content": fb}]
            r3 = call(a.base_url, build_body(a.model, msgs3, "repair", a.code_mode, seed + 1, preserve, a.base_url, a.program_cap, a.repair_cap))
            code3 = r3["code"]
            ex3 = execute(code3, task, j) if code3 else None
            g3 = grid_of(r3["content"])
            rec["turns"].append({"turn": 3, "finish": r3["finish"], "usage": r3["usage"], "seconds": r3["seconds"],
                                 "has_code": bool(code3), "parsable": parsable(code3), "tool_call": r3["tool_calls"], "g3": g3,
                                 **({k: ex3[k] for k in ("train_passed", "train_total", "test_output", "test_error")} if ex3 else {})})
            conv = msgs3 + [{"role": "assistant", "content": r3["content"], "reasoning_content": r3["reasoning"]}]
            if ex3 and ex3["train_passed"] == ex3["train_total"]:
                best = ex3
        rec["verified_program_output"] = best["test_output"] if best else None
        rec["generated_tokens"] = sum((x["usage"].get("completion_tokens") or 0) for x in rec["turns"])
        rec["prompt_tokens"] = sum((x["usage"].get("prompt_tokens") or 0) for x in rec["turns"])
        with gzip.open(self.out / "conversations" / f"{t}_{j}.json.gz", "wt") as fh:
            json.dump(conv, fh)
        with self.lock:
            with open(self.out / "records.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        print(json.dumps({"task": t, "j": j, "arm": a.arm, "turns": len(rec["turns"]),
                          "train": [(x.get("train_passed"), x.get("train_total")) for x in rec["turns"]],
                          "gen": rec["generated_tokens"], "verified": rec["verified_program_output"] is not None}), flush=True)

    def run(self):
        # fail closed: v4 (10-25 18:28) ran under systemd-run --user, where bwrap cannot set up its network namespace;
        # every program then 'failed' and the repair turns got sandbox errors as feedback. Refuse to start instead.
        probe = run_program("def transform(grid):\n    return [row[:] for row in grid]\n", [[[1, 2], [3, 4]]], timeout=20)
        if not (probe and probe[0].get("ok") and probe[0].get("output") == [[1, 2], [3, 4]]):
            raise SystemExit(f"sandbox self-test failed: {probe}")
        panel = [tuple(x) for x in json.load(open(self.a.panel))]
        todo = [(i, t, j) for i, (t, j) in enumerate(panel) if (t, j) not in self.done]
        with cf.ThreadPoolExecutor(self.a.concurrency) as ex:
            futs = {ex.submit(self.one, t, j, i): (t, j) for i, t, j in todo}
            for f in cf.as_completed(futs):
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001  (one output failing must not stop the arm)
                    t, j = futs[f]
                    print(json.dumps({"task": t, "j": j, "error": repr(e)[:300]}), flush=True)
        print("ARM_DONE", self.a.arm, flush=True)


def score(a):
    """Host-side scoring after generation. Splits by the source run's first-answer correctness (wrong = conversion
    opportunity, right = breakage risk) and reports agreement between the verified program and the first answer."""
    S = json.load(open(a.solutions))
    for d in a.out:
        recs = [json.loads(l) for l in open(Path(d) / "records.jsonl") if l.strip()]
        print(f"== {d}: {len(recs)} outputs")
        for label, want in (("wrong first answer", False), ("right first answer", True)):
            sub = [r for r in recs if (r["g1"] == S[r["task"]][r["test_index"]]) == want]
            if not sub:
                continue
            n = len(sub); code = sum(1 for r in sub if r["turns"] and r["turns"][0].get("has_code"))
            ver = [r for r in sub if r["verified_program_output"] is not None]
            agree = sum(1 for r in ver if r["verified_program_output"] == r["g1"])
            ok = sum(1 for r in ver if r["verified_program_output"] == S[r["task"]][r["test_index"]])
            rep = sum(1 for r in sub if len(r["turns"]) > 1)
            rep_ver = sum(1 for r in sub if len(r["turns"]) > 1 and r["verified_program_output"] is not None)
            anyc = sum(1 for r in sub if any(c == S[r["task"]][r["test_index"]] for c in
                       [r["verified_program_output"]] + [x.get("g3") for x in r["turns"]] + [x.get("test_output") for x in r["turns"]] if c is not None))
            gen = sum(r["generated_tokens"] for r in sub)
            print(f"  {label}: {n} | code on turn 2 {code} | verified program {len(ver)} (equals first answer {agree}, "
                  f"correct {ok}) | repair turns {rep} -> verified {rep_ver} | any candidate correct {anyc} | "
                  f"generated {gen:,} ({gen // max(1, n):,}/output)")
        wrong = [r for r in recs if r["g1"] != S[r["task"]][r["test_index"]]]
        right = [r for r in recs if r["g1"] == S[r["task"]][r["test_index"]]]
        conv = sum(1 for r in wrong if r["verified_program_output"] == S[r["task"]][r["test_index"]])
        brk = sum(1 for r in right if r["verified_program_output"] is not None and r["verified_program_output"] != r["g1"])
        print(f"  net if a verified program that differs replaced the first answer: +{conv} conversions, -{brk} breaks")
    paired_repair(a, S)


def run_isolated(a):
    """Arm I (2026-10-25 20:50 research dive; Hourglass Code-Only refiner): for every arm-P output that reached a repair
    turn, replay P's exact repair request (ARC Prize prompt, the turn-1 post-</think> answer and stated rule, the program
    request, P's turn-2 program, the identical Harness-check diffs) with every reasoning block removed, same seed, cap
    and effort. Paired with P's own repair turn; the only difference is the turn-1 reasoning trace."""
    run_program("def transform(grid):\n    return grid\n", [[[1]]], timeout=20)  # raises if the sandbox is broken
    out = Path(a.out); (out / "conversations").mkdir(parents=True, exist_ok=True)
    ch = json.load(open(a.challenges))
    panel = [tuple(x) for x in json.load(open(a.panel))]
    idx = {k: i for i, k in enumerate(panel)}
    done = set()
    if (out / "records.jsonl").exists():
        done = {(r["task"], r["test_index"]) for r in (json.loads(l) for l in open(out / "records.jsonl") if l.strip())}
    p_dir = Path(a.from_arm)
    lock = threading.Lock()
    todo = [json.loads(l) for l in open(p_dir / "records.jsonl") if l.strip()]
    todo = [r for r in todo if len(r["turns"]) >= 2 and (r["task"], r["test_index"]) not in done]

    def one(r):
        t, j = r["task"], r["test_index"]
        conv = json.load(gzip.open(p_dir / "conversations" / f"{t}_{j}.json.gz", "rt"))
        k = max(i for i, m in enumerate(conv) if m["role"] == "user" and m["content"].startswith("Harness check"))
        msgs = [{kk: vv for kk, vv in m.items() if kk != "reasoning_content"} for m in conv[:k + 1]]
        seed = 20261025 + idx[(t, j)] * 10 + 1
        mode = r.get("code_mode", "nothink")
        r3 = call(a.base_url, build_body(a.model, msgs, "repair", mode, seed, False, a.base_url, repair_cap=a.repair_cap))
        content, code3 = r3["content"], r3["code"]
        ex3 = execute(code3, ch[t], j) if code3 else None
        m = {"reasoning": r3["reasoning"]}
        turn = {"turn": 3, "finish": r3["finish"], "usage": r3["usage"], "seconds": r3["seconds"],
                "has_code": bool(code3), "parsable": parsable(code3), "tool_call": r3["tool_calls"], "g3": grid_of(content),
                **({kk: ex3[kk] for kk in ("train_passed", "train_total", "test_output", "test_error")} if ex3 else {})}
        rec = {"task": t, "test_index": j, "arm": "I", "g1": r["g1"], "turns": [turn],
               "verified_program_output": ex3["test_output"] if ex3 and ex3["train_passed"] == ex3["train_total"] else None,
               "generated_tokens": turn["usage"].get("completion_tokens") or 0, "prompt_tokens": turn["usage"].get("prompt_tokens") or 0}
        with gzip.open(out / "conversations" / f"{t}_{j}.json.gz", "wt") as fh:
            json.dump(msgs + [{"role": "assistant", "content": content, "reasoning_content": m.get("reasoning") or m.get("reasoning_content") or ""}], fh)
        with lock:
            with open(out / "records.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        print(json.dumps({"task": t, "j": j, "arm": "I", "train": (turn.get("train_passed"), turn.get("train_total")),
                          "gen": rec["generated_tokens"], "verified": rec["verified_program_output"] is not None}), flush=True)

    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        futs = {ex.submit(one, r): (r["task"], r["test_index"]) for r in todo}
        for f in cf.as_completed(futs):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                print(json.dumps({"task": futs[f][0], "j": futs[f][1], "arm": "I", "error": repr(e)[:300]}), flush=True)
    print("ARM_DONE I", flush=True)


def run_modecheck(a):
    """Pick a code-turn mode before a panel (research dive 2026-10-26 00:50): for N first-pass wrong answers, one
    isolated code request per mode (ARC Prize prompt + the turn-1 post-</think> answer and stated rule + the program
    request, no reasoning). Adopt the first mode, in the order given, with >= need/N parsable programs and a median of
    <= max_tokens generated tokens; write modecheck.json with "chosen" (null if none qualifies)."""
    run_program("def transform(grid):\n    return grid\n", [[[1]]], timeout=20)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ch = json.load(open(a.challenges))
    traces = json.load(gzip.open(a.traces, "rt")) if a.traces.endswith(".json.gz") else None
    sel = json.load(open(a.selection))
    wrong = [tuple(x) for x in sel["wrong_first_answer"]]
    kinds = sel.get("kinds", {})
    pool = [(t, j) for t, j in wrong if kinds.get(f"{t}_{j}", "first_pass") == "first_pass"]
    import random
    picks = random.Random(a.seed).sample(pool, min(a.n, len(pool)))
    modes = [m for m in a.modes.split(",") if m]
    rows, lock = [], threading.Lock()

    def one(mode, i, t, j):
        tr = traces[f"{t}_{j}"]
        msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in tr["messages"]]
        msgs = msgs + [{"role": "assistant", "content": tr["content"]}, {"role": "user", "content": program_request(mode)}]
        try:
            r = call(a.base_url, build_body(a.model, msgs, "code", mode, 20261026 + i, False, a.base_url))
        except Exception as e:  # noqa: BLE001
            row = {"mode": mode, "task": t, "j": j, "error": repr(e)[:300]}
        else:
            ok = parsable(r["code"])
            ex = execute(r["code"], ch[t], j) if ok else None
            row = {"mode": mode, "task": t, "j": j, "parsable": ok, "tool_call": r["tool_calls"], "finish": r["finish"],
                   "tokens": r["usage"].get("completion_tokens") or 0,
                   "train_passed": ex["train_passed"] if ex else None, "train_total": ex["train_total"] if ex else None,
                   "code_head": (r["code"] or "")[:300], "content_head": r["content"][:300]}
        with lock:
            rows.append(row)
            with open(out / "modecheck_rows.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
        print(json.dumps({k: row.get(k) for k in ("mode", "task", "parsable", "tokens", "train_passed", "train_total", "error")}), flush=True)

    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        list(ex.map(lambda x: one(*x), [(m, i, t, j) for m in modes for i, (t, j) in enumerate(picks)]))
    summary, chosen = {}, None
    for m in modes:
        rs = [r for r in rows if r["mode"] == m]
        toks = sorted(r.get("tokens", 0) for r in rs if "tokens" in r)
        med = toks[len(toks) // 2] if toks else None
        summary[m] = {"n": len(rs), "parsable": sum(1 for r in rs if r.get("parsable")), "median_tokens": med,
                      "train_passing": sum(1 for r in rs if r.get("train_passed") is not None and r["train_passed"] == r["train_total"]),
                      "errors": sum(1 for r in rs if "error" in r)}
        if chosen is None and summary[m]["parsable"] >= a.need and med is not None and med <= a.max_tokens:
            chosen = m
    res = {"picks": picks, "modes": modes, "summary": summary, "chosen": chosen,
           "rule": f"first mode with >= {a.need}/{len(picks)} parsable programs and median generated tokens <= {a.max_tokens}"}
    (out / "modecheck.json").write_text(json.dumps(res, indent=1) + "\n")
    print("MODECHECK", json.dumps({"summary": summary, "chosen": chosen}), flush=True)


def paired_repair(a, S):
    """P's repair turn vs arm I on the same outputs (both start from P's failing turn-2 program and identical diffs)."""
    if not (a.paired_p and a.paired_i):
        return
    P = {(r["task"], r["test_index"]): r for r in (json.loads(l) for l in open(Path(a.paired_p) / "records.jsonl") if l.strip())}
    I = {(r["task"], r["test_index"]): r for r in (json.loads(l) for l in open(Path(a.paired_i) / "records.jsonl") if l.strip())}
    common = [k for k in I if k in P and len(P[k]["turns"]) > 1]
    rows = {"P": [0, 0, 0, 0], "I": [0, 0, 0, 0]}  # verified, correct verified, any-candidate correct, generated
    for k in common:
        truth = S[k[0]][k[1]]
        for name, rr, turn in (("P", P[k], P[k]["turns"][1]), ("I", I[k], I[k]["turns"][0])):
            v = rr["verified_program_output"] if name == "I" else (turn.get("test_output") if turn.get("train_passed") == turn.get("train_total") and turn.get("train_total") else None)
            rows[name][0] += v is not None; rows[name][1] += v == truth
            rows[name][2] += any(c == truth for c in (v, turn.get("g3"), turn.get("test_output")) if c is not None)
            rows[name][3] += turn["usage"].get("completion_tokens") or 0
    first_wrong = sum(1 for k in common if P[k]["g1"] != S[k[0]][k[1]])
    print(f"== paired repair turns (P same-context vs I isolated), {len(common)} outputs ({first_wrong} with a wrong first answer)")
    for name, (v, vc, anyc, gen) in rows.items():
        print(f"  {name}: verified after repair {v} (correct {vc}) | any repair candidate correct {anyc} | generated {gen:,}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--source", required=True); r.add_argument("--panel", required=True)
    r.add_argument("--arm", choices=["P", "S"], required=True); r.add_argument("--out", required=True)
    r.add_argument("--challenges", default=str(HERE.parent / "data/arc-agi-2_evaluation_challenges.json"))
    r.add_argument("--base-url", default="http://127.0.0.1:18090"); r.add_argument("--model", default="q27")
    # v1 (12,288 at xhigh) capped out in both arms on the first output while still deliberating about code robustness;
    # the effort level is a system-prompt line (medium = none), so the code turn runs at medium and the repair at xhigh
    r.add_argument("--program-cap", type=int, default=8192); r.add_argument("--repair-cap", type=int, default=36864)
    # v2 (medium, 16k) still capped out: arm S re-derived the rule, arm P hand-simulated every training pair before
    # writing code. v3 tells the model the harness executes the code (as in the ARC-3 agent loop) and runs it at low.
    # v3 (low, 16k): the 27B ignores the "keep thinking brief" line (61k chars, no code). v4: no thinking on the code
    # turn, so arm P transcribes the rule it reasoned out and arm S must write it without that reasoning.
    r.add_argument("--program-effort", default="off", choices=["off", "xhigh", "medium", "low"])
    r.add_argument("--repair-effort", default="xhigh", choices=["xhigh", "medium", "low"])
    r.add_argument("--max-repairs", type=int, default=1); r.add_argument("--concurrency", type=int, default=1)
    r.add_argument("--code-mode", default="nothink", choices=CODE_MODES)
    i = sub.add_parser("isolated")
    i.add_argument("--from-arm", required=True); i.add_argument("--panel", required=True); i.add_argument("--out", required=True)
    i.add_argument("--challenges", default=str(HERE.parent / "data/arc-agi-2_evaluation_challenges.json"))
    i.add_argument("--base-url", default="http://127.0.0.1:18090"); i.add_argument("--model", default="q27")
    i.add_argument("--repair-cap", type=int, default=36864)
    i.add_argument("--concurrency", type=int, default=1)
    i.add_argument("--repair-effort", default="xhigh", choices=["xhigh", "medium", "low"])
    mc = sub.add_parser("modecheck")
    mc.add_argument("--traces", required=True); mc.add_argument("--selection", required=True); mc.add_argument("--out", required=True)
    mc.add_argument("--challenges", default=str(HERE.parent / "data/arc-agi-2_evaluation_challenges.json"))
    mc.add_argument("--base-url", default="http://127.0.0.1:18090"); mc.add_argument("--model", default="q27")
    mc.add_argument("--modes", default="budget,tool,prefill"); mc.add_argument("--n", type=int, default=10)
    mc.add_argument("--need", type=int, default=8); mc.add_argument("--max-tokens", type=int, default=10000)
    mc.add_argument("--seed", type=int, default=20261026); mc.add_argument("--concurrency", type=int, default=8)
    s = sub.add_parser("score")
    s.add_argument("--out", nargs="+", required=True); s.add_argument("--source")
    s.add_argument("--solutions", required=True)
    s.add_argument("--paired-p"); s.add_argument("--paired-i")
    a = ap.parse_args()
    if a.cmd == "run":
        Runner(a).run()
    elif a.cmd == "isolated":
        run_isolated(a)
    elif a.cmd == "modecheck":
        run_modecheck(a)
    else:
        score(a)


if __name__ == "__main__":
    main()
