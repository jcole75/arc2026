#!/usr/bin/env python3
"""ARC-2 coding loop (Lattice, 10-28): the model writes and debugs a Python transform(grid) against the task's own
demonstration pairs, with exact per-example feedback, over several moderate turns that keep their reasoning.

Idea sources (ideas only, our own code): ARC-3 notes on Tufa's public Duck harness (one Python tool, preserved
reasoning, short tool contract, many moderate turns, independent passes) plus the step Duck lacks for ARC-2: run the
program on every demonstration and only trust it when all of them match.

Per task and pass (passes are independent; attempt_1 / attempt_2 come from passes 1 / 2):
  1. A persistent Python worker holds train_inputs, train_outputs, test_inputs (lists of 2-D int lists) and keeps
     whatever the model defines across turns.
  2. Each turn the model reasons, then writes one ```python block. The worker runs it; if transform exists, the harness
     runs it on every demonstration and reports pass/fail plus a compact diff (shape, count and up to 12 wrong cells).
  3. Stops when every demonstration passes (verified), at --turns, or at the deadline. The test answer is
     transform(test_input). Without a verified program: the best partial program's output (most demonstrations
     passed), else the last grid written in the reply text.
Writes submission.json (attempt_1/attempt_2 per test input) and records.jsonl (one line per request with usage, one
summary line per loop with "loop": true), like direct_arm.py, so the fnx_acc farm runner and scorers read it unchanged.
Accepts direct_arm-style flags it does not use (parse_known_args) so it drops into an fnx_acc variants run.

--mode select (10-28, from the Haiku/Luna stand-in tests, docs/experiments/standin_harness_ideas_20261028.md): one xhigh
request per (task, test input, pass) asks for the direct answer grid AND a transform(grid) in the same reply (no follow-up
turn, which Flash-Next cannot do). The program is run on every demonstration; when all pass, its test output is the
candidate ahead of the direct answer, otherwise the direct answer stands alone. attempt_1 / attempt_2 = verified program
outputs first, then direct answers, deduplicated. --tail-resume (the farm baseline's capped-output recovery): once every
first pass is done, a request that hit --select-tokens inside thinking with no answer continues its own reasoning up to
--tail-resume-total tokens, then FORCE_ANSWER leaves --tail-force-tokens for the grid and program.

Usage: arc2_loop.py --challenges c.json --out dir --base-url URL --model fnx [--targets t.json] [--concurrency N]
       [--seed-base S] [--deadline-seconds D] [--turns 8] [--turn-tokens 16384] [--passes 2] [--effort medium]
       arc2_loop.py --mode select ... [--select-tokens 65536] [--passes 1]  (effort defaults to xhigh in this mode)
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SYSTEM = (
    "You solve ARC puzzles by writing Python. The task has demonstration pairs (input grid -> output grid) and test "
    "inputs. Grids are lists of rows of integers 0-9.\n"
    "Tool contract: end every reply with exactly one ```python code block. It runs in a persistent Python session "
    "where these variables already exist: train_inputs, train_outputs, test_inputs. Names you define stay defined in "
    "later turns. Standard library only (no numpy). Keep printed output short; never print whole grids.\n"
    "Define transform(grid) returning the output grid. After every run you will see your printed output and, if "
    "transform exists, which demonstrations it reproduces exactly, with the wrong cells listed. When transform "
    "reproduces every demonstration, it is applied to the test inputs and you are done. Use the feedback to debug: "
    "fix the rule, not the individual cells."
)

SELECT_SYSTEM = (
    "You solve ARC puzzles. The task has demonstration pairs (input grid -> output grid) and one test input. Grids are "
    "lists of rows of integers 0-9.\n"
    "Find the transformation, then answer with the test output grid as a JSON list of lists. After the answer, write "
    "exactly one ```python code block defining transform(grid) that implements the same rule (standard library only, "
    "grid is a list of lists of ints, return the same kind). The program is run on every demonstration; if it reproduces "
    "all of them, its output for the test input is used, otherwise your written answer is."
)

WORKER = r'''
import json, sys, signal, resource, io, contextlib, traceback
try:
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
except Exception:
    pass
class T(Exception):
    pass
def _alarm(*a):
    raise T()
signal.signal(signal.SIGALRM, _alarm)
ns = {"__name__": "arc"}
init = json.loads(sys.stdin.readline())
ns.update(train_inputs=init["train_inputs"], train_outputs=init["train_outputs"], test_inputs=init["test_inputs"])
def grid_ok(g):
    return isinstance(g, list) and g and all(isinstance(r, list) and r for r in g) and \
        len({len(r) for r in g}) == 1 and all(isinstance(v, int) and 0 <= v <= 9 for r in g for v in r)
def call(fn, g, secs):
    signal.alarm(secs)
    try:
        out = fn([row[:] for row in g])
    finally:
        signal.alarm(0)
    if hasattr(out, "tolist"):
        out = out.tolist()
    out = [list(map(int, r)) for r in out] if isinstance(out, (list, tuple)) else out
    return out
for line in sys.stdin:
    cmd = json.loads(line)
    res = {}
    if cmd["op"] == "exec":
        buf = io.StringIO()
        try:
            signal.alarm(cmd["secs"])
            with contextlib.redirect_stdout(buf):
                exec(compile(cmd["code"], "<turn>", "exec"), ns)
            signal.alarm(0)
            res["error"] = None
        except T:
            res["error"] = "TimeoutError: the code ran longer than %d s" % cmd["secs"]
        except BaseException:
            signal.alarm(0)
            res["error"] = traceback.format_exc(limit=3)[-1500:]
        res["stdout"] = buf.getvalue()
        fn = ns.get("transform")
        res["has_transform"] = callable(fn)
        if callable(fn):
            checks = []
            for x, y in zip(ns["train_inputs"], ns["train_outputs"]):
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        got = call(fn, x, cmd["secs"])
                    checks.append({"got": got if grid_ok(got) else None, "ok": got == y,
                                   "err": None if grid_ok(got) else "not a valid grid: %r" % (str(got)[:80],)})
                except T:
                    checks.append({"got": None, "ok": False, "err": "timeout"})
                except BaseException as e:
                    checks.append({"got": None, "ok": False, "err": (type(e).__name__ + ": " + str(e))[:200]})
            res["checks"] = checks
            if all(c["ok"] for c in checks):
                tests = []
                for x in ns["test_inputs"]:
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            got = call(fn, x, cmd["secs"])
                        tests.append(got if grid_ok(got) else None)
                    except BaseException:
                        tests.append(None)
                res["tests"] = tests
    elif cmd["op"] == "apply":
        fn = ns.get("transform")
        tests = []
        for x in ns["test_inputs"]:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    got = call(fn, x, cmd["secs"])
                tests.append(got if grid_ok(got) else None)
            except BaseException:
                tests.append(None)
        res["tests"] = tests
    sys.stdout.write(json.dumps(res) + "\n")
    sys.stdout.flush()
'''


class Sandbox:
    """One persistent Python worker per loop (the namespace survives across turns)."""

    def __init__(self, task):
        self.p = subprocess.Popen([sys.executable, "-I", "-c", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.p.stdin.write(json.dumps({"train_inputs": [p["input"] for p in task["train"]],
                                       "train_outputs": [p["output"] for p in task["train"]],
                                       "test_inputs": [p["input"] for p in task["test"]]}) + "\n")
        self.p.stdin.flush()

    def ask(self, cmd, timeout):
        try:
            self.p.stdin.write(json.dumps(cmd) + "\n")
            self.p.stdin.flush()
            box = {}
            t = threading.Thread(target=lambda: box.setdefault("line", self.p.stdout.readline()), daemon=True)
            t.start()
            t.join(timeout)
            if "line" not in box or not box["line"]:
                raise RuntimeError("worker did not answer")
            return json.loads(box["line"])
        except Exception as e:  # noqa: BLE001 - a dead worker ends this loop's tool use, not the run
            self.close()
            return {"error": "sandbox failure: %s" % e, "stdout": "", "dead": True}

    def close(self):
        try:
            self.p.kill()
        except Exception:  # noqa: BLE001
            pass


def fmt(g):
    return "\n".join(" ".join(str(v) for v in row) for row in g)


def task_prompt(task):
    parts = ["Demonstrations:"]
    for i, p in enumerate(task["train"]):
        parts.append(f"--Example {i}--\nINPUT ({len(p['input'])}x{len(p['input'][0])}):\n{fmt(p['input'])}\n"
                     f"OUTPUT ({len(p['output'])}x{len(p['output'][0])}):\n{fmt(p['output'])}")
    for i, p in enumerate(task["test"]):
        parts.append(f"--Test input {i}-- ({len(p['input'])}x{len(p['input'][0])}):\n{fmt(p['input'])}")
    parts.append("The same grids are in train_inputs, train_outputs and test_inputs (indexed as above). Study the "
                 "examples, then write code: inspect with small prints, then define transform(grid).")
    return "\n\n".join(parts)


def diff(got, exp):
    if got is None:
        return "no grid"
    if len(got) != len(exp) or len(got[0]) != len(exp[0]):
        return f"shape {len(got)}x{len(got[0])}, expected {len(exp)}x{len(exp[0])}"
    bad = [(r, c, got[r][c], exp[r][c]) for r in range(len(exp)) for c in range(len(exp[0])) if got[r][c] != exp[r][c]]
    cells = ", ".join(f"({r},{c}) got {g} want {e}" for r, c, g, e in bad[:12])
    return f"{len(bad)} of {len(exp) * len(exp[0])} cells wrong: {cells}" + (" ..." if len(bad) > 12 else "")


def feedback(res, task):
    out = []
    if res.get("stdout"):
        s = res["stdout"]
        out.append("stdout:\n" + (s[:3000] + "\n[output truncated]" if len(s) > 3000 else s))
    if res.get("error"):
        out.append("error:\n" + res["error"])
    if res.get("checks") is not None:
        lines = []
        for i, (c, p) in enumerate(zip(res["checks"], task["train"])):
            lines.append(f"Example {i}: " + ("PASS" if c["ok"] else "FAIL - " + (c["err"] or diff(c["got"], p["output"]))))
        out.append("transform check:\n" + "\n".join(lines))
    elif not res.get("error"):
        out.append("transform is not defined yet.")
    return "\n\n".join(out) if out else "(no output)"


def select_prompt(task, j):
    parts = ["Demonstrations:"]
    for i, p in enumerate(task["train"]):
        parts.append(f"--Example {i}--\nINPUT:\n{json.dumps(p['input'])}\nOUTPUT:\n{json.dumps(p['output'])}")
    parts.append(f"--Test input--\n{json.dumps(task['test'][j]['input'])}")
    parts.append("Give the test output grid, then the transform(grid) program.")
    return "\n\n".join(parts)


CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def last_grid(text):
    for m in reversed(list(re.finditer(r"\[\s*\[[\d,\s\[\]]*\]\s*\]", text or ""))):
        try:
            g = json.loads(m.group(0))
            if isinstance(g, list) and g and all(isinstance(r, list) and r for r in g):
                return g
        except ValueError:
            continue
    return None


def post(base, body, timeout):
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def run_loop(a, tid, task, pass_no, seed, deadline, rec_out):
    sb = Sandbox(task)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_prompt(task)}]
    best = {"passed": -1, "tests": None}
    verified, tokens, turns, last_text = None, 0, 0, ""
    try:
        for turn in range(a.turns):
            left = deadline - time.time()
            if left < 60:
                break
            body = {"model": a.model, "messages": msgs, "max_tokens": a.turn_tokens, "temperature": a.temperature,
                    "top_p": 0.95, "top_k": 20, "seed": seed * 100 + turn,
                    "chat_template_kwargs": {"reasoning_effort": a.effort}}
            t0 = time.time()
            try:
                r = post(a.base_url, body, min(left, 3600))
            except Exception as e:  # noqa: BLE001 - e.g. context overflow: trim old reasoning once and retry
                if any(m.get("reasoning_content") for m in msgs):
                    for m in msgs:
                        m.pop("reasoning_content", None)
                    continue
                rec_out({"task": tid, "pass": pass_no, "turn": turn, "error": str(e)[:300]})
                break
            ch = r["choices"][0]
            msg = ch["message"]
            content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or ""
            usage = r.get("usage") or {}
            tokens += usage.get("completion_tokens") or 0
            turns += 1
            last_text = content
            rec_out({"task": tid, "test_index": 0, "pass": pass_no, "turn": turn, "usage": usage,
                     "finish": ch.get("finish_reason"), "seconds": round(time.time() - t0, 1)})
            msgs.append({"role": "assistant", "content": content, "reasoning_content": reasoning})
            # context budget: drop the oldest turns' reasoning first once the prompt nears the server's window
            if (usage.get("prompt_tokens") or 0) + 2 * a.turn_tokens > a.context_tokens:
                for m in msgs[2:-1]:
                    if m.get("reasoning_content"):
                        m["reasoning_content"] = ""
                        break
            code = CODE.findall(content)
            if not code:
                msgs.append({"role": "user", "content": "No ```python block found. End your reply with exactly one "
                                                        "python code block."})
                continue
            res = sb.ask({"op": "exec", "code": code[-1], "secs": a.exec_seconds}, a.exec_seconds * (len(task["train"]) + len(task["test"]) + 2) + 10)
            if res.get("dead"):
                break
            checks = res.get("checks") or []
            passed = sum(c["ok"] for c in checks)
            if checks and passed > best["passed"]:
                best = {"passed": passed, "tests": None, "turn": turn}
                if passed > 0:
                    ap = sb.ask({"op": "apply", "secs": a.exec_seconds}, a.exec_seconds * (len(task["test"]) + 2) + 10)
                    best["tests"] = ap.get("tests")
            if checks and passed == len(checks):
                verified = res.get("tests")
                break
            msgs.append({"role": "user", "content": feedback(res, task) + "\n\nContinue: fix the rule and end with "
                                                                            "one python block."})
    finally:
        sb.close()
    if verified is not None:
        outs, source = verified, "verified"
    elif best["tests"] is not None:
        outs, source = best["tests"], "partial"
    else:
        g = last_grid(last_text)
        outs, source = [g] + [None] * (len(task["test"]) - 1), "text" if g else "none"
    rec_out({"task": tid, "pass": pass_no, "loop": True, "source": source, "turns": turns, "tokens": tokens,
             "best_passed": best["passed"], "n_train": len(task["train"])})
    return outs, source


def judge(a, task, j, content):
    """Score one select reply: run its program on every demonstration. Returns (cands best first, summary fields)."""
    # the written answer, ignoring lists inside the program (an untagged fence holding only the grid is kept)
    direct = last_grid(CODE.sub(lambda m: "" if "def " in m.group(1) else m.group(0), content))
    cands, passed, prog = [], -1, None
    code = [c for c in CODE.findall(content) if "def " in c]
    if code:
        sb = Sandbox(dict(task, test=[task["test"][j]]))
        try:
            res = sb.ask({"op": "exec", "code": code[-1], "secs": a.exec_seconds},
                         a.exec_seconds * (len(task["train"]) + 2) + 10)
        finally:
            sb.close()
        checks = res.get("checks") or []
        passed = sum(c["ok"] for c in checks)
        if checks and passed == len(checks) and res.get("tests") and res["tests"][0] is not None:
            prog = res["tests"][0]
            cands.append(("verified", prog))
    if direct is not None and direct != prog:
        cands.append(("text", direct))
    return cands, {"source": cands[0][0] if cands else "none", "has_code": bool(code), "demos_passed": passed,
                   "n_train": len(task["train"]), "agree": prog is not None and prog == direct}


def run_select(a, tid, task, j, pass_no, seed, deadline, rec_out):
    """One request: direct answer + transform in the same reply. Returns ([(source, grid)] best first, saved): saved
    holds a request that hit its cap inside thinking with no answer, for --tail-resume."""
    left = deadline - time.time()
    if left < 60:
        return [], None
    body = {"model": a.model, "max_tokens": a.select_tokens, "temperature": a.temperature, "top_p": 0.95, "top_k": 20,
            "seed": seed, "chat_template_kwargs": {"reasoning_effort": a.effort},
            "messages": [{"role": "system", "content": SELECT_SYSTEM}, {"role": "user", "content": select_prompt(task, j)}]}
    t0 = time.time()
    try:
        r = post(a.base_url, body, min(left, 3600))
    except Exception as e:  # noqa: BLE001
        rec_out({"task": tid, "test_index": j, "pass": pass_no, "error": str(e)[:300]})
        return [], None
    ch = r["choices"][0]
    msg = ch["message"]
    content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = r.get("usage") or {}
    rec_out({"task": tid, "test_index": j, "pass": pass_no, "turn": 0, "usage": usage, "finish": ch.get("finish_reason"),
             "seconds": round(time.time() - t0, 1)})
    cands, info = judge(a, task, j, content)
    tokens = usage.get("completion_tokens") or 0
    saved = None
    if not cands and ch.get("finish_reason") == "length" and reasoning:
        saved = {"tid": tid, "j": j, "pass": pass_no, "seed": seed, "messages": body["messages"], "reasoning": reasoning,
                 "tokens": tokens}
    rec_out({"task": tid, "test_index": j, "pass": pass_no, "loop": True, "mode": "select", **info, "tokens": tokens,
             "capped": saved is not None})
    return cands, saved


def post_path(base, path, body, timeout=3600):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# the farm baseline's forced-answer phrase (direct_arm_r64farm FORCE_ANSWER), so a forced select answer reads the same
FORCE_ANSWER = "\n\nI must stop thinking now and give my final answer.\n</think>\n\n"


def resume_select(a, task, saved, deadline, rec_out):
    """--tail-resume for select mode, after every first pass: a request that hit --select-tokens inside thinking with
    no answer continues its own reasoning (chat prompt + reasoning as a raw completion) up to --tail-resume-total
    tokens in all; if it still thinks at that limit, FORCE_ANSWER closes the thinking and --tail-force-tokens are left
    for the answer grid and program. Mirrors the farm baseline's --tail-resume / --tail-force-tokens."""
    tid, j, p = saved["tid"], saved["j"], saved["pass"]
    rec = {"task": tid, "test_index": j, "pass": p, "turn": 1, "tail": True, "resumed": True,
           "first_pass_tokens": saved["tokens"]}
    if deadline - time.time() < 60:
        rec_out(dict(rec, finish="no_time"))
        return []
    kw = {"model": a.model}
    force = a.tail_force_tokens
    t0 = time.time()
    try:
        prompt = post_path(a.base_url, "/tokenize", {**kw, "messages": saved["messages"], "add_generation_prompt": True,
                                                     "chat_template_kwargs": {"reasoning_effort": a.effort}})["tokens"]
        text = saved["reasoning"]
        if "<think>" not in post_path(a.base_url, "/detokenize", {**kw, "tokens": prompt[-8:]}).get("prompt", ""):
            text = "<think>\n" + text  # the template did not open the think block, so the model wrote it itself
        reasoning = post_path(a.base_url, "/tokenize", {**kw, "prompt": text, "add_special_tokens": False})["tokens"]
        extra = min(a.tail_resume_total - saved["tokens"], a.context_tokens - len(prompt) - len(reasoning) - 64 - force)
        body = {**kw, "skip_special_tokens": False, "seed": saved["seed"], "temperature": a.temperature, "top_p": 0.95,
                "top_k": 20}
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        def add(u):
            for k in usage:
                usage[k] += (u or {}).get(k) or 0
        out_text, finish = "", "length"
        if extra >= 256:
            c = post_path(a.base_url, "/v1/completions", dict(body, prompt=prompt + reasoning, max_tokens=extra),
                          max(60, deadline - time.time()))
            out_text, finish = c["choices"][0].get("text") or "", c["choices"][0].get("finish_reason")
            add(c.get("usage"))
        forced = False
        if "</think>" not in out_text and finish == "length" and force > 0:
            more = post_path(a.base_url, "/tokenize", {**kw, "prompt": out_text + FORCE_ANSWER,
                                                       "add_special_tokens": False})["tokens"]
            f = post_path(a.base_url, "/v1/completions", dict(body, prompt=prompt + reasoning + more, max_tokens=force),
                          max(60, deadline - time.time()))
            out_text += FORCE_ANSWER + (f["choices"][0].get("text") or "")
            finish = f["choices"][0].get("finish_reason")
            add(f.get("usage"))
            forced = True
    except Exception as e:  # noqa: BLE001
        rec_out(dict(rec, error=str(e)[:300]))
        return []
    content = out_text.split("</think>", 1)[1].split("<|im_end|>", 1)[0] if "</think>" in out_text else ""
    rec_out(dict(rec, usage=usage, finish=finish, forced=forced, resume_tokens=max(0, extra),
                 seconds=round(time.time() - t0, 1)))
    cands, info = judge(a, task, j, content)
    rec_out({"task": tid, "test_index": j, "pass": p, "loop": True, "mode": "select", "tail": True, **info,
             "forced": forced, "tokens": saved["tokens"] + usage["completion_tokens"]})
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8042")
    ap.add_argument("--model", required=True)
    ap.add_argument("--targets", default=None)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--deadline-seconds", type=float, default=0)
    ap.add_argument("--hard-deadline-seconds", type=float, default=0)
    ap.add_argument("--context-tokens", type=int, default=98304)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--turn-tokens", type=int, default=16384)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--effort", default=None, choices=("xhigh", "medium", "low"),
                    help="default medium for --mode loop, xhigh for --mode select")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--exec-seconds", type=int, default=10)
    ap.add_argument("--mode", default="loop", choices=("loop", "select"))
    ap.add_argument("--select-tokens", type=int, default=65536)
    ap.add_argument("--tail-resume", action="store_true",
                    help="select mode: after every first pass, capped no-answer requests continue their own reasoning")
    ap.add_argument("--tail-resume-total", type=int, default=98304, help="first pass + resume tokens per output")
    ap.add_argument("--tail-force-tokens", type=int, default=4096,
                    help="tokens left for the forced answer grid + program after FORCE_ANSWER (0: no forcing)")
    a, _ = ap.parse_known_args()
    a.effort = a.effort or ("xhigh" if a.mode == "select" else "medium")
    ch = json.load(open(a.challenges))
    if a.targets:
        tids = sorted({t for t, _ in json.load(open(a.targets))})
    else:
        tids = sorted(ch)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = max(a.deadline_seconds, a.hard_deadline_seconds) or 10 ** 9
    deadline = time.time() + budget
    lock = threading.Lock()
    rec_f = open(out / "records.jsonl", "a")

    def rec_out(r):
        with lock:
            rec_f.write(json.dumps(r) + "\n")
            rec_f.flush()

    rank = {"verified": 0, "partial": 1, "text": 2}
    cands = {}  # (tid, test index) -> [(rank, pass, grid)]
    capped = []  # select mode: first-pass requests that hit their cap inside thinking (for --tail-resume)

    if a.mode == "select":
        jobs = [(tid, j, p) for p in range(1, a.passes + 1) for tid in tids for j in range(len(ch[tid]["test"]))]
    else:
        jobs = [(tid, None, p) for p in range(1, a.passes + 1) for tid in tids]  # all first passes before second ones

    def work(job):
        tid, j, p = job
        seed = a.seed_base + p * 7919 + sum(map(ord, tid)) % 1000
        if a.mode == "select":
            res, saved = run_select(a, tid, ch[tid], j, p, seed * 10 + j, deadline, rec_out)
            got = [(j, src, g) for src, g in res]
            if saved is not None:
                with lock:
                    capped.append(saved)
        else:
            outs, src = run_loop(a, tid, ch[tid], p, seed, deadline, rec_out)
            got = [(k, src, g) for k, g in enumerate(outs)]
        with lock:
            for k, src, g in got:
                if g is not None:
                    cands.setdefault((tid, k), []).append((rank.get(src, 3), p, g))
            write_submission()

    def write_submission():
        sub = {}
        for tid in tids:
            n = len(ch[tid]["test"])
            rows = []
            for j in range(n):
                # verified answers first, then partial, then text, pass order within
                cand = sorted(cands.get((tid, j), []), key=lambda x: (x[0], x[1]))
                picks = []
                for _, _, g in cand:
                    if g not in picks:
                        picks.append(g)
                rows.append({"attempt_1": picks[0] if picks else [[0]],
                             "attempt_2": picks[1] if len(picks) > 1 else (picks[0] if picks else [[0]])})
            sub[tid] = rows
        tmp = out / "submission.json.tmp"
        tmp.write_text(json.dumps(sub))
        tmp.replace(out / "submission.json")

    with lock:
        write_submission()
    def tail_work(saved):
        got = resume_select(a, ch[saved["tid"]], saved, deadline, rec_out)
        with lock:
            for src, g in got:
                cands.setdefault((saved["tid"], saved["j"]), []).append((rank.get(src, 3), saved["pass"], g))
            write_submission()

    with ThreadPoolExecutor(max(1, a.concurrency)) as ex:
        list(ex.map(work, jobs))
        if a.mode == "select" and a.tail_resume:  # like the baseline's tail: only once the first passes are done
            list(ex.map(tail_work, sorted(capped, key=lambda x: (x["pass"], x["tid"], x["j"]))))
    rec_f.close()


if __name__ == "__main__":
    main()
