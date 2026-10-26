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

    def request(self, messages, cap, seed, effort):
        kw = ({"enable_thinking": False} if effort == "off" else {"reasoning_effort": effort})
        body = {"model": self.a.model, "messages": messages, "max_tokens": cap, "seed": seed,
                "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                "chat_template_kwargs": {**kw, "preserve_thinking": self.a.arm == "P"}}
        t0 = time.time()
        r = post(self.a.base_url, body)
        c = r["choices"][0]
        msg = c["message"]
        return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
                "finish": c.get("finish_reason"), "usage": r.get("usage") or {}, "seconds": round(time.time() - t0, 1)}

    def one(self, t, j, idx):
        tr = json.load(gzip.open(self.src / "traces" / f"{t}_{j}_a1.json.gz", "rt"))
        task = self.ch[t]
        g1 = grid_of(tr["content"])
        history = list(tr["messages"]) + [{"role": "assistant", "content": tr["content"], "reasoning_content": tr["reasoning"]}]
        seed = 20261025 + idx * 10
        rec = {"task": t, "test_index": j, "arm": self.a.arm, "g1": g1, "turns": []}
        msgs = history + [{"role": "user", "content": PROGRAM_REQUEST}]
        r2 = self.request(msgs, self.a.program_cap, seed, self.a.program_effort)
        code = last_code(r2["content"])
        ex2 = execute(code, task, j) if code else None
        rec["turns"].append({"turn": 2, "finish": r2["finish"], "usage": r2["usage"], "seconds": r2["seconds"],
                             "has_code": bool(code), **({k: ex2[k] for k in ("train_passed", "train_total", "test_output", "test_error")} if ex2 else {})})
        conv = msgs + [{"role": "assistant", "content": r2["content"], "reasoning_content": r2["reasoning"]}]
        best = ex2 if ex2 and ex2["train_passed"] == ex2["train_total"] else None
        if ex2 and best is None and self.a.max_repairs > 0:
            if ex2["test_output"] is None:
                test_line = f"failed ({ex2['test_error']})"
            elif ex2["test_output"] == g1:
                test_line = "returned the same grid as your answer above"
            else:
                test_line = "returned a grid different from your answer above"
            fb = ("Harness check: your `transform` was executed on the training examples.\n" + "\n".join(ex2["lines"])
                  + f"\nOn the test input it {test_line}.\n\n" + FEEDBACK_TAIL)
            msgs3 = conv + [{"role": "user", "content": fb}]
            r3 = self.request(msgs3, self.a.repair_cap, seed + 1, self.a.repair_effort)
            code3 = last_code(r3["content"])
            ex3 = execute(code3, task, j) if code3 else None
            g3 = grid_of(r3["content"])
            rec["turns"].append({"turn": 3, "finish": r3["finish"], "usage": r3["usage"], "seconds": r3["seconds"],
                                 "has_code": bool(code3), "g3": g3,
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
        print(json.dumps({"task": t, "j": j, "arm": self.a.arm, "turns": len(rec["turns"]),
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
        body = {"model": a.model, "messages": msgs, "max_tokens": a.repair_cap, "seed": seed,
                "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                "chat_template_kwargs": {"reasoning_effort": a.repair_effort, "preserve_thinking": False}}
        t0 = time.time(); resp = post(a.base_url, body); c = resp["choices"][0]; m = c["message"]
        content = m.get("content") or ""
        code3 = last_code(content); ex3 = execute(code3, ch[t], j) if code3 else None
        turn = {"turn": 3, "finish": c.get("finish_reason"), "usage": resp.get("usage") or {}, "seconds": round(time.time() - t0, 1),
                "has_code": bool(code3), "g3": grid_of(content),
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
    i = sub.add_parser("isolated")
    i.add_argument("--from-arm", required=True); i.add_argument("--panel", required=True); i.add_argument("--out", required=True)
    i.add_argument("--challenges", default=str(HERE.parent / "data/arc-agi-2_evaluation_challenges.json"))
    i.add_argument("--base-url", default="http://127.0.0.1:18090"); i.add_argument("--model", default="q27")
    i.add_argument("--repair-cap", type=int, default=36864)
    i.add_argument("--concurrency", type=int, default=1)
    i.add_argument("--repair-effort", default="xhigh", choices=["xhigh", "medium", "low"])
    s = sub.add_parser("score")
    s.add_argument("--out", nargs="+", required=True); s.add_argument("--source")
    s.add_argument("--solutions", required=True)
    s.add_argument("--paired-p"); s.add_argument("--paired-i")
    a = ap.parse_args()
    if a.cmd == "run":
        Runner(a).run()
    elif a.cmd == "isolated":
        run_isolated(a)
    else:
        score(a)


if __name__ == "__main__":
    main()
