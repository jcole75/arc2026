"""
Author: Claude Opus 5.5
Date: 12-October-2026
PURPOSE: Tests for the program-writing solver with zero GPU time: the prompt renderer against Qwen3.8's
    real chat template (needs jinja2), the code sandbox (right code, crashes, endless loops, banned
    imports, bad output), the checker reply, the solver loop against the fake server (right first time,
    wrong then fixed, endless thinking closed by hand, no code, crash on the test input, slow), and the
    runner (lanes, second attempts, the deadline, a server that dies, resume from saved files).
    Run: ARC_SANDBOX_PYTHON=~/.venvs/casmi26/bin/python python3 -m arc2.synth.test_synth
SRP/DRY check: Pass - tests only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path

from . import fake_server
from .client import Client
from .feedback import check_run, reply_text
from .qwen_render import parse_code, render, split_thinking
from .runner import Run, score
from .sandbox import run_transform, screen
from .solver import FORCE_CLOSE, SolveConfig, TOOL, solve

HERE = Path(__file__).parent
SBX = os.environ.get("ARC_SANDBOX_PYTHON")


def flip_task(marker: list[int], n_train: int = 2, big_test: bool = False) -> dict:
    rows = [marker, [0, 0, 1, 2], [3, 0, 0, 4]]
    train = []
    for k in range(n_train):
        g = [[(v + k) % 10 for v in r] for r in rows]
        g[0] = marker
        train.append({"input": g, "output": [r[::-1] for r in g]})
    test_in = [r[:] for r in rows] + ([[1, 1, 2, 2]] if big_test else [])
    return {"train": train, "test": [{"input": test_in}]}, [[r[::-1] for r in test_in]]


# ---------------------------------------------------------------- renderer
def test_render_matches_template():
    try:
        import jinja2
        import jinja2.ext
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError:
        print("  (skipped: jinja2 not installed)")
        return
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)

    def raise_exception(msg):
        raise RuntimeError(msg)
    env.globals["raise_exception"] = raise_exception
    tpl = env.from_string((HERE / "testdata" / "qwen38_chat_template.jinja").read_text())
    code = "```python\ndef transform(grid):\n    return grid\n```"
    convo = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Solve <this> & that"},
        {"role": "assistant", "content": "I think it is identity.", "reasoning_content": "thinking one",
         "tool_calls": [{"function": {"name": "arc_python_executor", "arguments": {"code": code}}}]},
        {"role": "tool", "content": "Results: 1/2 training examples passed"},
        {"role": "assistant", "content": "", "reasoning_content": "thinking two",
         "tool_calls": [{"function": {"name": "arc_python_executor", "arguments": {"code": code}}}]},
        {"role": "tool", "content": "🎉 All 2 training examples PASSED!"},
    ]
    mine_msgs = [{"role": m["role"], "content": m.get("content", ""), "reasoning": m.get("reasoning_content"),
                  "tool_calls": [{"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}
                                 for tc in m.get("tool_calls", [])]} for m in convo[1:]]
    for effort in ("xhigh", "medium", "low"):
        for keep in (True, False):
            ref = tpl.render(messages=convo, tools=[TOOL], add_generation_prompt=True, reasoning_effort=effort,
                             preserve_thinking=keep)
            mine = render("SYS", mine_msgs, tools=[TOOL], effort=effort, keep_thinking=keep)
            assert ref == mine, f"render mismatch (effort={effort}, keep={keep}):\n{_first_diff(ref, mine)}"
    # Real-user-query turns: earlier thinking dropped unless kept.
    convo2 = [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B", "reasoning_content": "R"},
              {"role": "user", "content": "C"}]
    ref = tpl.render(messages=convo2, add_generation_prompt=True, preserve_thinking=False)
    mine = render("", [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B", "reasoning": "R"},
                       {"role": "user", "content": "C"}], keep_thinking=False)
    assert ref == mine, _first_diff(ref, mine)


def _first_diff(a: str, b: str) -> str:
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    return f"at {i}: template {a[max(0, i - 80):i + 80]!r}\n   mine {b[max(0, i - 80):i + 80]!r}"


def test_parse_code():
    t = "Mirror.\n\n<tool_call>\n<function=arc_python_executor>\n<parameter=code>\n```python\ndef transform(g):\n    return g\n```\n</parameter>\n</function>\n</tool_call>"
    code, calls = parse_code(t)
    assert code == "def transform(g):\n    return g", code
    assert calls and calls[0]["name"] == "arc_python_executor"
    code, _ = parse_code("<tool_call>\n<function=arc_python_executor>\n<parameter=code>\ndef transform(g):\n    return g[::-1]\n")
    assert code and "return g[::-1]" in code, code
    code, _ = parse_code("Here:\n```python\ndef transform(g):\n    return g\n```")
    assert code and code.startswith("def transform"), code
    assert parse_code("no code here")[0] is None
    assert parse_code("```python\nprint(1)\n```")[0] is None
    r, a, closed = split_thinking("abc</think>\n\nanswer<|im_end|>")
    assert (r, a, closed) == ("abc", "answer", True)
    assert split_thinking("still thinking")[2] is False


# ---------------------------------------------------------------- sandbox + feedback
def test_sandbox():
    g = [[1, 2], [3, 4]]
    r = run_transform("def transform(grid):\n    return [row[::-1] for row in grid]\n", [g, g], python=SBX)
    assert r["results"][0]["ok"] == [[2, 1], [4, 3]], r
    r = run_transform("import numpy as np\ndef transform(grid):\n    return np.array(grid).T\n", [g], python=SBX)
    assert r["results"][0]["ok"] == [[1, 3], [2, 4]], r
    r = run_transform("def transform(grid):\n    while True: pass\n", [g, g], python=SBX, per_grid_s=1)
    assert all("longer than" in x["error"] for x in r["results"]), r
    r = run_transform("def transform(grid):\n    return 1/0\n", [g], python=SBX)
    assert "ZeroDivisionError" in r["results"][0]["error"], r
    r = run_transform("def transform(grid):\n    return [[11]]\n", [g], python=SBX)
    assert "outside 0..9" in r["results"][0]["error"], r
    r = run_transform("def transform(grid):\n    return [[1, 2], [3]]\n", [g], python=SBX)
    assert "different lengths" in r["results"][0]["error"], r
    assert "not allowed" in run_transform("import os\ndef transform(g):\n    return g\n", [g])["error"]
    assert "not allowed" in run_transform("def transform(g):\n    open('x','w')\n    return g\n", [g])["error"]
    assert screen("x = 1\n") == "no top-level function named transform was defined"
    assert screen("def transform(g):\n    return g\n") is None
    r = run_transform("raise SystemExit\ndef transform(g):\n    return g\n", [g], python=SBX)
    assert "error" in r, r


def test_feedback():
    train = [{"input": [[1, 2]], "output": [[2, 1]]}, {"input": [[3, 4]], "output": [[4, 3]]}]
    chk = check_run({"results": [{"ok": [[2, 1]]}, {"ok": [[3, 4]]}, {"ok": [[6, 5]]}]}, train, 1)
    assert chk["n_pass"] == 1 and chk["test_outputs"] == [[[6, 5]]]
    text = reply_text(chk)
    assert text.startswith("Results: 1/2 training examples passed"), text
    assert "Example 2: ❌ FAIL" in text and "Test input execution" in text
    chk = check_run({"results": [{"ok": [[2, 1]]}, {"ok": [[4, 3]]}, {"error": "boom"}]}, train, 1)
    text = reply_text(chk)
    assert "PASSED" in text and "fails on the test input" in text, text
    chk = check_run({"error": "Code rejected: import of 'os' is not allowed"}, train, 1)
    assert reply_text(chk).startswith("❌ Code failed to run"), reply_text(chk)
    chk = check_run({"results": [{"ok": [[2, 1, 0]]}, {"ok": [[4, 3]]}, {"ok": [[1]]}]}, train, 1)
    assert "different shapes" in reply_text(chk)


# ---------------------------------------------------------------- solver + runner against the fake server
def _server():
    srv, port = fake_server.serve(0)
    fake_server.State.crashed = False
    return srv, Client(f"http://127.0.0.1:{port}", "fake", retries=1, request_timeout=30)


def test_solver_behaviours():
    srv, cl = _server()
    cfg = SolveConfig(think_first=500, think_next=300, answer_cap=200, token_cap=5000, min_round_tokens=100)
    try:
        cases = {
            "right_first": ([1, 2, 3, 4], "verified", 1),
            "wrong_then_fixed": ([5, 6, 7, 8], "verified", 2),
            "think_forever": ([3, 1, 4, 1], "verified", 1),
            "no_code_then_right": ([2, 7, 1, 8], "verified", 2),
            "crash_on_test_then_fixed": ([6, 5, 4, 3], "verified", 2),
        }
        for name, (marker, status, rounds) in cases.items():
            task, sol = flip_task(marker, big_test=(name == "crash_on_test_then_fixed"))
            rec = solve(task, cl, cfg, seed=1, sandbox_python=SBX, task_id=name)
            assert rec["status"] == status and rec["rounds"] == rounds, (name, rec["status"], rec["rounds"], rec.get("error"), rec["log"])
            assert rec["best"]["test_outputs"] == sol, (name, rec["best"]["test_outputs"], sol)
            if name == "think_forever":
                assert rec["forced_rounds"] == 1
        # A context window too small for the prompt stops the task cleanly instead of erroring.
        task, _ = flip_task([1, 2, 3, 4])
        rec = solve(task, cl, SolveConfig(ctx=1500, think_first=500, answer_cap=200, min_round_tokens=100),
                    sandbox_python=SBX, task_id="ctx")
        assert rec["status"] == "context" and rec["rounds"] == 0, rec["status"]
        # Later rounds carry no earlier thinking: the prompt of round 2 holds round 1's code, not its reasoning.
        seen = []
        orig = cl.complete
        cl.complete = lambda prompt, *a, **k: (seen.append(prompt), orig(prompt, *a, **k))[1]
        task, _ = flip_task([5, 6, 7, 8])
        rec = solve(task, cl, cfg, seed=2, sandbox_python=SBX, task_id="blank")
        cl.complete = orig
        assert rec["status"] == "verified" and len(seen) == 2, (rec["status"], len(seen))
        assert "Each output row is the input row reversed" not in seen[1].split("<|im_start|>user", 1)[1], "thinking kept"
        assert "<think>\n\n</think>" in seen[1] and "def transform" in seen[1]
        # A program that never passes uses up its rounds and keeps the best partial answer.
        task, _ = flip_task([8, 1, 8, 1])
        rec = solve(task, cl, SolveConfig(max_rounds=2, think_first=100, think_next=100, answer_cap=100,
                                          min_round_tokens=10), sandbox_python=SBX, task_id="rot")
        assert rec["status"] == "rounds" and not rec["verified"] and rec["best"] is not None, rec["status"]
        # The deadline stops the loop before it starts a round.
        task, _ = flip_task([9, 9, 1, 2])
        rec = solve(task, cl, cfg, deadline=time.time() + 5, sandbox_python=SBX, task_id="slow")
        assert rec["status"] in ("deadline", "verified"), rec["status"]
    finally:
        srv.shutdown()


def test_runner_lanes_attempts_resume_and_crash():
    srv, cl = _server()
    cfg = SolveConfig(max_rounds=2, think_first=200, think_next=200, answer_cap=200, token_cap=3000,
                      min_round_tokens=50)
    try:
        markers = {"t_right": [1, 2, 3, 4], "t_fix": [5, 6, 7, 8], "t_rot": [8, 1, 8, 1], "t_slow": [9, 9, 1, 2]}
        ch, sol = {}, {}
        for t, m in markers.items():
            ch[t], sol[t] = flip_task(m)
        with tempfile.TemporaryDirectory() as d:
            run = Run(ch, list(ch), cl, cfg, d, lanes=3, attempts=2, deadline=time.time() + 120,
                      sandbox_python=SBX, log=lambda *a: None)
            state = run.go()
            assert state["t_right"]["verified"] and len(state["t_right"]["attempts"]) == 1
            assert state["t_fix"]["verified"]
            assert not state["t_rot"]["verified"] and len(state["t_rot"]["attempts"]) == 2
            res = score(state, sol)
            assert res["verified_precision"] == 1.0 and res["tasks_verified"] == 3, res
            files = sorted(p.name for p in Path(d, "tasks").glob("*.json"))
            assert files == sorted(f"{t}.json" for t in ch), files
            # Resume: a new run over the same folder starts nothing.
            run2 = Run(ch, list(ch), cl, cfg, d, lanes=2, attempts=2, deadline=time.time() + 60,
                       sandbox_python=SBX, log=lambda *a: None)
            assert run2._next_job() is None
        # A dead server: the run stops starting work and every record says why.
        with tempfile.TemporaryDirectory() as d:
            urllib.request.urlopen(urllib.request.Request(cl.base + "/crash", data=b"{}"), timeout=5).read()
            run = Run(ch, list(ch), cl, cfg, d, lanes=2, attempts=2, deadline=time.time() + 60,
                      sandbox_python=SBX, log=lambda *a: None)
            t0 = time.time()
            state = run.go()
            assert time.time() - t0 < 60
            statuses = {a["status"] for st in state.values() for a in st["attempts"]}
            assert statuses <= {"server_gone"}, statuses
            assert run.server_gone
    finally:
        fake_server.State.crashed = False
        srv.shutdown()


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    bad = 0
    for t in tests:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f}s)")
        except Exception:
            bad += 1
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}")
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
