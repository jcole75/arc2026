"""arc2_loop: a mock chat server scripts a wrong transform, then a fixed one; the loop must execute the code, feed back
per-example diffs, stop once every demonstration passes, and submit transform(test_input)."""
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = {"t1": {"train": [{"input": [[1, 0], [0, 0]], "output": [[0, 1], [0, 0]]},
                         {"input": [[0, 0], [2, 0]], "output": [[0, 0], [0, 2]]}],
               "test": [{"input": [[3, 0], [0, 4]]}]}}
WRONG = "First idea.\n```python\ndef transform(g):\n    return g\nprint(len(train_inputs))\n```"
RIGHT = "The rows are mirrored left-right.\n```python\ndef transform(g):\n    return [r[::-1] for r in g]\n```"


def serve(replies, seen):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            text = replies[min(len(seen) - 1, len(replies) - 1)]
            out = {"choices": [{"message": {"content": text, "reasoning_content": "thinking %d" % len(seen)},
                                "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def run(tmp_path, replies, extra=(), task=TASK):
    seen = []
    srv = serve(replies, seen)
    tmp_path.mkdir(parents=True, exist_ok=True)
    ch = tmp_path / "c.json"
    ch.write_text(json.dumps(task))
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts/arc2_loop.py"), "--challenges", str(ch), "--out", str(out),
                    "--base-url", f"http://127.0.0.1:{srv.server_port}", "--model", "m", "--passes", "1",
                    "--turns", "4", "--deadline-seconds", "300", "--unused-flag", *extra], check=True, timeout=120)
    srv.shutdown()
    sub = json.loads((out / "submission.json").read_text())
    recs = [json.loads(l) for l in (out / "records.jsonl").read_text().splitlines()]
    return seen, sub, recs


def test_debugs_to_a_verified_program(tmp_path):
    seen, sub, recs = run(tmp_path, [WRONG, RIGHT])
    assert sub["t1"][0]["attempt_1"] == [[0, 3], [4, 0]]
    loop = [r for r in recs if r.get("loop")][0]
    assert loop["source"] == "verified" and loop["turns"] == 2
    second = seen[1]["messages"]
    fb = second[-1]["content"]
    assert "Example 0: FAIL" in fb and "(0,0) got 1 want 0" in fb, fb  # exact per-cell feedback
    assert second[2]["reasoning_content"] == "thinking 1", "earlier reasoning is carried into the next turn"


def test_without_a_passing_program_falls_back_to_text_grid(tmp_path):
    seen, sub, recs = run(tmp_path, ["I think it is [[9, 9], [9, 9]] but no code."], ("--turns", "2"))
    assert sub["t1"][0]["attempt_1"] == [[9, 9], [9, 9]]
    assert [r for r in recs if r.get("loop")][0]["source"] == "text"


TASK2 = {"t1": dict(TASK["t1"], test=[{"input": [[3, 0], [0, 4]]}, {"input": [[5, 6], [0, 0]]}])}


def test_select_prefers_verified_program_then_direct(tmp_path):
    # direct answer is wrong on the cell order; the program mirrors rows and passes every demonstration
    reply = "Rows are mirrored.\nAnswer:\n[[3, 0], [4, 0]]\n```python\ndef transform(g):\n    return [r[::-1] for r in g]\n```"
    seen, sub, recs = run(tmp_path, [reply], ("--mode", "select"), TASK2)
    assert len(seen) == 2, "one request per test input, no follow-up turn"
    assert seen[0]["chat_template_kwargs"]["reasoning_effort"] == "xhigh" and seen[0]["max_tokens"] == 65536
    assert "[[5, 6], [0, 0]]" in seen[1]["messages"][-1]["content"] or "[[5, 6], [0, 0]]" in seen[0]["messages"][-1]["content"]
    rows = sub["t1"]
    assert [r["attempt_1"] for r in rows] == [[[0, 3], [4, 0]], [[6, 5], [0, 0]]], "program output per test input"
    assert rows[0]["attempt_2"] == [[3, 0], [4, 0]], "direct answer kept as attempt_2 when it differs"
    loops = [r for r in recs if r.get("loop")]
    assert {r["source"] for r in loops} == {"verified"} and all(r["demos_passed"] == 2 for r in loops)


def test_select_falls_back_to_direct_when_program_fails(tmp_path):
    reply = "```\n[[1, 2], [3, 4]]\n```\n```python\ndef transform(g):\n    return g\n```"
    seen, sub, recs = run(tmp_path, [reply], ("--mode", "select"))
    assert sub["t1"][0]["attempt_1"] == [[1, 2], [3, 4]], "untagged answer fence survives; failing program is ignored"
    loop = [r for r in recs if r.get("loop")][0]
    assert loop["source"] == "text" and loop["demos_passed"] == 0 and loop["has_code"]
    seen, sub, recs = run(tmp_path / "b", ["no grid, no code"], ("--mode", "select"))
    assert [r for r in recs if r.get("loop")][0]["source"] == "none" and sub["t1"][0]["attempt_1"] == [[0]]


def test_persistent_namespace_and_timeout(tmp_path):
    keep = "```python\nhelper = lambda g: [r[::-1] for r in g]\n```"
    use = "```python\ndef transform(g):\n    return helper(g)\n```"
    seen, sub, recs = run(tmp_path, [keep, use])
    assert sub["t1"][0]["attempt_1"] == [[0, 3], [4, 0]], "names defined in earlier turns persist"
    hang = "```python\nwhile True:\n    pass\n```"
    seen, sub, recs = run(tmp_path, [hang, RIGHT], ("--exec-seconds", "2"))
    assert "TimeoutError" in seen[1]["messages"][-1]["content"]
    assert sub["t1"][0]["attempt_1"] == [[0, 3], [4, 0]]
