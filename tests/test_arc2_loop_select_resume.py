"""arc2_loop --mode select --tail-resume: a first pass that hits its cap inside thinking with no answer continues its own
reasoning as a raw completion after every first pass; if it is still thinking at the limit, FORCE_ANSWER closes the
thinking and the forced reply's program and grid are judged like a first-pass reply."""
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
ANSWER = "Answer:\n[[3, 0], [4, 0]]\n```python\ndef transform(g):\n    return [r[::-1] for r in g]\n```"


def serve(completions, seen):
    """chat: always capped inside thinking; /tokenize: one token per character; /v1/completions: scripted."""
    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            if self.path == "/v1/chat/completions":
                out = {"choices": [{"message": {"content": "", "reasoning_content": "long thinking " * 10},
                                    "finish_reason": "length"}],
                       "usage": {"prompt_tokens": 100, "completion_tokens": body["max_tokens"]}}
            elif self.path == "/tokenize":
                text = body.get("prompt") or "chat prompt <think>\n"
                out = {"tokens": list(range(len(text)))}
            elif self.path == "/detokenize":
                out = {"prompt": "<|im_start|>assistant\n<think>\n"}
            else:
                n = sum(1 for p, _ in seen if p == "/v1/completions")
                text, finish = completions[min(n - 1, len(completions) - 1)]
                out = {"choices": [{"text": text, "finish_reason": finish}],
                       "usage": {"prompt_tokens": 500, "completion_tokens": 40, "total_tokens": 540}}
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


def run(tmp_path, completions, extra=("--tail-resume",)):
    seen = []
    srv = serve(completions, seen)
    ch = tmp_path / "c.json"
    ch.write_text(json.dumps(TASK))
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts/arc2_loop.py"), "--challenges", str(ch), "--out", str(out),
                    "--base-url", f"http://127.0.0.1:{srv.server_port}", "--model", "m", "--mode", "select",
                    "--passes", "1", "--select-tokens", "1000", "--tail-resume-total", "3000",
                    "--deadline-seconds", "300", *extra], check=True, timeout=120)
    srv.shutdown()
    sub = json.loads((out / "submission.json").read_text())
    recs = [json.loads(l) for l in (out / "records.jsonl").read_text().splitlines()]
    return seen, sub, recs


def test_capped_output_resumes_its_reasoning(tmp_path):
    seen, sub, recs = run(tmp_path, [("more thinking</think>\n\n" + ANSWER, "stop")])
    comp = [b for p, b in seen if p == "/v1/completions"]
    assert len(comp) == 1, "answered within the resume budget: no forcing"
    assert comp[0]["max_tokens"] == 3000 - 1000, "resume gets the rest of --tail-resume-total"
    assert comp[0]["prompt"][-1] == len("long thinking " * 10) - 1, "prompt = chat prompt + its own reasoning tokens"
    assert sub["t1"][0]["attempt_1"] == [[0, 3], [4, 0]], "the resumed program passes every demo and wins"
    first = [r for r in recs if r.get("loop") and not r.get("tail")][0]
    tail = [r for r in recs if r.get("loop") and r.get("tail")][0]
    assert first["capped"] and first["source"] == "none"
    assert tail["source"] == "verified" and not tail["forced"] and tail["tokens"] == 1000 + 40
    req = [r for r in recs if r.get("tail") and not r.get("loop")][0]
    assert req["usage"]["completion_tokens"] == 40 and req["resumed"], "resume usage is counted for the scorer"


def test_still_thinking_at_limit_gets_forced_answer(tmp_path):
    seen, sub, recs = run(tmp_path, [("still thinking", "length"), (ANSWER, "stop")])
    comp = [b for p, b in seen if p == "/v1/completions"]
    assert len(comp) == 2 and comp[1]["max_tokens"] == 4096, "forced call gets --tail-force-tokens"
    forced_prompt_extra = len("still thinking" + "\n\nI must stop thinking now and give my final answer.\n</think>\n\n")
    assert len(comp[1]["prompt"]) == len(comp[0]["prompt"]) + forced_prompt_extra
    assert sub["t1"][0]["attempt_1"] == [[0, 3], [4, 0]]
    tail = [r for r in recs if r.get("loop") and r.get("tail")][0]
    assert tail["forced"] and tail["source"] == "verified"
    req = [r for r in recs if r.get("tail") and not r.get("loop")][0]
    assert req["usage"]["completion_tokens"] == 80, "both resume calls are counted"


def test_without_flag_capped_output_stays_unanswered(tmp_path):
    seen, sub, recs = run(tmp_path, [("x", "stop")], extra=())
    assert not [p for p, _ in seen if p != "/v1/chat/completions"]
    assert sub["t1"][0]["attempt_1"] == [[0]]
