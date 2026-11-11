"""
Author: Claude Opus 5.5 (autoresearch-arena session)
Date: 12-October-2026
PURPOSE: Laptop tests of gen_traces.py and drift_probe.py against a fake vLLM server (no GPU): token-exact
    streaming to disk, the natural and forced-close paths with answer parsing by the notebook's own cells,
    and teacher-forced scoring plus the comparison metrics (a setting compared with itself is exact; a
    shifted setting moves by the shift). Run: python3 test_accuracy.py (needs the w4-vote notebook copy and
    the ARC-AGI-2 eval files; paths below, override with ACC_NB and ACC_DATA).
SRP/DRY check: Pass - tests only.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB = os.environ.get("ACC_NB", "/private/tmp/claude-501/-Users-macmini-GitHub-autoresearch-arena/"
                              "9f45443c-9d2e-4d35-a0dd-b9374122cd29/scratchpad/jethro_code/arc2-qwen38-w4-vote.ipynb")
DATA = os.environ.get("ACC_DATA", "/Volumes/Samsung 9100 SSD/kaggle/arc2")
SHIFT = {"value": 0.0}


class Fake(BaseHTTPRequestHandler):
    """Char-level tokens. A completion thinks in 'abc' cycles; when max_tokens leaves room it closes the
    thinking and answers [[1]] for the task id found in the prompt, otherwise it stops on length."""

    def log_message(self, *a):
        pass

    def _json(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._json({"data": [{"id": "qwen3.8-27b"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self._json({"tokens": [ord(c) for c in body["prompt"]], "count": len(body["prompt"])})
        ids = body["prompt"]
        if body.get("prompt_logprobs"):
            out = [None]
            for i in range(1, len(ids)):
                own = -0.1 - (i % 7) * 0.01 - SHIFT["value"]
                d = {str(ids[i]): {"logprob": own, "rank": 1 if i % 5 else 2}}
                if i % 5 == 0:
                    d["65"] = {"logprob": -0.05, "rank": 1}
                out.append(d)
            return self._json({"choices": [{"text": "x", "prompt_logprobs": out, "finish_reason": "length"}]})
        text = "".join(chr(t) for t in ids)
        m = re.search(r'\{"([0-9a-f]{8})":', text)
        tid = m.group(1) if m else "00000000"
        think = "abc" * 4000
        answer = "\n</think>\n\n" + json.dumps({tid: {"attempt_1": [[1]], "attempt_2": [[2]]}})
        if text.endswith("</think>\n\n"):          # forced close: answer only
            full, fin = json.dumps({tid: {"attempt_1": [[1]], "attempt_2": [[2]]}}), "stop"
        elif body["max_tokens"] >= len(think) + len(answer):
            full, fin = think + answer, "stop"
        else:
            full, fin = (think * 50)[: body["max_tokens"]], "length"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for k in range(0, len(full), 7):
            piece = full[k:k + 7]
            last = k + 7 >= len(full)
            ch = {"choices": [{"text": piece, "token_ids": [ord(c) for c in piece],
                               "finish_reason": fin if last else None}]}
            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def serve():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def run(cmd):
    p = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
    return p.stdout


def test_gen_and_drift():
    srv, base = serve()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "tasks.txt").write_text("2ba387bc bf45cf4b\n")
        (d / "data").mkdir()
        for f in ("arc-agi_evaluation_challenges.json", "arc-agi_evaluation_solutions.json"):
            (d / "data" / f).symlink_to(Path(DATA) / f)
        common = ["--tasks-file", str(d / "tasks.txt"), "--nb", NB, "--data", str(d / "data"), "--base", base,
                  "--lanes", "2"]
        run([str(HERE / "gen_traces.py"), str(d / "nat"), *common, "--think-cap", "20000"])
        run([str(HERE / "gen_traces.py"), str(d / "forced"), *common, "--think-cap", "50"])
        nat = json.load(gzip.open(d / "nat/traces/2ba387bc_0.json.gz", "rt"))
        assert nat["status"] == "done" and nat["natural"] and not nat["forced"], nat
        assert nat["payload"] and nat["right"] == 0.0, nat["payload"]
        assert "".join(chr(t) for t in nat["segments"][0]["ids"]) == nat["segments"][0]["text"]
        fo = json.load(gzip.open(d / "forced/traces/bf45cf4b_0.json.gz", "rt"))
        assert fo["forced"] and [s["kind"] for s in fo["segments"]] == ["think", "force_close", "answer"], fo["segments"]
        assert fo["payload"] is not None, fo
        out = d / "scores"
        SHIFT["value"] = 0.0
        run([str(HERE / "drift_probe.py"), "score", str(out), "--traces", str(d / "nat/traces"), "--label", "ctl",
             "--base", base, "--min-tokens", "10"])
        run([str(HERE / "drift_probe.py"), "score", str(out), "--traces", str(d / "nat/traces"), "--label", "ctl2",
             "--base", base, "--min-tokens", "10", "--lanes", "1"])
        SHIFT["value"] = 0.25
        run([str(HERE / "drift_probe.py"), "score", str(out), "--traces", str(d / "nat/traces"), "--label", "lossy",
             "--base", base, "--min-tokens", "10"])
        sys.path.insert(0, str(HERE))
        from drift_probe import compare
        same = compare(out / "ctl", out / "ctl2")["all"]
        assert same["mean_abs_dlogprob"] == 0 and same["top1_agree"] == 1.0, same
        moved = compare(out / "ctl", out / "lossy")
        assert abs(moved["all"]["mean_abs_dlogprob"] - 0.25) < 1e-3 and moved["traces"] == 2, moved
        assert moved["all"]["mean_logprob_b"] < moved["all"]["mean_logprob_a"], moved
        print(run([str(HERE / "drift_probe.py"), "compare", str(out / "ctl"), str(out / "lossy")]))
    srv.shutdown()


def main() -> int:
    bad = 0
    for t in [test_gen_and_drift]:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.0f}s)")
        except Exception:
            bad += 1
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
