"""
Author: Claude Opus 5.5 (autoresearch-arena session); landing-scorer checks by Claude Fable 5.1 Medium
Date: 12-October-2026, 16-October-2026
PURPOSE: Laptop test of the long-thinking notebook build_longthink.py produces (no GPU, no Kaggle time): its
    pipeline, vote and natural-first cells are exec'd as jethro_vote_run.py does, against a fake raw-completions
    server that thinks, closes naturally and answers right on some tasks, and runs to the cap on others (which the
    notebook must force-close and still parse). Checks the natural-first ballot (a natural right answer outranks
    forced wrong ones), the context clamp, the samples-per-task rule and a valid Kaggle submission; then the commit
    run's measuring stick (_evalbench) on a short clock with a fake /metrics.
    Run: python3 test_longthink.py   (needs port 8000 free; the eval files from ACC_DATA)
SRP/DRY check: Pass - test only.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("ACC_DATA", "/Volumes/Samsung 9100 SSD/kaggle/arc2"))
SOL = json.loads((DATA / "arc-agi_evaluation_solutions.json").read_text())
CH = json.loads((DATA / "arc-agi_evaluation_challenges.json").read_text())
STATE = {"gen": 0.0, "calls": 0, "max_seen": 0}
LOCK = threading.Lock()


def answer_text(tid, right):
    sol = SOL[tid]
    slots = {}
    for i, g in enumerate(sol):
        slots[f"attempt_{i + 1}"] = g if right else [[(c + 1) % 10 for c in row] for row in g]
    if len(sol) == 1:
        slots["attempt_2"] = [[0]]
    return json.dumps({tid: slots})


class Fake(BaseHTTPRequestHandler):
    """Raw completions: tasks whose id starts with 0-7 think briefly and answer right; others think to the cap."""

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200, ctype="application/json"):
        b = (obj if isinstance(obj, str) else json.dumps(obj)).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/metrics":
            return self._json(f'vllm:generation_tokens_total{{m="q"}} {STATE["gen"]}\n'
                              'vllm:num_requests_running{m="q"} 2\nvllm:kv_cache_usage_perc{m="q"} 0.4\n',
                              ctype="text/plain")
        self._json({"data": [{"id": "qwen3.8-27b"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self._json({"count": len(body["prompt"]) // 4, "tokens": []})
        prompt, mt = body["prompt"], int(body["max_tokens"])
        with LOCK:
            STATE["calls"] += 1
            STATE["max_seen"] = max(STATE["max_seen"], mt)
        tid = re.search(r'\{"([0-9a-f]{8})":', prompt).group(1)
        time.sleep(0.05)
        if prompt.rstrip().endswith("</think>"):                    # forced close: answer, wrong
            text, fin = answer_text(tid, False), "stop"
        elif tid[0] in "01234567":
            text, fin = "Rule found.\n</think>\n\n" + answer_text(tid, True) + "<|im_end|>", "stop"
        else:
            text, fin = "hmm " * min(mt, 50), "length"
        with LOCK:
            STATE["gen"] += min(mt, 400)
        self._json({"choices": [{"text": text, "finish_reason": fin}],
                    "usage": {"completion_tokens": min(mt, 400)}})


def build(name, *extra):
    subprocess.run([sys.executable, str(HERE / "build_longthink.py"), "--name", name, *extra], check=True,
                   capture_output=True)
    d = Path("/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/longthink") / name
    nb = json.loads((d / "arc2-longthink.ipynb").read_text())
    return [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]


def load_cells(code, work, think_cap_ctx=None):
    # code cells: 0 setup, 1 server, 2 ready, 3 pipeline, 4 vote, 5 natural-first, 6 run
    g = {"__name__": "nb", "RUN_START_TS": time.time(), "DEADLINE_MIN": 30, "RUN_MODE": "submit",
         "CHALLENGES_PATH": str(DATA / "arc-agi_evaluation_challenges.json"),
         "SOLUTIONS_PATH": str(DATA / "arc-agi_evaluation_solutions.json"), "ARC_DATA": str(DATA),
         "MODEL_DIR": "/nonexistent"}
    cwd = os.getcwd()
    os.chdir(work)
    exec(code[3], g)
    g.update(SUBMISSION_FILE=str(work / "submission.json"), OUTPUT_DIR=str(work / "output"))
    exec(code[4], g)
    exec(code[5], g)
    os.chdir(cwd)
    g["VOTE_DIR"] = work / "votes"
    if think_cap_ctx:
        g["THINK_CAP"], g["CTX"] = think_cap_ctx
    return g


def main() -> int:
    srv = ThreadingHTTPServer(("127.0.0.1", 8000), Fake)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    code = build("t-test", "--lanes", "3", "--think-cap", "3000", "--max-samples", "3")
    ids = sorted(CH)
    tasks = {t: CH[t] for t in [t for t in ids if t[0] in "01234567"][:6] + [t for t in ids if t[0] in "89abcdef"][:6]}
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        g = load_cells(code, work, (3000, 9000))
        assert g["LANES"] == 3 and g["MAX_SAMPLES"] == 3 and g["STOP_NEW_SEC"] == 45 * 60
        g["STOP_NEW_SEC"] = 5
        g["install_natural_first"](g, tasks, g["VOTE_DIR"])
        ballot, sub = g["run_vote"](challenges=tasks, n_parallel=3, think_cap=3000, effort="xhigh")
        votes = {f.stem: [json.loads(l) for l in open(f)] for f in (work / "votes").glob("*.jsonl")}
        assert set(votes) == set(tasks), set(tasks) - set(votes)
        for t, rs in votes.items():
            natural = t[0] in "01234567"
            # natural-first: one natural finish settles after two samples; all-forced tasks draw a third
            assert len(rs) == (2 if natural else 3), (t, len(rs))
            assert all(r["forced"] != natural for r in rs), (t, rs)
            right = SOL[t][0] in (sub[t][0]["attempt_1"], sub[t][0]["attempt_2"])
            assert right == natural, (t, natural, sub[t][0])
        assert STATE["max_seen"] <= 9000, STATE["max_seen"]          # every request clamped to the context
        assert not g["validate_kaggle"](str(work / "submission.json"), tasks)
        print(f"PASS natural-first vote path: {len(votes)} tasks, {sum(map(len, votes.values()))} samples")

        eb = work / "eb"
        eb.mkdir()
        os.environ["LT_WORK"] = str(eb)
        g2 = load_cells(code, eb, (3000, 9000))
        real = g2["load_json"]
        g2["load_json"] = lambda p: ({t: CH[t] for t in list(tasks)[:3] + list(tasks)[6:9]}
                                     if str(p).endswith("evaluation_challenges.json") else real(p))
        g2["ADMIT_KV"] = 0.85                     # the fake reports 40% KV use, so admission lets every sample in
        g2["_evalbench"](1.0)
        res = json.loads((eb / "evalbench.json").read_text())
        assert res["finished_samples"] >= 6 and res["natural_right"] == res["natural"] > 0, res
        assert res["forced_right"] == 0, res
        assert res["admit_kv"] == 0.85 and res["admission"]["waits"] == 0, res
        assert res["tasks_right"] >= 1 and res["tasks_right_per_hour"] > 0, res
        tl = [json.loads(l) for l in (eb / "timeline.jsonl").read_text().splitlines()]
        assert sum(1 for r in tl if not r.get("snapshot")) == res["finished_samples"], (len(tl), res["finished_samples"])
        assert any(r.get("snapshot") and r["tasks_right"] >= 1 for r in tl), tl[-2:]
        print(f"PASS evalbench: {res['finished_samples']} samples, natural {res['natural']} right "
              f"{res['natural_right']}, windows {res['windows']}")
        # the five-minute windows, on a made-up trace: 16 lanes, 400 tok/s, 4.5 tokens a step, two preemptions
        tr = []
        for i in range(41):                          # one sample every 15 s for 10 minutes
            ts = 60 + 15 * i
            tr.append((ts, {"vllm:generation_tokens_total": 400.0 * ts, "vllm:prompt_tokens_total": 50.0 * ts,
                            "vllm:spec_decode_num_drafts_total": 16 * 400.0 / 4.5 / 16 * ts,
                            "vllm:spec_decode_num_accepted_tokens_total": 3.5 * 400.0 / 4.5 * ts,
                            "vllm:num_preemptions_total": 2.0 if ts > 400 else 0.0,
                            "vllm:num_requests_running": 16.0, "vllm:num_requests_waiting": 0.0,
                            "vllm:kv_cache_usage_perc": 0.5}))
        w = g2["_eb_windows"](tr)
        assert len(w) == 2 and all(abs(x["tok_s"] - 400) < 1 and abs(x["prompt_tok_s"] - 50) < 1 for x in w), w
        assert all(abs(x["accept_len"] - 4.5) < 0.01 and x["running"] == 16 and x["kv"] == 0.5 for x in w), w
        assert [x["preemptions"] for x in w] == [0.0, 2.0], w     # windows 60-360 s and 360-660 s
        print(f"PASS evalbench windows: {w}")
    srv.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
