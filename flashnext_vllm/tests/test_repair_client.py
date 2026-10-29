"""Test jobs/fnx_repair/repair_client.py (gen / nll / compare) against a stub /v1/completions server.
Needs transformers and a Flash-Next tokenizer dir (FNX_TOKENIZER, default Son's local copy).
Run: python tests/test_repair_client.py"""
import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arc2vllm"))
sys.path.insert(0, str(ROOT / "jobs" / "fnx_repair"))
import repair_client as rc  # noqa: E402

TOKENIZER = os.environ.get("FNX_TOKENIZER", r"D:\codex-work\rl-20261001\hf-flashnext")
GEN = list(range(100, 140))
STATE = {"student": False, "seen": []}


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        STATE["seen"].append(body)
        ids = body["prompt"]
        if body.get("prompt_logprobs"):
            pl = [None]
            for i in range(1, len(ids)):
                tok = ids[i]
                lp = -0.5 - (0.25 if STATE["student"] and i % 2 else 0.0)
                entry = {str(tok): {"logprob": lp, "rank": 1 if tok % 3 else 2}}
                if tok % 3 == 0:
                    entry["7"] = {"logprob": -0.1, "rank": 1}
                pl.append(entry)
            out = {"choices": [{"text": "", "prompt_logprobs": pl, "finish_reason": "length"}]}
        else:
            assert body["return_token_ids"] and isinstance(ids, list) and isinstance(ids[0], int)
            out = {"choices": [{"text": "x", "token_ids": GEN, "finish_reason": "stop"}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ch = {"t1": {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]},
              "t2": {"train": [{"input": [[0, 1]], "output": [[1, 0]]}], "test": [{"input": [[1, 1]]}]}}
        (tmp / "ch.json").write_text(json.dumps(ch))
        (tmp / "tasks.json").write_text(json.dumps(["t1", "t2", "missing"]))
        gen = tmp / "gen.jsonl"
        rc.main(["gen", base, TOKENIZER, str(tmp / "ch.json"), str(tmp / "tasks.json"), str(gen), "--concurrency", "2"])
        rows = [json.loads(l) for l in gen.read_text().splitlines()]
        assert sorted(r["task"] for r in rows) == ["t1", "t2"]
        assert all(r["gen_ids"] == GEN and r["finish"] == "stop" for r in rows)
        rc.main(["gen", base, TOKENIZER, str(tmp / "ch.json"), str(tmp / "tasks.json"), str(gen)])  # resume: no new rows
        assert len(gen.read_text().splitlines()) == 2
        rc.main(["nll", base, str(gen), str(tmp / "t.jsonl")])
        STATE["student"] = True
        rc.main(["nll", base, str(gen), str(tmp / "s.jsonl")])
        t = [json.loads(l) for l in (tmp / "t.jsonl").read_text().splitlines()]
        assert all(len(r["lp"]) == len(GEN) for r in t)
        assert t[0]["top"][GEN.index(102)] == 7 and t[0]["top"][GEN.index(101)] == 101  # rank-1 entry
        rc.main(["compare", str(tmp / "t.jsonl"), str(tmp / "s.jsonl"), str(tmp / "c.json")])
        c = json.loads((tmp / "c.json").read_text())
        assert c["samples"] == 2 and c["positions"] == 2 * len(GEN)
        assert abs(c["dnll"] - 0.125) < 1e-9, c["dnll"]  # every other position is 0.25 nats worse
        assert c["top1_agree"] == 1.0
        prompt = STATE["seen"][0]["prompt"]
        assert len(prompt) > 50  # the chat template (reasoning-effort system line + ARC template) went in as ids
    srv.shutdown()
    print("ok")


if __name__ == "__main__":
    main()
