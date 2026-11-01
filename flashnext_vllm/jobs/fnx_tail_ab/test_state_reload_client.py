"""Offline check of direct_arm_reload.py --state-reload against a mock vLLM server (character tokenizer, Qwen-style chat
template with a think block, two DP engines by the X-data-parallel-rank header):
  every saved turn's ids are recorded server-side (prompt + output + <|im_end|>), and every continuation must send
  exactly those ids + "\\n<|im_start|>user\\n...<|im_end|>\\n" + the generation prompt, with arc2_load, to the engine
  that ran the turn. Covers single-output second guesses, a 3-input chain (each step continues the previous one and
  its own second guess forks from it), and the tail pass's follow-up.
Run: python -I test_state_reload_client.py"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPECIAL = {"<|im_start|>": 900001, "<|im_end|>": 900002, "<|endoftext|>": 900003}
INV = {v: k for k, v in SPECIAL.items()}
GEN = "<|im_start|>assistant\n<think>\n"


def tokenize(text):
    out, i = [], 0
    while i < len(text):
        for s, v in SPECIAL.items():
            if text.startswith(s, i):
                out.append(v)
                i += len(s)
                break
        else:
            out.append(ord(text[i]))
            i += 1
    return out


def detok(ids):
    return "".join(INV.get(t, chr(t)) for t in ids)


def render(messages, gen):
    s = ""
    for m in messages:
        body = m.get("content") or ""
        if m["role"] == "assistant" and m.get("reasoning_content"):
            body = "<think>\n" + m["reasoning_content"] + "\n</think>\n\n" + body
        s += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
    return s + (GEN if gen else "")


STATE = {"saves": {}, "loads": [], "errors": [], "chat": 0, "comp": 0, "lock": threading.Lock()}


CAPTEST = os.environ.get("CAPTEST") == "1"  # first passes think long: the client's --adaptive-cap stops them


def answer_text(n, first=False):
    return ("x" * 150 if CAPTEST and first else "") + f"thinking about it {n}\n</think>\n\n[[1, 2], [3, {n % 10}]]"


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _stream(self, chunks):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for c in chunks:
            self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        eng = self.headers.get("X-data-parallel-rank")
        xa = body.get("vllm_xargs") or {}
        if self.path == "/tokenize":
            if "messages" in body:
                ids = tokenize(render(body["messages"], body.get("add_generation_prompt")))
            else:
                ids = tokenize(body["prompt"])
            return self._json({"tokens": ids, "count": len(ids), "max_model_len": 98304})
        if self.path == "/detokenize":
            return self._json({"prompt": detok(body["tokens"])})
        with STATE["lock"]:
            n = STATE["chat"] + STATE["comp"]
            STATE["chat" if "chat" in self.path else "comp"] += 1
        text = answer_text(n, first=self.path == "/v1/chat/completions")
        out_ids = tokenize(text) + [SPECIAL["<|im_end|>"]]
        finish = "stop"
        if body.get("max_tokens") and len(out_ids) > body["max_tokens"]:  # vLLM stops at max_tokens: "length"
            out_ids, finish = out_ids[:body["max_tokens"]], "length"
            text = detok(out_ids)
        if self.path == "/v1/chat/completions":
            prompt = tokenize(render(body["messages"], True))
        else:
            prompt = list(body["prompt"])
            if xa.get("arc2_load"):
                key = xa["arc2_load"]
                with STATE["lock"]:
                    saved = STATE["saves"].get(key)
                    if saved is None:
                        STATE["errors"].append(f"load of unknown {key}")
                    else:
                        ok = prompt[:len(saved["ids"])] == saved["ids"]
                        tail = detok(prompt[len(saved["ids"]):])
                        if not ok:
                            STATE["errors"].append(f"{key}: prefix differs")
                        if saved.get("capped"):  # a capped turn continues as it stands
                            if tail:
                                STATE["errors"].append(f"{key}: capped turn continued with {tail[:40]!r}")
                        elif not (tail.startswith("\n<|im_start|>user\n") and tail.endswith("<|im_end|>\n" + GEN)):
                            STATE["errors"].append(f"{key}: new turn {tail[:60]!r}...{tail[-40:]!r}")
                        if saved["eng"] != eng:
                            STATE["errors"].append(f"{key}: saved on engine {saved['eng']}, loaded on {eng}")
                        STATE["loads"].append(key)
        # the server keeps a stopped turn for arc2_save_uses continuations, a length-capped one only with arc2_save_cap
        keep = (finish == "stop" and int(xa.get("arc2_save_uses", 1) or 0) > 0) or (finish == "length" and xa.get("arc2_save_cap"))
        if xa.get("arc2_save") and keep:
            with STATE["lock"]:
                STATE["saves"][xa["arc2_save"]] = {"ids": prompt + out_ids, "eng": eng, "uses": xa.get("arc2_save_uses"),
                                                   "capped": finish == "length"}
                STATE["capped_n"] = STATE.get("capped_n", 0) + (finish == "length")
        if body.get("stream"):
            if self.path == "/v1/chat/completions":
                reasoning, _, content = text.partition("</think>")
                chunks = [{"prompt_token_ids": prompt if body.get("return_token_ids") else None, "choices": []}]
                chunks += [{"choices": [{"delta": {"reasoning": reasoning}, "token_ids": out_ids[:len(tokenize(reasoning))]}]},
                           {"choices": [{"delta": {"content": content}, "token_ids": out_ids[len(tokenize(reasoning)):],
                                         "finish_reason": finish}]}]
            else:
                half = len(text) // 2
                chunks = [{"choices": [{"text": text[:half], "token_ids": out_ids[:half]}]},
                          {"choices": [{"text": text[half:], "token_ids": out_ids[half:], "finish_reason": finish}]}]
            chunks.append({"choices": [], "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(out_ids),
                                                    "total_tokens": len(prompt) + len(out_ids)}})
            return self._stream(chunks)
        reasoning, _, content = text.partition("</think>")
        if self.path == "/v1/chat/completions":
            return self._json({"prompt_token_ids": prompt, "choices": [{"message": {"content": content, "reasoning": reasoning},
                                                                       "finish_reason": "stop", "token_ids": out_ids}],
                               "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(out_ids)}})
        return self._json({"choices": [{"text": text, "finish_reason": "stop"}], "usage": {}})


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    tmp = Path(tempfile.mkdtemp())
    grid = [[1, 2], [3, 4]]
    ch = {"single": {"train": [{"input": grid, "output": grid}], "test": [{"input": grid}]},
          "chain3": {"train": [{"input": grid, "output": grid}], "test": [{"input": grid}] * 3}}
    (tmp / "ch.json").write_text(json.dumps(ch))
    (tmp / "tpl.txt").write_text("Solve.\n{training_examples}\n{test_input}\nYour response:")
    cmd = [sys.executable, str(HERE / "direct_arm_reload.py"), "--challenges", str(tmp / "ch.json"),
           "--out", str(tmp / "out"), "--base-url", f"http://127.0.0.1:{port}", "--model", "fnx",
           "--max-tokens", "65536", "--attempts", "1", "--concurrency", "3", "--template", str(tmp / "tpl.txt"),
           "--chain-tests", "--context-tokens", "98304", "--second-guess", "--second-guess-max-tokens", "16384",
           "--adaptive-cap", "65536", "--adaptive-answer-tokens", "6144", "--temperature", "0.6",
           "--tail-pass", "--tail-priority", "finish", "--tail-max-tries", "1", "--min-useful-tokens", "1024",
           "--tail-min-tokens", "1024", "--state-reload", "--dp-engines", "2"]
    if CAPTEST:  # cap at 60 tokens; CAPTEST_CUT=1: one lane, so main jobs wait and capped passes are cut for the tail
        cut = os.environ.get("CAPTEST_CUT") == "1"
        cmd = [x if not (x == "65536" and cmd[i - 1] == "--adaptive-cap") else "60" for i, x in enumerate(cmd)]
        cmd += ["--tail-resume", "--tail-resume-total", "98304", "--tail-force-tokens", "0"] + \
            (["--concurrency", "1"] if cut else [])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit("client failed")
    recs = [json.loads(x) for x in (tmp / "out" / "records.jsonl").read_text().splitlines() if x.strip()]
    sg = [x for x in recs if x.get("second_guess")]
    chained = [x for x in recs if (x.get("chain_step") or 0) > 0]
    reloaded = [x for x in recs if x.get("reload")]
    print({"records": len(recs), "second_guesses": len(sg), "chained": len(chained), "reloaded": len(reloaded),
           "saves": len(STATE["saves"]), "loads": len(STATE["loads"]), "errors": STATE["errors"][:5]})
    assert not STATE["errors"], STATE["errors"]
    if CAPTEST:
        first = [x for x in recs if not x.get("second_guess") and not x.get("tail") and not x.get("skipped")]
        inplace = [x for x in recs if (x.get("adaptive") or {}).get("in_place_reload")]
        resumed = [x for x in recs if x.get("resumed")]
        capped = STATE.get("capped_n", 0)  # (an in-place continuation saves again under the same key)
        print("CAPTEST", {"first": len(first), "in_place": len(inplace), "resumed": len(resumed),
                          "resumed_reloaded": sum(bool(x.get("reload")) for x in resumed), "capped_saves": capped})
        assert capped, "no length-capped save"
        assert all(x.get("reload") for x in resumed), [x for x in resumed if not x.get("reload")]
        if os.environ.get("CAPTEST_CUT") == "1":
            assert resumed, "nothing cut and resumed"
        else:
            assert len(inplace) >= 2, inplace  # the chat first passes (chained steps go to /v1/completions)
        assert all(x.get("parsed") for x in first + resumed if x.get("finish") != "length"), first + resumed
        print("STATE RELOAD CAP CHECK OK")
        return
    assert all(x.get("reload") for x in sg + chained), [x for x in sg + chained if not x.get("reload")]
    assert len(chained) == 2 and len(sg) >= 4, (len(chained), len(sg))
    uses = {k: v["uses"] for k, v in STATE["saves"].items()}
    assert sorted(uses.values()).count(2) == 2, uses  # chain steps 0 and 1: their second guess + the next input
    assert all(x.get("parsed") for x in recs if "skipped" not in x), [x for x in recs if not x.get("parsed")]
    sub = json.loads((tmp / "out" / "submission.json").read_text())
    assert len(sub["chain3"]) == 3 and all(s.get("attempt_1") for s in sub["chain3"]), sub
    srv.shutdown()
    print("STATE RELOAD CLIENT CHECK OK")


if __name__ == "__main__":
    main()
