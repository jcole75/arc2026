"""--hedge-stop: a streamed first pass that hedges past a checkpoint is cut there and answers (CPU-only mock server)."""
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import direct_arm as client


class Stream(io.BytesIO):
    """SSE body: one reasoning chunk per 1,000 tokens, then the answer; records how far it was read."""
    def __init__(self, words, chunks, answer):
        lines = []
        for k in range(chunks):
            lines.append({"choices": [{"delta": {"reasoning": words}}], "usage": {"completion_tokens": 1000 * (k + 1)}})
        lines.append({"choices": [{"delta": {"content": answer}, "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 10, "completion_tokens": 1000 * chunks + 5}})
        super().__init__(b"".join(b"data: " + json.dumps(x).encode() + b"\n\n" for x in lines) + b"data: [DONE]\n\n")


def run(tmp_path, monkeypatch, extra, words):
    ch = tmp_path / "challenges.json"
    ch.write_text(json.dumps({"a": {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]}}))
    argv = ["direct", "--challenges", str(ch), "--out", str(tmp_path / "out"), "--model", "m", "--effort", "xhigh",
            "--max-tokens", "65536", "--concurrency", "1", "--seed-base", "7", *extra]
    seen = []
    def urlopen(request, **kwargs):
        path = request.full_url
        body = json.loads(request.data)
        seen.append((path, body))
        if path.endswith("/v1/chat/completions"):
            assert body.get("stream"), "hedge-stop streams the first pass"
            return Stream(words, 50, "[[9]]")
        if path.endswith("/tokenize"):
            return io.BytesIO(json.dumps({"tokens": [1] * (20 if "messages" in body else 5)}).encode())
        if path.endswith("/detokenize"):
            return io.BytesIO(json.dumps({"prompt": "<think>\n"}).encode())
        return io.BytesIO(json.dumps({"choices": [{"text": "[[5]]<|im_end|>", "finish_reason": "stop"}],
                                      "usage": {"completion_tokens": 7}}).encode())
    monkeypatch.setattr(sys, "argv", argv + ["--base-url", "http://mock"])
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    client.main()
    sub = json.loads((tmp_path / "out/submission.json").read_text())
    rec = json.loads((tmp_path / "out/records.jsonl").read_text().splitlines()[0])
    return seen, sub, rec


def test_hedging_request_is_cut_and_forced_to_answer(tmp_path, monkeypatch):
    seen, sub, rec = run(tmp_path, monkeypatch, ["--hedge-stop", "40000:20"], "maybe the rule is perhaps this. ")
    assert rec["hedge"]["checkpoint"] == 40000 and rec["hedge"]["at_tokens"] == 40000
    assert rec["finish"] == "hedge_stop" and rec["usage"]["completion_tokens"] == 40007
    forced = [b for p, b in seen if p.endswith("/v1/completions")]
    assert len(forced) == 1 and forced[0]["max_tokens"] == 2048
    assert sub["a"][0]["attempt_1"] == [[5]], "the forced answer is the submission"


def test_confident_request_runs_to_its_own_answer(tmp_path, monkeypatch):
    seen, sub, rec = run(tmp_path, monkeypatch, ["--hedge-stop", "40000:20"], "the rule maps each cell to its color. ")
    assert rec["hedge"] is None and rec["finish"] == "stop"
    assert not [p for p, _ in seen if p.endswith("/v1/completions")]
    assert sub["a"][0]["attempt_1"] == [[9]]
