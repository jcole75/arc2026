"""--logit-bias-ids: every chat request carries logit_bias = {id: --logit-bias} for the listed switching markers."""
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import direct_arm as client


def test_requests_carry_the_bias(tmp_path, monkeypatch):
    ch = tmp_path / "challenges.json"
    ch.write_text(json.dumps({"a": {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]}}))
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps({"tokens": {"6970": " maybe", "12": "Hmm"}}))
    seen = []
    def urlopen(request, **kwargs):
        seen.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "[[9]]", "reasoning_content": "r"}, "finish_reason": "stop"}],
                                      "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode())
    monkeypatch.setattr(sys, "argv", ["direct", "--challenges", str(ch), "--out", str(tmp_path / "out"), "--model", "m",
                                      "--effort", "xhigh", "--max-tokens", "1000", "--concurrency", "1", "--seed-base", "7",
                                      "--base-url", "http://mock", "--logit-bias-ids", str(ids), "--logit-bias", "-3"])
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    client.main()
    assert seen and seen[0]["logit_bias"] == {"6970": -3.0, "12": -3.0}
    sub = json.loads((tmp_path / "out/submission.json").read_text())
    assert sub["a"][0]["attempt_1"] == [[9]]
