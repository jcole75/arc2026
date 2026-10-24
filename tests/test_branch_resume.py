"""Late-branch second answers: drop the reasoning tail, continue, parse (mock server)."""
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import branch_resume as br


def test_branch_drops_tail_and_parses(tmp_path, monkeypatch):
    run = tmp_path / "run"; (run / "traces").mkdir(parents=True)
    (run / "records.jsonl").write_text(json.dumps({"task": "a", "test_index": 0, "attempt": 1, "finish": "stop",
                                                   "seed": 5}) + "\n")
    (run / "submission.json").write_text(json.dumps({"a": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}))
    with gzip.open(run / "traces" / "a_0_a1.json.gz", "wt") as fh:
        json.dump({"messages": [{"role": "user", "content": "q"}], "reasoning": "r" * 10}, fh)
    seen = []
    def post(base, path, body, timeout):
        seen.append((path, body))
        if path == "/tokenize":
            return {"tokens": list(range(100 if "messages" in body else 20000))}
        if path == "/detokenize":
            return {"prompt": "<think>\n"}
        return {"choices": [{"text": "more</think>[[2]]", "finish_reason": "stop"}], "usage": {"completion_tokens": 9}}
    monkeypatch.setattr(br, "post", post)
    br.main(["--run", str(run), "--out", str(tmp_path / "out"), "--base-url", "x", "--model", "m",
             "--max-model-len", "98304"])
    row = json.loads((tmp_path / "out/records.jsonl").read_text())
    comp = [b for p, b in seen if p == "/v1/completions"][0]
    assert len(comp["prompt"]) == 100 + 20000 - 8192, "prompt + reasoning minus the dropped tail"
    assert row["grid"] == [[2]] and row["same_as_first"] is False and row["kept_reasoning_tokens"] == 20000 - 8192
