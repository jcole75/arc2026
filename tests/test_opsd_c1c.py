"""Meaningful boundaries for expensive C1c collection/training gates (CPU fixtures)."""
import copy
import hashlib
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts.direct_arm import build_prompt, hinted_prompt
from scripts.opsd.dataset import full_row, target_text
from scripts.opsd.hinted_dataset import content_through_grid, trace_candidate
from scripts.opsd.check_adapter import difference_stats
from scripts.opsd.length_precheck import check_lengths

RULE = "Preserve each input cell and the dimensions: the demonstrated transformation is the identity."
TASK = {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}
TEMPLATE = "{training_examples}\n{test_input}\nYour response:"


def trace():
    prompt = hinted_prompt(build_prompt(TEMPLATE, TASK, 0), RULE)
    return {"task": "t", "test_index": 0, "attempt": 1, "messages": [{"role": "user", "content": prompt}],
            "reasoning": "Check the hint against every training example. " + "Verify the cells. " * 100,
            "content": "The output is:\n```json\n[[2]]\n```", "finish": "stop", "max_tokens": 65536,
            "seed": 20260910, "hint_sha256": hashlib.sha256(RULE.encode()).hexdigest(),
            "usage": {"completion_tokens": 1200}}


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "<think>\n"

    def __call__(self, text, **kwargs):
        return {"input_ids": list(text.encode())}


def test_complete_student_reasoning_and_original_unhinted_prompt():
    source = trace()
    c, error = trace_candidate(source, TASK, [[2]], TEMPLATE, RULE, "source")
    assert error is None and c["reasoning"] == source["reasoning"]
    assert c["messages"] == [{"role": "user", "content": build_prompt(TEMPLATE, TASK, 0)}]
    assert "Rule:" not in c["messages"][0]["content"] and c["hint_reference_in_reasoning"]
    assert c["content"] == "The output is:\n```json\n[[2]]"
    row = full_row(c, Tokenizer(), 49152)
    n = row["prompt_tokens"]
    assert row["loss_mask"] == [0] * n + [1] * row["target_tokens"]
    assert bytes(row["input_ids"][n:]).decode() == target_text(c)
    assert full_row(c, Tokenizer(), len(row["input_ids"]) - 1) is None


@pytest.mark.parametrize("change,reason", [({"finish": "length"}, "unfinished_or_capped"),
    ({"usage": {"completion_tokens": 65536}}, "unfinished_or_capped"),
    ({"content": "[[3]]"}, "grid_mismatch"), ({"content": "No answer"}, "unparsed"),
    ({"reasoning": ""}, "missing_reasoning")])
def test_only_exact_uncapped_complete_traces(change, reason):
    value = trace(); value.update(change)
    assert trace_candidate(value, TASK, [[2]], TEMPLATE, RULE, "source") == (None, reason)


def test_hint_seed_and_prompt_provenance_drift_fails():
    for key, value in (("seed", 7), ("hint_sha256", "wrong"), ("messages", [{"role": "user", "content": "wrong"}])):
        source = trace(); source[key] = value
        with pytest.raises(ValueError):
            trace_candidate(source, TASK, [[2]], TEMPLATE, RULE, "source")
    assert content_through_grid("earlier [[1]] then [[2]] tail") == "earlier [[1]] then [[2]]"


def test_length_screen_uses_first_24_and_paired_reference():
    base = [{"task": str(i), "test_index": 0, "usage": {"completion_tokens": 30000}} for i in range(30)]
    candidate = copy.deepcopy(base)
    assert check_lengths(candidate[:23], base) is None
    assert check_lengths(candidate, base)["passed"]
    for r in candidate[:24]:
        r["usage"]["completion_tokens"] = 7999
    assert check_lengths(candidate, base)["reason"] == "too_short"
    for r in candidate[:24]:
        r["usage"]["completion_tokens"] = 90001
    assert check_lengths(candidate, base)["reason"] == "too_long"


def test_logprob_summary_preserves_signed_difference_and_tails():
    summary = difference_stats([-5, -1, 0, 2])
    assert summary["signed_mean"] == -1
    assert summary["absolute_mean"] == 2
    assert summary["absolute_max"] == 5 and summary["signed_min"] == -5


def test_external_hints_reach_two_independent_requests_and_saved_traces(tmp_path):
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"finish_reason": "stop", "message": {"reasoning": "Full reasoning here.",
                "content": "[[2]]"}}], "usage": {"completion_tokens": 30, "prompt_tokens": 20}}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(body)

        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    challenges, hints, template = [tmp_path / n for n in ("challenges.json", "hints.json", "template.txt")]
    challenges.write_text(json.dumps({"t": TASK})); hints.write_text(json.dumps({"t": RULE})); template.write_text(TEMPLATE)
    try:
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/direct_arm.py"),
            "--challenges", str(challenges), "--hint-file", str(hints), "--template", str(template),
            "--base-url", f"http://127.0.0.1:{server.server_port}", "--model", "fixture", "--attempts", "2",
            "--save-traces", "--out", str(tmp_path / "out")], capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0, proc.stderr
    finally:
        server.shutdown(); server.server_close()
    assert sorted(r["seed"] for r in requests) == [20260910, 20260911]
    assert all(r["messages"][0]["content"] == hinted_prompt(build_prompt(TEMPLATE, TASK, 0), RULE) for r in requests)
    assert len(list((tmp_path / "out/traces").glob("*.json.gz"))) == 2
