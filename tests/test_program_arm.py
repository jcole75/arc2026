"""CPU fixtures for C13: real OS sandbox and a local mock vLLM endpoint."""

from contextlib import contextmanager, suppress
import copy
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import pytest
from scripts import program_arm as arm


ROOT = Path(__file__).resolve().parents[1]
IDENTITY = "def transform(grid: list[list[int]]) -> list[list[int]]:\n    return [row[:] for row in grid]"
WRONG = "def transform(grid):\n    return [[0]]"
TASK = {"train": [{"input": [[1]], "output": [[1]]}, {"input": [[3]], "output": [[3]]}], "test": [{"input": [[2]]}]}


def response(program=IDENTITY, grid="[[2]]", *, finish="stop", tokens=20, prompt_tokens=100):
    return {
        "choices": [
            {
                "finish_reason": finish,
                "message": {
                    "reasoning": "Retained reasoning for this round.",
                    "content": f"Rule: Preserve each cell.\n```python\n{program}\n```\nTest Output:\n{grid}",
                },
            }
        ],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": tokens, "total_tokens": tokens + prompt_tokens},
    }


@contextmanager
def mock_server(responses, delay=0):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            value = responses[min(len(requests) - 1, len(responses) - 1)]
            if delay:
                time.sleep(delay)
            self.send_response(200)
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(json.dumps(value).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def run_cli(tmp_path, base_url, task=None, extra=()):
    challenges = tmp_path / "challenges.json"
    challenges.write_text(json.dumps({"fixture": task or TASK}))
    out = tmp_path / "out"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/program_arm.py"),
            "--challenges",
            str(challenges),
            "--out",
            str(out),
            "--model",
            "mock-27b",
            "--base-url",
            base_url,
            "--concurrency",
            "1",
            "--save-traces",
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    return out, records


def test_parse_code_and_grid_separately():
    parsed = arm.parse_response(response()["choices"][0]["message"]["content"])
    assert parsed["program"] == IDENTITY and parsed["model_grid"] == [[2]]
    assert parsed["rule"] == "Preserve each cell."
    assert parsed["program_sha256"] == arm.sha256(IDENTITY)
    assert arm.parse_response(f"```python\n{WRONG}\n```")["model_grid"] is None


@pytest.mark.parametrize(
    "content",
    [
        "No code or answer",
        "```python\ndef transform(grid):\n    return [[1]]",
        "```python\ndef transform(grid):\n    return [[1]]\n```\nTest Output: [[10]]",
        "Test Output: [[1, 2], [3]]",
    ],
)
def test_parse_missing_truncated_or_invalid_output(content):
    assert arm.parse_response(content)["model_grid"] is None


def test_parse_last_complete_program_and_digit_grid(monkeypatch):
    monkeypatch.setattr(arm.direct, "GRID_FORMAT", "digits")
    content = f"```python\n{WRONG}\n```\n```py\n{IDENTITY}\n```\nTest Output:\n12\n34"
    parsed = arm.parse_response(content)
    assert parsed["program"] == IDENTITY and parsed["model_grid"] == [[1, 2], [3, 4]]


def test_real_os_policy_denies_read_write_network_and_fork():
    assert all(arm.sandbox_self_test()["probe"].values())


@pytest.mark.parametrize(
    "program",
    [
        "import socket\n" + IDENTITY,
        "import os\n" + IDENTITY,
        "def transform(grid):\n    open('/tmp/program-arm-malicious', 'w').write('bad')\n    return grid",
        "def transform(grid):\n    return eval('grid')",
        "def transform(grid):\n    return grid.__class__(grid)",
    ],
)
def test_malicious_program_cannot_escape(program):
    result = arm.sandbox_call({"program": program, "input": [[1]]})
    assert "exception" in result and "grid" not in result
    assert not Path("/tmp/program-arm-malicious").exists()


def test_loop_has_wall_timeout():
    started = time.monotonic()
    result = arm.sandbox_call(
        {"program": "def transform(grid):\n    while True:\n        pass", "input": [[1]]}, timeout=0.2
    )
    assert result["error_kind"] == "timeout" and time.monotonic() - started < 2


def test_memory_limit_is_enforced():
    result = arm.sandbox_call(
        {"program": "def transform(grid):\n    a = [0] * 200000000\n    return grid", "input": [[1]]}, memory_mb=128
    )
    assert "MemoryError" in result["exception"]


@pytest.mark.parametrize(
    "program",
    [
        "import collections, itertools, math\ndef transform(grid):\n"
        "    c = collections.Counter(itertools.chain.from_iterable(grid))\n    return [[int(math.sqrt(4))]]",
        "from copy import deepcopy\ndef transform(grid):\n    return deepcopy(grid)",
        "from __future__ import annotations\nfrom dataclasses import dataclass\n"
        "@dataclass\nclass Box:\n    color: int\ndef transform(grid):\n    return [[Box(2).color]]",
    ],
)
def test_computation_standard_library_is_available(program):
    result = arm.sandbox_call({"program": program, "input": [[2]]})
    assert result["grid"] == [[2]] and result["sandbox"] == "linux-seccomp-allowlist"


def test_fresh_processes_reset_state_and_hash_seed():
    program = "state = []\ndef transform(grid):\n    state.append(1)\n    return [[len(state), hash('stable') % 10]]"
    first = arm.sandbox_call({"program": program, "input": [[2]]})
    second = arm.sandbox_call({"program": program, "input": [[4]]})
    assert first["grid"] == second["grid"] and first["grid"][0][0] == 1


@pytest.mark.parametrize(
    "program",
    [
        "def transform(grid):\n    return [[True]]",
        "def transform(grid):\n    return [[10]]",
        "def transform(grid):\n    return [[1, 2], [3]]",
        "def transform(grid):\n    raise ValueError('diagnostic')",
    ],
)
def test_invalid_return_or_exception_has_diagnostic(program):
    result = arm.sandbox_call({"program": program, "input": [[1]]})
    assert "exception" in result and "grid" not in result


def test_verification_exact_per_pair_and_model_agreement():
    task = copy.deepcopy(TASK)
    task["test"].append({"input": [[4]]})
    receipt = arm.verify_program(IDENTITY, task, [[9]], 0)
    assert receipt["all_train_pass"] and receipt["train_pass_count"] == 2
    assert receipt["program_model_agree"] is False
    assert [r["produced"] for r in receipt["test"]] == [[[2]], [[4]]]
    failed = arm.verify_program(WRONG, task, [[0]], 0)
    assert [pair["pass"] for pair in failed["train"]] == [False, False]
    feedback = arm.feedback_prompt(failed)
    assert "Training Example 0" in feedback and "Training Example 1" in feedback
    assert "Expected:\n[[1]]" in feedback and "Produced:\n[[0]]" in feedback


def test_child_receives_no_expected_outputs(monkeypatch):
    payloads = []

    def execute(payload, timeout, memory_mb):
        payloads.append(payload)
        return {"grid": payload["input"]}

    monkeypatch.setattr(arm, "sandbox_call", execute)
    assert arm.verify_program(IDENTITY, TASK, [[2]], 0)["all_train_pass"]
    assert all(set(payload) == {"program", "input"} for payload in payloads)


def test_no_program_and_verification_deadline_are_recorded():
    receipt = arm.verify_program(None, TASK, [[2]], 0)
    assert receipt["state"] == "parse_error" and all("exception" in p for p in receipt["train"])
    expired = arm.verify_program(IDENTITY, TASK, [[2]], 0, hard_stop=time.monotonic() - 1)
    assert not expired["all_train_pass"] and all(p["error_kind"] == "deadline" for p in expired["train"])


@pytest.mark.parametrize(
    "a,b,first,second",
    [
        ([[1]], [[2]], [[1]], [[2]]),
        ([[1]], [[1]], [[1]], [[0]]),
        (None, [[2]], [[2]], [[0]]),
        ([[1]], None, [[1]], [[0]]),
    ],
)
def test_submission_verified_program_then_distinct_model(a, b, first, second):
    assert arm.answer_slots(a, b) == {"attempt_1": first, "attempt_2": second}


def test_mock_feedback_preserves_conversation_and_both_candidates(tmp_path):
    with mock_server([response(WRONG), response(IDENTITY, "[[9]]", tokens=30)]) as (url, requests):
        out, records = run_cli(tmp_path, url)
    assert len(requests) == 2 and [r["max_tokens"] for r in requests] == [102400, 32768]
    assert all(
        r["chat_template_kwargs"] == {"reasoning_effort": "xhigh"} and "thinking_token_budget" not in r
        for r in requests
    )
    assert requests[1]["messages"][1]["reasoning_content"] == "Retained reasoning for this round."
    assert "Expected:\n[[1]]" in requests[1]["messages"][-1]["content"]
    final = records[-1]
    assert final["round_count"] == 2 and final["tokens_per_round"] == [20, 30]
    assert final["usage"]["completion_tokens"] == 50 and final["verified"] and final["agreement"] is False
    assert final["candidate_a"] == [[2]] and final["candidate_b"] == [[9]]
    assert final["complete"] and final["stop_reason"] == "all_train_pass"
    assert json.loads((out / "submission.json").read_text())["fixture"][0] == {"attempt_1": [[2]], "attempt_2": [[9]]}
    traces = sorted((out / "traces").glob("*.gz"))
    assert len(traces) == 2
    with gzip.open(traces[1], "rt") as fh:
        trace = json.load(fh)
    assert trace["program"] == IDENTITY and trace["program_sha256"] == arm.sha256(IDENTITY)
    assert trace["usage"]["completion_tokens"] == 30 and trace["verification"]["all_train_pass"]
    assert (out / "DONE.json").exists()


def test_mock_stops_at_first_train_pass(tmp_path):
    with mock_server([response()]) as (url, requests):
        out, records = run_cli(tmp_path, url)
    assert len(requests) == 1 and records[-1]["round_count"] == 1
    assert records[-1]["agreement"] and records[-1]["verified"]
    assert json.loads((out / "submission.json").read_text())["fixture"][0]["attempt_2"] == [[0]]


@pytest.mark.parametrize("last_program,verified", [(IDENTITY, True), (WRONG, False)])
def test_mock_two_feedback_rounds_and_limit(tmp_path, last_program, verified):
    with mock_server([response(WRONG), response(WRONG), response(last_program)]) as (url, requests):
        out, records = run_cli(tmp_path, url)
    assert len(requests) == 3 and records[-1]["round_count"] == 3
    assert records[-1]["verified"] is verified
    assert records[-1]["stop_reason"] == ("all_train_pass" if verified else "feedback_round_limit")
    assert records[-1]["candidate_b"] == [[2]]
    assert len(list((out / "traces").glob("*.gz"))) == 3


def test_mock_chain_tests_retains_repair_history_and_prior_verified_program(tmp_path):
    task = copy.deepcopy(TASK)
    task["test"].append({"input": [[4]]})
    with mock_server([response(WRONG), response(), response(WRONG, "[[8]]")]) as (url, requests):
        out, records = run_cli(tmp_path, url, task, ("--chain-tests", "--feedback-rounds", "1"))
    # First input repairs successfully; second input needs its own attempted repair.
    assert len(requests) == 4 and len(requests[2]["messages"]) == 5
    assert requests[2]["messages"][3]["role"] == "assistant"
    latest = {r["test_index"]: r for r in records}
    assert latest[1]["candidate_a"] == [[4]] and latest[1]["candidate_b"] == [[8]]
    assert latest[1]["verified"] and not latest[1]["verification"]["all_train_pass"]
    assert latest[1]["candidate_a_source"]["test_index"] == 0
    assert json.loads((out / "submission.json").read_text())["fixture"][1] == {"attempt_1": [[4]], "attempt_2": [[8]]}


def test_mock_deadline_skips_feedback_but_saves_initial_answer(tmp_path):
    with mock_server([response(WRONG)], delay=0.08) as (url, requests):
        out, records = run_cli(tmp_path, url, extra=("--deadline-seconds", "0.05"))
    assert len(requests) == 1 and records[-1]["stop_reason"] == "launch_deadline"
    assert records[-1]["complete"] and records[-1]["candidate_b"] == [[2]]
    assert len(list((out / "traces").glob("*.gz"))) == 1


def test_mock_no_room_for_feedback(tmp_path):
    with mock_server([response(WRONG, tokens=102400, prompt_tokens=2000)]) as (url, requests):
        _, records = run_cli(tmp_path, url, extra=("--context-tokens", "106000"))
    assert len(requests) == 1 and records[-1]["stop_reason"] == "insufficient_time_or_context"
    assert records[-1]["complete"]


def test_mock_hard_deadline_bounds_http_wait(tmp_path):
    with mock_server([response()], delay=0.8) as (url, requests):
        _, records = run_cli(tmp_path, url, extra=("--hard-deadline-seconds", "0.2", "--sandbox-timeout", "0.01"))
    assert len(requests) == 1 and records[-1]["stop_reason"] == "request_error"
    assert records[-1]["seconds"] < 0.7


def test_budget_minimums_and_deadline_aware_token_caps(tmp_path):
    args = arm.argument_parser().parse_args(
        ["--out", str(tmp_path), "--hard-deadline-seconds", "500", "--stream-tokens-per-second", "50"]
    )
    runner = arm.ProgramArm(args, {"fixture": TASK}, arm.direct.FALLBACK_TEMPLATE)
    assert runner.budget(102400, 0, "prompt")[0] == 0
    tokens, reason = runner.budget(32768, 0, "feedback", feedback=True)
    assert 2000 < tokens < 32768 and reason is None


def test_test_labels_are_rejected_before_any_request(tmp_path):
    task = copy.deepcopy(TASK)
    task["test"][0]["output"] = [[2]]
    challenges = tmp_path / "labels.json"
    challenges.write_text(json.dumps({"fixture": task}))
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/program_arm.py"),
            "--challenges",
            str(challenges),
            "--out",
            str(tmp_path / "out"),
            "--model",
            "mock",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0 and "Test outputs are prohibited" in proc.stderr


@pytest.mark.parametrize(
    "line,claimed",
    [
        ("- 2026-10-13 06:00 ARC-3: CLAIMS GPU", True),
        ("- 2026-10-13 06:00:15 CDT ARC-3: CLAIMS GPU", True),
        ("ARC-3: CLAIMS GPU", True),
        ("- 2026-10-13 06:00 ARC-2: note - append 'ARC-3: CLAIMS GPU' to claim", False),
        ("- 2026-10-13 06:00 ARC-2: START c13", False),
    ],
)
def test_queue_claim_matcher_ignores_quoted_historical_notes(tmp_path, line, claimed):
    script = (ROOT / "scripts/memhole/gh200_queue/q20_program_arm_eval120.sh").read_text()
    function = re.search(r"(?m)^claimed\(\) \{[^\n]*\}", script).group(0)
    schedule = tmp_path / "schedule.txt"
    schedule.write_text(line + "\n")
    result = subprocess.run(["bash", "-c", function + "\nSCHED=$1\nclaimed", "fixture", str(schedule)])
    assert (result.returncode == 0) is claimed
