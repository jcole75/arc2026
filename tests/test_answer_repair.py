"""C17 CPU-only localhost mock-server tests. No weights, GPUs or eval labels."""

from contextlib import contextmanager, suppress
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading

import pytest
from scripts import answer_repair as repair
from scripts import direct_arm as direct


ROOT = Path(__file__).resolve().parents[1]
GRID = [[2, 0], [0, 2]]


def response(content="", *, reasoning="Reasoned answer.  \n", finish="stop", tokens=20):
    return {
        "choices": [{"message": {"reasoning": reasoning, "content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 100, "completion_tokens": tokens, "total_tokens": 100 + tokens},
    }


@contextmanager
def mock_server(replies):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            value = replies[min(len(requests) - 1, len(replies) - 1)]
            status, body = value if isinstance(value, tuple) else (200, value)
            self.send_response(status)
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(json.dumps(body).encode())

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


def source_run(tmp_path, *, extra=False):
    run = tmp_path / "source"
    (run / "traces").mkdir(parents=True)
    row = {
        "task": "fixture",
        "test_index": 0,
        "attempt": 1,
        "max_tokens": 245760,
        "finish": "stop",
        "parsed": False,
        "usage": {"prompt_tokens": 5, "completion_tokens": 123, "total_tokens": 128},
        "reasoning_chars": 99,
    }
    rows = [row]
    slots = [{"attempt_1": [[0]], "attempt_2": [[9]]}]
    if extra:
        for index, finish, parsed in ((1, "stop", True), (2, "length", False), (3, None, False)):
            rows.append({**row, "test_index": index, "finish": finish, "parsed": parsed})
            slots.append({"attempt_1": [[7]] if parsed else [[0]], "attempt_2": [[8]]})
    (run / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "submission.json").write_text(json.dumps({"fixture": slots}))
    trace = {
        "task": "fixture",
        "test_index": 0,
        "attempt": 1,
        "finish": "stop",
        "content": None,
        "reasoning": "Prior reasoning includes an example [[9]].  \n",
        "messages": [{"role": "user", "content": "Original puzzle prompt."}],
    }
    with gzip.open(run / "traces/fixture_0_a1.json.gz", "wt") as stream:
        json.dump(trace, stream)
    return run, rows, trace


def cli(run, url, *extra):
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/answer_repair.py"),
            "--run-dir",
            str(run),
            "--base-url",
            url,
            "--model",
            "mock-27b",
            "--effort",
            "low",
            "--concurrency",
            "1",
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_one_unparsed_trace_is_repaired_without_changing_originals(tmp_path):
    run, original, trace = source_run(tmp_path, extra=True)
    hashes = {p.name: repair.file_hash(p) for p in (run / "records.jsonl", run / "submission.json")}
    with mock_server([response(json.dumps(GRID), tokens=10)]) as (url, requests):
        proc = cli(run, url, "--expected-records", "4", "--expected-eligible", "1", "--temperature", "1.0")
        assert proc.returncode == 0, proc.stderr
        assert len(requests) == 1
        path, body = requests[0]
        assert path == "/v1/chat/completions"
        assert body["messages"] == trace["messages"] + [
            {"role": "assistant", "content": "<think>\n" + trace["reasoning"].rstrip() + "\n</think>\n\n"}
        ]
        assert body["continue_final_message"] is True and body["add_generation_prompt"] is False
        assert body["chat_template_kwargs"] == {"reasoning_effort": "low"}
        assert body["max_tokens"] == 4096 and body["temperature"] == 1.0
        assert cli(run, url, "--resume", "--temperature", "1.0").returncode == 0
        assert len(requests) == 1
    records = [json.loads(line) for line in (run / "records_repaired.jsonl").read_text().splitlines()]
    assert len(records) == 4
    assert {k: records[0][k] for k in original[0]} == original[0]
    assert records[0]["repair_grid"] == GRID and records[0]["repair_parsed"] is True
    assert records[0]["repair_usage"]["completion_tokens"] == 10
    assert records[1:] == original[1:]
    sub = json.loads((run / "submission_repaired.json").read_text())
    assert sub["fixture"][0] == {"attempt_1": GRID, "attempt_2": [[9]]}
    assert sub["fixture"][1] == {"attempt_1": [[7]], "attempt_2": [[8]]}
    summary = json.loads((run / "repair_summary.json").read_text())
    assert summary["complete"] and summary["recovered_answers"] == 1
    assert summary["repair_tokens"]["completion_tokens"] == 10
    assert summary["combined_completion_tokens"] == 502
    assert hashes == {name: repair.file_hash(run / name) for name in hashes}


def test_no_grid_in_new_content_does_not_parse_saved_reasoning(tmp_path):
    run, _, _ = source_run(tmp_path)
    with mock_server([response("")]) as (url, requests):
        assert cli(run, url).returncode == 0
        assert len(requests) == 1
    row = json.loads((run / "records_repaired.jsonl").read_text())
    assert not row["repair_parsed"] and row["repair_grid"] is None


def test_preflight_and_unknown_launched_request_never_generate_again(tmp_path):
    run, _, _ = source_run(tmp_path)
    with mock_server([response("")]) as (url, requests):
        assert cli(run, url, "--preflight").returncode == 0
        assert not requests and not (run / "repair_manifest.json").exists()
        assert cli(run, url).returncode == 0
        row = json.loads((run / "records.jsonl").read_text())
        (run / "records_repaired.jsonl").write_text(json.dumps(row) + "\n")
        assert cli(run, url, "--resume").returncode == 2
        assert len(requests) == 1
    assert json.loads((run / "repair_summary.json").read_text())["unreturned_requests"] == 1


def test_missing_trace_fails_before_http(tmp_path):
    run, _, _ = source_run(tmp_path)
    (run / "traces/fixture_0_a1.json.gz").unlink()
    with mock_server([response()]) as (url, requests):
        assert cli(run, url, "--preflight").returncode != 0
        assert not requests


def test_repair_cannot_exceed_requested_4096_token_ceiling(tmp_path):
    run, _, _ = source_run(tmp_path)
    with mock_server([response()]) as (url, requests):
        assert cli(run, url, "--max-tokens", "4097").returncode == 2
        assert not requests


def test_explicit_chat_rejection_falls_back_to_tokenizer_rendered_completions(monkeypatch):
    raw = {
        "choices": [{"text": json.dumps(GRID), "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 101, "completion_tokens": 10, "total_tokens": 111},
    }
    with mock_server([(400, {"error": "continue_final_message is unsupported"}), raw]) as (url, requests):
        client = repair.RepairClient(url, "mock-27b", tokenizer_path="/local/model")

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                assert kwargs == {
                    "tokenize": False,
                    "add_generation_prompt": False,
                    "continue_final_message": True,
                    "reasoning_effort": "low",
                }
                return "RENDERED:" + messages[-1]["content"]

        client._tokenizer = Tokenizer()
        result = client.repair([{"role": "user", "content": "Puzzle"}], "Saved. \n", direct.parse_grid)
        assert result["grid"] == GRID and result["endpoint"] == "completions"
        assert [p for p, _ in requests] == ["/v1/chat/completions", "/v1/completions"]
        body = requests[1][1]
        assert body["prompt"] == "RENDERED:<think>\nSaved.\n</think>\n\n"
        assert body["max_tokens"] == 4096 and body["add_special_tokens"] is False
        assert "messages" not in body and "temperature" not in body


@pytest.mark.parametrize("status,detail", [(500, "server error"), (400, "maximum context length exceeded")])
def test_non_compatibility_errors_do_not_retry(status, detail):
    with mock_server([(status, {"error": detail})]) as (url, requests):
        result = repair.RepairClient(url, "mock").repair(
            [{"role": "user", "content": "Puzzle"}], "Saved.", direct.parse_grid
        )
        assert result["error"] and not result["parsed"] and len(requests) == 1


def test_transport_timeout_does_not_retry(monkeypatch):
    client = repair.RepairClient("http://127.0.0.1:1", "mock")
    calls = []

    def timeout(*args):
        calls.append(args)
        raise TimeoutError("No reply")

    monkeypatch.setattr(client, "post", timeout)
    assert client.repair([{"role": "user", "content": "Puzzle"}], "Saved", direct.parse_grid)["error"]
    assert len(calls) == 1


def direct_cli(tmp_path, url, *extra, tests=1):
    path = tmp_path / "challenges.json"
    path.write_text(
        json.dumps({"fixture": {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}] * tests}})
    )
    out = tmp_path / "direct"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/direct_arm.py"),
            "--challenges",
            str(path),
            "--out",
            str(out),
            "--base-url",
            url,
            "--model",
            "mock-27b",
            "--concurrency",
            "1",
            "--save-traces",
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    return out, [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]


def test_direct_default_does_not_repair(tmp_path):
    with mock_server([response()]) as (url, requests):
        _, rows = direct_cli(tmp_path, url)
        assert len(requests) == 1
        assert requests[0][1]["chat_template_kwargs"] == {"reasoning_effort": "xhigh"}
        assert not rows[0]["parsed"] and "repair_requested" not in rows[0]


def test_direct_opt_in_repair_fills_attempt_one_and_accounts_for_both_requests(tmp_path):
    with mock_server([response(tokens=120), response(json.dumps(GRID), tokens=10)]) as (url, requests):
        out, rows = direct_cli(tmp_path, url, "--effort", "low", "--repair-on-eos")
        assert len(requests) == 2
        assert requests[1][1]["max_tokens"] == 4096
        assert requests[1][1]["chat_template_kwargs"] == {"reasoning_effort": "low"}
        assert requests[1][1]["seed"] == requests[0][1]["seed"]
    row = rows[0]
    assert row["parsed"] and row["repair_parsed"] and row["initial_parsed"] is False
    assert row["initial_usage"]["completion_tokens"] == 120
    assert row["usage"]["completion_tokens"] == 130
    assert json.loads((out / "submission.json").read_text())["fixture"][0]["attempt_1"] == GRID
    with gzip.open(out / "traces/fixture_0_a1.json.gz", "rt") as stream:
        assert json.load(stream)["content"] == ""


@pytest.mark.parametrize("first", [response(json.dumps(GRID)), response(finish="length")])
def test_direct_repair_only_for_stop_without_grid(tmp_path, first):
    with mock_server([first]) as (url, requests):
        _, rows = direct_cli(tmp_path, url, "--effort", "low", "--repair-on-eos")
        assert len(requests) == 1 and "repair_requested" not in rows[0]


def test_direct_chain_keeps_recovered_answer_and_reasoning(tmp_path):
    with mock_server([response(), response(json.dumps(GRID)), response(json.dumps(GRID))]) as (url, requests):
        _, rows = direct_cli(tmp_path, url, "--effort", "low", "--repair-on-eos", "--chain-tests", tests=2)
        assert len(requests) == 3 and len(rows) == 2
        assert requests[2][1]["messages"][1]["content"] == json.dumps(GRID)
        assert "Reasoned answer." in requests[2][1]["messages"][1]["reasoning_content"]


def test_direct_parser_is_identical_to_git_baseline():
    import ast
    import inspect

    old = subprocess.check_output(["git", "show", "HEAD:scripts/direct_arm.py"], cwd=ROOT, text=True)
    node = next(n for n in ast.parse(old).body if isinstance(n, ast.FunctionDef) and n.name == "parse_grid")
    assert ast.dump(node, include_attributes=False) == ast.dump(
        ast.parse(inspect.getsource(direct.parse_grid)).body[0], include_attributes=False
    )
