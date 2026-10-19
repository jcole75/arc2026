import copy
import importlib.util
import json
import threading
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


runner = load_module(ROOT / "scripts/opencode_l4_realistic_replay_benchmark.py", "realistic_replay_runner")
builder = load_module(ROOT / "scripts/create_opencode_l4_realistic_replay_benchmark_20260922.py", "realistic_replay_builder")


def sample_payload():
    return {
        "model": "captured-model",
        "messages": [
            {"role": "system", "content": "stable system"},
            {"role": "user", "content": "task prompt"},
        ],
        "tools": [
            {"type": "function", "function": {"name": f"tool_{index}", "parameters": {}}}
            for index in range(8)
        ],
        "tool_choice": "auto",
    }


def test_replay_payload_preserves_cold_prompt_and_tools():
    template = sample_payload()
    original = copy.deepcopy(template)
    result = runner.build_replay_payload(template, index=3)
    assert result["model"] == runner.MODEL_NAME
    assert result["messages"] == original["messages"]
    assert result["tools"] == original["tools"]
    assert result["messages"] is not template["messages"]
    assert result["tools"] is not template["tools"]
    assert result["max_tokens"] == 1024
    assert result["temperature"] == 0.0
    assert result["seed"] == 73
    assert result["stream"] is True
    assert result["stream_options"] == {"include_usage": True}
    assert template == original


def test_replay_validation_rejects_prior_history():
    payload = sample_payload()
    payload["messages"].append({"role": "assistant", "content": "old answer"})
    with pytest.raises(ValueError, match="system and user"):
        runner.validate_replay_payloads([payload] * 16)


def test_replay_validation_requires_stable_eight_tool_panel():
    payloads = [sample_payload() for _ in range(16)]
    payloads[4]["tools"] = payloads[4]["tools"][:-1]
    with pytest.raises(ValueError, match="eight tool"):
        runner.validate_replay_payloads(payloads)


def test_sse_parser_captures_reasoning_content_tools_and_usage_without_text():
    stream = [
        'data: {"choices":[{"delta":{"role":"assistant","reasoning":"think"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"bash","arguments":"{\\"cmd\\":\\"pwd\\"}"}}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":17,"completion_tokens":5,"total_tokens":22}}',
        "data: [DONE]",
    ]
    result = runner.parse_stream_events(stream)
    assert result["status"] == "ok"
    assert result["done_seen"] is True
    assert result["finish_reasons"] == ["tool_calls"]
    assert result["usage"] == {"prompt_tokens": 17, "completion_tokens": 5, "total_tokens": 22}
    assert result["reasoning_chars"] == len("think")
    assert result["content_chars"] == len("answer")
    assert result["tool_call_events"] == 1
    assert result["tool_names"] == ["bash"]
    assert result["tool_call_argument_chars"] > 0
    assert "answer" not in json.dumps(result)


def test_sse_parser_rejects_non_object_events_and_missing_receipts():
    result = runner.parse_stream_events(["data: []", "data: [DONE]"])
    assert result["status"] == "malformed"
    assert "event_not_object" in result["errors"]
    assert "missing_finish_reason" in result["errors"]
    assert "missing_usage" in result["errors"]


def test_prometheus_parser_handles_counter_total_suffix():
    values = runner.parse_prometheus(
        """
        vllm:num_requests_running 0
        vllm:num_requests_waiting 0
        vllm:prefix_cache_queries_total{engine=\"0\"} 96
        vllm:prefix_cache_hits_total{engine=\"0\"} 48
        """
    )
    assert runner._metric(values, "prefix_cache_queries") == 96
    assert runner._metric(values, "prefix_cache_hits") == 48


def test_p2p_topology_receipt_runs_read_only_read_and_write_queries(tmp_path, monkeypatch):
    calls = []

    def fake_command(argv, *, timeout=30):
        calls.append((argv, timeout))
        return SimpleNamespace(returncode=0, stdout=f"{argv[-1]}-topology\n", stderr="")

    monkeypatch.setattr(runner, "command", fake_command, raising=False)
    monkeypatch.setattr(runner, "WORK", tmp_path, raising=False)
    receipt = runner.record_gpu_p2p_topology()
    assert [call[0][-1] for call in calls] == ["r", "w"]
    assert all(call[1] == 30 for call in calls)
    assert all(row["returncode"] == 0 for row in receipt["commands"])
    assert receipt["read_only"] is True
    assert json.loads((tmp_path / "GPU_P2P_RECEIPT.json").read_text())["schema"] == "nvidia-smi-p2p-topology-receipt-v1"


def test_reset_and_stream_receipts_against_local_openai_shape_server(tmp_path, monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_GET(self):
            if self.path == "/metrics":
                body = (
                    b"vllm:num_requests_running 0\n"
                    b"vllm:num_requests_waiting 0\n"
                    b"vllm:prefix_cache_queries_total 8\n"
                    b"vllm:prefix_cache_hits_total 4\n"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            if self.path == "/reset_prefix_cache":
                body = b'{"success":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/v1/chat/completions":
                events = [
                    b'data: {"choices":[{"delta":{"reasoning":"r"},"finish_reason":null}]}\n\n',
                    b'data: {"choices":[{"delta":{"content":"c"},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":1,"total_tokens":9}}\n\n',
                    b"data: [DONE]\n\n",
                ]
                body = b"".join(events)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(runner, "WORK", tmp_path, raising=False)
    try:
        reset = runner.reset_prefix_cache(server.server_port, reason="unit")
        assert reset["success"] is True
        assert reset["status"] == "reset_succeeded"
        assert reset["reset_running_requests"] is False
        assert reset["reset_external"] is False
        receipt_path = tmp_path / f"reset_unit_{server.server_port}.json"
        assert json.loads(receipt_path.read_text())["success"] is True
        row = runner.stream_chat(server.server_port, sample_payload(), index=1, label="unit")
        assert row["status"] == "ok"
        assert row["usage"]["total_tokens"] == 9
        assert row["reasoning_chars"] == 1
        assert row["content_chars"] == 1
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_reset_false_never_passes_as_cold(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "WORK", tmp_path, raising=False)
    monkeypatch.setattr(
        runner,
        "read_metrics",
        lambda port: ({"port": port, "available": True, "selected": {"running": 0, "waiting": 0}}, ""),
    )
    monkeypatch.setattr(
        runner,
        "_post_json",
        lambda *args, **kwargs: {"status": 200, "body": {"success": False}, "body_preview": ""},
    )
    monkeypatch.setattr(runner.time, "sleep", lambda _seconds: None)
    with pytest.raises(RuntimeError, match="success=true"):
        runner.reset_prefix_cache(8123, reason="false")
    receipt = json.loads((tmp_path / "reset_false_8123.json").read_text())
    assert receipt["status"] == "reset_failed"
    assert receipt["success"] is False
    assert len(receipt["attempts"]) == 6


def test_each_replay_case_keeps_a_distinct_reset_receipt_stem(monkeypatch):
    calls = []
    monkeypatch.setattr(
        runner,
        "reset_prefix_cache",
        lambda port, *, reason: calls.append((port, reason))
        or {"port": port, "reason": reason, "success": True, "status": "reset_succeeded"},
    )
    monkeypatch.setattr(runner, "metric_snapshot", lambda *_args: {})
    monkeypatch.setattr(
        runner,
        "wait_for_idle",
        lambda *_args: {"idle_observed": True},
    )
    monkeypatch.setattr(
        runner,
        "run_wave",
        lambda ports, payloads, *, label: {
            "label": label,
            "requested": len(payloads),
            "complete_requests": len(payloads),
            "requests": [],
        },
    )
    arm = {"name": "tp4_mtp2_replay", "tp": 4, "replicas": 1, "mtp": 2, "batch": 8192}
    result = runner.run_case(arm, [8042], [sample_payload()], label="c8")
    assert result["label"] == "c8"
    assert calls == [(8042, "tp4_mtp2_replay_c8_cold")]


def test_malformed_cases_are_all_detected():
    receipts = runner.malformed_case_receipts()
    assert {receipt["name"] for receipt in receipts} == {
        "invalid_json",
        "missing_done",
        "missing_finish",
        "missing_usage",
        "negative_usage",
    }
    assert all(receipt["actual"]["status"] == "malformed" for receipt in receipts)


def test_generator_embeds_exact_first_sixteen_and_compiles():
    notebook, manifest = builder.build_notebook()
    assert manifest["count"] == 16
    assert manifest["requests"][0]["roles"] == ["system", "user"]
    assert all(row["tool_count"] == 8 for row in manifest["requests"])
    assert manifest["panels"]["c8"]["count"] == 8
    assert manifest["panels"]["c16"]["count"] == 16
    code = "".join(notebook["cells"][1]["source"])
    compile(code, "generated-realistic-replay", "exec")
    assert "MAX_SECONDS = 3300" in code
    assert "benchmark_results_are_complete" in code
    assert 'STATE["status"] = "complete" if benchmark_results_are_complete(RESULTS)' in code
    assert "root_selects_winner" in json.dumps(notebook["metadata"])
    assert "--attention-config" in code
    assert '"use_trtllm_attention": False' in code
    assert notebook["metadata"]["benchmark"]["attention_config"] == {
        "use_trtllm_attention": False
    }
    assert "aggregate_batch_capacity_caveat" in notebook["metadata"]["benchmark"]
    assert notebook["metadata"]["benchmark"]["runtime_mode"] == "serving_only"
    assert "intentionally not copied or executed" in notebook["metadata"]["benchmark"]["runtime_note"]
    assert "REPLAY_PAYLOADS = [" in code
    assert "REPLAY_SOURCE_MANIFEST = {" in code
    assert "def prepare_runtime(" not in code
    assert "prepare_runtime()" not in code
    assert '"binaries": {}' in code


def test_serving_replay_does_not_stage_agent_runtime(monkeypatch):
    source = (ROOT / "scripts/opencode_l4_realistic_replay_benchmark.py").read_text()
    assert "prepare_runtime()" not in source
    assert "prepare_assets()" in source


def test_completion_gate_rejects_missing_arms_and_incomplete_waves():
    def wave(count):
        return {
            "requested": count,
            "complete_requests": count,
            "requests": [{"status": "ok", "valid": True} for _ in range(count)],
        }

    def arm(name, replicas):
        return {
            "arm": {
                "name": name,
                "tp": 4 if name == "tp4_mtp2_replay" else 2,
                "replicas": replicas,
                "mtp": 2,
                "batch": 8192,
            },
            "status": "complete",
            "cases": [
                {
                    "label": "c8",
                    "concurrency": 8,
                    "cold": {
                        "reset_receipts": [
                            {"success": True, "status": "reset_succeeded"}
                            for _ in range(replicas)
                        ],
                        **wave(8),
                    },
                    "repeat": wave(8),
                },
                {
                    "label": "c16",
                    "concurrency": 16,
                    "cold": {
                        "reset_receipts": [
                            {"success": True, "status": "reset_succeeded"}
                            for _ in range(replicas)
                        ],
                        **wave(16),
                    },
                    "repeat": wave(16),
                },
            ],
        }

    results = [
        arm("tp4_mtp2_replay", 1),
        arm("tp2x2_mtp2_replay", 2),
    ]
    assert runner.benchmark_results_are_complete(results) is True

    missing = copy.deepcopy(results)
    missing[1]["status"] = "not_started_budget"
    assert runner.benchmark_results_are_complete(missing) is False

    partial_wave = copy.deepcopy(results)
    partial_wave[1]["cases"][0]["cold"]["complete_requests"] = 7
    partial_wave[1]["cases"][0]["cold"]["requests"].pop()
    assert runner.benchmark_results_are_complete(partial_wave) is False
