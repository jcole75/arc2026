import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_rlm_mixed_helper_gpu_smoke as smoke


IMAGE = "sha256:" + "1" * 64
MOUNT = {
    "Type": "bind",
    "Source": "/models/qwen",
    "Destination": "/models/Qwen",
    "RW": False,
    "ReadOnly": True,
}


def source(model_path="/models/Qwen", *, speculative_tokens=2):
    return {
        "Image": IMAGE,
        "Config": {
            "Entrypoint": ["vllm", "serve"],
            "Cmd": [
                "--model", model_path,
                "--host", "0.0.0.0",
                "--port", "8000",
                "--max-model-len", "65536",
                "--served-model-name", "fixture-model",
                "--kv-cache-memory-bytes", str(51 * 1024**3),
                "--enable-prefix-caching",
                "--language-model-only",
                "--max-num-batched-tokens", "131072",
                "--max-num-seqs", "144",
                "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": speculative_tokens}),
            ],
            "Env": ["VLLM_USE_V1=1", "HF_HUB_OFFLINE=1", "NO_FORWARD=secret"],
        },
        "Mounts": [MOUNT],
    }


def stage(name, *, model_port, max_model_len, kv_cache_memory_bytes, gpu_memory_utilization, speculative_tokens):
    value = {
        "source_container": f"source-{name}",
        "expected_image_id": IMAGE,
        "model_id": f"fixture-{name}",
        "container_name": f"owned-{name}",
        "model_port": model_port,
        "capture_port": None,
        "max_model_len": max_model_len,
        "max_num_seqs": smoke.MAX_NUM_SEQS,
        "max_num_batched_tokens": smoke.MAX_BATCHED_TOKENS,
        "kv_cache_memory_bytes": kv_cache_memory_bytes,
        "gpu_memory_utilization": gpu_memory_utilization,
        "language_model_only": True,
        "speculative_method": "mtp",
        "speculative_tokens": speculative_tokens,
    }
    value["expected_server_argv"] = ["vllm", "serve", *smoke.derive_server_argv(source(speculative_tokens=speculative_tokens), value)]
    value["expected_server_argv_sha256"] = smoke.sha256_json(value["expected_server_argv"])
    value["expected_mounts_sha256"] = smoke.sha256_json(smoke.source_mounts(source(speculative_tokens=speculative_tokens)))
    return value


def make_bundle(tmp_path, *, timeout_seconds=30):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    predecessor = tmp_path / "predecessor"
    predecessor.mkdir()
    (predecessor / "TERMINAL").write_text("1")
    (predecessor / "COMPLETED").write_text("1")
    summary = predecessor / "summary.json"
    summary.write_text(json.dumps({"official_score_claimed": False}))
    (bundle / "runtime.txt").write_text("runtime\n")
    payload = {
        "schema": smoke.SCHEMA,
        "run_id": "fixture-mixed-helper",
        "output": str(tmp_path / "output"),
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "official_score_claimed": False,
        "predecessor": {
            "path": str(predecessor),
            "summary_path": str(summary),
            "terminal_marker": "TERMINAL",
            "success_marker": "COMPLETED",
            "require_empty_gpu": True,
        },
        "stages": {
            "root27": stage(
                "root27", model_port=smoke.ROOT_MODEL_PORT, max_model_len=smoke.ROOT_MAX_MODEL_LEN,
                kv_cache_memory_bytes=smoke.ROOT_KV_CACHE_BYTES,
                gpu_memory_utilization=smoke.ROOT_GPU_MEMORY_UTILIZATION, speculative_tokens=2,
            ),
            "helper9": stage(
                "helper9", model_port=smoke.HELPER_MODEL_PORT, max_model_len=smoke.HELPER_MAX_MODEL_LEN,
                kv_cache_memory_bytes=smoke.HELPER_KV_CACHE_BYTES,
                gpu_memory_utilization=smoke.HELPER_GPU_MEMORY_UTILIZATION, speculative_tokens=1,
            ),
        },
        "canary": {
            "root_prompt_token_target": smoke.ROOT_PROMPT_TOKENS,
            "root_max_tokens": smoke.ROOT_MAX_TOKENS,
            "helper_max_tokens": smoke.HELPER_MAX_TOKENS,
            "helper_context_max_chars": smoke.HELPER_CONTEXT_CHARS,
            "helper_thinking": True,
            "helper_synthetic_only": True,
            "timeout_seconds": timeout_seconds,
        },
        "source_runtime_receipt": "runtime.txt",
    }
    (bundle / "PLAN.json").write_text(json.dumps(payload, indent=2))
    payload["source_runtime_receipt_sha256"] = hashlib.sha256((bundle / "runtime.txt").read_bytes()).hexdigest()
    (bundle / "PLAN.json").write_text(json.dumps(payload, indent=2))
    (bundle / "SHA256SUMS").write_text(
        f"{hashlib.sha256((bundle / 'runtime.txt').read_bytes()).hexdigest()}  runtime.txt\n"
    )
    sources = {
        payload["stages"][name]["source_container"]: source(speculative_tokens=payload["stages"][name]["speculative_tokens"])
        for name in smoke.STAGE_ORDER
    }
    return bundle, payload, sources


def test_validate_only_binds_sources_and_does_no_lifecycle_or_gpu_work(tmp_path):
    bundle, payload, sources = make_bundle(tmp_path)
    inspected = []
    receipt = smoke.validate_bundle(bundle, inspect=lambda name: inspected.append(name) or sources[name])
    assert receipt["lifecycle_actions"] == []
    assert receipt["gpu_queries"] == 0
    assert set(inspected) == {payload["stages"][name]["source_container"] for name in smoke.STAGE_ORDER}


def long_helper_plan(payload, sources):
    payload['schema'] = smoke.LONG_HELPER_SCHEMA
    payload['canary'].update(helper_max_tokens=32768, helper_prompt_chars=24000, helper_thinking=True)
    for role, port in [('root27', 8032), ('helper9', 8033)]:
        stage = payload['stages'][role]
        stage['model_port'] = port
        stage['expected_server_argv'] = ['vllm', 'serve', *smoke.derive_server_argv(sources[stage['source_container']], stage)]
        stage['expected_server_argv_sha256'] = smoke.sha256_json(stage['expected_server_argv'])
    return payload


def test_long_helper_envelope_requires_explicit_full_budget_and_thinking(tmp_path):
    _bundle, payload, sources = make_bundle(tmp_path)
    long_helper_plan(payload, sources)
    smoke.validate_plan(payload)
    body = smoke.helper_payload('fixture-helper9', thinking=True, max_tokens=32768, prompt_chars=24000)
    smoke._validate_payload('helper9', body, helper_thinking=True, helper_max_tokens=32768)
    assert len(body['messages'][0]['content']) == 24000
    body['chat_template_kwargs']['enable_thinking'] = False
    with pytest.raises(smoke.SmokePlanError, match='thinking metadata'):
        smoke._validate_payload('helper9', body, helper_thinking=True, helper_max_tokens=32768)
    payload['canary']['helper_max_tokens'] = 8192
    with pytest.raises(smoke.SmokePlanError, match='output allowances'):
        smoke.validate_plan(payload)


def test_long_helper_ownership_does_not_accept_old_profile_labels(tmp_path):
    _bundle, payload, sources = make_bundle(tmp_path)
    long_helper_plan(payload, sources)
    stage = payload['stages']['helper9']
    source = sources[stage['source_container']]
    identity = smoke.derive_stage_identity(source, stage)
    command = smoke.owned_create_command(payload, 'helper9', source, identity)
    assert f'arc.queue.schema={smoke.LONG_HELPER_SCHEMA}' in command
    state = {'Config': {'Labels': {'arc.queue.schema': smoke.SCHEMA,
              'arc.queue.run_id': payload['run_id'], 'arc.queue.stage': 'helper9'}}}
    assert not smoke._owned_container(stage['container_name'], payload['run_id'], 'helper9',
                                     inspect=lambda _: state, schema=smoke.LONG_HELPER_SCHEMA)


def test_server_identity_preserves_readonly_source_and_target_limits(tmp_path):
    bundle, payload, sources = make_bundle(tmp_path)
    identity = smoke.derive_stage_identity(sources[payload["stages"]["root27"]["source_container"]], payload["stages"]["root27"])
    assert identity["server_argv"][identity["server_argv"].index("--port") + 1] == "8008"
    assert "--gpu-memory-utilization" in identity["server_argv"]
    assert identity["mounts"][0]["read_only"] is True
    command = smoke.owned_create_command(payload, "root27", sources[payload["stages"]["root27"]["source_container"]], identity)
    assert "--entrypoint" in command and "vllm" in command
    assert "NO_FORWARD=secret" not in command
    assert all("--gpus" in command for _ in [0])


def test_validate_only_rejects_argv_or_source_drift(tmp_path):
    bundle, payload, sources = make_bundle(tmp_path)
    changed = dict(sources[payload["stages"]["root27"]["source_container"]])
    changed["Image"] = "sha256:" + "2" * 64
    with pytest.raises(smoke.SmokePlanError, match="image ID"):
        smoke.validate_bundle(bundle, inspect=lambda name: changed if name == payload["stages"]["root27"]["source_container"] else sources[name])
    payload["stages"]["helper9"]["gpu_memory_utilization"] = 0.40
    with pytest.raises(smoke.SmokePlanError, match="gpu_memory"):
        smoke.validate_plan(payload)


def test_synthetic_payloads_are_label_free_and_helper_can_disable_thinking_only_as_canary():
    root = smoke.root_payload("qwen38-nvfp4")
    helper = smoke.helper_payload("qwen35-9b", thinking=False)
    smoke._validate_payload("root27", root, helper_thinking=False)
    smoke._validate_payload("helper9", helper, helper_thinking=False)
    assert root["max_tokens"] == smoke.ROOT_MAX_TOKENS
    assert helper["max_tokens"] == smoke.HELPER_MAX_TOKENS
    assert root["chat_template_kwargs"]["enable_thinking"] is False
    assert helper["chat_template_kwargs"]["enable_thinking"] is False
    assert "ARC" not in json.dumps(root).upper()


def test_gpu_process_gate_rejects_ambiguous_nvidia_output():
    assert smoke._gpu_process_pids(lambda: "No running processes found.") == []
    assert smoke._gpu_process_pids(lambda: "1234\n5678\n") == [1234, 5678]
    with pytest.raises(RuntimeError, match="unrecognized compute-process row"):
        smoke._gpu_process_pids(lambda: "N/A\n")


class _AdmissionHandler(BaseHTTPRequestHandler):
    prompt_override = None
    def do_POST(self):  # noqa: N802
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        prompt_tokens = smoke.ROOT_PROMPT_TOKENS if body["max_tokens"] == smoke.ROOT_MAX_TOKENS else 100
        if self.prompt_override is not None:
            prompt_tokens = self.prompt_override
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        events = [
            {"model": body["model"], "choices": [{"delta": {"content": "READY"}}]},
            {"model": body["model"], "choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"model": body["model"], "choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1}},
        ]
        for event in events:
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, *_args):
        return


def test_stream_request_requires_natural_stop_usage_and_model_identity(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _AdmissionHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        root = smoke.run_stream_request(
            "root27", f"http://127.0.0.1:{server.server_port}", "qwen38-nvfp4",
            smoke.root_payload("qwen38-nvfp4"), tmp_path / "root", timeout_seconds=None,
        )
        helper = smoke.run_stream_request(
            "helper9", f"http://127.0.0.1:{server.server_port}", "qwen35-9b",
            smoke.helper_payload("qwen35-9b"), tmp_path / "helper", timeout_seconds=10,
        )
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert root["status"] == "passed"
    assert root["admission_tokens"] == smoke.ROOT_PROMPT_TOKENS + smoke.ROOT_MAX_TOKENS
    assert helper["status"] == "passed"


def test_wait_for_model_retries_transient_container_inspection(tmp_path):
    calls = {"probe": 0, "inspect": 0}

    def probe(_url):
        calls["probe"] += 1
        return calls["probe"] >= 2

    def inspect(_name):
        calls["inspect"] += 1
        if calls["inspect"] == 1:
            raise RuntimeError("temporary docker inspect failure")
        return {"State": {"Running": True, "Status": "running"}}

    smoke.wait_for_model(
        "http://127.0.0.1:1", "owned-root27", tmp_path, 0,
        inspect=inspect, probe=probe, sleep=lambda _seconds: None,
    )
    assert calls == {"probe": 2, "inspect": 1}
    assert json.loads((tmp_path / "STARTUP_STATUS.json").read_text())["status"] == "ready"


@pytest.mark.parametrize('long_helper', [False, True])
def test_run_smoke_starts_root_then_helper_and_stops_only_owned_containers(tmp_path, long_helper, monkeypatch):
    bundle, payload, sources = make_bundle(tmp_path)
    if long_helper:
        long_helper_plan(payload, sources)
        (bundle / 'PLAN.json').write_text(json.dumps(payload))
    states = {}
    creates = []
    starts = []
    stops = []
    original_write_text = Path.write_text

    def checked_write(path, *args, **kwargs):
        if path.parent == Path(payload['output']) and path.name in ('COMPLETED', 'FAILED', 'TERMINAL'):
            assert (path.parent / 'RESULT.json').is_file()
        return original_write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'write_text', checked_write)

    def inspect(name):
        if name in sources:
            return sources[name]
        return states[name]

    def create(command):
        name = command[command.index("--name") + 1]
        stage_name = next(stage for stage in smoke.STAGE_ORDER if payload["stages"][stage]["container_name"] == name)
        states[name] = {"Config": {"Labels": {
            "arc.queue.schema": payload['schema'],
            "arc.queue.run_id": payload["run_id"],
            "arc.queue.stage": stage_name,
        }}, "State": {"Running": False, "Status": "created"}}
        creates.append(command)

    def start(name):
        states[name]["State"] = {"Running": True, "Status": "running"}
        starts.append(name)

    def stop(name):
        states[name]["State"] = {"Running": False, "Status": "exited"}
        stops.append(name)

    def request(role, _url, model, body, _path):
        if role == 'helper9':
            assert body['max_tokens'] == (32768 if long_helper else 8192)
            assert body['chat_template_kwargs']['enable_thinking'] is True
            if long_helper:
                assert len(body['messages'][0]['content']) == 24000
        return {"status": "passed", "role": role, "model_id": model, "usage": {
            "prompt_tokens": smoke.ROOT_PROMPT_TOKENS if role == "root27" else 100,
            "completion_tokens": 1,
        }, "content": "READY"}

    result = smoke.run_smoke(
        bundle, inspect=inspect, create=create, start=start, stop=stop,
        gpu_query=lambda: "", health_probe=lambda _url: True, sleep=lambda _seconds: None,
        request_fn=request,
    )
    assert result["status"] == "complete"
    assert result['plan_schema'] == payload['schema']
    assert starts == ["owned-root27", "owned-helper9"]
    assert stops == ["owned-helper9", "owned-root27"]
    assert (Path(payload["output"]) / "COMPLETED").is_file()
    assert (Path(payload["output"]) / "TERMINAL").is_file()
    assert result["requests"]["root27"]["status"] == "passed"
    assert result["requests"]["helper9"]["status"] == "passed"
    status = json.loads((Path(payload["output"]) / "STATUS.json").read_text())
    assert status["state"] == "terminal"
    assert status["status"] == "complete"
    assert status['schema'] == payload['schema']


@pytest.mark.parametrize('reported_tokens,expected', [(1, 'failed'), (12000, 'passed'), (40000, 'failed')])
def test_long_helper_stream_enforces_real_prompt_usage_and_context(tmp_path, monkeypatch, reported_tokens, expected):
    monkeypatch.setattr(_AdmissionHandler, 'prompt_override', reported_tokens)
    server = ThreadingHTTPServer(('127.0.0.1', 0), _AdmissionHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = smoke.run_stream_request(
            'helper9', f'http://127.0.0.1:{server.server_port}', 'fixture-helper9',
            smoke.helper_payload('fixture-helper9', thinking=True, max_tokens=32768, prompt_chars=24000),
            tmp_path / 'long-helper', timeout_seconds=10, plan_schema=smoke.LONG_HELPER_SCHEMA)
    finally:
        server.shutdown()
        thread.join(timeout=5)
    assert result['status'] == expected
    assert result['schema'].startswith(smoke.LONG_HELPER_SCHEMA)
    if expected == 'passed':
        assert result['admission_tokens'] == 44768
        assert result['prompt_characters'] == 24000


def test_run_smoke_passes_null_canary_timeout_without_defaulting_to_wall_deadline(tmp_path, monkeypatch):
    bundle, payload, sources = make_bundle(tmp_path, timeout_seconds=None)
    states = {}
    timeouts = []

    def inspect(name):
        if name in sources:
            return sources[name]
        return states[name]

    def create(command):
        name = command[command.index("--name") + 1]
        stage_name = next(stage for stage in smoke.STAGE_ORDER if payload["stages"][stage]["container_name"] == name)
        states[name] = {"Config": {"Labels": {
            "arc.queue.schema": smoke.SCHEMA, "arc.queue.run_id": payload["run_id"], "arc.queue.stage": stage_name,
        }}, "State": {"Running": False, "Status": "created"}}

    def start(name):
        states[name]["State"] = {"Running": True, "Status": "running"}

    def stop(_name):
        return None

    def default_request(_role, _url, _model, _body, _path, timeout_seconds, *, plan_schema):
        timeouts.append(timeout_seconds)
        return {"status": "passed", "content": "READY"}

    monkeypatch.setattr(smoke, "_default_request", default_request)
    result = smoke.run_smoke(
        bundle, inspect=inspect, create=create, start=start, stop=stop,
        gpu_query=lambda: "", health_probe=lambda _url: True, sleep=lambda _seconds: None,
    )
    assert result["status"] == "complete"
    assert timeouts == [None, None]


def test_run_smoke_revalidates_plan_and_manifest_before_first_create(tmp_path):
    bundle, payload, sources = make_bundle(tmp_path)
    states = {}
    creates = []
    calls = 0

    def inspect(name):
        if name in sources:
            return sources[name]
        return states[name]

    def create(command):
        creates.append(command)

    def gpu_query():
        nonlocal calls
        calls += 1
        if calls == 2:  # first empty-GPU gate query, after the initial snapshot
            (bundle / "runtime.txt").write_text("changed after queue wait\n")
        return ""

    result = smoke.run_smoke(
        bundle, inspect=inspect, create=create, gpu_query=gpu_query,
        health_probe=lambda _url: True, sleep=lambda _seconds: None,
    )
    assert result["status"] == "failed"
    assert creates == []
    assert "hash mismatch" in result["error"]


def test_run_smoke_records_failure_and_stops_both_owned_servers(tmp_path):
    bundle, payload, sources = make_bundle(tmp_path)
    states = {}
    stopped = []

    def inspect(name):
        if name in sources:
            return sources[name]
        return states[name]

    def create(command):
        name = command[command.index("--name") + 1]
        stage_name = next(stage for stage in smoke.STAGE_ORDER if payload["stages"][stage]["container_name"] == name)
        states[name] = {"Config": {"Labels": {
            "arc.queue.schema": smoke.SCHEMA, "arc.queue.run_id": payload["run_id"], "arc.queue.stage": stage_name,
        }}, "State": {"Running": False, "Status": "created"}}

    def start(name):
        states[name]["State"] = {"Running": True, "Status": "running"}

    def stop(name):
        stopped.append(name)

    def request(role, _url, model, _body, _path):
        return {"status": "failed" if role == "helper9" else "passed", "role": role, "model_id": model}

    result = smoke.run_smoke(
        bundle, inspect=inspect, create=create, start=start, stop=stop,
        gpu_query=lambda: "", health_probe=lambda _url: True, sleep=lambda _seconds: None,
        request_fn=request,
    )
    assert result["status"] == "failed"
    assert stopped == ["owned-helper9", "owned-root27"]
    assert (Path(payload["output"]) / "FAILED").is_file()
    assert (Path(payload["output"]) / "TERMINAL").is_file()
