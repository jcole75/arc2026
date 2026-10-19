"""Replay a small, fixed OpenCode request panel on the physical L4 serving arms.

The notebook builder injects ``REPLAY_PAYLOADS`` from the first sixteen captured
requests and runs fixed c8 and c16 cases. This module deliberately keeps the panel independent of any prior
assistant/tool response: only the captured system and user messages and tool
schemas are sent.  It is a serving diagnostic, not an ARC evaluator.
"""

import concurrent.futures
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import time
import traceback
import urllib.error
import urllib.request


MODEL_NAME = "opencode-replay"
REPLAY_MAX_TOKENS = 1024
REPLAY_SEED = 73
CANARY_MAX_TOKENS = 32
REPLAY_COUNT = 16
REPLAY_CASES = (
    {"label": "c8", "count": 8},
    {"label": "c16", "count": 16},
)
REPLAY_WAVES = ("cold", "repeat")
SERVING_CONFIG = {
    "gpu_memory_utilization": 0.90,
    "kv_cache_memory_bytes": None,
    "custom_all_reduce": "disabled (NCCL comparison baseline)",
    "attention_config": {"use_trtllm_attention": False},
    "aggregate_batch_capacity_caveat": (
        "max_num_batched_tokens is per vLLM server: TP4 has one 8192-token scheduler; "
        "TP2x2 has two independent 8192-token schedulers (16384 aggregate)."
    ),
    "kv_cache_note": (
        "Controlled comparison uses the deployed public2h/speed-screen 0.90 setting; "
        "the separate quickconclusion production server uses an 8 GiB KV pool, so this "
        "replay does not claim equivalence on that long-tail memory configuration."
    ),
}
ARMS = [
    {"name": "tp4_mtp2_replay", "tp": 4, "replicas": 1, "mtp": 2, "batch": 8192},
    {"name": "tp2x2_mtp2_replay", "tp": 2, "replicas": 2, "mtp": 2, "batch": 8192},
]
EXPECTED_ARM_CONFIG = {arm["name"]: arm for arm in ARMS}

# The generator replaces these two constants with the audited request panel.
REPLAY_PAYLOADS = []
REPLAY_SOURCE_MANIFEST = {}
PROCESSES = []
RESULTS = []

_PROM_LINE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|NaN|[+-]?Inf)(?:\s+\d+)?$"
)


def wave_is_complete(wave, *, expected_count=None):
    """Return true only when every request in a measured wave is valid."""
    if not isinstance(wave, dict):
        return False
    requested = wave.get("requested")
    complete = wave.get("complete_requests")
    requests = wave.get("requests")
    if expected_count is None:
        expected_count = REPLAY_COUNT
    if (
        type(requested) is not int
        or requested != expected_count
        or type(complete) is not int
        or complete != requested
        or not isinstance(requests, list)
        or len(requests) != requested
    ):
        return False
    return all(
        isinstance(row, dict)
        and row.get("status") == "ok"
        and row.get("valid") is True
        for row in requests
    )


def case_is_complete(case, *, replica_count, expected_count=None):
    """Return true only for a complete cold/repeat case with reset receipts."""
    if not isinstance(case, dict):
        return False
    cold = case.get("cold")
    repeat = case.get("repeat")
    receipts = cold.get("reset_receipts") if isinstance(cold, dict) else None
    count = case.get("concurrency", expected_count)
    if expected_count is None and type(count) is not int:
        count = None
    return (
        type(count) is int
        and (expected_count is None or count == expected_count)
        and wave_is_complete(cold, expected_count=count)
        and wave_is_complete(repeat, expected_count=count)
        and isinstance(receipts, list)
        and len(receipts) == replica_count
        and all(
            isinstance(receipt, dict)
            and receipt.get("success") is True
            and receipt.get("status") == "reset_succeeded"
            for receipt in receipts
        )
    )


def arm_result_is_complete(result):
    """Return true only when this arm contains every planned measured wave."""
    if not isinstance(result, dict) or result.get("status") != "complete":
        return False
    arm = result.get("arm")
    if not isinstance(arm, dict) or type(arm.get("replicas")) is not int:
        return False
    expected = EXPECTED_ARM_CONFIG.get(arm.get("name"))
    if expected is None or any(arm.get(key) != value for key, value in expected.items()):
        return False
    cases = result.get("cases")
    if not isinstance(cases, list) or len(cases) != len(REPLAY_CASES):
        return False
    by_label = {
        case.get("label"): case
        for case in cases
        if isinstance(case, dict) and isinstance(case.get("label"), str)
    }
    return all(
        isinstance(case := by_label.get(spec["label"]), dict)
        and case.get("concurrency") == spec["count"]
        and case_is_complete(
            case,
            replica_count=arm["replicas"],
            expected_count=spec["count"],
        )
        for spec in REPLAY_CASES
    )


def benchmark_results_are_complete(results):
    """Return true only when every declared arm completed both replay waves."""
    if not isinstance(results, list) or len(results) != len(ARMS):
        return False
    expected = {arm["name"] for arm in ARMS}
    names = {
        row.get("arm", {}).get("name")
        for row in results
        if isinstance(row, dict) and isinstance(row.get("arm"), dict)
    }
    return names == expected and all(arm_result_is_complete(row) for row in results)


def _budget_remaining():
    helper = globals().get("remaining")
    if callable(helper):
        return float(helper())
    return 3600.0


def _clock():
    helper = globals().get("now")
    return float(helper()) if callable(helper) else time.time()


def _artifact(name, value):
    helper = globals().get("write_json")
    if callable(helper):
        return helper(name, value)
    work = globals().get("WORK")
    path = work / name if work is not None else Path(name).absolute()
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return path


def _write_text(name, value):
    work = globals().get("WORK")
    path = (work / name) if work is not None else Path(name).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")
    return path


def validate_replay_payloads(payloads):
    """Validate the no-history replay contract and return a compact manifest."""
    if not isinstance(payloads, list) or len(payloads) != REPLAY_COUNT:
        raise ValueError(f"replay panel must contain exactly {REPLAY_COUNT} payloads")
    manifest = []
    system_hashes = set()
    tool_hashes = set()
    for index, payload in enumerate(payloads, 1):
        if not isinstance(payload, dict):
            raise ValueError(f"payload {index} is not an object")
        forbidden = {"response", "responses", "solution", "solutions", "assistant_message"}
        leaked = sorted(forbidden.intersection(payload))
        if leaked:
            raise ValueError(f"payload {index} contains response fields: {leaked}")
        messages = payload.get("messages")
        if not isinstance(messages, list) or [m.get("role") for m in messages if isinstance(m, dict)] != ["system", "user"]:
            raise ValueError(f"payload {index} must contain exactly system and user messages")
        if any(not isinstance(message, dict) or set(message) - {"role", "content"} for message in messages):
            raise ValueError(f"payload {index} has unexpected message fields")
        if any(message.get("role") in {"assistant", "tool"} for message in messages):
            raise ValueError(f"payload {index} contains prior assistant/tool history")
        if not all(isinstance(message.get("content"), str) for message in messages):
            raise ValueError(f"payload {index} message content must be text")
        tools = payload.get("tools")
        if not isinstance(tools, list) or len(tools) != 8 or any(not isinstance(tool, dict) for tool in tools):
            raise ValueError(f"payload {index} must preserve exactly eight tool schemas")
        tool_names = []
        for tool in tools:
            function = tool.get("function")
            if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                raise ValueError(f"payload {index} has an invalid tool schema")
            tool_names.append(function["name"])
        system_hash = hashlib.sha256(messages[0]["content"].encode()).hexdigest()
        tool_hash = hashlib.sha256(
            json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
        system_hashes.add(system_hash)
        tool_hashes.add(tool_hash)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        manifest.append(
            {
                "index": index,
                "source_sha256": hashlib.sha256(canonical).hexdigest(),
                "message_roles": [message["role"] for message in messages],
                "message_chars": [len(message["content"]) for message in messages],
                "tool_count": len(tools),
                "tool_names": tool_names,
                "tools_sha256": tool_hash,
                "system_sha256": system_hash,
            }
        )
    if len(system_hashes) != 1:
        raise ValueError("the replay panel does not share a stable system prefix")
    if len(tool_hashes) != 1:
        raise ValueError("the replay panel does not share stable tool schemas")
    return {
        "count": len(manifest),
        "system_sha256": next(iter(system_hashes)),
        "tools_sha256": next(iter(tool_hashes)),
        "requests": manifest,
    }


def build_replay_payload(template, *, index, max_tokens=REPLAY_MAX_TOKENS, canary=False):
    """Make a deterministic request while preserving the captured prompt/tool prefix."""
    if not isinstance(template, dict):
        raise TypeError("template must be an object")
    result = {
        "model": MODEL_NAME,
        "messages": copy.deepcopy(template["messages"]),
        "tools": copy.deepcopy(template["tools"]),
        "tool_choice": copy.deepcopy(template.get("tool_choice", "auto")),
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
        "seed": REPLAY_SEED,
        "max_tokens": CANARY_MAX_TOKENS if canary else int(max_tokens),
    }
    return result


def parse_prometheus(raw):
    """Parse Prometheus samples, summing duplicate label sets by metric name."""
    values = {}
    for line in raw.splitlines():
        match = _PROM_LINE.match(line.strip())
        if not match:
            continue
        name, number = match.groups()
        try:
            value = float(number)
        except ValueError:
            continue
        if value != value:  # NaN is not useful for queue/reset decisions.
            continue
        values[name] = values.get(name, 0.0) + value
    return values


def _metric(values, suffix):
    exact = values.get(suffix)
    if exact is not None:
        return exact
    matches = [
        value
        for name, value in values.items()
        if name.endswith(suffix) or name.endswith(suffix + "_total")
    ]
    return sum(matches) if matches else None


def read_metrics(port):
    started = time.monotonic()
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as response:
        raw = response.read().decode("utf-8", errors="replace")
    values = parse_prometheus(raw)
    selected = {
        "running": _metric(values, "num_requests_running"),
        "waiting": _metric(values, "num_requests_waiting"),
        "kv_cache_usage": _metric(values, "gpu_cache_usage_perc"),
        "prefix_queries": _metric(values, "prefix_cache_queries"),
        "prefix_hits": _metric(values, "prefix_cache_hits"),
    }
    return {
        "port": port,
        "elapsed_seconds": time.monotonic() - started,
        "raw_bytes": len(raw),
        "selected": selected,
        "available": selected["running"] is not None and selected["waiting"] is not None,
    }, raw


def metric_snapshot(ports, name):
    snapshots = []
    for port in ports:
        try:
            parsed, raw = read_metrics(port)
            _write_text(f"{name}_{port}.prom", raw)
            snapshots.append(parsed)
        except Exception as exc:
            snapshots.append({"port": port, "available": False, "error": repr(exc)})
    return snapshots


def record_gpu_p2p_topology():
    """Capture read-only CUDA P2P read/write topology before starting servers."""
    receipt = {
        "schema": "nvidia-smi-p2p-topology-receipt-v1",
        "read_only": True,
        "commands": [],
    }
    for mode in ("r", "w"):
        argv = ["nvidia-smi", "topo", "-p2p", mode]
        try:
            result = command(argv, timeout=30)
            stdout = result.stdout or ""
            stderr = result.stderr or ""
            row = {
                "mode": mode,
                "argv": argv,
                "returncode": result.returncode,
                "stdout": stdout,
                "stderr": stderr,
                "stdout_sha256": hashlib.sha256(stdout.encode()).hexdigest(),
                "stderr_sha256": hashlib.sha256(stderr.encode()).hexdigest(),
            }
        except Exception as exc:
            row = {"mode": mode, "argv": argv, "returncode": None, "error": repr(exc)}
        receipt["commands"].append(row)
    _artifact("GPU_P2P_RECEIPT.json", receipt)
    return receipt


def wait_for_idle(ports, timeout=60):
    started = time.monotonic()
    attempts = 0
    last = []
    while time.monotonic() - started < timeout and _budget_remaining() > 90:
        attempts += 1
        last = []
        try:
            for port in ports:
                parsed, _ = read_metrics(port)
                last.append(parsed)
        except Exception as exc:
            last = [{"available": False, "error": repr(exc)}]
        if last and all(
            row.get("available") and row["selected"]["running"] <= 0 and row["selected"]["waiting"] <= 0
            for row in last
        ):
            return {"idle_observed": True, "attempts": attempts, "elapsed_seconds": time.monotonic() - started, "metrics": last}
        time.sleep(0.5)
    return {"idle_observed": False, "attempts": attempts, "elapsed_seconds": time.monotonic() - started, "metrics": last}


def _post_json(port, path, payload=None, timeout=15):
    data = None if payload is None else json.dumps(payload, separators=(",", ":")).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            status = response.status
    except urllib.error.HTTPError as exc:
        raw = exc.read(512).decode("utf-8", errors="replace")
        return {"status": exc.code, "body": None, "body_preview": raw[:200], "error": f"HTTP {exc.code}"}
    try:
        body = json.loads(raw) if raw else None
    except json.JSONDecodeError:
        body = None
    return {"status": status, "body": body, "body_preview": raw[:200]}


def reset_prefix_cache(port, *, reason, attempts=6):
    """Reset only after proving the scheduler is idle, and retain the receipt."""
    receipt = {
        "schema": "vllm-reset-prefix-cache-receipt-v1",
        "port": port,
        "reason": reason,
        "endpoint": "/reset_prefix_cache",
        "reset_running_requests": False,
        "reset_external": False,
        "started_unix": _clock(),
        "success": False,
        "attempts": [],
    }
    idle = wait_for_idle([port])
    receipt["idle"] = idle
    if not idle.get("idle_observed"):
        receipt["status"] = "reset_not_attempted_scheduler_not_idle"
        _artifact(f"reset_{reason}_{port}.json", receipt)
        raise RuntimeError(f"refusing unverified prefix reset on port {port}: scheduler not idle")
    for attempt in range(1, attempts + 1):
        before, _ = read_metrics(port)
        try:
            response = _post_json(port, "/reset_prefix_cache", {})
        except Exception as exc:
            response = {"status": None, "body": None, "body_preview": "", "error": repr(exc)}
        after = None
        try:
            after, _ = read_metrics(port)
        except Exception as exc:
            after = {"available": False, "error": repr(exc)}
        row = {"attempt": attempt, "response": response, "metrics_before": before, "metrics_after": after}
        receipt["attempts"].append(row)
        body = response.get("body") if isinstance(response, dict) else None
        if response.get("status") == 200 and isinstance(body, dict) and body.get("success") is True:
            receipt.update({"success": True, "status": "reset_succeeded", "finished_unix": _clock()})
            _artifact(f"reset_{reason}_{port}.json", receipt)
            return receipt
        if _budget_remaining() <= 90:
            break
        time.sleep(0.5)
    receipt.update({"status": "reset_failed", "finished_unix": _clock()})
    _artifact(f"reset_{reason}_{port}.json", receipt)
    raise RuntimeError(f"vLLM prefix reset did not return success=true on port {port}")


def parse_stream_events(lines):
    """Summarize an OpenAI-compatible SSE stream without retaining generated text."""
    started = time.monotonic()
    output_hash = hashlib.sha256()
    event_count = 0
    data_count = 0
    content_chars = 0
    reasoning_chars = 0
    tool_call_events = 0
    tool_call_argument_chars = 0
    tool_names = []
    finish_reasons = []
    usage = None
    done_seen = False
    errors = []
    first_event_seconds = None
    for raw in lines:
        if isinstance(raw, bytes):
            line = raw.decode("utf-8", errors="replace").strip()
        else:
            line = str(raw).strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done_seen = True
            continue
        data_count += 1
        try:
            event = json.loads(data)
        except (TypeError, json.JSONDecodeError) as exc:
            errors.append(f"invalid_json:{type(exc).__name__}")
            continue
        if not isinstance(event, dict):
            errors.append("event_not_object")
            continue
        event_count += 1
        if first_event_seconds is None:
            first_event_seconds = time.monotonic() - started
        if event.get("error"):
            errors.append("server_error")
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        choices = event.get("choices") or []
        for choice in choices:
            if not isinstance(choice, dict):
                errors.append("choice_not_object")
                continue
            finish = choice.get("finish_reason")
            if finish is not None:
                finish_reasons.append(str(finish))
            delta = choice.get("delta") or choice.get("message") or {}
            if not isinstance(delta, dict):
                errors.append("delta_not_object")
                continue
            for key in ("reasoning_content", "reasoning"):
                value = delta.get(key)
                if value:
                    if not isinstance(value, str):
                        errors.append(f"{key}_not_text")
                    else:
                        reasoning_chars += len(value)
                        output_hash.update(key.encode() + b"\0" + value.encode())
            value = delta.get("content")
            if value:
                if not isinstance(value, str):
                    errors.append("content_not_text")
                else:
                    content_chars += len(value)
                    output_hash.update(b"content\0" + value.encode())
            calls = delta.get("tool_calls") or []
            if not isinstance(calls, list):
                errors.append("tool_calls_not_list")
                continue
            for call in calls:
                tool_call_events += 1
                if not isinstance(call, dict):
                    errors.append("tool_call_not_object")
                    continue
                function = call.get("function") or {}
                if not isinstance(function, dict):
                    errors.append("tool_function_not_object")
                    continue
                name = function.get("name")
                if name:
                    if not isinstance(name, str):
                        errors.append("tool_name_not_text")
                    elif name not in tool_names:
                        tool_names.append(name)
                    output_hash.update(b"tool_name\0" + str(name).encode())
                arguments = function.get("arguments")
                if arguments:
                    if not isinstance(arguments, str):
                        errors.append("tool_arguments_not_text")
                    else:
                        tool_call_argument_chars += len(arguments)
                        output_hash.update(b"tool_args\0" + arguments.encode())
    if not done_seen:
        errors.append("missing_done")
    if not finish_reasons:
        errors.append("missing_finish_reason")
    if not isinstance(usage, dict):
        errors.append("missing_usage")
    else:
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if field in usage and (not isinstance(usage[field], int) or isinstance(usage[field], bool) or usage[field] < 0):
                errors.append(f"invalid_usage_{field}")
    return {
        "schema": "opencode-replay-stream-v1",
        "status": "ok" if not errors else "malformed",
        "valid": not errors,
        "event_count": event_count,
        "data_event_count": data_count,
        "done_seen": done_seen,
        "finish_reasons": finish_reasons,
        "usage": usage,
        "content_chars": content_chars,
        "reasoning_chars": reasoning_chars,
        "tool_call_events": tool_call_events,
        "tool_call_argument_chars": tool_call_argument_chars,
        "tool_names": tool_names,
        "response_sha256": output_hash.hexdigest(),
        "ttft_seconds": first_event_seconds,
        "errors": errors,
    }


def malformed_case_receipts():
    valid = [
        'data: {"choices":[{"delta":{"reasoning":"think"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}',
        "data: [DONE]",
    ]
    cases = {
        "invalid_json": ["data: {bad", "data: [DONE]"],
        "missing_done": valid[:-1],
        "missing_finish": [valid[0].replace('"finish_reason":null', '"finish_reason":null'), valid[1].replace('"finish_reason":"stop"', '"finish_reason":null'), valid[2]],
        "missing_usage": [valid[0], valid[2]],
        "negative_usage": [valid[0], valid[1].replace('"prompt_tokens":4', '"prompt_tokens":-1'), valid[2]],
    }
    receipts = []
    for name, stream in cases.items():
        result = parse_stream_events(stream)
        receipts.append({"name": name, "expected_status": "malformed", "actual": result})
    return receipts


def stream_chat(port, template, *, index, label, max_tokens=REPLAY_MAX_TOKENS, canary=False):
    payload = build_replay_payload(template, index=index, max_tokens=max_tokens, canary=canary)
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode()
    row = {
        "schema": "opencode-replay-request-v1",
        "index": index,
        "label": label,
        "port": port,
        "request_bytes": len(encoded),
        "request_sha256": hashlib.sha256(encoded).hexdigest(),
        "max_tokens": payload["max_tokens"],
        "started_unix": _clock(),
    }
    started = time.monotonic()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=encoded,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    try:
        timeout = min(300.0, max(1.0, _budget_remaining() - 90.0))
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = parse_stream_events(response)
        row.update(result)
    except Exception as exc:
        row.update({"schema": "opencode-replay-request-v1", "status": "transport_error", "valid": False, "errors": [repr(exc)]})
    row["elapsed_seconds"] = time.monotonic() - started
    row["finished_unix"] = _clock()
    return row


def run_wave(ports, payloads, *, label):
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(payloads)) as executor:
        futures = [
            executor.submit(stream_chat, ports[index % len(ports)], payload, index=index + 1, label=label)
            for index, payload in enumerate(payloads)
        ]
        rows = [future.result() for future in futures]
    elapsed = time.monotonic() - started
    good = [row for row in rows if row.get("status") == "ok" and row.get("valid")]
    completion_tokens = sum((row.get("usage") or {}).get("completion_tokens", 0) for row in good)
    prompt_tokens = sum((row.get("usage") or {}).get("prompt_tokens", 0) for row in good)
    return {
        "schema": "opencode-replay-wave-v1",
        "label": label,
        "wall_seconds": elapsed,
        "requested": len(rows),
        "concurrency": len(rows),
        "complete_requests": len(good),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "completion_tokens_per_second": completion_tokens / elapsed if elapsed else None,
        "median_ttft_seconds": statistics.median([row["ttft_seconds"] for row in good if row.get("ttft_seconds") is not None]) if good else None,
        "reasoning_chars": sum(row.get("reasoning_chars", 0) for row in good),
        "content_chars": sum(row.get("content_chars", 0) for row in good),
        "tool_call_events": sum(row.get("tool_call_events", 0) for row in good),
        "requests": rows,
    }


def run_case(arm, ports, payloads, *, label):
    reset_receipts = [
        reset_prefix_cache(port, reason=f"{arm['name']}_{label}_cold")
        for port in ports
    ]
    cold_before = metric_snapshot(ports, f"{arm['name']}_cold_before")
    cold = run_wave(ports, payloads, label="cold")
    cold["idle_after"] = wait_for_idle(ports)
    if not cold["idle_after"].get("idle_observed"):
        raise RuntimeError("cold replay completed without an observable idle scheduler")
    cold["metrics_after"] = metric_snapshot(ports, f"{arm['name']}_cold_after")
    repeat_before = metric_snapshot(ports, f"{arm['name']}_repeat_before")
    repeat = run_wave(ports, payloads, label="repeat")
    repeat["idle_after"] = wait_for_idle(ports)
    if not repeat["idle_after"].get("idle_observed"):
        raise RuntimeError("repeat replay completed without an observable idle scheduler")
    repeat["metrics_after"] = metric_snapshot(ports, f"{arm['name']}_repeat_after")
    return {
        "schema": "opencode-replay-case-v1",
        "label": label,
        "concurrency": len(payloads),
        "prompt_panel": REPLAY_SOURCE_MANIFEST.get("panels", {}).get(label, REPLAY_SOURCE_MANIFEST),
        "cold": {"reset_receipts": reset_receipts, "metrics_before": cold_before, **cold},
        "repeat": {"metrics_before": repeat_before, **repeat},
    }


def _signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def stop_servers():
    for process in PROCESSES:
        _signal_group(process, signal.SIGTERM)
    deadline = time.monotonic() + 15
    for process in PROCESSES:
        try:
            process.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
        _signal_group(process, signal.SIGKILL)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    PROCESSES.clear()


def start_arm(arm, model_root, site):
    ports = []
    started = _clock()
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4")
    env["PYTHONPATH"] = str(site) + os.pathsep + env.get("PYTHONPATH", "")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(STATE["wheelhouse"]["cuda_library_dirs"] + [env.get("LD_LIBRARY_PATH", "")])
    env = prepare_cuda_linker(env)
    commands = []
    for replica in range(arm["replicas"]):
        port = 8042 + replica
        ports.append(port)
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(model_root), "--served-model-name", MODEL_NAME,
            "--host", "127.0.0.1", "--port", str(port),
            "--quantization", "compressed-tensors", "--tensor-parallel-size", str(arm["tp"]),
            "--distributed-executor-backend", "mp", "--max-model-len", "262144",
            "--max-num-seqs", str(16 // arm["replicas"]), "--max-num-batched-tokens", str(arm["batch"]),
            "--gpu-memory-utilization", "0.90", "--disable-custom-all-reduce",
            "--attention-config", json.dumps({"use_trtllm_attention": False}, separators=(",", ":")),
            "--reasoning-parser", "qwen3",
            "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--language-model-only",
            "--enable-prefix-caching", "--no-enable-log-requests",
        ]
        if arm["mtp"]:
            cmd += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": arm["mtp"]})]
        child_env = env.copy()
        child_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(replica * arm["tp"], (replica + 1) * arm["tp"]))
        log = WORK / f"{arm['name']}_replica{replica}.log"
        with log.open("w") as stream:
            process = subprocess.Popen(cmd, env=child_env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        PROCESSES.append(process)
        commands.append({"argv": cmd, "gpu_ids": child_env["CUDA_VISIBLE_DEVICES"], "pid": process.pid, "log": str(log)})
    _artifact(f"{arm['name']}_starting.json", commands)
    deadline = min(_clock() + _budget_remaining() - 120, started + 1000)
    pending = set(ports)
    while pending and _clock() < deadline:
        if any(process.poll() is not None for process in PROCESSES):
            raise RuntimeError(f"server exited: {[process.poll() for process in PROCESSES]}")
        for port in list(pending):
            try:
                _post_json(port, "/health", timeout=2)
                models = _post_json(port, "/v1/models", timeout=5)
                if models.get("status") == 200 and [item["id"] for item in models["body"]["data"]] == [MODEL_NAME]:
                    pending.remove(port)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if pending:
            time.sleep(2)
    if pending:
        raise TimeoutError(f"startup deadline, pending ports {sorted(pending)}")
    return ports, {"startup_seconds": _clock() - started, "commands": commands}


def benchmark_main():
    global RESULTS
    panel = validate_replay_payloads(REPLAY_PAYLOADS)
    _artifact("REPLAY_SOURCE_MANIFEST.json", {**REPLAY_SOURCE_MANIFEST, "validation": panel})
    malformed = malformed_case_receipts()
    _artifact("MALFORMED_CASES.json", malformed)
    if any(row["actual"]["status"] != row["expected_status"] for row in malformed):
        raise RuntimeError("malformed SSE parser canary failed")
    try:
        enforce_four_l4()
        STATE["serving_config"] = SERVING_CONFIG
        STATE["gpu_p2p"] = record_gpu_p2p_topology()
        topology = command(["nvidia-smi", "topo", "-m"])
        _write_text("gpu_topology.txt", topology.stdout + topology.stderr)
        setup_started = _clock()
        model_root, site, _ = prepare_assets()
        STATE["setup_seconds"] = _clock() - setup_started
        for arm in ARMS:
            if _budget_remaining() < 1200:
                RESULTS.append({"arm": arm, "status": "not_started_budget"})
                continue
            result = {"arm": arm, "status": "starting", "cases": []}
            RESULTS.append(result)
            try:
                ports, info = start_arm(arm, model_root, site)
                result.update(info)
                canaries = [stream_chat(port, REPLAY_PAYLOADS[0], index=1, label="canary", canary=True) for port in ports]
                _artifact(f"{arm['name']}_CANARY.json", canaries)
                if any(row.get("status") != "ok" or not row.get("valid") for row in canaries):
                    raise RuntimeError(f"stream canary failed: {canaries}")
                if _budget_remaining() < 900:
                    result["status"] = "partial_budget_after_canary"
                    continue
                for case_spec in REPLAY_CASES:
                    case_payloads = REPLAY_PAYLOADS[: case_spec["count"]]
                    result["cases"].append(
                        run_case(
                            arm,
                            ports,
                            case_payloads,
                            label=case_spec["label"],
                        )
                    )
                result["status"] = "complete"
                if not arm_result_is_complete(result):
                    result["status"] = "partial_or_failed"
            except Exception as exc:
                result.update({"status": "error", "error": repr(exc), "traceback": traceback.format_exc()})
            finally:
                stop_servers()
            _artifact("BENCHMARK_RESULTS.json", RESULTS)
    finally:
        stop_servers()
        STATE["status"] = "complete" if benchmark_results_are_complete(RESULTS) else "partial_or_failed"
        STATE["finished_unix"] = _clock()
        STATE["query_labels_read"] = False
        STATE["held_out_query_output_labels_read"] = False
        STATE["competition_submission_created"] = False
        _artifact("BENCHMARK_RESULTS.json", RESULTS)
        _artifact("FINAL_RECEIPT.json", {"schema": "opencode-l4-realistic-replay-v1", "state": STATE, "arms": RESULTS, "root_selects_winner": True})


if __name__ == "__main__":
    benchmark_main()
