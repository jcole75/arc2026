"""Bounded Kaggle serving benchmark; embedded by its notebook builder.

The builder supplies verified offline setup helpers and META. No query labels,
competition submission, external model endpoint, or local GPU are used.
"""

import concurrent.futures
import statistics
import traceback


ARMS = [
    {"name": "tp4_mtp2_b8192", "tp": 4, "replicas": 1, "mtp": 2, "batch": 8192},
    {"name": "tp4_no_mtp_b8192", "tp": 4, "replicas": 1, "mtp": 0, "batch": 8192},
    {"name": "tp4_mtp2_b16384", "tp": 4, "replicas": 1, "mtp": 2, "batch": 16384},
    {"name": "tp2x2_mtp2_b8192", "tp": 2, "replicas": 2, "mtp": 2, "batch": 8192},
]
PROCESSES = []
RESULTS = []
DEADLINE_RESERVE_SECONDS = 45.0


class BenchmarkDeadline(BaseException):
    """Internal wall-clock expiry that bypasses per-request error handling."""


_DEADLINE_PREVIOUS_HANDLER = None
_DEADLINE_ARMED = False


def _disarm_deadline():
    """Cancel the alarm before owned-server cleanup or receipt writes."""
    global _DEADLINE_PREVIOUS_HANDLER, _DEADLINE_ARMED
    if not _DEADLINE_ARMED:
        return
    signal.setitimer(signal.ITIMER_REAL, 0.0)
    previous = _DEADLINE_PREVIOUS_HANDLER
    _DEADLINE_PREVIOUS_HANDLER = None
    _DEADLINE_ARMED = False
    if previous is not None:
        signal.signal(signal.SIGALRM, previous)


def _deadline_handler(signum, _frame):
    STATE["deadline_expired"] = True
    STATE["deadline_signal"] = int(signum)
    # Bypass request/arm Exception handlers so a truncated benchmark cannot
    # be reported as an ordinary arm error.
    _disarm_deadline()
    raise BenchmarkDeadline("global benchmark deadline expired")


def _arm_deadline(seconds=None):
    """Arm a Linux wall-clock alarm, leaving time for cleanup and receipts."""
    global _DEADLINE_PREVIOUS_HANDLER, _DEADLINE_ARMED
    if not hasattr(signal, "SIGALRM") or not hasattr(signal, "setitimer"):
        raise RuntimeError("Linux SIGALRM/setitimer is required for bounded serving diagnostics")
    _disarm_deadline()
    delay = max(0.05, float(seconds if seconds is not None else MAX_SECONDS - DEADLINE_RESERVE_SECONDS))
    _DEADLINE_PREVIOUS_HANDLER = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _deadline_handler)
    signal.setitimer(signal.ITIMER_REAL, delay)
    _DEADLINE_ARMED = True
    STATE["deadline_guard"] = {
        "armed": True,
        "seconds": delay,
        "reserve_seconds": DEADLINE_RESERVE_SECONDS,
        "signal": "SIGALRM",
    }


def _deadline_checkpoint():
    """Check between large local I/O units as well as relying on SIGALRM."""
    if STATE.get("deadline_expired") or remaining() <= DEADLINE_RESERVE_SECONDS:
        STATE["deadline_expired"] = True
        _disarm_deadline()
        raise BenchmarkDeadline("global benchmark deadline expired")


def api(port, path, payload=None, timeout=30):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode()
    return json.loads(raw) if raw else None


def reset_prefix_cache(port, timeout=30):
    """Require vLLM's reset acknowledgement before naming a wave cold.

    A completed HTTP stream can precede scheduler cleanup. A false reset
    receipt therefore gets a bounded retry; it must never silently count as
    a cold cache. The successful response proves the block hashes were reset.
    """
    started = time.monotonic()
    attempts = 0
    last = None
    while time.monotonic() - started < timeout and remaining() > 90:
        attempts += 1
        last = api(port, "/reset_prefix_cache", {}, timeout=min(10, timeout))
        if isinstance(last, dict) and last.get("success") is True:
            return {"port": port, "success": True, "attempts": attempts,
                    "elapsed_seconds": time.monotonic() - started}
        time.sleep(0.1)
    raise RuntimeError(f"prefix reset did not succeed on port {port}: {last!r}")


def stop_servers():
    # Only process groups started by this benchmark belong to this lifecycle.
    if globals().get("STATE", {}).get("deadline_expired"):
        _disarm_deadline()
    for process in PROCESSES:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 15
    for process in PROCESSES:
        try:
            process.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    PROCESSES.clear()


def metric_snapshot(ports, name):
    snapshots = []
    for port in ports:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as response:
                raw = response.read().decode()
            (WORK / f"{name}_{port}.prom").write_text(raw)
            snapshots.append({"port": port, "bytes": len(raw)})
        except Exception as exc:
            snapshots.append({"port": port, "error": repr(exc)})
    return snapshots


def start_arm(arm, model_root, site):
    ports = []
    started = now()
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
            "--model", str(model_root), "--served-model-name", "opencode-benchmark",
            "--host", "127.0.0.1", "--port", str(port),
            "--quantization", "compressed-tensors", "--tensor-parallel-size", str(arm["tp"]),
            "--distributed-executor-backend", "mp", "--max-model-len", "262144",
            "--max-num-seqs", str(16 // arm["replicas"]),
            "--max-num-batched-tokens", str(arm["batch"]), "--gpu-memory-utilization", "0.90",
            "--disable-custom-all-reduce", "--reasoning-parser", "qwen3",
            "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
            "--language-model-only", "--enable-prefix-caching", "--no-enable-log-requests",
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
    write_json(f"{arm['name']}_starting.json", commands)
    deadline = min(STARTED + MAX_SECONDS - 120, started + 1000)
    pending = set(ports)
    next_progress = 0
    while pending and now() < deadline:
        if any(process.poll() is not None for process in PROCESSES):
            raise RuntimeError(f"server exited: {[p.poll() for p in PROCESSES]}")
        for port in list(pending):
            try:
                api(port, "/health", timeout=2)
                models = api(port, "/v1/models")
                assert [m["id"] for m in models["data"]] == ["opencode-benchmark"]
                pending.remove(port)
            except (OSError, ValueError):
                pass
        if now() >= next_progress:
            print(json.dumps({"arm": arm["name"], "startup_elapsed": now() - started, "pending": sorted(pending)}), flush=True)
            next_progress = now() + 30
        if pending:
            time.sleep(2)
    if pending:
        raise TimeoutError(f"startup deadline, pending ports {pending}")
    return ports, {"startup_seconds": now() - started, "commands": commands}


def stream_completion(port, tokens, max_tokens=256):
    payload = {"model": "opencode-benchmark", "prompt": tokens, "max_tokens": max_tokens,
               "temperature": 0, "seed": 73, "ignore_eos": True, "stream": True,
               "stream_options": {"include_usage": True}}
    started = time.monotonic()
    first = None
    usage = None
    chunks = []
    finish_reason = None
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions",
                                     data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=min(240, max(1, remaining() - 60))) as response:
        for raw in response:
            if time.monotonic() - started > 240 or remaining() < 60:
                raise TimeoutError("request total wall deadline")
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                chunk = choice.get("text", "")
                if chunk:
                    if first is None:
                        first = time.monotonic()
                    chunks.append(chunk)
                finish_reason = choice.get("finish_reason") or finish_reason
    elapsed = time.monotonic() - started
    text = "".join(chunks)
    if not usage or usage.get("completion_tokens") != max_tokens:
        raise RuntimeError(f"incomplete fixed-length response: {usage!r}, finish={finish_reason}")
    return {"elapsed_seconds": elapsed, "ttft_seconds": None if first is None else first - started,
            "usage": usage, "finish_reason": finish_reason,
            "response_sha256": hashlib.sha256(text.encode()).hexdigest(), "response_preview": text[:300]}


def make_prompts(port, length, count):
    # Fixed synthetic grids only. Distinct leading tokens prevent inter-request
    # cache reuse; the second round repeats exactly the same per-worker prompt.
    body = "\n".join(" ".join(str((i * 3 + j * 7) % 10) for j in range(30)) for i in range(30))
    tokens = api(port, "/tokenize", {"model": "opencode-benchmark", "prompt": body})["tokens"]
    tail = api(port, "/tokenize", {"model": "opencode-benchmark", "prompt": "\nWrite Python code to identify connected same-color objects in this grid and return their coordinates.\n"})["tokens"]
    result = []
    for index in range(count):
        prefix = api(port, "/tokenize", {"model": "opencode-benchmark", "prompt": f"Synthetic training fixture {index:04d}\n"})["tokens"]
        fill = length - len(prefix) - len(tail)
        result.append(prefix + (tokens * (fill // len(tokens) + 1))[:fill] + tail)
    return result


def run_wave(ports, prompts):
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as executor:
        futures = [executor.submit(stream_completion, ports[i % len(ports)], prompt) for i, prompt in enumerate(prompts)]
        rows = []
        for future in futures:
            try:
                rows.append(future.result())
            except Exception as exc:
                rows.append({"error": repr(exc)})
    elapsed = time.monotonic() - started
    good = [row for row in rows if "error" not in row]
    total = sum(row["usage"]["completion_tokens"] for row in good)
    return {"wall_seconds": elapsed, "complete_requests": len(good), "requested": len(prompts),
            "completion_tokens": total, "completion_tokens_per_second": total / elapsed,
            "median_ttft_seconds": statistics.median([r["ttft_seconds"] for r in good if r["ttft_seconds"] is not None]) if good else None,
            "requests": rows}


def benchmark_main():
    _arm_deadline()
    try:
        enforce_four_l4()
        topology = command(["nvidia-smi", "topo", "-m"])
        (WORK / "gpu_topology.txt").write_text(topology.stdout + topology.stderr)
        started = now()
        prepare_runtime()
        model_root, site, _ = prepare_assets()
        STATE["setup_seconds"] = now() - started
        for arm in ARMS:
            if remaining() < 900:
                RESULTS.append({"arm": arm, "status": "not_started_budget"})
                continue
            result = {"arm": arm, "status": "starting", "cases": []}
            RESULTS.append(result)
            try:
                ports, info = start_arm(arm, model_root, site)
                result.update(info)
                # Explicit unmeasured graph/kernel warmup on every replica.
                for port in ports:
                    warm = make_prompts(port, 1024, 1)[0]
                    stream_completion(port, warm, max_tokens=32)
                for length, concurrency in ((8192, 8), (8192, 16), (32768, 8)):
                    if remaining() < 300:
                        result["status"] = "partial_budget"
                        break
                    case = {"prompt_tokens": length, "concurrency": concurrency, "rounds": []}
                    result["cases"].append(case)
                    prompts = make_prompts(ports[0], length, concurrency)
                    case["cache_reset_receipts"] = [reset_prefix_cache(port) for port in ports]
                    for repeat in range(2):
                        key = f"{arm['name']}_p{length}_c{concurrency}_r{repeat}"
                        metric_snapshot(ports, key + "_before")
                        wave = run_wave(ports, prompts)
                        wave["cache_round"] = "cold" if repeat == 0 else "repeat"
                        case["rounds"].append(wave)
                        metric_snapshot(ports, key + "_after")
                        write_json(key + ".json", wave)
                        write_json("BENCHMARK_RESULTS.json", RESULTS)
                else:
                    result["status"] = "complete" if all(r["complete_requests"] == r["requested"] for c in result["cases"] for r in c["rounds"]) else "request_errors"
            except Exception as exc:
                result.update(status="error", error=repr(exc), traceback=traceback.format_exc())
            finally:
                stop_servers()
                write_json("BENCHMARK_RESULTS.json", RESULTS)
        STATE["status"] = "complete" if all(r["status"] == "complete" for r in RESULTS) else "partial_or_failed"
    except BenchmarkDeadline as exc:
        STATE.update(status="deadline_expired", deadline_expired=True, error=repr(exc))
    except BaseException as exc:
        STATE.update(status="error", error=repr(exc), traceback=traceback.format_exc())
    finally:
        _disarm_deadline()
        stop_servers()
        if STATE.get("deadline_expired"):
            STATE["status"] = "deadline_expired"
        STATE["wall_seconds"] = now() - STARTED
        STATE["query_labels_read"] = False
        STATE["competition_submission_created"] = False
        write_json("BENCHMARK_RESULTS.json", RESULTS)
        write_json("FINAL_RECEIPT.json", STATE)
        print(json.dumps(STATE, indent=2), flush=True)


benchmark_main()
