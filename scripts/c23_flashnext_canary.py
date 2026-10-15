#!/usr/bin/env python3
"""Self-contained C23 L4 speed runtime, embedded verbatim in the notebook.

No solver repository, network downloads, labels, or code dataset is used.
The separate watchdog starts in the first notebook cell, before installation.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback

WORK = Path(os.environ.get("C23_WORK", "/kaggle/working/c23"))
PORT = 8043
MODEL_NAME = "flashnext-c23-prune12"
MODEL_CONFIG_SHA256 = "e765305daba0951974308f4d32c075b52a6a45974730d273f2216718a994d624"
OVERLAY_SHA256 = "97c0caa9fa17649d0108ad1df03a1d0ce36d1c815c778f0cecd9bad9bddd0d00"
WHEEL_LOCK_SHA256 = "98efa12796bb605c4704abc630d40f44109ea247469caaa26d248b8d00707f9f"
DEPTH_TOKENS = 59000
PHASE_SECONDS = 1500
SERVER_CONTEXT = 98304
OUTPUT_CAP = 32768
CHILDREN = []


def write_json(name, value):
    target = WORK / name
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)


def event(kind, **values):
    value = dict(unix=time.time(), ct=time.strftime("%Y-%m-%d %H:%M:%S %Z"), kind=kind, **values)
    with (WORK / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
    print(json.dumps(value, allow_nan=False), flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def proc_identity(pid):
    try:
        # Only Python/pip/vLLM descendants are registered by this notebook.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def register(proc):
    CHILDREN.append(proc)
    try:
        existing = json.loads((WORK / "owned_processes.json").read_text())
    except (OSError, ValueError):
        existing = []
    identities = {v["pid"]: v for v in existing if v["start"] is not None
                  and proc_identity(v["pid"]) == v["start"]}
    for child in CHILDREN:
        if child.poll() is None:
            identities[child.pid] = dict(pid=child.pid, start=proc_identity(child.pid))
    identities[os.getpid()] = dict(pid=os.getpid(), start=proc_identity(os.getpid()))
    write_json("owned_processes.json", list(identities.values()))
    return proc


def owned_descendants(pid):
    result = []
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    except OSError:
        return result
    for child in children:
        child = int(child)
        result.extend(owned_descendants(child))
        result.append((child, proc_identity(child)))
    return result


def stop_owned(pid, start):
    if start is None or proc_identity(pid) != start:
        return
    targets = owned_descendants(pid) + [(pid, start)]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for child, identity in targets:
            if identity is not None and proc_identity(child) == identity:
                try:
                    os.kill(child, sig)
                except ProcessLookupError:
                    pass
        if sig == signal.SIGTERM:
            time.sleep(3)


def watchdog(deadline):
    """An independent process survives blocked installs and notebook interrupts."""
    while not (WORK / "WATCHDOG_DONE").exists() and time.time() < deadline:
        time.sleep(min(2, max(.01, deadline - time.time())))
    if (WORK / "WATCHDOG_DONE").exists():
        return
    write_json("TIMEOUT.json", dict(deadline=deadline, fired=time.time()))
    try:
        owned = json.loads((WORK / "owned_processes.json").read_text())
    except (OSError, ValueError):
        owned = []
    for entry in owned:
        stop_owned(entry["pid"], entry["start"])


def get_json(path, timeout=5):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"GET {path}: HTTP {resp.status}")
        return json.loads(resp.read())
    finally:
        conn.close()


def parse_metrics(text):
    result = {}
    for line in text.splitlines():
        match = re.match(r"^(vllm:[a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+(\S+)$", line)
        if match:
            value = float(match[2])
            if math.isfinite(value):
                result[match[1]] = result.get(match[1], 0) + value
    return result


def metrics():
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=4)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError("metrics endpoint failed")
        raw = response.read().decode()
        parsed = parse_metrics(raw)
        names = ["generation_tokens_total", "prompt_tokens_total", "num_preemptions_total",
                 "kv_cache_usage_perc", "num_requests_running", "num_requests_waiting"]
        values = {k: parsed.get("vllm:" + k) for k in names}
        if any(values[k] is None for k in names):
            raise RuntimeError("required native counters are missing: " + str(values))
        return dict(unix=time.time(), **values)
    finally:
        conn.close()


def rate_summary(samples, seconds=PHASE_SECONDS):
    """Counters include incomplete requests. Never sum SSE chunks as tokens."""
    if len(samples) < 2:
        raise ValueError("insufficient counter samples")
    for a, b in zip(samples, samples[1:]):
        if b["generation_tokens_total"] < a["generation_tokens_total"]:
            raise ValueError("generation counter reset")
        if b["num_preemptions_total"] < a["num_preemptions_total"]:
            raise ValueError("preemption counter reset")
    first, last = samples[0], samples[-1]
    elapsed = last["unix"] - first["unix"]
    windows = []
    for end in range(300, seconds + 1, 300):
        start_time, end_time = first["unix"] + end - 300, first["unix"] + end
        a = min(samples, key=lambda s: abs(s["unix"] - start_time))
        b = min(samples, key=lambda s: abs(s["unix"] - end_time))
        duration = b["unix"] - a["unix"]
        complete = duration >= 290 and abs(b["unix"] - end_time) <= 8
        windows.append(dict(start=end - 300, end=end, complete=complete,
                            seconds=duration, tok_s=(b["generation_tokens_total"] -
                                                    a["generation_tokens_total"]) / max(duration, .001)))
    kv = [s["kv_cache_usage_perc"] for s in samples]
    return dict(seconds=elapsed, complete=elapsed >= seconds - 5,
                generated_tokens=last["generation_tokens_total"] - first["generation_tokens_total"],
                aggregate_tok_s=(last["generation_tokens_total"] - first["generation_tokens_total"]) / max(elapsed, .001),
                five_minute=windows,
                preemptions=last["num_preemptions_total"] - first["num_preemptions_total"],
                kv_fraction_mean=sum(kv) / len(kv), kv_fraction_max=max(kv),
                running_mean=sum(s["num_requests_running"] for s in samples) / len(samples),
                waiting_mean=sum(s["num_requests_waiting"] for s in samples) / len(samples))


def single_asset(root, basename, expected):
    matches = [p for p in root.rglob(basename) if sha(p) == expected]
    if len(matches) != 1:
        raise RuntimeError(f"need exactly one pinned {basename}; found {len(matches)}")
    return matches[0]


def prepare_assets(setup_deadline):
    root = Path("/kaggle/input")
    config = single_asset(root, "config.json", MODEL_CONFIG_SHA256)
    base = config.parent
    overlay = single_asset(root, "overlay-manifest.json", OVERLAY_SHA256)
    manifest = json.loads(overlay.read_text())
    if (manifest.get("format") != "arc-expert-overlay-v1" or not manifest.get("complete")
            or manifest.get("layers") != list(range(48)) or len(manifest["shards"]) != 192):
        raise RuntimeError("unexpected ARC-GPTQ overlay")
    weights = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    view = WORK / "checkpoint"
    view.mkdir()
    for item in base.iterdir():
        source = overlay.parent / item.name if item.name in manifest["shards"] else item
        if item.name in manifest["shards"]:
            spec = manifest["shards"][item.name]
            if source.stat().st_size != spec["bytes"] or item.stat().st_size != spec["bytes"]:
                raise RuntimeError("expert shard size mismatch: " + item.name)
        (view / item.name).symlink_to(source.resolve())
    if not set(manifest["shards"]) <= set(weights.values()):
        raise RuntimeError("expert overlay and index disagree")
    for name in set(weights.values()):
        if not (view / name).is_file():
            raise RuntimeError("missing checkpoint shard: " + name)
    lock = single_asset(root, "requirements.lock", WHEEL_LOCK_SHA256)
    wheels = sorted(lock.parent.rglob("*.whl"))
    if not wheels or not any(p.name.startswith("vllm-0.30.0-") for p in wheels):
        raise RuntimeError("vLLM 0.30.0 wheelhouse is absent")
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("offline wheelhouse requires Python 3.12")
    site = WORK / "site"
    with (WORK / "pip_install.log").open("w") as log:
        proc = register(subprocess.Popen(
            [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--target", str(site),
             *map(str, wheels)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        rc = proc.wait(timeout=max(1, min(600, setup_deadline - time.time())))
        if rc:
            raise RuntimeError(f"offline wheel installation failed: {rc}")
    sys.path.insert(0, str(site))
    from c23_flashnext_prune import patch_source

    model_py = site / "vllm/models/qwen4_exp/nvidia/model.py"
    original = model_py.read_bytes()
    patched = patch_source(original, "v030-physical")
    model_py.write_text(patched)
    write_json("ASSETS.json", dict(
        base=str(base), model_config_sha256=sha(config), overlay_manifest_sha256=sha(overlay),
        overlay_shards=192, overlay_check="pinned manifest + immutable attachment sizes; payloads not rehashed",
        wheel_lock_sha256=sha(lock), wheels=len(wheels), model_source_sha256=hashlib.sha256(original).hexdigest(),
        patched_source_sha256=sha(model_py), mask_sha256=sha(WORK / "prune12.json")))
    return view, site


def make_prompt_ids(tokenizer, challenges, streams):
    """Pad with public TRAINING examples to start every request at 59k depth."""
    tasks = sorted(challenges)
    if len(tasks) < 8:
        raise RuntimeError("need visible training challenges for the canary")
    prompts, receipts = [], []
    for index in range(streams):
        task_id = tasks[index % len(tasks)]
        task = challenges[task_id]
        examples = "\n\n".join(
            "Input:\n" + json.dumps(pair["input"]) + "\nOutput:\n" + json.dumps(pair["output"])
            for pair in task["train"])
        test_input = task["test"][0]["input"]
        message = ("Infer the grid transformation. Use the worked training examples below.\n" + examples +
                   "\nTest input:\n" + json.dumps(test_input) + "\nThink carefully and give its output grid.")
        tail = tokenizer.apply_chat_template(
            [{"role": "user", "content": message}], tokenize=True, add_generation_prompt=True,
            reasoning_effort="xhigh")
        filler = tokenizer.encode("Additional worked training examples:\n" + examples + "\n", add_special_tokens=False)
        if not filler or len(tail) >= DEPTH_TOKENS:
            raise RuntimeError("unexpected visible prompt length")
        prefix = (filler * math.ceil((DEPTH_TOKENS - len(tail)) / len(filler)))[:DEPTH_TOKENS - len(tail)]
        ids = prefix + tail
        prompts.append(ids)
        receipts.append(dict(task=task_id, tokens=len(ids), source="arc-agi_training_challenges.json",
                             training_examples_only=True, synthetic_depth_padding=True))
    return prompts, receipts


def run_phase(streams, prompts, deadline):
    phase = WORK / f"c{streams}"
    phase.mkdir()
    stop = threading.Event()
    connections, active, failures = {}, {}, []
    lock = threading.Lock()
    samples = []
    began = time.time()
    phase_end = min(began + PHASE_SECONDS, deadline - 30)

    def worker(index):
        serial = 0
        while time.time() < phase_end and not stop.is_set():
            serial += 1
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=max(1, phase_end - time.time() + 10))
            with lock:
                connections[index] = conn
                active[index] = dict(prompt_tokens=len(prompts[index]), generated_tokens=0, usage_observed=False)
            try:
                body = dict(model=MODEL_NAME, prompt=prompts[index], max_tokens=OUTPUT_CAP,
                            temperature=.6, top_p=.95, top_k=20, seed=20261015 + index + serial,
                            ignore_eos=True, stream=True,
                            stream_options=dict(include_usage=True, continuous_usage_stats=True))
                conn.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
                response = conn.getresponse()
                if response.status != 200:
                    raise RuntimeError(f"completion HTTP {response.status}: {response.read(1024)!r}")
                while not stop.is_set() and time.time() < phase_end:
                    line = response.readline()
                    if not line or line.strip() == b"data: [DONE]":
                        break
                    if line.startswith(b"data: "):
                        row = json.loads(line[6:])
                        if "error" in row:
                            raise RuntimeError(str(row["error"]))
                        usage = row.get("usage") or {}
                        if usage.get("completion_tokens") is not None:
                            with lock:
                                active[index].update(generated_tokens=int(usage["completion_tokens"]),
                                                     usage_observed=True, last_usage_unix=time.time())
            except Exception as exc:
                if not stop.is_set() and time.time() < phase_end:
                    with lock:
                        failures.append(dict(unix=time.time(), stream=index, error=repr(exc)[:500]))
                    stop.wait(1)
            finally:
                conn.close()
                with lock:
                    connections.pop(index, None)
                    active.pop(index, None)

    # Baseline is sampled before any request is launched, so prefill is included.
    baseline = metrics()
    samples.append(baseline)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=streams)
    futures = [pool.submit(worker, i) for i in range(streams)]
    try:
        next_sample = began + 5
        with (phase / "metrics.jsonl").open("w") as out:
            out.write(json.dumps(baseline) + "\n")
            while time.time() < phase_end:
                time.sleep(max(0, min(next_sample, phase_end) - time.time()))
                sample = metrics()
                with lock:
                    generating = [v for v in active.values() if v["usage_observed"] and v["generated_tokens"] > 0
                                  and sample["unix"] - v.get("last_usage_unix", 0) <= 10]
                    depths = [v["prompt_tokens"] + v["generated_tokens"] for v in generating]
                    sample.update(generating_clients=len(generating),
                                  resident_context_min=min(depths) if depths else None,
                                  resident_context_mean=sum(depths) / len(depths) if depths else None,
                                  request_errors=len(failures))
                samples.append(sample)
                out.write(json.dumps(sample) + "\n")
                out.flush()
                if int(sample["unix"] - began) // 60 > int(next_sample - began - 5) // 60:
                    event("phase_progress", streams=streams, elapsed=round(sample["unix"] - began), **{
                        k: sample[k] for k in ["kv_cache_usage_perc", "num_preemptions_total", "num_requests_running", "resident_context_mean"]})
                next_sample += 5
    finally:
        stop.set()
        with lock:
            for conn in connections.values():
                try:
                    if conn.sock:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                conn.close()
        concurrent.futures.wait(futures, timeout=10)
        pool.shutdown(wait=False, cancel_futures=True)
    summary = rate_summary(samples)
    summary.update(streams=streams, prompt_tokens_each=DEPTH_TOKENS, errors=len(failures),
                   usage_depth_observed=any(s.get("generating_clients", 0) for s in samples),
                   late_depth_min=min((s["resident_context_min"] for s in samples
                                       if s["unix"] >= began + 600 and s.get("resident_context_min") is not None), default=None))
    late = summary["five_minute"][-3:]
    summary["speed_gate"] = (summary["complete"] and len(late) == 3 and summary["aggregate_tok_s"] >= 350
                             and all(w["complete"] and w["tok_s"] >= 350 for w in late)
                             and summary["late_depth_min"] is not None and summary["late_depth_min"] >= DEPTH_TOKENS
                             and summary["errors"] == 0)
    (phase / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (phase / "errors.json").write_text(json.dumps(failures, indent=2) + "\n")
    event("phase_complete", **summary)
    # Cancelled HTTP requests must drain before the next counter baseline.
    for _ in range(12):
        state = metrics()
        if not state["num_requests_running"] and not state["num_requests_waiting"]:
            return summary
        time.sleep(1)
    raise RuntimeError("cancelled phase did not drain within 12 s")


def run(started):
    deadline, setup_deadline = started + 4470, started + 1320
    status = dict(status="starting", started=started, deadline=deadline,
                  accuracy="not measured", cpu_weight_offload_gb=0, mtp_tokens=0)
    server = None
    try:
        if os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "").lower() in {"1", "true", "yes"}:
            raise RuntimeError("C23 is a visible speed canary and must not run as a hidden submission")
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"], text=True, timeout=10)
        rows = [line.split(",") for line in inventory.strip().splitlines()]
        if len(rows) != 4 or any("L4" not in r[0] or r[2].strip() != "8.9" for r in rows):
            raise RuntimeError("requires exactly four physical SM89 L4 GPUs: " + inventory)
        busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True, timeout=10)
        if any(x.isdigit() for x in busy.split()):
            raise RuntimeError("unrelated GPU process already exists; no server launched")
        (WORK / "gpu_inventory.txt").write_text(inventory)
        view, site = prepare_assets(setup_deadline)
        env = os.environ.copy()
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                   HF_HUB_DISABLE_TELEMETRY="1", VLLM_NO_USAGE_STATS="1", VLLM_PLE_CPU_OFFLOAD="1",
                   C23_PRUNE_MASK=str(WORK / "prune12.json"), OMP_NUM_THREADS="4",
                   PYTHONPATH=str(WORK / "code") + os.pathsep + str(site),
                   HF_HOME=str(WORK / "cache/hf"), TORCH_HOME=str(WORK / "cache/torch"),
                   VLLM_CACHE_ROOT=str(WORK / "cache/vllm"), TRITON_CACHE_DIR=str(WORK / "cache/triton"))
        lib_dirs = [str(p) for p in (site / "nvidia").glob("*/lib") if p.is_dir()]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs + [str(site / "torch/lib"), env.get("LD_LIBRARY_PATH", "")])
        command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                   "--model", str(view), "--tokenizer", str(view), "--served-model-name", MODEL_NAME,
                   "--host", "127.0.0.1", "--port", str(PORT), "--dtype", "bfloat16",
                   "--tensor-parallel-size", "4", "--enable-expert-parallel",
                   "--distributed-executor-backend", "mp", "--language-model-only",
                   "--max-model-len", str(SERVER_CONTEXT), "--max-num-seqs", "16",
                   "--max-num-batched-tokens", "2048", "--gpu-memory-utilization", "0.97",
                   "--kv-cache-dtype", "bfloat16", "--mamba-ssm-cache-dtype", "bfloat16",
                   "--moe-backend", "marlin", "--reasoning-parser", "qwen3",
                   "--enable-chunked-prefill", "--no-enable-prefix-caching", "--cpu-offload-gb", "0",
                   "--engram-config", '{"cpu_offload":true}',
                   "--compilation-config", '{"cudagraph_capture_sizes":[1,2,4,8,16]}']
        recorded = ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN",
                    "HF_HUB_DISABLE_TELEMETRY", "VLLM_NO_USAGE_STATS", "VLLM_PLE_CPU_OFFLOAD",
                    "C23_PRUNE_MASK", "OMP_NUM_THREADS", "PYTHONPATH", "HF_HOME", "TORCH_HOME",
                    "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "LD_LIBRARY_PATH"]
        write_json("server_command.json", dict(argv=command, env={k: env[k] for k in recorded}))
        with (WORK / "server.log").open("w") as log:
            server = register(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                               env=env, start_new_session=True))
        event("server_loading", setup_deadline=setup_deadline)
        while time.time() < setup_deadline:
            if server.poll() is not None:
                raise RuntimeError(f"server exited before health: {server.returncode}")
            try:
                get_json("/v1/models")
                break
            except (OSError, ValueError, RuntimeError):
                time.sleep(3)
        else:
            raise TimeoutError("installation/load exceeded 22 minutes; preserving <=75min total")
        log_text = (WORK / "server.log").read_text(errors="replace")
        if len(re.findall(r"C23_PHYSICAL_PRUNE ", log_text)) != 4:
            raise RuntimeError("missing four-rank physical-pruning receipts")
        if len(re.findall(r"weight_dtype=torch.float8_e4m3fn, weight_device=cpu, pinned=True", log_text)) != 4:
            raise RuntimeError("native FP8 pinned-host PLE was not verified on all four ranks")
        if "'MARLIN' NvFp4 MoE backend" not in log_text:
            raise RuntimeError("Marlin selection was not verified")
        training = Path(json.loads((WORK / "inputs.json").read_text())["training"])
        tokenize_command = [sys.executable, str(WORK / "code/c23_flashnext_canary.py"), "tokenize",
                            "--started", str(started), "--model", str(view), "--training", str(training)]
        with (WORK / "tokenize.log").open("w") as log:
            token_proc = register(subprocess.Popen(tokenize_command, env=env, stdout=log,
                                                  stderr=subprocess.STDOUT, start_new_session=True))
            if token_proc.wait(timeout=max(1, min(90, setup_deadline - time.time()))):
                raise RuntimeError("offline prompt tokenization failed")
        tokenized = json.loads((WORK / "prompt_ids.json").read_text())
        prompts, prompt_receipts = tokenized["prompts"], tokenized["receipts"]
        write_json("PROMPTS.json", dict(training_sha256=sha(training), prompts=prompt_receipts,
                                        ignore_eos=True, output_cap=OUTPUT_CAP, reasoning_effort="xhigh"))
        if time.time() + 2 * PHASE_SECONDS + 60 > deadline:
            raise TimeoutError("less than 50 minutes remain for both complete phases")
        event("server_ready", load_seconds=time.time() - started)
        status["phases"] = [run_phase(8, prompts[:8], deadline), run_phase(16, prompts, deadline)]
        passing = [x for x in status["phases"] if x["speed_gate"]]
        status.update(status="complete", speed_gate=bool(passing),
                      recommended_streams=max(passing, key=lambda x: x["aggregate_tok_s"])["streams"] if passing else None,
                      decision="accuracy gate still requires complete GH200 dev40 >=22/40")
    except Exception as exc:
        status.update(status="failed", speed_gate=False, error=repr(exc), traceback=traceback.format_exc())
        event("failure", error=repr(exc))
    finally:
        for child in reversed(CHILDREN):
            if child.poll() is None:
                stop_owned(child.pid, proc_identity(child.pid))
        status.update(finished=time.time(), seconds=time.time() - started)
        write_json("RESULT.json", status)
        (WORK / "WATCHDOG_DONE").touch()
        event("finished", status=status["status"], seconds=status["seconds"])
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "watchdog", "tokenize"])
    parser.add_argument("--started", type=float, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--training", type=Path)
    args = parser.parse_args()
    if args.command == "watchdog":
        watchdog(args.started + 4470)
    elif args.command == "run":
        run(args.started)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        prompts, receipts = make_prompt_ids(tokenizer, json.loads(args.training.read_text()), 16)
        write_json("prompt_ids.json", dict(prompts=prompts, receipts=receipts))
