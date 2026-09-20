#!/usr/bin/env python3
"""Continue a verified ARC RLVR campaign from a frozen adapter and optimizer."""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import random
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from rlvr_core import (
    DATA, INITIAL, INITIAL_SHA, MODEL, PYTHON, SETUP, controlled_stage_stops,
    digest, exact_score, load_capture, read_json, validate_data, write_json,
)
from rlvr_harness_reward import harness_reward, training_metrics
from rlvr_harness_contract import HARNESS_MODEL_ID, vllm_identity_args


HERE = Path(__file__).resolve().parent


def gpu_idle() -> bool:
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=10, check=True,
    )
    return not result.stdout.strip()


def stop_owned(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=20)


def environment(source: Path, seed=20260919):
    env = dict(os.environ)
    env.update(
        PATH=f"{SETUP}/venv-lego/bin:/usr/local/bin:/usr/bin:/bin",
        CUDA_VISIBLE_DEVICES="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        HF_HOME=str(SETUP / "cache/hf"),
        VLLM_CACHE_ROOT=str(SETUP / "cache/vllm"),
        ARC_OPENCODE_SAMPLING_SEED=str(seed),
        ARC_RLVR_SOURCE=str(source),
        ARC_RLVR_SETUP=str(SETUP),
        PYTHONUNBUFFERED="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    return env


def spawn(command, folder, name, source, seed=20260919):
    write_json(folder / (name + ".command.json"), command)
    with (folder / (name + ".log")).open("w") as log:
        return subprocess.Popen(
            command, cwd=source, env=environment(source, seed), stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )


def wait_ready(process, port, timeout=480):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"owned process exited: {process.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as reply:
                if reply.status == 200:
                    reply.read()
                    return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise TimeoutError(f"endpoint {port} did not become ready")


def start_server(folder, adapter, source):
    if not gpu_idle():
        raise RuntimeError("GPU occupied; refusing to interfere")
    command = [
        str(PYTHON), "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(MODEL), "--tokenizer", str(SETUP / "reference-tokenizer"),
        "--host", "127.0.0.1", "--port", "18081",
        "--dtype", "bfloat16", "--max-model-len", "65536", "--max-num-seqs", "4",
        "--max-num-batched-tokens", "8192", "--gpu-memory-utilization", "0.85",
        "--compilation-config", '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]}',
        "--enable-lora", "--max-lora-rank", "32", "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
        "--generation-config", "vllm", "--limit-mm-per-prompt", '{"image":0,"video":0}',
        *vllm_identity_args(adapter),
    ]
    process = spawn(command, folder, "server_" + str(time.time_ns()), source)
    try:
        wait_ready(process, 18081)
    except BaseException:
        stop_owned(process)
        raise
    return process


def episode_command(folder, task_id, source, port, seconds):
    return [
        str(PYTHON), "-u", str(HERE / "rlvr_harness_native_entry.py"),
        "--single-code-only", "--airv-mode", "single", "--prompt-only-test-inputs",
        "--board-encoding", "digits", "--disable-runtime-recovery",
        "--disable-direct-candidates", "--rlm-training-context", "--no-task-timeout",
        "--deadline-seconds", "0", "--final-buffer-seconds", "0",
        "--task-budget-seconds", str(seconds), "--context-size", "65536",
        "--output-limit", "32768", "--opencode-variant", "xhigh",
        "--stop-on-training-pass", "--detailed-training-feedback", "--concurrency", "1",
        "--autonomous-artifact-contract", "--solver-tool-first",
        "--repeated-observation-guard", "--max-unmodified-solver-steps", "6",
        "--no-write-rescue-timeout", "inf", "--no-write-rescue-variant", "xhigh",
        "--no-write-rescue-max-steps", "0", "--no-write-rescue-disable-thinking",
        "--rlm-compaction-policy", "qwen27_nonthinking_matched",
        "--challenges", str(folder / "challenges.json"),
        "--nvarc-submission", str(folder / "baseline.json"),
        "--output", str(folder / "submission.json"),
        "--records-output", str(folder / "records.json"),
        "--scratch-root", str(folder / "scratch"),
        "--base-url", f"http://127.0.0.1:{port}", "--model-id", HARNESS_MODEL_ID,
        "--opencode-bin", "/home/ubuntu/.opencode/bin/opencode",
        "--bwrap-bin", "/usr/bin/bwrap", "--opencode-sandbox",
        "--sandbox-network-mode", "isolated",
    ]


def run_episode(folder, task_id, task, sibling, seed, seconds, source):
    folder.mkdir()
    write_json(folder / "challenges.json", {task_id: task})
    write_json(folder / "baseline.json", {})
    port = 18400 + sibling
    proxy = runner = None
    started = time.time()
    try:
        proxy = spawn([
            str(PYTHON), str(HERE / "rlvr_harness_capture.py"), "--listen-host", "127.0.0.1",
            "--listen-port", str(port), "--upstream-host", "127.0.0.1",
            "--upstream-port", "18081", "--capture-root", str(folder / "capture"),
            "--include-usage",
        ], folder, "proxy", source, seed)
        wait_ready(proxy, port, 30)
        runner = spawn(episode_command(folder, task_id, source, port, seconds), folder, "native", source, seed)
        code = runner.wait(timeout=seconds + 120)
        if code != 0:
            raise RuntimeError(f"native runner exit {code}")
        raw = (folder / "submission.json").read_bytes()
        selected = json.loads(raw)[task_id]
        write_json(folder / "FINALIZER_RECEIPT.json", {
            "task_id": task_id,
            "submission_sha256": hashlib.sha256(raw).hexdigest(),
            "selected": selected,
            "frozen_unix": time.time(),
            "seed": seed,
            "native_exit_code": code,
        })
        time.sleep(2)
        stops = controlled_stage_stops(folder / "records.json")
        requests = load_capture(folder / "capture", stops=stops)
        if not any(request["tool_count"] for request in requests):
            raise ValueError("not a native tool-bearing rollout")
        records = read_json(folder / "records.json").get("records") or []
        if len(records) != 1 or records[0].get("task_id") != task_id:
            raise ValueError("episode does not contain exactly one matching task record")
        metrics = training_metrics(records[0], len(task["train"]))
        episode = {
            "valid": True,
            "episode_id": folder.name,
            "task_id": task_id,
            "seed": seed,
            "selected": selected,
            "requests": requests,
            "generated_tokens": sum(len(request["gen_token_ids"]) for request in requests),
            "training_metrics": metrics,
            "elapsed_seconds": time.time() - started,
            "finalizer_receipt_sha256": digest(folder / "FINALIZER_RECEIPT.json"),
        }
        write_json(folder / "EPISODE.json", episode)
        return episode
    except Exception as error:
        failure = {
            "valid": False, "episode_id": folder.name, "task_id": task_id,
            "error": repr(error), "elapsed_seconds": time.time() - started,
        }
        write_json(folder / "FAILED.json", failure)
        return failure
    finally:
        stop_owned(runner)
        stop_owned(proxy)


def collect_group(folder, task_id, task, adapter, seed, seconds, source):
    folder.mkdir(exist_ok=False)
    identity = {
        "task_id": task_id,
        "policy_sha256": digest(adapter / "adapter_model.safetensors"),
        "dataset_manifest_sha256": digest(DATA / "MANIFEST.json"),
        "group_size": 4,
        "minimum_valid_siblings": 2,
        "episode_seconds": seconds,
        "seed": seed,
        "input_sha256": hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest(),
    }
    write_json(folder / "IDENTITY.json", identity)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(run_episode, folder / f"episode_{index}", task_id, task, index,
                        seed + index, seconds, source)
            for index in range(4)
        ]
        episodes = [future.result() for future in futures]
    valid = [episode for episode in episodes if episode.get("valid")]
    if len(valid) >= 2:
        gold = read_json(DATA / "grader/train_solutions.json")[task_id]
        for episode in valid:
            episode["query_exact_fraction"] = exact_score(episode["selected"], gold)
            episode["reward"] = harness_reward(
                query_exact_fraction=episode["query_exact_fraction"],
                generated_tokens=episode["generated_tokens"],
                metrics=episode["training_metrics"],
            )
    group = {
        "identity": identity,
        "valid": len(valid) >= 2,
        "valid_siblings": len(valid),
        "episodes": episodes,
    }
    write_json(folder / "GROUP.json", group)
    return group


def visible_size(task):
    pairs = task["train"] + task["test"]
    return sum(
        len(row) for pair in pairs for key in ("input", "output")
        for row in pair.get(key, [])
    )


def curriculum(tasks, seed):
    eligible = [key for key, task in tasks.items() if 150 <= visible_size(task) <= 1400]
    eligible.sort()
    random.Random(seed).shuffle(eligible)
    if not eligible:
        raise ValueError("curriculum is empty")
    return eligible


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=12)
    parser.add_argument("--max-groups", type=int, default=40)
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--seed", type=int, default=20260919)
    parser.add_argument("--predecessor", type=Path, required=True)
    parser.add_argument("--initial-adapter", type=Path, required=True)
    parser.add_argument("--initial-optimizer", type=Path, required=True)
    parser.add_argument("--initial-update", type=int, required=True)
    parser.add_argument("--exclude-campaign", type=Path, action="append", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    smoke_valid = args.smoke and args.updates == 1 and 1 <= args.max_groups <= 4
    campaign_valid = (
        not args.smoke and 4 <= args.updates <= 48
        and args.updates <= args.max_groups <= 160
        and args.initial_update >= 1
    )
    if not (smoke_valid or campaign_valid):
        raise ValueError("continuation requires 4..48 new updates and enough bounded task groups")
    source = args.source.resolve()
    if not (source / "scripts/run_nvarc_opencode_fallback.py").is_file():
        raise FileNotFoundError("frozen harness source is incomplete")
    args.output.mkdir(exist_ok=False)
    tasks = validate_data()
    excluded = set()
    for campaign in args.exclude_campaign:
        for path in sorted(campaign.glob("group_*/GROUP.json")):
            value = read_json(path)
            task_id = (value.get("identity") or {}).get("task_id")
            if task_id:
                excluded.add(task_id)
    order = [task_id for task_id in curriculum(tasks, args.seed) if task_id not in excluded]
    if len(order) < args.max_groups:
        raise ValueError("not enough unused curriculum tasks for continuation")
    adapter = args.initial_adapter.resolve()
    optimizer_path = args.initial_optimizer.resolve()
    initial_adapter_sha = digest(adapter / "adapter_model.safetensors")
    server = None
    updates = args.initial_update
    new_updates = 0
    lock = (SETUP / "gpu.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    write_json(args.output / "QUEUED.json", {
        "status": "waiting_for_predecessor_and_empty_gpu",
        "queued_unix": time.time(),
        "predecessor": str(args.predecessor),
    })
    while not (args.predecessor / "TERMINAL").is_file():
        time.sleep(10)
    while not gpu_idle():
        time.sleep(5)
    started = time.time()
    write_json(args.output / "STARTED.json", {
        "started_unix": started,
        "predecessor_terminal": str(args.predecessor / "TERMINAL"),
    })

    def status(phase, **extra):
        value = {
            "phase": phase, "completed_updates": updates,
            "new_updates": new_updates,
            "elapsed_seconds": time.time() - started, **extra,
        }
        write_json(args.output / "STATUS.json", value)
        with (args.output / "EVENTS.jsonl").open("a") as stream:
            stream.write(json.dumps(value) + "\n")
        print(json.dumps(value), flush=True)

    write_json(args.output / "PLAN.json", {
        "target_new_updates": args.updates,
        "target_total_updates": args.initial_update + args.updates,
        "initial_update": args.initial_update,
        "smoke": args.smoke,
        "max_groups": args.max_groups,
        "seconds": args.seconds,
        "task_order": order[:args.max_groups],
        "initial_adapter_sha256": initial_adapter_sha,
        "initial_adapter": str(adapter),
        "initial_optimizer": str(optimizer_path),
        "initial_policy": "frozen verified dense-r16 checkpoint with preserved optimizer state",
        "excluded_task_ids": sorted(excluded),
        "excluded_campaigns": [str(path.resolve()) for path in args.exclude_campaign],
        "predecessor": str(args.predecessor),
        "algorithm": "group-relative PPO, dense harness reward, token IS cap 2, reference KL 0.001",
        "reward": {
            "query_exact_fraction": 2.0,
            "training_perfect": 0.75,
            "exact_training_pair_fraction": 0.50,
            "minimum_training_pair_pixel_accuracy": 0.25,
            "mean_training_pair_pixel_accuracy": 0.25,
            "source_written": 0.05,
            "generated_tokens_per_32768": -0.10,
        },
        "source_hashes": {
            path.name: digest(path)
            for path in (
                HERE / "run_rlvr_harness_continuation_20260920.py",
                HERE / "rlvr_harness_adaptation_update.py",
                HERE / "rlvr_harness_reward.py",
                HERE / "rlvr_harness_capture.py",
                HERE / "rlvr_harness_native_entry.py",
            )
        },
    })
    try:
        if digest(adapter / "adapter_model.safetensors") != initial_adapter_sha:
            raise RuntimeError("initial adapter identity changed")
        if not optimizer_path.is_file():
            raise RuntimeError("initial optimizer is absent")
        for index in range(args.max_groups):
            if new_updates >= args.updates:
                break
            status("collecting", group=index, adapter=str(adapter), task_id=order[index])
            if server is None:
                server = start_server(args.output, adapter, source)
            folder = args.output / f"group_{index:03d}"
            group = collect_group(
                folder, order[index], tasks[order[index]], adapter,
                args.seed * 100 + 4 * index, args.seconds, source,
            )
            valid = [episode for episode in group["episodes"] if episode.get("valid")]
            if len(valid) < 2:
                status("group_invalid", group=index, valid_siblings=len(valid))
                continue
            rewards = [float(episode["reward"]) for episode in valid]
            if max(rewards) - min(rewards) < 0.02:
                status("skip_low_dense_reward_contrast", group=index, rewards=rewards)
                continue
            stop_owned(server)
            server = None
            deadline = time.monotonic() + 45
            while not gpu_idle() and time.monotonic() < deadline:
                time.sleep(1)
            if not gpu_idle():
                raise RuntimeError("GPU was not released before update")
            destination = args.output / f"update_{updates + 1:03d}"
            command = [
                str(PYTHON), str(HERE / "rlvr_harness_adaptation_update.py"),
                "--group", str(folder / "GROUP.json"), "--adapter", str(adapter),
                "--output", str(destination), "--lr", "2e-6",
                "--max-sequence-tokens", "20000",
            ]
            if optimizer_path:
                command.extend(["--optimizer", str(optimizer_path)])
            status("updating", group=index, rewards=rewards)
            trainer = spawn(command, args.output, f"update_{updates + 1:03d}", source)
            try:
                returncode = trainer.wait(timeout=2700)
                if returncode != 0:
                    raise RuntimeError(f"policy update subprocess failed: {returncode}")
            finally:
                stop_owned(trainer)
            result = read_json(destination / "RESULT.json")
            if result["status"] != "PASS" or result["changed_adapter_tensors"] <= 0:
                raise RuntimeError("update verification failed")
            adapter = destination / "policy_adapter"
            optimizer_path = destination / "optimizer.pt"
            updates += 1
            new_updates += 1
            if int(result.get("optimizer_updates", -1)) != updates:
                raise RuntimeError("optimizer update count is not continuous")
            status("update_verified", group=index, result=result, adapter=str(adapter))
        status(
            "completed" if new_updates == args.updates else "stopped_at_group_budget",
            final_adapter=str(adapter), trained_model_promoted=False,
        )
        if new_updates == args.updates:
            (args.output / "TERMINAL").write_text(str(time.time()) + "\n")
        return 0
    except BaseException as error:
        status("failed", error=repr(error), final_adapter=str(adapter))
        raise
    finally:
        stop_owned(server)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
