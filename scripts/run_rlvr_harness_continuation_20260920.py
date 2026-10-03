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
from rlvr_harness_reward import REWARD_V2, verified_reward, has_learning_signal, task_training_metrics
from rlvr_harness_contract import BASE_MODEL_ID, HARNESS_MODEL_ID, validate_scheduler_contract
from rlvr_serving import start_pinned_server
from rlvr_integrity import require_episode_isolation
from rlvr_training_diagnostics import group_diagnostics, summarize_groups


HERE = Path(__file__).resolve().parent


def gpu_idle() -> bool:
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=10, check=True,
    )
    return not result.stdout.strip()


def stop_owned(process):
    if process is not None and hasattr(process, 'stop_server'):
        process.stop_server()
        return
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


def start_server(folder, adapter, source, max_num_seqs=4):
    validate_scheduler_contract(source)
    if not gpu_idle():
        raise RuntimeError("GPU occupied; refusing to interfere")
    return start_pinned_server(
        folder, MODEL, os.environ.get('ARC2_RLVR_TOKENIZER_PATH', str(SETUP / 'reference-tokenizer')),
        adapter, BASE_MODEL_ID, HARNESS_MODEL_ID, max_num_seqs, spawn, source, wait_ready)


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
        "--no-write-rescue-max-steps", "0",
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
            raise ValueError("rollout was not offered the native tools")
        records = read_json(folder / "records.json").get("records") or []
        require_episode_isolation(records)
        subprocess.run([str(PYTHON), str(HERE / 'rlvr_host_verifier.py'),
                        '--episode', str(folder), '--task-id', task_id],
                       env=environment(source, seed), check=True, capture_output=True, timeout=60)
        verified = read_json(folder / 'HOST_TRAINING_RECEIPT.json')
        if verified['source_sha256'] != hashlib.sha256((records[0].get('solver_source_final') or '').encode()).hexdigest():
            raise ValueError('training receipt source identity mismatch')
        metrics = task_training_metrics(records, task_id, task, selected, verified_metrics=verified['metrics'])
        episode = {
            "valid": True,
            "episode_id": folder.name,
            "task_id": task_id,
            "seed": seed,
            "selected": selected,
            "requests": requests,
            "generated_tokens": sum(len(request["gen_token_ids"]) for request in requests),
            "training_metrics": metrics,
            "protocol_isolation_verified": True,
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


def no_solver_written(episodes):
    valid = [episode for episode in episodes if episode.get("valid")]
    if any('parser integrity:' in str(episode.get('error', '')) for episode in episodes):
        write_json(folder / 'INFRASTRUCTURE_FAILURE.json', {'episodes': episodes,
                   'reason': 'unparsed tool calls; no rewards or optimizer update permitted'})
        raise RuntimeError('parser integrity failure; repair serving before collecting more groups')
    return len(valid) >= 2 and not any(
        episode.get("training_metrics", {}).get("source_written") for episode in valid
    )


def needs_extended_rollout(episodes):
    return no_solver_written(episodes)


def collect_group(folder, task_id, task, adapter, seed, seconds, source, retry_seconds=0):
    folder.mkdir(exist_ok=False)
    identity = {
        "task_id": task_id,
        "policy_sha256": digest(adapter / "adapter_model.safetensors"),
        "dataset_manifest_sha256": digest(DATA / "MANIFEST.json"),
        "initial_group_size": 4,
        "group_size": 4,
        "minimum_valid_siblings": 2,
        "episode_seconds": seconds,
        "seed": seed,
        "input_sha256": hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest(),
        "reward_version": REWARD_V2,
    }
    write_json(folder / "IDENTITY.json", identity)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(run_episode, folder / f"episode_{index}", task_id, task, index,
                        seed + index, seconds, source)
            for index in range(4)
        ]
        episodes = [future.result() for future in futures]
    # Keep all four serving slots busy for one bounded second wave. The retry
    # decision uses only visible training verification, never query labels.
    # Reuse the identical actor; all eight trajectories remain in the group.
    if retry_seconds and needs_extended_rollout(episodes):
        write_json(folder / "RETRY.json", {
            "reason": "no valid sibling wrote a solver", "new_siblings": 4,
            "episode_seconds": retry_seconds, "query_labels_used_for_decision": False,
            "started_unix": time.time()})
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(run_episode, folder / f"episode_{index + 4}", task_id, task,
                                   index, seed + index + 4, retry_seconds, source)
                       for index in range(4)]
            episodes.extend(future.result() for future in futures)
        identity["group_size"] = 8
        identity["retry_episode_seconds"] = retry_seconds
        write_json(folder / "IDENTITY.json", identity)
    valid = [episode for episode in episodes if episode.get("valid")]
    if len(valid) >= 2:
        gold = read_json(DATA / "grader/train_solutions.json")[task_id]
        for episode in valid:
            episode["query_exact_fraction"] = exact_score(episode["selected"], gold)
            components = verified_reward(
                query_exact_fraction=episode["query_exact_fraction"],
                query_count=len(task['test']),
                generated_tokens=episode["generated_tokens"],
                metrics=episode["training_metrics"],
            )
            episode['reward_components'] = components
            episode['reward'] = components['reward']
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
    # Size restrictions were an initial curriculum, not a permanent admission
    # rule. Explicit source/size balancing is supplied by a frozen manifest.
    eligible = list(tasks)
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
    parser.add_argument("--initial-optimizer", type=Path)
    parser.add_argument("--initial-update", type=int, default=0)
    parser.add_argument("--exclude-campaign", type=Path, action="append", default=[])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--curriculum-manifest", type=Path)
    parser.add_argument("--training-python", type=Path, default=PYTHON)
    parser.add_argument("--max-sequence-tokens", type=int, default=65536)
    parser.add_argument("--require-fast-kernels", action="store_true")
    parser.add_argument("--kernel-profile", choices=['native','torch_full','torch_segmented','delta_fp32_tf32x3'], default='native')
    parser.add_argument("--update-timeout-seconds", type=int, default=0,
                        help="Optional infrastructure watchdog; zero allows updates to finish")
    parser.add_argument("--retry-no-write-seconds", type=int, default=0,
                        help="One extra four-sibling wave if all valid siblings wrote no solver")
    args = parser.parse_args()
    if args.max_sequence_tokens < 65536:
        raise ValueError("training must cover the complete 65536-token rollout context")
    if args.update_timeout_seconds < 0 or not args.training_python.is_file():
        raise ValueError("invalid trainer runtime or watchdog")
    if args.retry_no_write_seconds and not args.seconds < args.retry_no_write_seconds <= 2 * args.seconds:
        raise ValueError("extended rollout must be longer, bounded to twice the initial allocation")
    smoke_valid = args.smoke and args.updates == 1 and 1 <= args.max_groups <= 4
    campaign_valid = (
        not args.smoke and 4 <= args.updates <= 48
        and args.updates <= args.max_groups <= 160
        and args.initial_update >= 0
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
    curriculum_receipt = None
    if args.curriculum_manifest:
        curriculum_receipt = read_json(args.curriculum_manifest)
        order = curriculum_receipt["task_order"]
        if len(order) != len(set(order)) or not set(order) <= set(tasks):
            raise ValueError("curriculum contains duplicate or forbidden tasks")
        if set(order) & excluded:
            raise ValueError("curriculum repeats previously consumed tasks")
    else:
        order = [task_id for task_id in curriculum(tasks, args.seed) if task_id not in excluded]
    if len(order) < args.max_groups:
        raise ValueError("not enough unused curriculum tasks for continuation")
    adapter = args.initial_adapter.resolve()
    optimizer_path = args.initial_optimizer.resolve() if args.initial_optimizer else None
    if (optimizer_path is None) != (args.initial_update == 0):
        raise ValueError("a fresh adapter must start at update 0 without optimizer; a continuation requires both")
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
    diagnostics = []
    task_metadata = {row["task_id"]: row for row in (curriculum_receipt or {}).get("rows", [])}

    def record_group(group, disposition, result=None):
        metadata = task_metadata.get(group["identity"]["task_id"], {})
        row = group_diagnostics(group, metadata, disposition, result)
        diagnostics.append(row)
        with (args.output / "GROUP_DIAGNOSTICS.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        write_json(args.output / "TRAINING_DIAGNOSTICS.json", summarize_groups(diagnostics))
    write_json(args.output / "STARTED.json", {
        "started_unix": started,
        "predecessor_terminal": str(args.predecessor / "TERMINAL"),
    })

    def status(phase, **extra):
        value = {
            "phase": phase, "completed_updates": updates,
            "new_updates": new_updates,
            "observed_unix": time.time(),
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
        "curriculum_manifest": curriculum_receipt,
        "initial_adapter_sha256": initial_adapter_sha,
        "initial_adapter": str(adapter),
        "initial_optimizer": str(optimizer_path) if optimizer_path else None,
        "initial_policy": ("verified predecessor checkpoint with preserved optimizer state"
                           if optimizer_path else "fresh verified zero-update adapter"),
        "excluded_task_ids": sorted(excluded),
        "excluded_campaigns": [str(path.resolve()) for path in args.exclude_campaign],
        "predecessor": str(args.predecessor),
        "algorithm": "single-step group-relative policy gradient, token IS cap 2, reference KL 0.001",
        "training_python": str(args.training_python),
        "max_sequence_tokens": args.max_sequence_tokens,
        "gradient_policy": "full_actions_required",
        "require_fast_kernels": args.require_fast_kernels,
        "kernel_profile": args.kernel_profile,
        "update_timeout_seconds": args.update_timeout_seconds,
        "retry_no_write_seconds": args.retry_no_write_seconds,
        "retry_policy": "at most four extra siblings; training-only no-solver condition; same actor",
        "reward": {
            "version": REWARD_V2,
            "correct_query_outputs": 2.0,
            "training_perfect": 0.50,
            "exact_training_pair_fraction": 0.25,
            "minimum_training_pair_pixel_accuracy": 0.10,
            "mean_training_pair_pixel_accuracy": 0.10,
            "success_cost": "0.05 per correct output times min(generated_tokens/32768,1)",
            "length_only_failure_updates": False,
        },
        "source_hashes": {
            path.name: digest(path)
            for path in (
                HERE / "run_rlvr_harness_continuation_20260920.py",
                HERE / "rlvr_harness_adaptation_update.py",
                HERE / "rlvr_harness_reward.py",
                HERE / "rlvr_harness_capture.py",
                HERE / "rlvr_harness_native_entry.py",
                HERE / "rlvr_core.py",
                HERE / "rlvr_training_diagnostics.py",
                HERE / "rlvr_training_kernels.py",
                HERE / "rlvr_serving.py",
                HERE / "rlvr_integrity.py",
                HERE / "rlvr_host_verifier.py",
            )
        },
    })
    group = None
    try:
        if digest(adapter / "adapter_model.safetensors") != initial_adapter_sha:
            raise RuntimeError("initial adapter identity changed")
        if optimizer_path and not optimizer_path.is_file():
            raise RuntimeError("initial optimizer is absent")
        for index in range(args.max_groups):
            if new_updates >= args.updates:
                break
            if (args.output / "STOP_AFTER_GROUP").exists():
                status("paused_at_group_boundary", final_adapter=str(adapter),
                       final_optimizer=str(optimizer_path), next_group=index)
                return 0
            status("collecting", group=index, adapter=str(adapter), task_id=order[index])
            if server is None:
                server = start_server(args.output, adapter, source)
            folder = args.output / f"group_{index:03d}"
            group = collect_group(
                folder, order[index], tasks[order[index]], adapter,
                args.seed * 100 + 8 * index, args.seconds, source, args.retry_no_write_seconds,
            )
            valid = [episode for episode in group["episodes"] if episode.get("valid")]
            if len(valid) < 2:
                record_group(group, "group_invalid")
                status("group_invalid", group=index, valid_siblings=len(valid))
                continue
            if no_solver_written(valid):
                # With no executable solver in any valid sibling, the only
                # reward contrast is token cost. Replaying all their actions
                # teaches shorter failures, not a correct ARC transform.
                record_group(group, "skip_no_solver_written")
                status("skip_no_solver_written", group=index,
                       valid_siblings=len(valid), attempted_siblings=len(group["episodes"]),
                       rollout_tokens=sum(row.get("generated_tokens", 0) for row in valid))
                continue
            rewards = [float(episode["reward"]) for episode in valid]
            if not has_learning_signal(valid):
                record_group(group, "skip_low_dense_reward_contrast")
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
                str(args.training_python), str(HERE / "rlvr_harness_adaptation_update.py"),
                "--group", str(folder / "GROUP.json"), "--adapter", str(adapter),
                "--output", str(destination), "--lr", "2e-6",
                "--max-sequence-tokens", str(args.max_sequence_tokens),
                "--kernel-profile", args.kernel_profile,
            ]
            if args.require_fast_kernels:
                command.append("--require-fast-kernels")
            if optimizer_path:
                command.extend(["--optimizer", str(optimizer_path)])
            status("updating", group=index, rewards=rewards)
            trainer = spawn(command, args.output, f"update_{updates + 1:03d}", source)
            try:
                returncode = trainer.wait(timeout=args.update_timeout_seconds or None)
                if returncode != 0:
                    raise RuntimeError(f"policy update subprocess failed: {returncode}")
            finally:
                stop_owned(trainer)
            result = read_json(destination / "RESULT.json")
            if result["status"] != "PASS" or result["changed_adapter_tensors"] <= 0:
                raise RuntimeError("update verification failed")
            if result.get("full_gradient_coverage") is not True:
                raise RuntimeError("trainer did not cover every captured action")
            record_group(group, "update_verified", result)
            adapter = destination / "policy_adapter"
            optimizer_path = destination / "optimizer.pt"
            updates += 1
            new_updates += 1
            if int(result.get("optimizer_updates", -1)) != updates:
                raise RuntimeError("optimizer update count is not continuous")
            status("update_verified", group=index, result=result, adapter=str(adapter))
        status(
            "completed" if new_updates == args.updates else "stopped_at_group_budget",
            final_adapter=str(adapter), final_optimizer=str(optimizer_path), trained_model_promoted=False,
        )
        return 0
    except BaseException as error:
        if group is not None and not any(
            row["task_id"] == group["identity"]["task_id"] for row in diagnostics
        ):
            # A failed optimizer/audit stage is still an admitted task group.
            # Excluding it would make learning-signal charts selectively rosy.
            record_group(group, "update_failed")
        status("failed", error=repr(error), final_adapter=str(adapter), final_optimizer=str(optimizer_path))
        raise
    finally:
        stop_owned(server)
        # Publish termination only after owned GPU work has exited. A bounded
        # campaign that exhausted its groups is terminal too, not still running.
        write_json(args.output / "TERMINAL", {
            "finished_unix": time.time(),
            "phase": read_json(args.output / "STATUS.json")["phase"],
            "completed_updates": updates,
        })
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
