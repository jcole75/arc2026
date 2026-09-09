#!/usr/bin/env python3
"""Measure real Qwen3.5-9B helper delivery through the training REPL.

This is a label-safe, training-only transport smoke.  It runs three fixed ARC
training tasks concurrently in two waves: the default 90-second helper wall
budget and an explicit ``None`` helper wall budget.  Each task gets one helper
call, so the run has exactly six calls.  The model server is caller-owned and
is never started, stopped, or reconfigured here.

The child REPL is entered through the existing Landlock loopback bridge.  The
host relay owns the helper budget and forwards to the caller-supplied 9B HTTP
endpoint.  Full prompts, model responses, usage, and available stream timing
are retained in each task's ``rlm_calls.jsonl``; the receipt stores hashes and
bounded metadata rather than duplicating those bodies.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any
from urllib import request as urllib_request


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules.landlock_rlm_relay_20260908 import LandlockRLMRelayBridge  # noqa: E402
from src.modules.opencode_arc_runner import (  # noqa: E402
    LocalModelRelay,
    build_landlock_sandbox_command,
    landlock_abi_version,
)


RUN_ID = "opencode_local9b_helper_delivery_20260908"
DEFAULT_OUTPUT_ROOT = Path("/media/jcole75/8T/arc2026-runs") / RUN_ID
TRAINING_BUNDLE = ROOT / "eval_out/opencode_rlm_training15_20260907/bundle"
TASK_IDS = ("332efdb3", "d4c90558", "18286ef8")
MODEL_URL = "http://127.0.0.1:8086"
MODEL_ID = "qwen35-9b-local-helper"
SEED = 8192
HELPER_MAX_TOKENS = 8192
HELPER_CALLS_PER_TASK = 1
WAVE_CONCURRENCY = 3
RUNTIME_FILES = ("arc_rlm_support.py", "arc_training_repl.py")
DEFAULT_CONTEXT_TOKENS_PER_SLOT = 0
MATCHED_CONTEXT_TOKENS_PER_SLOT = 49152
DEFAULT_WAVE_SPECS = (
    {"name": "wall90", "helper_wall_seconds": 90.0, "helper_max_tokens": HELPER_MAX_TOKENS},
    {"name": "uncapped", "helper_wall_seconds": None, "helper_max_tokens": HELPER_MAX_TOKENS},
)
MATCHED_TOKEN_WAVE_SPECS = (
    {"name": "cap8192", "helper_wall_seconds": None, "helper_max_tokens": 8192},
    {"name": "cap32768", "helper_wall_seconds": None, "helper_max_tokens": 32768},
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def check_model_health(base_url: str) -> dict[str, Any]:
    """Check metadata endpoints without sending a completion request."""
    observations: dict[str, Any] = {"base_url": base_url, "observed_unix": time.time()}
    for suffix in ("/health", "/v1/models"):
        url = base_url.rstrip("/") + suffix
        started = time.monotonic()
        try:
            with urllib_request.urlopen(url, timeout=5) as response:
                body = response.read(64 * 1024)
                observations[suffix] = {
                    "status": int(response.status),
                    "elapsed_seconds": time.monotonic() - started,
                    "body_sha256": sha256_bytes(body),
                    "body_bytes": len(body),
                }
        except Exception as exc:  # health failure is recorded and handled by caller
            observations[suffix] = {
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_seconds": time.monotonic() - started,
            }
    if observations.get("/health", {}).get("status") != 200:
        raise RuntimeError(f"model health check failed: {observations}")
    return observations


def load_training_tasks() -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load only the training side of the frozen training bundle."""
    plan = read_json(TRAINING_BUNDLE / "PLAN.json")
    if plan.get("query_outputs_on_remote") is not False:
        raise ValueError("training source does not explicitly exclude query outputs")
    if tuple(plan.get("task_ids", ()))[: len(TASK_IDS)] != TASK_IDS:
        raise ValueError("selected tasks no longer match the frozen training panel order")
    challenges = read_json(TRAINING_BUNDLE / "challenges.json")
    tasks: dict[str, list[dict[str, Any]]] = {}
    for task_id in TASK_IDS:
        challenge = challenges.get(task_id)
        if not isinstance(challenge, dict) or not isinstance(challenge.get("train"), list):
            raise ValueError(f"missing training pairs for {task_id}")
        # Deliberately construct a new object containing only train.  The test
        # side is never copied into a smoke workspace or sent to the model.
        tasks[task_id] = challenge["train"]
    return tasks, plan


def _normalize_wave_specs(waves: Any) -> list[dict[str, Any]]:
    """Validate a frozen wave schedule without silently changing it."""
    if not isinstance(waves, (list, tuple)) or not waves:
        raise ValueError("at least one helper wave is required")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in waves:
        if not isinstance(raw, dict):
            raise ValueError("helper wave specification must be an object")
        name = str(raw.get("name", "")).strip()
        if not name or name in seen or any(part in name for part in ("/", "\\", "..")):
            raise ValueError(f"invalid or duplicate helper wave name: {name!r}")
        seen.add(name)
        wall = raw.get("helper_wall_seconds")
        if wall is not None:
            if isinstance(wall, bool):
                raise ValueError("helper wall budget must be a positive number or null")
            wall = float(wall)
            if not math.isfinite(wall) or wall <= 0:
                raise ValueError("helper wall budget must be a positive number or null")
        max_tokens = raw.get("helper_max_tokens", HELPER_MAX_TOKENS)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 0 < max_tokens <= 32768:
            raise ValueError("helper max tokens must be an integer from 1 through 32768")
        normalized.append({
            "name": name,
            "helper_wall_seconds": wall,
            "helper_max_tokens": max_tokens,
        })
    return normalized


def _verify_existing_preparation(output_root: Path, expected_waves: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Reuse a prepared root only when its immutable inputs still match."""
    plan_path = output_root / "PLAN.json"
    if not plan_path.is_file():
        return None
    plan = read_json(plan_path)
    if plan.get("schema") != "opencode-local9b-helper-delivery-smoke-v1":
        raise RuntimeError(f"refusing to reuse unrelated preparation: {plan_path}")
    if plan.get("status") != "prepared":
        raise RuntimeError("prepared root is no longer in the prepared state")
    if plan.get("task_ids") != list(TASK_IDS):
        raise RuntimeError("prepared root has a different frozen task panel")
    if plan.get("waves") != expected_waves:
        raise RuntimeError("prepared root has a different frozen wave schedule")
    for name, expected_hash in (plan.get("runtime_files") or {}).items():
        path = output_root / "runtime" / name
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise RuntimeError(f"prepared runtime file changed: {path}")
    for task_id, expected_hash in (plan.get("training_input_sha256") or {}).items():
        path = output_root / "training_inputs" / task_id / "arc_data.json"
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise RuntimeError(f"prepared training input changed: {path}")
    return plan


def load_prepared_training_tasks(output_root: Path, plan: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Load exactly the bytes frozen by ``prepare_run`` for execution."""
    tasks: dict[str, list[dict[str, Any]]] = {}
    for task_id in plan.get("task_ids", []):
        path = output_root / "training_inputs" / task_id / "arc_data.json"
        if not path.is_file():
            raise RuntimeError(f"prepared training input is missing: {path}")
        expected_hash = (plan.get("training_input_sha256") or {}).get(task_id)
        if expected_hash is None or sha256_file(path) != expected_hash:
            raise RuntimeError(f"prepared training input hash changed: {path}")
        value = read_json(path)
        if set(value) != {"train"} or not isinstance(value["train"], list):
            raise RuntimeError(f"prepared training input is not training-only: {path}")
        tasks[task_id] = value["train"]
    return tasks


def prepare_run(
    output_root: Path,
    tasks: dict[str, list[dict[str, Any]]],
    source_plan: dict[str, Any],
    *,
    waves: Any = DEFAULT_WAVE_SPECS,
    required_context_tokens: int = DEFAULT_CONTEXT_TOKENS_PER_SLOT,
) -> dict[str, Any]:
    normalized_waves = _normalize_wave_specs(waves)
    if isinstance(required_context_tokens, bool) or not isinstance(required_context_tokens, int) or required_context_tokens < 0:
        raise ValueError("required context tokens per slot must be a non-negative integer")
    existing = _verify_existing_preparation(output_root, normalized_waves) if output_root.exists() else None
    if existing is not None:
        if existing.get("required_context_tokens_per_slot", 0) != required_context_tokens:
            raise RuntimeError("prepared root has a different required model context")
        return existing
    output_root.mkdir(parents=True, exist_ok=True)
    runtime_root = output_root / "runtime"
    runtime_root.mkdir(exist_ok=True)
    runtime_hashes: dict[str, str] = {}
    for name in RUNTIME_FILES:
        source = ROOT / "scripts" / name
        destination = runtime_root / name
        shutil.copy2(source, destination)
        runtime_hashes[name] = sha256_file(destination)
    input_hashes: dict[str, str] = {}
    pair_counts: dict[str, int] = {}
    input_root = output_root / "training_inputs"
    for task_id, train in tasks.items():
        input = {"train": train}
        encoded = json.dumps(input, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        path = input_root / task_id / "arc_data.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encoded)
        input_hashes[task_id] = sha256_bytes(encoded)
        pair_counts[task_id] = len(train)
    plan = {
        "schema": "opencode-local9b-helper-delivery-smoke-v1",
        "run_id": output_root.name,
        "status": "prepared",
        "model_url": MODEL_URL,
        "model_id": MODEL_ID,
        "task_ids": list(TASK_IDS),
        "training_source_plan_sha256": sha256_file(TRAINING_BUNDLE / "PLAN.json"),
        "training_source_challenges_sha256": sha256_file(TRAINING_BUNDLE / "challenges.json"),
        "query_inputs_used": False,
        "query_labels_used": False,
        "waves": normalized_waves,
        "concurrency": WAVE_CONCURRENCY,
        "calls_per_task_per_wave": HELPER_CALLS_PER_TASK,
        "expected_total_calls": len(TASK_IDS) * len(normalized_waves) * HELPER_CALLS_PER_TASK,
        "seed": SEED,
        "request_seed_rule": "base_seed + zero_based_call_count + 1",
        "helper_max_tokens": (
            normalized_waves[0]["helper_max_tokens"]
            if len({wave["helper_max_tokens"] for wave in normalized_waves}) == 1
            else None
        ),
        "helper_max_tokens_by_wave": {
            wave["name"]: wave["helper_max_tokens"] for wave in normalized_waves
        },
        "required_context_tokens_per_slot": required_context_tokens,
        "server_admission": {
            "context_tokens_per_slot": required_context_tokens or None,
            "concurrency": WAVE_CONCURRENCY,
            "max_requested_output_tokens": max(wave["helper_max_tokens"] for wave in normalized_waves),
            "admission_must_precede_generation": True,
        },
        "runtime_files": runtime_hashes,
        "training_input_sha256": input_hashes,
        "training_pair_counts": pair_counts,
        "source_plan_role": source_plan.get("role"),
        "prepared_unix": time.time(),
        "landlock_abi": landlock_abi_version(),
    }
    if plan["landlock_abi"] < 4:
        raise RuntimeError(f"Landlock ABI 4 is required for loopback restriction: {plan['landlock_abi']}")
    write_json(output_root / "PLAN.json", plan)
    return plan


def _safe_pid_cwd(pid: int) -> Path | None:
    try:
        return Path(os.readlink(f"/proc/{pid}/cwd"))
    except OSError:
        return None


def stop_owned_repl(workspace: Path) -> dict[str, Any]:
    """Terminate only the REPL server whose cwd is this task workspace."""
    pid_path = workspace / ".training-repl.pid"
    result: dict[str, Any] = {"pid_path": str(pid_path), "status": "absent"}
    if not pid_path.is_file():
        return result
    try:
        pid = int(pid_path.read_text().strip())
    except (OSError, ValueError) as exc:
        result.update(status="invalid_pid", error=f"{type(exc).__name__}: {exc}")
        return result
    result["pid"] = pid
    if _safe_pid_cwd(pid) != workspace.resolve():
        result.update(status="ownership_mismatch", observed_cwd=str(_safe_pid_cwd(pid)))
        return result
    try:
        os.kill(pid, signal.SIGTERM)
        result["status"] = "sigterm_sent"
    except ProcessLookupError:
        result["status"] = "already_exited"
        return result
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            result["status"] = "terminated"
            return result
        except PermissionError:
            result["status"] = "permission_observation_error"
            return result
        time.sleep(0.05)
    if _safe_pid_cwd(pid) == workspace.resolve():
        try:
            os.kill(pid, signal.SIGKILL)
            result["status"] = "sigkill_sent_after_sigterm_timeout"
        except ProcessLookupError:
            result["status"] = "terminated_after_sigterm_timeout"
    else:
        result["status"] = "exit_observation_timeout"
    return result


def _parse_outer_reply(stdout: str) -> dict[str, Any]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("sandbox produced no JSON reply")
    value = json.loads(lines[-1])
    if not isinstance(value, dict):
        raise ValueError("sandbox reply is not an object")
    return value


def _task_receipt(workspace: Path, *, wave: str, task_id: str, process: dict[str, Any], cleanup: dict[str, Any], started: float, finished: float) -> dict[str, Any]:
    journal = workspace / "rlm_calls.jsonl"
    repl_journal = workspace / "training_repl_journal.jsonl"
    events: list[dict[str, Any]] = []
    if journal.is_file():
        events = [json.loads(line) for line in journal.read_text().splitlines() if line.strip()]
    finished_events = [event for event in events if event.get("event") == "finished"]
    finished_event = finished_events[-1] if finished_events else None
    summary = None
    if finished_event is not None:
        summary = {
            "name": finished_event.get("name"),
            "helper_wall_seconds": finished_event.get("helper_wall_seconds"),
            "helper_max_tokens": finished_event.get("helper_max_tokens", finished_event.get("max_tokens")),
            "request_seed": finished_event.get("request_seed"),
            "transport_idle_seconds": finished_event.get("transport_idle_seconds"),
            "seconds": finished_event.get("seconds"),
            "content_characters": len(finished_event.get("content") or ""),
            "reasoning_characters": len(finished_event.get("reasoning") or ""),
            "finish_reason": finished_event.get("finish_reason"),
            "error": finished_event.get("error"),
            "timeout_kind": finished_event.get("timeout_kind"),
            "usage": finished_event.get("usage"),
            "usage_incomplete": finished_event.get("usage_incomplete"),
            "response_complete": finished_event.get("response_complete"),
            "complete_answer_delivered": finished_event.get("complete_answer_delivered"),
            "first_sse_data_seconds": finished_event.get("first_sse_data_seconds"),
            "first_final_content_seconds": finished_event.get("first_final_content_seconds"),
            "last_sse_data_seconds": finished_event.get("last_sse_data_seconds"),
        }
    receipt = {
        "schema": "opencode-local9b-helper-task-receipt-v1",
        "wave": wave,
        "task_id": task_id,
        "query_inputs_used": False,
        "query_labels_used": False,
        "process": process,
        "cleanup": cleanup,
        "started_unix": started,
        "finished_unix": finished,
        "elapsed_seconds": finished - started,
        "rlm_call_event_count": len(events),
        "rlm_finished_event_count": len(finished_events),
        "rlm_journal_sha256": sha256_file(journal) if journal.is_file() else None,
        "training_repl_journal_sha256": sha256_file(repl_journal) if repl_journal.is_file() else None,
        "finished_event": summary,
    }
    write_json(workspace / "TASK_RECEIPT.json", receipt)
    return receipt


def run_task(
    output_root: Path,
    runtime_root: Path,
    task_id: str,
    train: list[dict[str, Any]],
    wave: str,
    helper_wall_seconds: float | None,
    helper_max_tokens: int,
) -> dict[str, Any]:
    started = time.time()
    workspace = output_root / "waves" / wave / "tasks" / task_id
    workspace.mkdir(parents=True, exist_ok=True)
    for name in RUNTIME_FILES:
        shutil.copy2(runtime_root / name, workspace / name)
    (workspace / "arc_data.json").write_text(
        json.dumps({"train": train}, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    # The relay counter is host-owned and must be unique per task.  Sharing a
    # wave-level file would turn the per-task two-call allowance into a
    # wave-level allowance and produce false 429 failures under c3.
    budget = workspace.parent / f".host-helper-budget-{task_id}"
    process: dict[str, Any] = {"command_sha256": None, "returncode": None, "stdout_sha256": None, "stderr_sha256": None}
    cleanup: dict[str, Any] = {"status": "not_run"}
    try:
        with LocalModelRelay(
            MODEL_URL,
            rlm_budget_path=budget,
            rlm_deadline_unix=math.inf,
        ) as relay:
            if relay.socket_path is None:
                raise RuntimeError("LocalModelRelay did not expose a socket")
            with LandlockRLMRelayBridge(relay.socket_path) as bridge:
                deadline = None if helper_wall_seconds is None else time.time() + 300
                config = {
                    "base_url": bridge.relay_url,
                    "model_id": MODEL_ID,
                    "deadline_unix": deadline,
                    "helper_wall_seconds": helper_wall_seconds,
                    "helper_max_tokens": helper_max_tokens,
                    "seed": SEED,
                }
                write_json(workspace / "rlm_config.json", config)
                cell = (
                    "import json\n"
                    "context = {'pair_count': len(train), 'examples': train[:3]}\n"
                    "answer = llm_query(\"Infer the general transformation from these training examples. "
                    "Return a concise hypothesis and mention uncertainty; do not discuss test data.\", context)\n"
                    "print(json.dumps(answer, ensure_ascii=False))\n"
                )
                outer = (
                    "import json\n"
                    "from pathlib import Path\n"
                    "from arc_training_repl import client\n"
                    f"print(json.dumps(client(Path.cwd(), {cell!r}), ensure_ascii=False))\n"
                )
                command = build_landlock_sandbox_command(
                    scratch_dir=workspace,
                    command=["/usr/bin/python3", "-c", outer],
                    allow_connect_ports=(bridge.port,),
                )
                process["command_sha256"] = sha256_bytes(json.dumps(command, separators=(",", ":")).encode())
                stdout_path = workspace / "sandbox.stdout"
                stderr_path = workspace / "sandbox.stderr"
                with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
                    completed = subprocess.run(command, stdout=stdout, stderr=stderr, check=False)
                process["returncode"] = completed.returncode
                process["stdout_sha256"] = sha256_file(stdout_path)
                process["stderr_sha256"] = sha256_file(stderr_path)
                outer_reply = _parse_outer_reply(stdout_path.read_text(encoding="utf-8"))
                process["repl_error"] = outer_reply.get("error")
                process["repl_stdout_characters"] = len(outer_reply.get("stdout") or "")
                if outer_reply.get("error") is not None:
                    process["repl_reply_status"] = "error"
                else:
                    process["repl_reply_status"] = "returned"
    except Exception as exc:
        process["exception"] = f"{type(exc).__name__}: {exc}"
    finally:
        cleanup = stop_owned_repl(workspace)
    finished = time.time()
    receipt = _task_receipt(
        workspace,
        wave=wave,
        task_id=task_id,
        process=process,
        cleanup=cleanup,
        started=started,
        finished=finished,
    )
    return receipt


def run_wave(
    output_root: Path,
    runtime_root: Path,
    tasks: dict[str, list[dict[str, Any]]],
    wave: str,
    helper_wall_seconds: float | None,
    helper_max_tokens: int,
) -> dict[str, Any]:
    started = time.time()
    results: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=WAVE_CONCURRENCY, thread_name_prefix=f"{wave}-task") as executor:
        pending = {
            executor.submit(
                run_task, output_root, runtime_root, task_id, train, wave,
                helper_wall_seconds, helper_max_tokens,
            ): task_id
            for task_id, train in tasks.items()
        }
        for future in as_completed(pending):
            task_id = pending[future]
            try:
                results[task_id] = future.result()
            except Exception as exc:  # run_task already captures normal task failures
                results[task_id] = {"task_id": task_id, "status": "driver_exception", "error": f"{type(exc).__name__}: {exc}"}
    finished = time.time()
    summary = {
        "wave": wave,
        "helper_wall_seconds": helper_wall_seconds,
        "helper_max_tokens": helper_max_tokens,
        "concurrency": WAVE_CONCURRENCY,
        "started_unix": started,
        "finished_unix": finished,
        "elapsed_seconds": finished - started,
        "tasks": results,
        "finished_task_count": sum(bool((row.get("finished_event") if isinstance(row, dict) else None)) for row in results.values()),
    }
    write_json(output_root / "waves" / wave / "WAVE_RECEIPT.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--base-url", default=MODEL_URL)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--matched-token-budgets",
        action="store_true",
        help="Prepare/run two no-wall waves at 8192 and 32768 output tokens.",
    )
    parser.add_argument(
        "--helper-max-tokens",
        type=int,
        default=HELPER_MAX_TOKENS,
        help="Output-token cap for the ordinary two-wave schedule (default: 8192).",
    )
    parser.add_argument(
        "--required-context-tokens-per-slot",
        type=int,
        default=None,
        help="Frozen model admission context per concurrent slot; matched budget defaults to 49152.",
    )
    args = parser.parse_args()
    if args.base_url != MODEL_URL or args.model_id != MODEL_ID:
        raise SystemExit("This receipt is bound to the caller-owned local 9B server identity")
    if not 0 < args.helper_max_tokens <= 32768:
        raise SystemExit("--helper-max-tokens must be from 1 through 32768")
    if args.required_context_tokens_per_slot is not None and args.required_context_tokens_per_slot < 0:
        raise SystemExit("--required-context-tokens-per-slot must be non-negative")
    if args.matched_token_budgets:
        wave_specs = list(MATCHED_TOKEN_WAVE_SPECS)
        required_context_tokens = (
            MATCHED_CONTEXT_TOKENS_PER_SLOT
            if args.required_context_tokens_per_slot is None
            else args.required_context_tokens_per_slot
        )
        if required_context_tokens < MATCHED_CONTEXT_TOKENS_PER_SLOT:
            raise SystemExit("matched token budgets require at least 49152 context tokens per slot")
    else:
        wave_specs = [
            {**spec, "helper_max_tokens": args.helper_max_tokens}
            for spec in DEFAULT_WAVE_SPECS
        ]
        required_context_tokens = args.required_context_tokens_per_slot or DEFAULT_CONTEXT_TOKENS_PER_SLOT
    marker_paths = [args.output_root / name for name in ("STARTED.json", "TERMINAL.json", "RESULT.json")]
    existing_markers = [str(path) for path in marker_paths if path.exists()]
    if existing_markers and not (args.output_root / "PLAN.json").is_file():
        raise SystemExit(f"refusing to prepare over an incomplete started root: {existing_markers}")
    tasks, source_plan = load_training_tasks()
    plan = prepare_run(
        args.output_root,
        tasks,
        source_plan,
        waves=wave_specs,
        required_context_tokens=required_context_tokens,
    )
    if args.prepare_only:
        print(json.dumps({"status": "prepared", "plan": str(args.output_root / "PLAN.json")}, sort_keys=True))
        return 0
    tasks = load_prepared_training_tasks(args.output_root, plan)
    marker_paths = [args.output_root / name for name in ("STARTED.json", "TERMINAL.json", "RESULT.json")]
    existing_markers = [str(path) for path in marker_paths if path.exists()]
    if existing_markers:
        raise SystemExit(f"refusing to rerun a started or terminal preparation: {existing_markers}")
    started = time.time()
    write_json(args.output_root / "STARTED.json", {
        "schema": "opencode-local9b-helper-delivery-start-v1",
        "run_id": plan["run_id"],
        "started_unix": started,
        "waves": plan["waves"],
        "required_context_tokens_per_slot": plan["required_context_tokens_per_slot"],
        "query_inputs_used": False,
        "query_labels_used": False,
    })
    health = check_model_health(args.base_url)
    write_json(args.output_root / "SERVER_HEALTH.json", health)
    waves = [
        run_wave(
            args.output_root,
            args.output_root / "runtime",
            tasks,
            spec["name"],
            spec["helper_wall_seconds"],
            spec["helper_max_tokens"],
        )
        for spec in plan["waves"]
    ]
    finished = time.time()
    complete_calls = sum(
        row.get("rlm_finished_event_count", 0)
        for wave in waves
        for row in wave.get("tasks", {}).values()
        if isinstance(row, dict)
    )
    terminal = {
        **plan,
        "status": "completed" if complete_calls == plan["expected_total_calls"] else "completed_with_failures",
        "started_unix": started,
        "finished_unix": finished,
        "elapsed_seconds": finished - started,
        "server_health_path": "SERVER_HEALTH.json",
        "waves": waves,
        "observed_finished_helper_calls": complete_calls,
        "terminal_unix": time.time(),
    }
    write_json(args.output_root / "TERMINAL.json", terminal)
    write_json(args.output_root / "RESULT.json", terminal)
    print(json.dumps({"status": terminal["status"], "output_root": str(args.output_root), "finished_helper_calls": complete_calls}, sort_keys=True))
    return 0 if complete_calls == plan["expected_total_calls"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
