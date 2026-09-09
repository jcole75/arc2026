#!/usr/bin/env python3
"""Run the matched local Q4 early-source pair on one caller-owned server.

The model server and its lifecycle are deliberately outside this wrapper.  The
caller supplies a ready server clock and a frozen source bundle.  Each arm gets
its own immutable derived bundle and output root, then uses the existing L4
early-pilot controller unchanged.  The only solver-policy difference is
``--early-source-prompt`` on the treatment arm.

This wrapper records the shared server clock and each arm's own clock
separately.  In particular, the second arm is not presented as a second cold
startup.  It is a sequential warm-cache arm on the same server.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any


CONTROLLER = Path("scripts/run_rlm_l4_early_pilot.py")
REQUIRED_CONTROLLER_FILES = {
    "PLAN.json",
    "challenges.json",
    "empty_baseline.json",
    "scripts/run_nvarc_opencode_fallback.py",
    "scripts/eval_opencode_precommit_reconcile_arc2.py",
    "scripts/opencode_early_snapshot_queue.py",
    "scripts/opencode_early_answer_consumer.py",
    "scripts/opencode_early_answer_worker.py",
    "scripts/opencode_early_candidate_selection.py",
    "scripts/opencode_early_submission.py",
    "scripts/capture_openai_http_traffic.py",
    "scripts/arc_training_repl.py",
    "scripts/arc_rlm_support.py",
    "src/modules/opencode_arc_runner.py",
    "src/modules/landlock_rlm_relay_20260908.py",
    str(CONTROLLER),
}
DEFAULT_RUN_ID = "opencode_rlm_local9b_early_source_pair_training15_20260908"
DEFAULT_MODEL_ID = "qwen35-9b-q4-local-pair"
DEFAULT_MODEL_PORT = 8086
DEFAULT_CAPTURE_PORT = 8087
DEFAULT_PYTHON = "/usr/bin/python3"
DEFAULT_OPENCODE = "/home/jcole75/.opencode/bin/opencode"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, value: Any) -> None:
    """Publish a JSON receipt atomically within one filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def manifest_entries(manifest: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for line_number, line in enumerate(manifest.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or len(fields[0]) != 64:
            raise ValueError(f"malformed SHA256SUMS line {line_number}")
        name = fields[1].lstrip("*")
        if not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"unsafe manifest path: {name!r}")
        entries.append((name, fields[0].lower()))
    if not entries:
        raise ValueError("empty SHA256SUMS")
    return entries


def verify_manifest(bundle: Path) -> tuple[str, list[tuple[str, str]]]:
    """Verify a source/derived bundle without importing its mutable modules."""
    manifest = bundle / "SHA256SUMS"
    entries = manifest_entries(manifest)
    names = {name for name, _digest in entries}
    missing = sorted(REQUIRED_CONTROLLER_FILES - names)
    if missing:
        raise ValueError(f"bundle is missing required frozen files: {missing}")
    for name, expected in entries:
        path = bundle / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(bundle.resolve()):
            raise ValueError(f"unsafe or missing bundle member: {name}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"bundle hash mismatch: {name}")
    return sha256_file(manifest), entries


def load_plan(bundle: Path) -> tuple[dict[str, Any], str]:
    plan_path = bundle / "PLAN.json"
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    if not isinstance(plan, dict):
        raise ValueError("PLAN.json must contain an object")
    if plan.get("query_outputs_on_remote") is not False:
        raise ValueError("source bundle must explicitly exclude query outputs")
    if type(plan.get("seed")) is not int:
        raise ValueError("source plan must bind an integer seed")
    if not isinstance(plan.get("fixed_solver_arguments"), list):
        raise ValueError("source plan must bind fixed_solver_arguments")
    return plan, sha256_bytes(plan_bytes)


def load_server_clock(path: Path) -> tuple[dict[str, Any], str, str]:
    """Read the caller's actual clock and select its recorded launch field."""
    path = path.resolve()
    raw = path.read_bytes()
    clock = json.loads(raw)
    if not isinstance(clock, dict):
        raise ValueError("server clock must contain an object")
    launch_field = next(
        (field for field in ("launch_started_unix", "launch_requested_unix") if field in clock),
        None,
    )
    if launch_field is None or "server_ready_unix" not in clock:
        raise ValueError("server clock needs a launch field and server_ready_unix")
    started = clock[launch_field]
    ready = clock["server_ready_unix"]
    if not all(isinstance(value, (int, float)) and math.isfinite(float(value))
               for value in (started, ready)):
        raise ValueError("server clock timestamps must be finite numbers")
    if not 0 < float(started) <= float(ready):
        raise ValueError("server clock timestamps are out of order")
    # The existing child controller performs the live ready<=now check.  Do
    # not reject a clock a few milliseconds ahead because of host clock skew.
    return clock, sha256_bytes(raw), launch_field


def _strip_flag(arguments: Iterable[str], flag: str) -> list[str]:
    """Remove an action flag and any accidental duplicate spelling."""
    return [value for value in arguments if value != flag and not value.startswith(flag + "=")]


def _replace_option(arguments: Iterable[str], flag: str, value: str) -> list[str]:
    """Replace one ``--flag value`` option while preserving surrounding order."""
    source = list(arguments)
    result: list[str] = []
    inserted = False
    index = 0
    while index < len(source):
        token = source[index]
        if token == flag:
            if not inserted:
                result.extend([flag, value])
                inserted = True
            index += 2
            continue
        if token.startswith(flag + "="):
            if not inserted:
                result.extend([flag, value])
                inserted = True
            index += 1
            continue
        result.append(token)
        index += 1
    if not inserted:
        result.extend([flag, value])
    return result


def local_fixed_arguments(source: dict[str, Any], *, prompted: bool, concurrency: int) -> list[str]:
    """Bind local concurrency and the one preregistered treatment change."""
    arguments = [str(value) for value in source["fixed_solver_arguments"]]
    arguments = _strip_flag(arguments, "--early-source-prompt")
    arguments = _replace_option(arguments, "--concurrency", str(concurrency))

    required_flags = (
        "--single-code-only", "--prompt-only-test-inputs", "--rlm-training-context",
        "--landlock-rlm-bridge", "--no-task-timeout", "--opencode-sandbox",
        "--sandbox-network-mode", "--stop-on-training-pass", "--detailed-training-feedback",
    )
    for flag in required_flags:
        if flag not in arguments:
            raise ValueError(f"source solver policy is missing {flag}")
    for flag, expected in (
        ("--airv-mode", "single"),
        ("--deadline-seconds", "0"),
        ("--final-buffer-seconds", "0"),
        ("--context-size", "65536"),
        ("--output-limit", "32768"),
        ("--opencode-variant", "xhigh"),
        ("--sandbox-network-mode", "landlock"),
        ("--concurrency", str(concurrency)),
    ):
        arguments = _replace_option(arguments, flag, expected)
    if prompted:
        arguments.append("--early-source-prompt")
    return arguments


def arm_plan(  # noqa: PLR0913
    source_plan: dict[str, Any], *, arm_name: str, prompted: bool,
    bundle: Path, source_manifest_sha256: str, source_plan_sha256: str,
    output_root: Path, server_clock: Path, server_clock_sha256: str,
    server_launch_field: str, model_port: int, capture_port: int,
    model_id: str, python: str, opencode: str, concurrency: int,
    run_id: str,
) -> dict[str, Any]:
    plan = copy.deepcopy(source_plan)
    plan["status"] = "frozen_ready_to_dispatch"
    plan["run_id"] = f"{run_id}_{arm_name}"
    plan["fixed_solver_arguments"] = local_fixed_arguments(
        source_plan, prompted=prompted, concurrency=concurrency
    )
    source_runtime = copy.deepcopy(source_plan.get("runtime", {}))
    source_runtime.update({
        "python": python,
        "opencode": opencode,
        "model_id": model_id,
        "model_port": model_port,
        "capture_port": capture_port,
        "output_root": str(output_root.resolve()),
        "server_clock_path": str(server_clock.resolve()),
        "server_clock_sha256": server_clock_sha256,
        "server_launch_field": server_launch_field,
    })
    plan["runtime"] = source_runtime
    plan["concurrency"] = concurrency
    plan["model_id"] = model_id
    plan["model"] = "Qwen3.5-9B Q4 local llama.cpp server"
    plan["local_pair"] = {
        "arm": arm_name,
        "early_source_prompt": prompted,
        "shared_server": True,
        "server_clock_path": str(server_clock.resolve()),
        "server_clock_sha256": server_clock_sha256,
        "source_bundle": str(bundle.resolve()),
        "source_bundle_manifest_sha256": source_manifest_sha256,
        "source_plan_sha256": source_plan_sha256,
        "comparison_note": "Sequential warm-cache pair; second arm is not a cold-start measurement.",
        "query_outputs_on_remote": False,
    }
    return plan


def _manifest_text(bundle: Path, entries: Iterable[tuple[str, str]], plan_digest: str) -> str:
    lines = []
    for name, _old_digest in entries:
        digest = plan_digest if name == "PLAN.json" else sha256_file(bundle / name)
        lines.append(f"{digest}  {name}")
    return "\n".join(lines) + "\n"


def prepare_arm_bundle(
    source_bundle: Path, destination: Path, plan: dict[str, Any],
    source_entries: list[tuple[str, str]], source_manifest_sha256: str,
) -> dict[str, str]:
    """Copy source bytes, replace only PLAN, then freeze a fresh manifest."""
    if destination.exists():
        raise ValueError(f"derived arm bundle already exists: {destination}")
    shutil.copytree(source_bundle, destination, copy_function=shutil.copy2)
    plan_path = destination / "PLAN.json"
    plan_bytes = json.dumps(plan, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    plan_path.write_bytes(plan_bytes)
    plan_digest = sha256_bytes(plan_bytes)
    manifest_path = destination / "SHA256SUMS"
    manifest_path.write_text(_manifest_text(destination, source_entries, plan_digest))
    derived_manifest_sha256 = sha256_file(manifest_path)
    verify_manifest(destination)
    write_json(destination / "BUNDLE_PROVENANCE.json", {
        "source_bundle": str(source_bundle.resolve()),
        "source_manifest_sha256": source_manifest_sha256,
        "derived_plan_sha256": plan_digest,
        "derived_manifest_sha256": derived_manifest_sha256,
        "source_bytes_copied_without_solver_changes": True,
    })
    return {"plan_sha256": plan_digest, "manifest_sha256": derived_manifest_sha256}


def controller_command(bundle: Path, python: str, *, validate_only: bool = False) -> list[str]:
    command = [python, "-u", str(bundle / CONTROLLER), "--bundle", str(bundle)]
    if validate_only:
        command.append("--validate-only")
    return command


def child_completion_error(arm_root: Path, child_exit: int | None) -> str | None:
    """Require the controller's durable completion contract, not only rc=0."""
    if child_exit != 0:
        return f"controller exited {child_exit}"
    required = ("DISPATCH.json", "FINAL_STATUS.json", "TERMINAL", "COMPLETED")
    missing = [name for name in required if not (arm_root / name).is_file()]
    if missing:
        return f"controller exit 0 without required completion markers: {missing}"
    try:
        final = json.loads((arm_root / "FINAL_STATUS.json").read_text())
        dispatch = json.loads((arm_root / "DISPATCH.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        return f"controller completion receipt is unreadable: {error}"
    if final.get("status") != "complete":
        return f"controller FINAL_STATUS is {final.get('status')!r}"
    if final.get("generation_exit_code") != 0 or final.get("consumer_exit_code") != 0:
        return "controller completion receipt has a nonzero component exit"
    if dispatch.get("run_id") is None or dispatch.get("generation_dispatched_unix") is None:
        return "controller DISPATCH.json lacks generation dispatch evidence"
    return None


def _arm_clock(  # noqa: PLR0913
    *, clock: dict[str, Any], launch_field: str, arm: str, prompted: bool,
    arm_started: float, validate_started: float, validate_finished: float,
    dispatch_started: float, arm_finished: float, child_exit: int | None,
    cold_start_included: bool, dispatch_receipt: dict[str, Any] | None,
) -> dict[str, Any]:
    server_started = float(clock[launch_field])
    server_ready = float(clock["server_ready_unix"])
    return {
        "arm": arm,
        "early_source_prompt": prompted,
        "shared_server": True,
        "cold_start_included": cold_start_included,
        "server_launch_unix": server_started,
        "server_ready_unix": server_ready,
        "arm_started_unix": arm_started,
        "controller_validate_started_unix": validate_started,
        "controller_validate_finished_unix": validate_finished,
        "controller_dispatch_started_unix": dispatch_started,
        "arm_finished_unix": arm_finished,
        "server_startup_seconds": server_ready - server_started,
        "arm_elapsed_seconds": arm_finished - arm_started,
        "server_start_inclusive_elapsed_seconds": arm_finished - server_started,
        "controller_exit_code": child_exit,
        "generation_dispatched_unix": (
            dispatch_receipt.get("generation_dispatched_unix")
            if dispatch_receipt else None
        ),
        "clock_semantics": (
            "first arm includes the caller-owned server startup; second arm reuses "
            "the same server clock and has its own arm_elapsed_seconds"
        ),
    }


def run_pair(args: argparse.Namespace) -> int:
    source_bundle = args.bundle.resolve()
    if not source_bundle.is_dir():
        raise ValueError(f"source bundle does not exist: {source_bundle}")
    source_manifest_sha256, source_entries = verify_manifest(source_bundle)
    source_plan, source_plan_sha256 = load_plan(source_bundle)
    clock_path = args.server_clock.resolve()
    clock, clock_sha256, launch_field = load_server_clock(clock_path)
    output_root = args.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"output root must be new and empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    lock = (output_root / "pair.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    pair_config = {
        "status": "frozen_ready_to_dispatch",
        "run_id": args.run_id,
        "source_bundle": str(source_bundle),
        "source_bundle_manifest_sha256": source_manifest_sha256,
        "source_plan_sha256": source_plan_sha256,
        "server_clock_path": str(clock_path),
        "server_clock_sha256": clock_sha256,
        "server_launch_field": launch_field,
        "server_launch_unix": clock[launch_field],
        "server_ready_unix": clock["server_ready_unix"],
        "model_id": args.model_id,
        "model_port": args.model_port,
        "capture_port": args.capture_port,
        "python": args.python,
        "opencode": args.opencode,
        "concurrency": args.concurrency,
        "arms": [
            {"name": "control", "early_source_prompt": False},
            {"name": "early_source", "early_source_prompt": True},
        ],
        "shared_server_warm_cache": True,
        "query_outputs_on_remote": False,
        "created_unix": time.time(),
    }
    write_json(output_root / "PAIR_PLAN.json", pair_config)
    (output_root / "PAIR_STARTED").write_text(str(time.time()))
    results: list[dict[str, Any]] = []
    try:
        for index, (arm_name, prompted) in enumerate(
                (("control", False), ("early_source", True))):
            arm_root = output_root / arm_name
            arm_bundle = output_root / "bundles" / arm_name
            arm_root.mkdir(parents=False)
            plan = arm_plan(
                source_plan, arm_name=arm_name, prompted=prompted,
                bundle=source_bundle, source_manifest_sha256=source_manifest_sha256,
                source_plan_sha256=source_plan_sha256, output_root=arm_root,
                server_clock=clock_path, server_clock_sha256=clock_sha256,
                server_launch_field=launch_field, model_port=args.model_port,
                capture_port=args.capture_port, model_id=args.model_id,
                python=args.python, opencode=args.opencode,
                concurrency=args.concurrency, run_id=args.run_id,
            )
            bundle_hashes = prepare_arm_bundle(
                source_bundle, arm_bundle, plan, source_entries, source_manifest_sha256
            )
            write_json(arm_root / "RUNTIME_PLAN_RECEIPT.json", {
                "arm": arm_name, "early_source_prompt": prompted,
                "plan_sha256": bundle_hashes["plan_sha256"],
                "manifest_sha256": bundle_hashes["manifest_sha256"],
                "source_bundle_manifest_sha256": source_manifest_sha256,
                "source_plan_sha256": source_plan_sha256,
                "server_clock_sha256": clock_sha256,
                "immutable_before_validate_only": True,
            })
            validate_command = controller_command(arm_bundle, args.python, validate_only=True)
            run_command = controller_command(arm_bundle, args.python)
            write_json(arm_root / "COMMANDS.json", {
                "validate_only": validate_command,
                "controller": run_command,
                "environment_overrides": {
                    "PYTHONPATH": str(arm_bundle),
                    "ARC_OPENCODE_SAMPLING_SEED": str(plan["seed"]),
                },
            })
            arm_started = time.time()
            (arm_root / "ARM_STARTED_UNIX").write_text(str(arm_started))
            validate_started = arm_started
            validate_finished = arm_started
            dispatch_started = arm_started
            child_exit: int | None = None
            dispatch_receipt = None
            failure = None
            env = {**os.environ, "PYTHONPATH": str(arm_bundle),
                   "ARC_OPENCODE_SAMPLING_SEED": str(plan["seed"])}
            try:
                validate_started = time.time()
                with (arm_root / "validate.log").open("w") as log:
                    validation = subprocess.run(
                        validate_command, cwd=arm_bundle, env=env,
                        stdout=log, stderr=subprocess.STDOUT, check=False,
                    )
                validate_finished = time.time()
                write_json(arm_root / "VALIDATE_RESULT.json", {
                    "exit_code": validation.returncode,
                    "started_unix": validate_started,
                    "finished_unix": validate_finished,
                    "command": validate_command,
                })
                if validation.returncode != 0:
                    raise RuntimeError(f"{arm_name}: controller --validate-only failed")
                dispatch_started = time.time()
                with (arm_root / "controller.log").open("w") as log:
                    process = subprocess.Popen(
                        run_command, cwd=arm_bundle, env=env,
                        stdout=log, stderr=subprocess.STDOUT,
                    )
                    child_exit = process.wait()
                dispatch_receipt_path = arm_root / "DISPATCH.json"
                if dispatch_receipt_path.is_file():
                    try:
                        dispatch_receipt = json.loads(dispatch_receipt_path.read_text())
                    except json.JSONDecodeError:
                        failure = "controller wrote malformed DISPATCH.json"
                if failure is None:
                    failure = child_completion_error(arm_root, child_exit)
            except (OSError, RuntimeError) as error:
                failure = str(error)
            arm_finished = time.time()
            arm_clock = _arm_clock(
                clock=clock, launch_field=launch_field, arm=arm_name,
                prompted=prompted, arm_started=arm_started,
                validate_started=validate_started, validate_finished=validate_finished,
                dispatch_started=dispatch_started, arm_finished=arm_finished,
                child_exit=child_exit, cold_start_included=index == 0,
                dispatch_receipt=dispatch_receipt,
            )
            write_json(arm_root / "ARM_CLOCK.json", arm_clock)
            result = {
                "arm": arm_name,
                "early_source_prompt": prompted,
                "status": "complete" if failure is None else "failed",
                "controller_exit_code": child_exit,
                "failure": failure,
                "arm_clock": str(arm_root / "ARM_CLOCK.json"),
                "runtime_plan": str(arm_bundle / "PLAN.json"),
            }
            write_json(arm_root / "ARM_RESULT.json", result)
            results.append(result)
            if failure is not None and index == 0:
                write_json(output_root / "PAIR_ABORTED.json", {
                    "reason": "control arm failed; treatment was not dispatched",
                    "control_failure": failure,
                    "observed_unix": time.time(),
                })
                break
        status = "complete" if all(item["status"] == "complete" for item in results) else "failed"
        write_json(output_root / "PAIR_RESULT.json", {
            "status": status, "run_id": args.run_id, "arms": results,
            "shared_server": True, "query_outputs_on_remote": False,
            "treatment_dispatched": any(item["arm"] == "early_source" for item in results),
            "completed_unix": time.time(),
        })
        (output_root / "PAIR_TERMINAL").write_text(str(time.time()))
        if status == "complete":
            (output_root / "PAIR_COMPLETED").write_text(str(time.time()))
            return 0
        return 1
    finally:
        lock.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True,
                        help="Frozen source bundle copied for both local arms.")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="New pair output directory on the approved run disk.")
    parser.add_argument("--server-clock", type=Path, required=True,
                        help="Caller-owned JSON clock containing launch and ready timestamps.")
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-port", type=int, default=DEFAULT_MODEL_PORT)
    parser.add_argument("--capture-port", type=int, default=DEFAULT_CAPTURE_PORT)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--opencode", default=DEFAULT_OPENCODE)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.concurrency != 4:
        raise SystemExit("local pair policy requires --concurrency 4")
    if not 1 <= args.model_port <= 65535 or not 1 <= args.capture_port <= 65535:
        raise SystemExit("ports must be valid TCP ports")
    if args.model_port == args.capture_port:
        raise SystemExit("model and capture ports must differ")
    try:
        return run_pair(args)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"local early-source pair refused: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
