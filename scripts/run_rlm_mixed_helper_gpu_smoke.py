#!/usr/bin/env python3
"""Run a label-free, co-resident Qwen27B/Qwen9B admission smoke.

This is a lifecycle and transport canary.  It does not load ARC challenges,
query labels, solver code, or official scores.  A frozen PLAN.json names two
read-only source containers and two new run-owned containers.  The controller
starts the 27B container first, then the 9B helper, verifies both are resident,
and sends one synthetic streamed request to each concurrently.  It never
restarts a server after an observation error and it stops only containers with
matching ownership labels.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from typing import Any
from urllib import request as urllib_request


SCHEMA = "opencode-rlm-mixed-helper-gpu-smoke-v1"
LONG_HELPER_SCHEMA = "opencode-rlm-mixed-helper-gpu-smoke-long-helper-v2"
STAGE_ORDER = ("root27", "helper9")
ROOT_MODEL_PORT = 8008
HELPER_MODEL_PORT = 8009
ROOT_KV_CACHE_BYTES = 24 * 1024**3
HELPER_KV_CACHE_BYTES = 8 * 1024**3
MAX_NUM_SEQS = 15
MAX_BATCHED_TOKENS = 32768
ROOT_MAX_MODEL_LEN = 262144
HELPER_MAX_MODEL_LEN = 65536
ROOT_GPU_MEMORY_UTILIZATION = 0.60
HELPER_GPU_MEMORY_UTILIZATION = 0.35
ROOT_PROMPT_TOKENS = 40000
ROOT_MAX_TOKENS = 32768
HELPER_MAX_TOKENS = 8192
HELPER_CONTEXT_CHARS = 24000
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class SmokePlanError(ValueError):
    """Raised before a lifecycle mutation when the smoke plan is unsafe."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json(value))


def _regular_file(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise SmokePlanError(f"{label} must be a regular file: {path}")
    return path


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise SmokePlanError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SmokePlanError(f"{label} must be nonempty text")
    return value


def _safe_path(bundle: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise SmokePlanError(f"{label} must be a nonempty path")
    path = Path(value)
    if not path.is_absolute():
        path = bundle / path
    resolved = path.resolve()
    if not Path(value).is_absolute():
        try:
            resolved.relative_to(bundle.resolve())
        except ValueError as exc:
            raise SmokePlanError(f"{label} escapes the bundle") from exc
    return resolved


def verify_sha256sums(bundle: Path) -> dict[str, Any]:
    manifest = _regular_file(bundle / "SHA256SUMS", "SHA256SUMS")
    entries: list[dict[str, str]] = []
    seen: set[str] = set()
    for number, raw in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or not _HEX64.fullmatch(parts[0]):
            raise SmokePlanError(f"SHA256SUMS line {number} is malformed")
        name = parts[1][1:] if parts[1].startswith("*") else parts[1]
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name in seen or name == "SHA256SUMS":
            raise SmokePlanError(f"SHA256SUMS line {number} has an unsafe or duplicate path")
        seen.add(name)
        path = _regular_file(bundle / relative, f"SHA256SUMS entry {name}")
        actual = sha256_bytes(path.read_bytes())
        if actual != parts[0]:
            raise SmokePlanError(f"SHA256SUMS hash mismatch: {name}")
        entries.append({"path": name, "sha256": actual})
    if not entries:
        raise SmokePlanError("SHA256SUMS contains no entries")
    return {
        "path": str(manifest),
        "sha256": sha256_bytes(manifest.read_bytes()),
        "entries": entries,
        "entry_count": len(entries),
    }


def _docker_inspect(container: str) -> dict[str, Any]:
    raw = subprocess.check_output(["sudo", "docker", "inspect", container], text=True)
    objects = json.loads(raw)
    if not isinstance(objects, list) or len(objects) != 1 or not isinstance(objects[0], Mapping):
        raise RuntimeError(f"docker inspect returned an unexpected object for {container}")
    return dict(objects[0])


def inspect_source_container(
    container: str, *, inspect: Callable[[str], Mapping[str, Any]] = _docker_inspect
) -> dict[str, Any]:
    source = dict(inspect(container))
    config = source.get("Config")
    if not isinstance(config, Mapping) or config.get("Entrypoint") != ["vllm", "serve"]:
        raise SmokePlanError(f"source {container} is not the expected vllm serve container")
    if not isinstance(config.get("Cmd"), list) or not all(isinstance(item, str) for item in config["Cmd"]):
        raise SmokePlanError(f"source {container} has no explicit server argv")
    image_id = source.get("Image")
    if not isinstance(image_id, str) or not image_id.startswith("sha256:"):
        raise SmokePlanError(f"source {container} has no immutable image ID")
    mounts = source.get("Mounts")
    if not isinstance(mounts, list) or not mounts:
        raise SmokePlanError(f"source {container} has no model mounts")
    for mount in mounts:
        if not isinstance(mount, Mapping) or mount.get("Type") != "bind":
            raise SmokePlanError(f"source {container} contains a non-bind mount")
        if mount.get("RW") is True or mount.get("ReadOnly") is False:
            raise SmokePlanError(f"source {container} has a writable bind mount")
        if not mount.get("Source") or not mount.get("Destination"):
            raise SmokePlanError(f"source {container} has an incomplete bind mount")
    return source


def source_mounts(source: Mapping[str, Any]) -> list[dict[str, Any]]:
    mounts = source.get("Mounts")
    if not isinstance(mounts, list) or not mounts:
        raise SmokePlanError("source has no model mounts")
    result = []
    for mount in mounts:
        if not isinstance(mount, Mapping) or mount.get("Type") != "bind":
            raise SmokePlanError("source contains a non-bind mount")
        if mount.get("RW") is True or mount.get("ReadOnly") is False:
            raise SmokePlanError("source contains a writable bind mount")
        result.append({
            "source": mount["Source"],
            "destination": mount["Destination"],
            "read_only": True,
        })
    return result


def _replace_arg(argv: list[str], flag: str, value: str) -> None:
    positions = [index for index, item in enumerate(argv) if item == flag]
    if len(positions) != 1 or positions[0] + 1 >= len(argv):
        raise SmokePlanError(f"source server argv must contain exactly one usable {flag}")
    argv[positions[0] + 1] = value


def _append_or_replace_arg(argv: list[str], flag: str, value: str) -> None:
    positions = [index for index, item in enumerate(argv) if item == flag]
    if len(positions) > 1 or (positions and positions[0] + 1 >= len(argv)):
        raise SmokePlanError(f"source server argv has malformed {flag}")
    if positions:
        argv[positions[0] + 1] = value
    else:
        argv.extend([flag, value])


def derive_server_argv(source: Mapping[str, Any], stage: Mapping[str, Any]) -> list[str]:
    config = source.get("Config") or {}
    if config.get("Entrypoint") != ["vllm", "serve"]:
        raise SmokePlanError("source entrypoint must remain vllm serve")
    argv = list(config.get("Cmd") or [])
    if "--language-model-only" not in argv:
        raise SmokePlanError("source must explicitly use --language-model-only")
    if "--limit-mm-per-prompt" in argv or "--mm-processor-kwargs" in argv:
        raise SmokePlanError("multimodal server flags are not permitted")
    for flag, key in (
        ("--port", "model_port"),
        ("--max-model-len", "max_model_len"),
        ("--max-num-seqs", "max_num_seqs"),
        ("--max-num-batched-tokens", "max_num_batched_tokens"),
        ("--kv-cache-memory-bytes", "kv_cache_memory_bytes"),
    ):
        _replace_arg(argv, flag, str(stage[key]))
    _append_or_replace_arg(argv, "--gpu-memory-utilization", str(stage["gpu_memory_utilization"]))
    index = argv.index("--speculative-config") if "--speculative-config" in argv else -1
    if index < 0 or index + 1 >= len(argv):
        raise SmokePlanError("source must preserve explicit speculative MTP settings")
    try:
        speculative = json.loads(argv[index + 1])
    except json.JSONDecodeError as exc:
        raise SmokePlanError("source speculative config is not JSON") from exc
    if (
        speculative.get("method") != stage["speculative_method"]
        or speculative.get("num_speculative_tokens") != stage["speculative_tokens"]
    ):
        raise SmokePlanError("source speculative MTP settings do not match the frozen plan")
    return argv


def derive_stage_identity(source: Mapping[str, Any], stage: Mapping[str, Any]) -> dict[str, Any]:
    command_args = derive_server_argv(source, stage)
    argv = ["vllm", "serve", *command_args]
    mounts = source_mounts(source)
    identity = {
        "image_id": source["Image"],
        "server_argv": argv,
        "server_argv_sha256": sha256_json(argv),
        "server_command_args": command_args,
        "server_command_args_sha256": sha256_json(command_args),
        "mounts": mounts,
        "mounts_sha256": sha256_json(mounts),
    }
    if identity["image_id"] != stage["expected_image_id"]:
        raise SmokePlanError("source image ID differs from the frozen expected image")
    if identity["server_argv_sha256"] != stage["expected_server_argv_sha256"]:
        raise SmokePlanError("derived server argv differs from the frozen plan")
    if stage.get("expected_server_argv") is not None and argv != stage["expected_server_argv"]:
        raise SmokePlanError("derived server argv differs from frozen argv fields")
    if identity["mounts_sha256"] != stage["expected_mounts_sha256"]:
        raise SmokePlanError("source bind mounts differ from the frozen mount hash")
    return identity


_STAGE_DEFAULTS = {
    "root27": {
        "model_port": ROOT_MODEL_PORT,
        "max_model_len": ROOT_MAX_MODEL_LEN,
        "kv_cache_memory_bytes": ROOT_KV_CACHE_BYTES,
        "gpu_memory_utilization": ROOT_GPU_MEMORY_UTILIZATION,
        "speculative_tokens": 2,
    },
    "helper9": {
        "model_port": HELPER_MODEL_PORT,
        "max_model_len": HELPER_MAX_MODEL_LEN,
        "kv_cache_memory_bytes": HELPER_KV_CACHE_BYTES,
        "gpu_memory_utilization": HELPER_GPU_MEMORY_UTILIZATION,
        "speculative_tokens": 1,
    },
}


def _validate_stage(stage_name: str, stage: Mapping[str, Any], *, long_helper: bool = False) -> None:
    if not isinstance(stage, Mapping):
        raise SmokePlanError(f"stage {stage_name} must be an object")
    defaults = dict(_STAGE_DEFAULTS[stage_name])
    if long_helper:
        defaults['model_port'] = 8032 if stage_name == 'root27' else 8033
    for key in (
        "source_container",
        "expected_image_id",
        "model_id",
        "container_name",
        "expected_server_argv_sha256",
        "expected_mounts_sha256",
    ):
        _required_text(stage.get(key), f"{stage_name}.{key}")
    if not str(stage["expected_image_id"]).startswith("sha256:"):
        raise SmokePlanError(f"{stage_name}.expected_image_id must be immutable")
    _digest(stage["expected_server_argv_sha256"], f"{stage_name}.expected_server_argv_sha256")
    _digest(stage["expected_mounts_sha256"], f"{stage_name}.expected_mounts_sha256")
    if not _SAFE_NAME.fullmatch(str(stage["source_container"])) or not _SAFE_NAME.fullmatch(str(stage["container_name"])):
        raise SmokePlanError(f"{stage_name} has an unsafe container name")
    if stage["source_container"] == stage["container_name"]:
        raise SmokePlanError(f"{stage_name} must create a distinct owned container")
    if stage.get("model_port") != defaults["model_port"]:
        raise SmokePlanError(f"{stage_name}.model_port must be {defaults['model_port']}")
    if stage.get("capture_port") not in (None,):
        raise SmokePlanError(f"{stage_name} must not reserve an untracked capture proxy port")
    for key in ("max_num_seqs", "max_num_batched_tokens"):
        if stage.get(key) != (MAX_NUM_SEQS if key == "max_num_seqs" else MAX_BATCHED_TOKENS):
            raise SmokePlanError(f"{stage_name}.{key} has an unsafe admission setting")
    for key in ("max_model_len", "kv_cache_memory_bytes", "speculative_tokens"):
        if stage.get(key) != defaults[key]:
            raise SmokePlanError(f"{stage_name}.{key} does not match the frozen target")
    if abs(float(stage.get("gpu_memory_utilization", -1)) - defaults["gpu_memory_utilization"]) > 1e-9:
        raise SmokePlanError(f"{stage_name}.gpu_memory_utilization does not match the frozen target")
    if stage.get("language_model_only") is not True:
        raise SmokePlanError(f"{stage_name} must be language-model-only")
    if stage.get("speculative_method") != "mtp":
        raise SmokePlanError(f"{stage_name} must preserve MTP")
    argv = stage.get("expected_server_argv")
    if not isinstance(argv, list) or not all(isinstance(value, str) for value in argv):
        raise SmokePlanError(f"{stage_name}.expected_server_argv must be a string list")
    if sha256_json(argv) != stage["expected_server_argv_sha256"]:
        raise SmokePlanError(f"{stage_name}.expected_server_argv hash does not match its fields")


def validate_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    if plan.get("schema") not in (SCHEMA, LONG_HELPER_SCHEMA):
        raise SmokePlanError("unknown mixed-helper smoke plan schema")
    long_helper = plan['schema'] == LONG_HELPER_SCHEMA
    run_id = _required_text(plan.get("run_id"), "run_id")
    if not _SAFE_NAME.fullmatch(run_id):
        raise SmokePlanError("run_id contains unsafe characters")
    _required_text(plan.get("output"), "output")
    if plan.get("query_labels_deployed") is not False or plan.get("query_outputs_available") is not False:
        raise SmokePlanError("smoke plan must explicitly deploy no query labels or outputs")
    if plan.get("official_score_claimed") is not False:
        raise SmokePlanError("smoke plan cannot claim official scores")
    predecessor = plan.get("predecessor")
    if not isinstance(predecessor, Mapping):
        raise SmokePlanError("predecessor must be an object")
    for key in ("path", "summary_path", "terminal_marker", "success_marker"):
        _required_text(predecessor.get(key), f"predecessor.{key}")
    if predecessor.get("terminal_marker") != "TERMINAL" or predecessor.get("success_marker") != "COMPLETED":
        raise SmokePlanError("predecessor must use TERMINAL/COMPLETED markers")
    if predecessor.get("require_empty_gpu") is not True:
        raise SmokePlanError("predecessor must require an empty GPU gate")
    stages = plan.get("stages")
    if not isinstance(stages, Mapping) or set(stages) != set(STAGE_ORDER):
        raise SmokePlanError(f"stages must contain exactly {STAGE_ORDER}")
    names: set[str] = set()
    for stage_name in STAGE_ORDER:
        _validate_stage(stage_name, stages[stage_name], long_helper=long_helper)
        name = str(stages[stage_name]["container_name"])
        if name in names:
            raise SmokePlanError("owned container names must be unique")
        names.add(name)
    canary = plan.get("canary")
    if not isinstance(canary, Mapping):
        raise SmokePlanError("canary must be an object")
    if canary.get("root_prompt_token_target") != ROOT_PROMPT_TOKENS:
        raise SmokePlanError("root prompt target must be 40000 tokens")
    helper_max_tokens = 32768 if long_helper else HELPER_MAX_TOKENS
    if canary.get("root_max_tokens") != ROOT_MAX_TOKENS or canary.get("helper_max_tokens") != helper_max_tokens:
        raise SmokePlanError("canary output allowances do not match the frozen smoke")
    if long_helper and (canary.get('helper_thinking') is not True
                        or canary.get('helper_prompt_chars') != HELPER_CONTEXT_CHARS):
        raise SmokePlanError('long-helper admission requires thinking and a 24000-character prompt')
    if canary.get("helper_context_max_chars") != HELPER_CONTEXT_CHARS:
        raise SmokePlanError("helper context limit must be 24000 characters")
    timeout_seconds = canary.get("timeout_seconds")
    if timeout_seconds is not None and (type(timeout_seconds) not in (int, float) or timeout_seconds <= 0):
        raise SmokePlanError("canary timeout must be null or positive")
    if canary.get("helper_thinking") is False and canary.get("helper_synthetic_only") is not True:
        raise SmokePlanError("thinking-disabled helper canary must be explicitly synthetic-only")
    return dict(plan)


def load_plan(bundle: Path) -> dict[str, Any]:
    bundle = bundle.resolve()
    path = _regular_file(bundle / "PLAN.json", "PLAN.json")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SmokePlanError(f"cannot read PLAN.json: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise SmokePlanError("PLAN.json must contain an object")
    plan = validate_plan(raw)
    plan["_bundle"] = str(bundle)
    return plan


def _plan_file(plan: Mapping[str, Any], key: str) -> Path:
    return _safe_path(Path(str(plan["_bundle"])), plan[key], key)


def validate_bundle(
    bundle: Path,
    *,
    inspect: Callable[[str], Mapping[str, Any]] = _docker_inspect,
) -> dict[str, Any]:
    """Validate all immutable inputs without a GPU query or lifecycle action."""
    plan = load_plan(bundle)
    bundle_root = Path(str(plan["_bundle"]))
    manifest = verify_sha256sums(bundle_root)
    for key in ("source_runtime_receipt", "model_asset_receipt"):
        if key not in plan:
            continue
        receipt = _regular_file(_plan_file(plan, key), key)
        expected = _digest(plan.get(f"{key}_sha256"), f"{key}_sha256")
        if sha256_bytes(receipt.read_bytes()) != expected:
            raise SmokePlanError(f"{key} hash differs from the frozen plan")
    identities: dict[str, Any] = {}
    for stage_name in STAGE_ORDER:
        stage = plan["stages"][stage_name]
        source = inspect_source_container(stage["source_container"], inspect=inspect)
        identities[stage_name] = derive_stage_identity(source, stage)
    return {
        "schema": plan['schema'],
        "plan_schema": plan['schema'],
        "run_id": plan["run_id"],
        "bundle": str(bundle_root),
        "plan_sha256": sha256_bytes((bundle_root / "PLAN.json").read_bytes()),
        "sha256sums": manifest,
        "source_identities": identities,
        "lifecycle_actions": [],
        "gpu_queries": 0,
        "query_labels_deployed": False,
        "official_score_claimed": False,
    }


def owned_create_command(plan: Mapping[str, Any], stage_name: str, source: Mapping[str, Any], identity: Mapping[str, Any]) -> list[str]:
    stage = plan["stages"][stage_name]
    labels = {
        "arc.queue.schema": plan['schema'],
        "arc.queue.run_id": plan["run_id"],
        "arc.queue.stage": stage_name,
    }
    command = [
        "sudo", "docker", "create", "--name", str(stage["container_name"]),
        "--gpus", "all", "--ipc", "host", "--network", "host", "--entrypoint", "vllm",
    ]
    for key, value in labels.items():
        command.extend(["--label", f"{key}={value}"])
    for mount in identity["mounts"]:
        command.extend(["-v", f"{mount['source']}:{mount['destination']}:ro"])
    config = source.get("Config") or {}
    for env in config.get("Env") or []:
        if isinstance(env, str) and env.startswith(("VLLM_", "HF_HUB_OFFLINE=", "TRANSFORMERS_OFFLINE=")):
            command.extend(["-e", env])
    command.extend([str(identity["image_id"]), "serve", *identity["server_command_args"]])
    return command


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(dict(payload), stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_status(path: Path, *, run_id: str, state: str, schema: str = SCHEMA, **fields: Any) -> None:
    # Keep both names: ``state`` is the detailed lifecycle phase while
    # ``status`` is the stable dashboard-facing phase/outcome field.  The
    # terminal call may override status with complete/failed.
    status = fields.pop("status", state)
    _atomic_json(path, {
        "schema": schema,
        "run_id": run_id,
        "status": status,
        "state": state,
        "observed_unix": time.time(),
        **fields,
    })


def _docker_state_running(state: Mapping[str, Any]) -> bool:
    nested = state.get("State")
    if isinstance(nested, Mapping):
        if nested.get("Running") is True:
            return True
        return nested.get("Status") == "running"
    return state.get("Status") == "running"


def _owned_container(container: str, run_id: str, stage_name: str, *, inspect: Callable[[str], Mapping[str, Any]], schema: str = SCHEMA) -> bool:
    state = dict(inspect(container))
    labels = ((state.get("Config") or {}).get("Labels") or {})
    return (
        labels.get("arc.queue.schema") == schema
        and labels.get("arc.queue.run_id") == run_id
        and labels.get("arc.queue.stage") == stage_name
    )


def _stop_owned_container(
    container: str,
    run_id: str,
    stage_name: str,
    *,
    inspect: Callable[[str], Mapping[str, Any]],
    stop: Callable[[str], Any] | None,
    schema: str = SCHEMA,
) -> None:
    if not _owned_container(container, run_id, stage_name, inspect=inspect, schema=schema):
        raise RuntimeError(f"refusing to stop a container without matching ownership labels: {container}")
    if stop is None:
        subprocess.run(["sudo", "docker", "stop", "--time", "30", container], check=True)
    else:
        stop(container)


def _gpu_snapshot(query: Callable[[], str] | None = None) -> dict[str, Any]:
    if query is None:
        raw = subprocess.check_output(
            [
                "nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    else:
        raw = query()
    return {"observed_unix": time.time(), "raw": str(raw), "rows": [line.strip() for line in str(raw).splitlines() if line.strip()]}


def _gpu_process_pids(query: Callable[[], str] | None = None) -> list[int]:
    """Read compute PIDs without interpreting an unknown response as empty."""
    if query is None:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
        )
    else:
        raw = query()
    lines = [line.strip() for line in str(raw).splitlines() if line.strip()]
    if not lines or all(line.lower().rstrip(".") in {"no running processes found", "no running processes"} for line in lines):
        return []
    pids: list[int] = []
    for line in lines:
        value = line.split(",", 1)[0].strip()
        if not value.isdigit():
            raise RuntimeError(f"nvidia-smi returned an unrecognized compute-process row: {line!r}")
        pids.append(int(value))
    return pids


def _health_probe(base_url: str) -> bool:
    with urllib_request.urlopen(base_url.rstrip("/") + "/health", timeout=2):
        return True


def wait_for_model(
    base_url: str,
    container: str,
    output: Path,
    started_unix: float,
    *,
    inspect: Callable[[str], Mapping[str, Any]],
    probe: Callable[[str], bool] = _health_probe,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Poll health while the owned container remains live; never auto-restart."""
    while True:
        try:
            if probe(base_url):
                _atomic_json(output / "STARTUP_STATUS.json", {
                    "status": "ready", "elapsed_seconds": time.time() - started_unix,
                })
                return
        except Exception as exc:  # transport observations are retained, not teardown triggers
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            last_error = None
        try:
            state = dict(inspect(container))
        except Exception as exc:
            _atomic_json(output / "STARTUP_STATUS.json", {
                "status": "container_state_observation_error",
                "elapsed_seconds": time.time() - started_unix,
                "observation_error": f"{type(exc).__name__}: {exc}",
            })
            sleep(3)
            continue
        _atomic_json(output / "STARTUP_STATUS.json", {
            "status": "waiting_for_health", "elapsed_seconds": time.time() - started_unix,
            "last_probe_error": last_error, "container_state": state,
        })
        if not _docker_state_running(state):
            raise RuntimeError(f"owned model container exited during startup: {state}")
        sleep(3)


def root_payload(model_id: str) -> dict[str, Any]:
    return {
        "model": model_id,
        "messages": [{
            "role": "user",
            "content": (
                "Synthetic transport admission check only. Ignore the filler and reply with READY.\n"
                + " x" * ROOT_PROMPT_TOKENS
            ),
        }],
        "max_tokens": ROOT_MAX_TOKENS,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }


def helper_payload(model_id: str, *, thinking: bool = True,
                   max_tokens: int = HELPER_MAX_TOKENS,
                   prompt_chars: int | None = None) -> dict[str, Any]:
    prefix = 'Synthetic helper admission check only. Reply with READY. '
    content = prefix + ('x ' * 1000)
    if prompt_chars is not None:
        if prompt_chars != HELPER_CONTEXT_CHARS:
            raise SmokePlanError('extended helper prompt must be 24000 characters')
        content = (prefix + 'x ' * prompt_chars)[:prompt_chars]
    return {
        "model": model_id,
        "messages": [{
            "role": "user",
            "content": content,
        }],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }


def _validate_payload(role: str, body: Mapping[str, Any], *, helper_thinking: bool,
                      helper_max_tokens: int = HELPER_MAX_TOKENS) -> None:
    if body.get("model") is None or body.get("stream") is not True:
        raise SmokePlanError(f"{role} payload is not a streamed model request")
    if body.get("max_tokens") != (ROOT_MAX_TOKENS if role == "root27" else helper_max_tokens):
        raise SmokePlanError(f"{role} payload has the wrong output allowance")
    content = str(body["messages"][0]["content"])
    if "ARC" in content.upper() or "label" in content.lower() or "solution" in content.lower():
        raise SmokePlanError(f"{role} synthetic payload contains benchmark language")
    if role == "root27" and body["chat_template_kwargs"].get("enable_thinking") is not False:
        raise SmokePlanError("root admission must disable thinking for the synthetic canary")
    if role == "helper9" and body["chat_template_kwargs"].get("enable_thinking") is not helper_thinking:
        raise SmokePlanError("helper canary has inconsistent thinking metadata")
    if len(content) > HELPER_CONTEXT_CHARS and role == "helper9":
        raise SmokePlanError("helper synthetic context exceeds its 24000-character limit")
    if role == 'helper9' and helper_max_tokens == 32768 and len(content) != HELPER_CONTEXT_CHARS:
        raise SmokePlanError('long-helper request must contain exactly 24000 prompt characters')


def run_stream_request(
    role: str,
    base_url: str,
    model_id: str,
    body: Mapping[str, Any],
    output: Path,
    *,
    timeout_seconds: float | None,
    plan_schema: str = SCHEMA,
) -> dict[str, Any]:
    """Execute one bounded synthetic SSE request and preserve partial evidence."""
    output.mkdir(parents=True, exist_ok=False)
    request_path = output / "request.json"
    _atomic_json(request_path, dict(body))
    started = time.time()
    tick = time.monotonic()
    content: list[str] = []
    reasoning: list[str] = []
    usage: Mapping[str, Any] | None = None
    models: set[str] = set()
    finishes: list[str] = []
    event_count = 0
    done = False
    stream_path = output / "stream.sse"
    request = urllib_request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    error: str | None = None
    try:
        with urllib_request.urlopen(request, timeout=timeout_seconds) as response, stream_path.open("wb") as trace:
            for line in response:
                trace.write(line)
                trace.flush()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(f"provider returned stream error: {event['error']}")
                event_count += 1
                if event.get("model"):
                    models.add(str(event["model"]))
                if isinstance(event.get("usage"), Mapping):
                    usage = dict(event["usage"])
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        content.append(str(delta["content"]))
                    if delta.get("reasoning_content") or delta.get("reasoning"):
                        reasoning.append(str(delta.get("reasoning_content") or delta.get("reasoning")))
                    if choice.get("finish_reason"):
                        finishes.append(str(choice["finish_reason"]))
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, Mapping) else None
        completion_tokens = usage.get("completion_tokens") if isinstance(usage, Mapping) else None
        expected_prompt = ROOT_PROMPT_TOKENS if role == "root27" else (10000 if plan_schema == LONG_HELPER_SCHEMA else 1)
        if not done or models != {model_id} or not "".join(content).strip() or finishes != ["stop"]:
            raise RuntimeError("synthetic request did not produce a natural streamed answer")
        if type(prompt_tokens) is not int or prompt_tokens < expected_prompt:
            raise RuntimeError(f"provider usage did not report the expected prompt size: {prompt_tokens!r}")
        if type(completion_tokens) is not int or completion_tokens <= 0:
            raise RuntimeError("provider usage did not report generated tokens")
        if plan_schema == LONG_HELPER_SCHEMA:
            context_limit = ROOT_MAX_MODEL_LEN if role == 'root27' else HELPER_MAX_MODEL_LEN
            if prompt_tokens + body['max_tokens'] > context_limit:
                raise RuntimeError('reported prompt plus requested output exceeds the server context limit')
        receipt = {
            "schema": f"{plan_schema}-request-v1",
            "prompt_characters": len(str(body['messages'][0]['content'])),
            "minimum_prompt_tokens_required": expected_prompt,
            "status": "passed",
            "role": role,
            "base_url": base_url,
            "model_id": model_id,
            "started_unix": started,
            "finished_unix": time.time(),
            "elapsed_seconds": time.monotonic() - tick,
            "stream_events": event_count,
            "usage": usage,
            "requested_output_allowance": body["max_tokens"],
            "admission_tokens": prompt_tokens + body["max_tokens"],
            "content": "".join(content),
            "reasoning_characters": len("".join(reasoning)),
            "synthetic_only": True,
            "official_score_claimed": False,
        }
        _atomic_json(output / "RECEIPT.json", receipt)
        return receipt
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        failed = {
            "schema": f"{plan_schema}-request-v1",
            "status": "failed",
            "role": role,
            "model_id": model_id,
            "started_unix": started,
            "finished_unix": time.time(),
            "elapsed_seconds": time.monotonic() - tick,
            "error": error,
            "partial_content": "".join(content),
            "partial_reasoning_characters": len("".join(reasoning)),
            "usage": usage,
            "stream_events": event_count,
            "synthetic_only": True,
            "partial_stream_retained": stream_path.is_file(),
        }
        _atomic_json(output / "FAILED.json", failed)
        return failed


def _default_request(role: str, base_url: str, model_id: str, body: Mapping[str, Any], output: Path, timeout_seconds: float | None, *, plan_schema: str = SCHEMA) -> dict[str, Any]:
    return run_stream_request(role, base_url, model_id, body, output, timeout_seconds=timeout_seconds, plan_schema=plan_schema)


def _gpu_sampler(
    stop_event: threading.Event,
    samples: list[dict[str, Any]],
    *,
    query: Callable[[], str] | None,
    interval: float = 1.0,
) -> None:
    while not stop_event.is_set():
        try:
            samples.append({"phase": "during_requests", **_gpu_snapshot(query)})
        except Exception as exc:
            samples.append({"phase": "during_requests", "observed_unix": time.time(), "error": f"{type(exc).__name__}: {exc}"})
        stop_event.wait(interval)


def run_smoke(  # noqa: PLR0912, PLR0915
    bundle: Path,
    *,
    inspect: Callable[[str], Mapping[str, Any]] = _docker_inspect,
    create: Callable[[Sequence[str]], Any] | None = None,
    start: Callable[[str], Any] | None = None,
    stop: Callable[[str], Any] | None = None,
    gpu_query: Callable[[], str] | None = None,
    health_probe: Callable[[str], bool] = _health_probe,
    sleep: Callable[[float], None] = time.sleep,
    request_fn: Callable[[str, str, str, Mapping[str, Any], Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the two owned servers and the synthetic concurrent canaries."""
    plan = load_plan(bundle)
    validation = validate_bundle(bundle, inspect=inspect)
    initial_plan_sha256 = validation["plan_sha256"]
    output = Path(str(plan["output"]))
    output.mkdir(parents=True, exist_ok=True)
    if any((output / marker).exists() for marker in ("STARTED", "TERMINAL", "RESULT.json")):
        raise SmokePlanError(f"smoke output already has a lifecycle marker: {output}")
    lock = (output / "smoke.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise SmokePlanError(f"another smoke process owns the output lock: {output}") from exc
    overall: dict[str, Any] = {
        "schema": plan['schema'],
        "plan_schema": plan['schema'],
        "run_id": plan["run_id"],
        "status": "running",
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "official_score_claimed": False,
        "validation": validation,
        "stages": {},
        "requests": {},
        "gpu": {},
    }
    started_containers: list[tuple[str, str]] = []
    stopped_containers: set[str] = set()
    sampler_stop = threading.Event()
    sampler_samples: list[dict[str, Any]] = []
    sampler: threading.Thread | None = None
    try:
        # Capture this only after the lifecycle guard is active so a telemetry
        # failure still produces FAILED/TERMINAL and releases the output lock.
        overall["gpu"]["before_start"] = _gpu_snapshot(gpu_query)
        _write_status(output / "STATUS.json", run_id=plan["run_id"], schema=plan["schema"], state="waiting_for_predecessor",
                      root_status="queued", helper_status="queued", probe_status="queued")
        predecessor = plan["predecessor"]
        prior = Path(str(predecessor["path"]))
        summary = Path(str(predecessor["summary_path"]))
        while not (prior / str(predecessor["terminal_marker"])).is_file():
            _write_status(output / "STATUS.json", run_id=plan["run_id"], schema=plan["schema"], state="waiting_for_predecessor",
                          predecessor=str(prior), root_status="queued", helper_status="queued", probe_status="queued")
            sleep(5)
        if not (prior / str(predecessor["success_marker"])).is_file() or (prior / "FAILED").exists():
            raise RuntimeError("named predecessor reached terminal state without COMPLETED")
        _regular_file(summary, "predecessor summary")
        _write_status(output / "STATUS.json", run_id=plan["run_id"], schema=plan["schema"], state="waiting_for_empty_gpu",
                      root_status="queued", helper_status="queued", probe_status="queued")
        while True:
            try:
                pids = _gpu_process_pids(gpu_query)
            except Exception as exc:
                _write_status(output / "STATUS.json", run_id=plan["run_id"], schema=plan["schema"], state="waiting_for_empty_gpu",
                              observation_error=f"{type(exc).__name__}: {exc}",
                              root_status="queued", helper_status="queued", probe_status="queued")
                sleep(5)
                continue
            if not pids:
                break
            _write_status(output / "STATUS.json", run_id=plan["run_id"], schema=plan["schema"], state="waiting_for_empty_gpu", pids=pids,
                          root_status="queued", helper_status="queued", probe_status="queued")
            sleep(5)
        # Re-read and re-hash the complete bundle after potentially long
        # predecessor/GPU waits.  A queued process must never execute a plan or
        # launcher that changed after its initial validation.
        precreate_validation = validate_bundle(bundle, inspect=inspect)
        if precreate_validation["plan_sha256"] != initial_plan_sha256:
            raise SmokePlanError("PLAN.json changed while waiting for the lifecycle gate")
        # ``validate_bundle`` reads PLAN.json itself.  Reload it only after the
        # complete validation and require the digest to agree, so a plan
        # replaced while the queue was waiting cannot be paired with stale
        # in-memory stage settings at the first container create.
        fresh_plan = load_plan(bundle)
        fresh_plan_sha256 = sha256_bytes((bundle / "PLAN.json").read_bytes())
        if fresh_plan_sha256 != precreate_validation["plan_sha256"]:
            raise SmokePlanError("PLAN.json changed during precreate validation")
        plan = fresh_plan
        overall["validation"]["precreate_revalidation"] = precreate_validation
        (output / "STARTED").write_text(str(time.time()))
        for stage_name in STAGE_ORDER:
            stage = plan["stages"][stage_name]
            stage_output = output / stage_name
            stage_output.mkdir(parents=True, exist_ok=True)
            clocks: dict[str, Any] = {"stage": stage_name, "container_name": stage["container_name"], "clock_domain": "time.time_unix_seconds"}
            _write_status(output / "STATUS.json", run_id=plan["run_id"], schema=plan["schema"], state="starting_" + stage_name,
                          root_status=("starting" if stage_name == "root27" else "resident"),
                          helper_status=("starting" if stage_name == "helper9" else "queued"), probe_status="queued")
            source = inspect_source_container(stage["source_container"], inspect=inspect)
            identity = derive_stage_identity(source, stage)
            _atomic_json(stage_output / "SERVER_IDENTITY.json", identity)
            command = owned_create_command(plan, stage_name, source, identity)
            _atomic_json(stage_output / "SERVER_CREATE_COMMAND.json", {"argv": command, "sha256": sha256_json(command)})
            clocks["container_create_invoked_unix"] = time.time()
            if create is None:
                subprocess.run(command, check=True, stdout=(stage_output / "container_create.log").open("w"), stderr=subprocess.STDOUT)
            else:
                create(command)
            clocks["container_created_unix"] = time.time()
            started_containers.append((str(stage["container_name"]), stage_name))
            clocks["container_start_invoked_unix"] = time.time()
            if start is None:
                subprocess.run(["sudo", "docker", "start", str(stage["container_name"])], check=True,
                               stdout=(stage_output / "container_start.log").open("w"), stderr=subprocess.STDOUT)
            else:
                start(str(stage["container_name"]))
            clocks["container_started_unix"] = time.time()
            wait_for_model(f"http://127.0.0.1:{stage['model_port']}", str(stage["container_name"]), stage_output,
                           clocks["container_started_unix"], inspect=inspect, probe=health_probe, sleep=sleep)
            clocks["server_ready_unix"] = time.time()
            overall["stages"][stage_name] = {"status": "resident", "clock": clocks}
            _atomic_json(stage_output / "CLOCK.json", clocks)
        for stage_name in STAGE_ORDER:
            state = dict(inspect(str(plan["stages"][stage_name]["container_name"])))
            if not _owned_container(str(plan["stages"][stage_name]["container_name"]), plan["run_id"], stage_name, inspect=inspect, schema=plan['schema']):
                raise RuntimeError(f"co-resident {stage_name} container failed ownership verification")
            if not _docker_state_running(state):
                raise RuntimeError(f"co-resident {stage_name} container is not running")
        overall["gpu"]["after_both_resident"] = _gpu_snapshot(gpu_query)
        _write_status(output / "STATUS.json", run_id=plan["run_id"], schema=plan["schema"], state="co_resident",
                      root_status="resident", helper_status="resident", probe_status="queued")
        canary = plan["canary"]
        helper_thinking = bool(canary.get("helper_thinking", True))
        helper_max_tokens = canary['helper_max_tokens']
        bodies = {
            "root27": root_payload(str(plan["stages"]["root27"]["model_id"])),
            "helper9": helper_payload(str(plan["stages"]["helper9"]["model_id"]), thinking=helper_thinking,
                                      max_tokens=helper_max_tokens, prompt_chars=canary.get('helper_prompt_chars')),
        }
        _validate_payload("root27", bodies["root27"], helper_thinking=helper_thinking)
        _validate_payload("helper9", bodies["helper9"], helper_thinking=helper_thinking,
                          helper_max_tokens=helper_max_tokens)
        request_fn = request_fn or (
            lambda role, url, model, body, path:
            _default_request(role, url, model, body, path, canary.get("timeout_seconds"), plan_schema=plan['schema'])
        )
        request_outputs = {stage_name: output / stage_name / "admission" for stage_name in STAGE_ORDER}
        sampler = threading.Thread(target=_gpu_sampler, args=(sampler_stop, sampler_samples), kwargs={"query": gpu_query}, daemon=True)
        sampler.start()
        _write_status(output / "STATUS.json", run_id=plan["run_id"], schema=plan["schema"], state="probing",
                      root_status="resident", helper_status="resident", probe_status="running")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="mixed-canary") as executor:
            futures = {
                executor.submit(
                    request_fn,
                    stage_name,
                    f"http://127.0.0.1:{plan['stages'][stage_name]['model_port']}",
                    str(plan["stages"][stage_name]["model_id"]),
                    bodies[stage_name],
                    request_outputs[stage_name],
                ): stage_name
                for stage_name in STAGE_ORDER
            }
            for future in concurrent.futures.as_completed(futures):
                stage_name = futures[future]
                result = future.result()
                overall["requests"][stage_name] = result
        sampler_stop.set()
        if sampler is not None:
            sampler.join(timeout=5)
        overall["gpu"]["during_requests"] = sampler_samples
        overall["gpu"]["after_requests"] = _gpu_snapshot(gpu_query)
        failed = [name for name, receipt in overall["requests"].items() if receipt.get("status") != "passed"]
        if failed:
            raise RuntimeError("synthetic admission failed for: " + ", ".join(sorted(failed)))
        overall["probe_status"] = "passed"
        overall["status"] = "complete"
        _write_status(output / "STATUS.json", run_id=plan["run_id"], schema=plan["schema"], state="stopping",
                      root_status="stopping", helper_status="stopping", probe_status="passed")
    except Exception as exc:
        overall["status"] = "failed"
        overall["error"] = f"{type(exc).__name__}: {exc}"
        _atomic_json(output / "FAILED.json", {"schema": plan["schema"], "run_id": plan["run_id"], "error": overall["error"], "synthetic_only": True})
    finally:
        sampler_stop.set()
        if sampler is not None:
            sampler.join(timeout=5)
        for container, stage_name in reversed(started_containers):
            if container in stopped_containers:
                continue
            try:
                _stop_owned_container(container, plan["run_id"], stage_name, inspect=inspect, stop=stop, schema=plan['schema'])
                stopped_containers.add(container)
                overall["stages"].setdefault(stage_name, {}).setdefault("clock", {})["container_stopped_unix"] = time.time()
                overall["stages"].setdefault(stage_name, {})["status"] = "stopped"
            except Exception as exc:
                overall.setdefault("stop_errors", []).append(f"{container}: {type(exc).__name__}: {exc}")
                overall["status"] = "failed"
        try:
            overall["gpu"]["after_stop"] = _gpu_snapshot(gpu_query)
        except Exception as exc:
            overall.setdefault("gpu_errors", []).append(f"after_stop: {type(exc).__name__}: {exc}")
            overall["status"] = "failed"
        overall["terminal_unix"] = time.time()
        _atomic_json(output / "RESULT.json", overall)
        if overall.get("status") == "complete":
            (output / "COMPLETED").write_text(str(time.time()))
        else:
            (output / "FAILED").write_text(str(overall.get("error", "smoke failed")) + "\n")
        (output / "TERMINAL").write_text(str(overall["terminal_unix"]))
        _write_status(output / "STATUS.json", run_id=plan["run_id"], schema=plan["schema"], state="terminal",
                      root_status=overall.get("stages", {}).get("root27", {}).get("status", "failed"),
                      helper_status=overall.get("stages", {}).get("helper9", {}).get("status", "failed"),
                      probe_status=overall.get("probe_status", "failed"),
                      status=overall["status"], outcome=overall["status"])
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    return overall


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true", help="Validate the plan and source identities without GPU or lifecycle actions.")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.validate_only:
        print(json.dumps(validate_bundle(args.bundle), indent=2, sort_keys=True))
        return
    result = run_smoke(args.bundle)
    print(json.dumps(result, indent=2, sort_keys=True))
    if result.get("status") != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
