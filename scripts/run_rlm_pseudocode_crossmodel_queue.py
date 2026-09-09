#!/usr/bin/env python3
"""Queue a label-safe 27B teacher -> 27B/9B coder comparison.

This controller is deliberately a lifecycle wrapper, not an evaluator.  It
waits for a named successful predecessor, waits for an actually empty GPU,
derives each new vLLM container from a pinned read-only source container, and
runs the teacher and coder stages in order.  The two coder stages consume the
same immutable teacher handoff.  No query labels or official scores are
accepted by this process.

The PLAN.json contract is intentionally explicit because this file may be
detached on a remote host.  A stage must name its source container, immutable
image ID, model and capture ports, owned container name, and expected server
argv digest.  The controller verifies those values before creating anything.
It never stops a container unless the container's ownership labels match the
current run and stage.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any


try:
    from run_rlm_vision_pair import predecessor_succeeded, wait_for_model
except ModuleNotFoundError:  # Package imports from the repository test suite.
    from scripts.run_rlm_vision_pair import predecessor_succeeded, wait_for_model


SCHEMA = "opencode-rlm-pseudocode-crossmodel-queue-v1"
STAGE_ORDER = ("teacher27", "coder27", "coder9")
MODEL_PORT = 8006
CAPTURE_PORT = 8007
CONCURRENCY = 15
MAX_NUM_SEQS = 15
MAX_BATCHED_TOKENS = 32768
KV_CACHE_BYTES = 40 * 1024**3
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class QueuePlanError(ValueError):
    """Raised before a lifecycle mutation when PLAN.json is unsafe."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json(value))


def verify_sha256sums(bundle: Path) -> dict[str, Any]:
    """Verify every entry in the bundle's immutable SHA256SUMS manifest.

    The queue is often copied to a remote host before it is started.  Hashing
    only the four launcher scripts leaves the plan, panel, and runtime files
    mutable.  Use a strict, local-only parser instead of ``sha256sum -c`` so
    a manifest cannot make the validator read an absolute path or escape the
    bundle through ``..``.
    """

    manifest = _regular_file(bundle / "SHA256SUMS", "SHA256SUMS")
    entries: list[dict[str, str]] = []
    seen: set[str] = set()
    for line_number, raw_line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or not _HEX64.fullmatch(parts[0]):
            raise QueuePlanError(f"SHA256SUMS line {line_number} is malformed")
        relative_name = parts[1]
        if relative_name.startswith("*"):
            relative_name = relative_name[1:]
        relative = Path(relative_name)
        if relative.is_absolute() or ".." in relative.parts or not relative_name:
            raise QueuePlanError(f"SHA256SUMS line {line_number} escapes the bundle")
        if relative_name == "SHA256SUMS":
            raise QueuePlanError("SHA256SUMS cannot contain a self-hash entry")
        if relative_name in seen:
            raise QueuePlanError(f"SHA256SUMS contains a duplicate entry: {relative_name}")
        seen.add(relative_name)
        raw_path = bundle / relative
        _regular_file(raw_path, f"SHA256SUMS entry {relative_name}")
        path = raw_path.resolve()
        try:
            path.relative_to(bundle.resolve())
        except ValueError as exc:
            raise QueuePlanError(f"SHA256SUMS entry escapes the bundle: {relative_name}") from exc
        _regular_file(path, f"SHA256SUMS entry {relative_name}")
        actual = sha256_bytes(path.read_bytes())
        if actual != parts[0]:
            raise QueuePlanError(f"SHA256SUMS hash mismatch: {relative_name}")
        entries.append({"path": relative_name, "sha256": actual})
    if not entries:
        raise QueuePlanError("SHA256SUMS contains no file entries")
    return {
        "path": str(manifest),
        "sha256": sha256_bytes(manifest.read_bytes()),
        "entries": entries,
        "entry_count": len(entries),
    }


def _regular_file(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise QueuePlanError(f"{label} must be a regular file: {path}")
    return path


def _safe_path(bundle: Path, value: str, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise QueuePlanError(f"{label} must be a nonempty path")
    path = Path(value)
    if not path.is_absolute():
        path = bundle / path
    return path.resolve()


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise QueuePlanError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _positive_port(value: Any, label: str) -> int:
    if type(value) is not int or not 1 <= value <= 65535:
        raise QueuePlanError(f"{label} must be a valid TCP port")
    return value


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise QueuePlanError(f"{label} must be nonempty text")
    return value


def _validate_stage(stage_name: str, stage: Mapping[str, Any]) -> None:  # noqa: PLR0912
    if not isinstance(stage, Mapping):
        raise QueuePlanError(f"stage {stage_name} must be an object")
    for key in (
        "source_container",
        "expected_image_id",
        "model_id",
        "container_name",
        "expected_server_argv_sha256",
    ):
        _required_text(stage.get(key), f"{stage_name}.{key}")
    if not str(stage["expected_image_id"]).startswith("sha256:"):
        raise QueuePlanError(f"{stage_name}.expected_image_id must be an immutable image ID")
    _digest(stage["expected_server_argv_sha256"], f"{stage_name}.expected_server_argv_sha256")
    container = str(stage["container_name"])
    source = str(stage["source_container"])
    if not _SAFE_NAME.fullmatch(container) or not _SAFE_NAME.fullmatch(source):
        raise QueuePlanError(f"{stage_name} container names contain unsafe characters")
    if container == source:
        raise QueuePlanError(f"{stage_name} must create a new container, not mutate its source")
    if _positive_port(stage.get("model_port"), f"{stage_name}.model_port") != MODEL_PORT:
        raise QueuePlanError(f"{stage_name}.model_port must reserve {MODEL_PORT}")
    if _positive_port(stage.get("capture_port"), f"{stage_name}.capture_port") != CAPTURE_PORT:
        raise QueuePlanError(f"{stage_name}.capture_port must reserve {CAPTURE_PORT}")
    if stage.get("max_num_seqs") != MAX_NUM_SEQS:
        raise QueuePlanError(f"{stage_name}.max_num_seqs must be {MAX_NUM_SEQS}")
    if stage.get("max_num_batched_tokens") != MAX_BATCHED_TOKENS:
        raise QueuePlanError(f"{stage_name}.max_num_batched_tokens must be {MAX_BATCHED_TOKENS}")
    if stage.get("kv_cache_memory_bytes") != KV_CACHE_BYTES:
        raise QueuePlanError(f"{stage_name}.kv_cache_memory_bytes must be {KV_CACHE_BYTES}")
    if stage.get("language_model_only") is not True:
        raise QueuePlanError(f"{stage_name} must be language-model-only")
    if stage.get("speculative_method") != "mtp":
        raise QueuePlanError(f"{stage_name} must preserve MTP speculative decoding")
    if stage.get("speculative_tokens") not in (1, 2):
        raise QueuePlanError(f"{stage_name}.speculative_tokens must be 1 or 2")
    max_len = stage.get("max_model_len")
    expected_len = 262144 if stage_name in ("teacher27", "coder27") else 131072
    if max_len != expected_len:
        raise QueuePlanError(f"{stage_name}.max_model_len must be {expected_len}")
    argv = stage.get("expected_server_argv")
    if argv is not None:
        if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
            raise QueuePlanError(f"{stage_name}.expected_server_argv must be a string list")
        if sha256_json(argv) != stage["expected_server_argv_sha256"]:
            raise QueuePlanError(f"{stage_name}.expected_server_argv hash does not match its fields")


def validate_plan(plan: Mapping[str, Any]) -> dict[str, Any]:  # noqa: PLR0912
    """Validate the immutable queue contract without inspecting model data."""

    if plan.get("schema") != SCHEMA:
        raise QueuePlanError("unknown crossmodel queue plan schema")
    run_id = _required_text(plan.get("run_id"), "run_id")
    if not _SAFE_NAME.fullmatch(run_id):
        raise QueuePlanError("run_id contains unsafe characters")
    output = plan.get("output", plan.get("remote_output"))
    _required_text(output, "output")
    if plan.get("concurrency") != CONCURRENCY:
        raise QueuePlanError(f"concurrency must be {CONCURRENCY}")
    if plan.get("query_labels_deployed") not in (None, False):
        raise QueuePlanError("queue plans cannot deploy query labels")
    if plan.get("query_outputs_available") not in (None, False):
        raise QueuePlanError("queue plans cannot accept query outputs")
    if plan.get("official_score_claimed") not in (None, False):
        raise QueuePlanError("queue plans cannot claim official scores")
    if plan.get("capture_proxy_stream_mode") not in (None, "read1"):
        raise QueuePlanError("capture proxy must use the read1 streaming path")
    teacher_mode = plan.get("teacher_mode", "rlm")
    if teacher_mode not in {"rlm", "single_call"}:
        raise QueuePlanError("unknown teacher_mode")
    if teacher_mode == "single_call":
        if plan.get("recovery_cohort") is not None:
            raise QueuePlanError("single-call teacher cannot reuse a recovered handoff")
        if plan.get("output_limit") != 32768 or plan.get("context_size") != 65536:
            raise QueuePlanError("single-call teacher requires the frozen context/output limits")
    predecessor = plan.get("predecessor")
    if not isinstance(predecessor, Mapping):
        raise QueuePlanError("predecessor must name a path and completion markers")
    for key in ("path", "summary_path", "terminal_marker", "success_marker"):
        _required_text(predecessor.get(key), f"predecessor.{key}")
    if predecessor["success_marker"] != "COMPLETED":
        raise QueuePlanError("predecessor success marker must be COMPLETED")
    if predecessor["terminal_marker"] != "TERMINAL":
        raise QueuePlanError("predecessor terminal marker must be TERMINAL")
    stages = plan.get("stages")
    if not isinstance(stages, Mapping) or set(stages) != set(STAGE_ORDER):
        raise QueuePlanError(f"stages must contain exactly {STAGE_ORDER}")
    names = set()
    for stage_name in STAGE_ORDER:
        _validate_stage(stage_name, stages[stage_name])
        name = stages[stage_name]["container_name"]
        if name in names:
            raise QueuePlanError("owned container names must be unique")
        names.add(name)
    scripts = plan.get("scripts")
    if not isinstance(scripts, Mapping):
        raise QueuePlanError("scripts must name teacher, coder, proxy, and admission tools")
    for key in ("teacher_panel", "coder_arm", "capture_proxy", "admission_smoke"):
        _required_text(scripts.get(key), f"scripts.{key}")
    for key in ("python", "opencode", "runtime", "challenges"):
        _required_text(plan.get(key), key)
    normalized = dict(plan)
    if "output" not in normalized:
        normalized["output"] = normalized["remote_output"]
    return normalized


def load_plan(bundle: Path) -> dict[str, Any]:
    bundle = bundle.resolve()
    plan_path = _regular_file(bundle / "PLAN.json", "PLAN.json")
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise QueuePlanError(f"cannot read PLAN.json: {exc}") from exc
    if not isinstance(plan, Mapping):
        raise QueuePlanError("PLAN.json must contain an object")
    plan = validate_plan(plan)
    plan["_bundle"] = str(bundle)
    return plan


def plan_path(plan: Mapping[str, Any], key: str) -> Path:
    return _safe_path(Path(str(plan["_bundle"])), str(plan[key]), key)


def stage_path(plan: Mapping[str, Any], stage_name: str) -> Path:
    root = Path(str(plan["output"]))
    return root / stage_name


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(dict(payload), sort_keys=True, indent=2) + "\n").encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        try:
            directory = os.open(path.parent, os.O_RDONLY)
        except OSError:
            pass
        else:
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _status(path: Path, *, run_id: str, stage: str | None, state: str, **fields: Any) -> None:
    payload = {
        "schema": SCHEMA,
        "run_id": run_id,
        "stage": stage,
        "state": state,
        "observed_unix": time.time(),
        **fields,
    }
    _atomic_json(path, payload)


def _predecessor_terminal_published(plan: Mapping[str, Any]) -> bool:
    """Return whether the declared predecessor published a real terminal marker.

    This distinction matters while the queue is still in its pre-start wait:
    an interrupted observation (or a transient filesystem/SSH failure) must
    not be converted into a terminal failure while the predecessor is still
    live.  The plan contract uses a plain, non-symlinked marker here.
    """

    predecessor = plan["predecessor"]
    marker = Path(str(predecessor["path"])) / str(predecessor["terminal_marker"])
    return marker.is_file() and not marker.is_symlink()


def _publish_prestart_failure(
    output: Path,
    plan: Mapping[str, Any],
    overall: dict[str, Any],
    *,
    phase: str,
    error: BaseException,
) -> None:
    """Close a queue that failed before it could publish ``STARTED``.

    The normal stage loop already has this lifecycle in its ``except`` /
    ``finally`` block.  Predecessor and initial-GPU waits run before that
    block, so without this helper a real pre-start failure leaves successors
    waiting forever for ``TERMINAL``.
    """

    error_text = f"{type(error).__name__}: {error}"
    terminal_unix = time.time()
    overall.update(
        {
            "status": "failed",
            "error": error_text,
            "failure_phase": phase,
            "pre_start_failure": True,
            "terminal_unix": terminal_unix,
            "stages": {},
        }
    )
    (output / "FAILED").write_text(error_text + "\n", encoding="utf-8")
    _atomic_json(output / "RESULT.json", overall)
    (output / "TERMINAL").write_text(str(terminal_unix), encoding="utf-8")
    _status(
        output / "queue_status.json",
        run_id=str(plan["run_id"]),
        stage=None,
        state="terminal",
        outcome="failed",
        error=error_text,
        failure_phase=phase,
        pre_start_failure=True,
        result=overall,
    )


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
        raise QueuePlanError(f"source {container} is not the expected vllm serve container")
    if not isinstance(config.get("Cmd"), list) or not all(isinstance(item, str) for item in config["Cmd"]):
        raise QueuePlanError(f"source {container} has no explicit argv")
    image_id = source.get("Image")
    if not isinstance(image_id, str) or not image_id.startswith("sha256:"):
        raise QueuePlanError(f"source {container} has no immutable image ID")
    mounts = source.get("Mounts")
    if not isinstance(mounts, list) or not mounts:
        raise QueuePlanError(f"source {container} has no model mounts")
    for mount in mounts:
        if not isinstance(mount, Mapping) or mount.get("Type") != "bind":
            raise QueuePlanError(f"source {container} contains a non-bind mount")
        if mount.get("RW") is True or mount.get("ReadOnly") is False:
            raise QueuePlanError(f"source {container} has a writable bind mount")
        if not mount.get("Source") or not mount.get("Destination"):
            raise QueuePlanError(f"source {container} has an incomplete bind mount")
    return source


def _replace_arg(argv: list[str], flag: str, value: str) -> None:
    positions = [index for index, item in enumerate(argv) if item == flag]
    if len(positions) != 1:
        raise QueuePlanError(f"source server argv must contain exactly one {flag}")
    index = positions[0]
    if index + 1 >= len(argv):
        raise QueuePlanError(f"source server argv has no value for {flag}")
    argv[index + 1] = value


def derive_server_argv(source: Mapping[str, Any], stage: Mapping[str, Any]) -> list[str]:
    """Derive a stage argv while preserving source model/runtime flags."""

    config = source.get("Config")
    if not isinstance(config, Mapping) or config.get("Entrypoint") != ["vllm", "serve"]:
        raise QueuePlanError("source entrypoint must remain vllm serve")
    argv = list(config.get("Cmd") or [])
    if "--language-model-only" not in argv:
        raise QueuePlanError("source server must explicitly use --language-model-only")
    if "--limit-mm-per-prompt" in argv or "--mm-processor-kwargs" in argv:
        raise QueuePlanError("multimodal server flags are not permitted in this language-only queue")
    _replace_arg(argv, "--port", str(stage["model_port"]))
    _replace_arg(argv, "--max-model-len", str(stage["max_model_len"]))
    _replace_arg(argv, "--max-num-seqs", str(stage["max_num_seqs"]))
    _replace_arg(argv, "--max-num-batched-tokens", str(stage["max_num_batched_tokens"]))
    _replace_arg(argv, "--kv-cache-memory-bytes", str(stage["kv_cache_memory_bytes"]))
    speculative_index = argv.index("--speculative-config") if "--speculative-config" in argv else -1
    if speculative_index < 0 or speculative_index + 1 >= len(argv):
        raise QueuePlanError("source server must preserve explicit speculative MTP settings")
    try:
        speculative = json.loads(argv[speculative_index + 1])
    except json.JSONDecodeError as exc:
        raise QueuePlanError("source speculative config is not JSON") from exc
    if (
        speculative.get("method") != stage["speculative_method"]
        or speculative.get("num_speculative_tokens") != stage["speculative_tokens"]
    ):
        raise QueuePlanError("source speculative MTP settings do not match the plan")
    return argv


def source_mounts(source: Mapping[str, Any]) -> list[dict[str, Any]]:
    mounts = source.get("Mounts")
    if not isinstance(mounts, list) or not mounts:
        raise QueuePlanError("source has no model mounts")
    mounts = []
    for mount in source["Mounts"]:
        if not isinstance(mount, Mapping) or mount.get("Type") != "bind":
            raise QueuePlanError("source contains a non-bind mount")
        if mount.get("RW") is True or mount.get("ReadOnly") is False:
            raise QueuePlanError("source has a writable bind mount")
        if not mount.get("Source") or not mount.get("Destination"):
            raise QueuePlanError("source has an incomplete bind mount")
        mounts.append(
            {
                "source": mount["Source"],
                "destination": mount["Destination"],
                "read_only": True,
            }
        )
    return mounts


def derive_stage_identity(source: Mapping[str, Any], stage: Mapping[str, Any]) -> dict[str, Any]:
    command_args = derive_server_argv(source, stage)
    argv = ["vllm", "serve", *command_args]
    identity = {
        "image_id": source["Image"],
        "server_argv": argv,
        "server_argv_sha256": sha256_json(argv),
        "server_command_args": command_args,
        "server_command_args_sha256": sha256_json(command_args),
        "mounts": source_mounts(source),
        "mounts_sha256": sha256_json(source_mounts(source)),
    }
    if identity["image_id"] != stage["expected_image_id"]:
        raise QueuePlanError("source image ID differs from the frozen expected image")
    if identity["server_argv_sha256"] != stage["expected_server_argv_sha256"]:
        raise QueuePlanError("derived server argv differs from the frozen expected argv hash")
    expected_argv = stage.get("expected_server_argv")
    if expected_argv is not None and argv != expected_argv:
        raise QueuePlanError("derived server argv differs from frozen argv fields")
    expected_mounts = stage.get("expected_mounts_sha256")
    if expected_mounts is not None and identity["mounts_sha256"] != expected_mounts:
        raise QueuePlanError("source bind mounts differ from frozen mount hash")
    return identity


def owned_create_command(
    plan: Mapping[str, Any], stage_name: str, source: Mapping[str, Any], identity: Mapping[str, Any]
) -> list[str]:
    stage = plan["stages"][stage_name]
    labels = {
        "arc.queue.schema": SCHEMA,
        "arc.queue.run_id": plan["run_id"],
        "arc.queue.stage": stage_name,
    }
    command = [
        "sudo",
        "docker",
        "create",
        "--name",
        stage["container_name"],
        "--gpus",
        "all",
        "--ipc",
        "host",
        "--network",
        "host",
        # The source image's Entrypoint is checked, but pinning it here keeps
        # the command unambiguous if the image tag/default changes later.
        "--entrypoint",
        "vllm",
    ]
    for key, value in labels.items():
        command.extend(["--label", f"{key}={value}"])
    for mount in identity["mounts"]:
        command.extend(["-v", f"{mount['source']}:{mount['destination']}:ro"])
    config = source.get("Config") or {}
    for environment in config.get("Env") or []:
        if isinstance(environment, str) and environment.startswith(
            ("VLLM_", "HF_HUB_OFFLINE=", "TRANSFORMERS_OFFLINE=")
        ):
            command.extend(["-e", environment])
    command.extend([identity["image_id"], "serve", *identity["server_command_args"]])
    return command


def _script_path(plan: Mapping[str, Any], key: str) -> Path:
    return _safe_path(Path(str(plan["_bundle"])), str(plan["scripts"][key]), f"scripts.{key}")


def validate_bundle(
    bundle: Path,
    *,
    inspect: Callable[[str], Mapping[str, Any]] = _docker_inspect,
) -> dict[str, Any]:
    """Validate paths and source-container identities without lifecycle actions."""

    plan = load_plan(bundle)
    recovery = None
    if plan.get("recovery_cohort") is not None:
        try:
            from validate_rlm_recovered_handoff import validate_recovery
        except ModuleNotFoundError:
            from scripts.validate_rlm_recovered_handoff import validate_recovery
        recovery = validate_recovery(plan)
    bundle_root = Path(str(plan["_bundle"]))
    manifest = verify_sha256sums(bundle_root)
    path_keys = ("runtime", "challenges", "opencode")
    for key in path_keys:
        path = plan_path(plan, key)
        if not path.exists():
            raise QueuePlanError(f"{key} path does not exist: {path}")
    for key in ("source_runtime_receipt", "model_asset_receipt"):
        if key not in plan:
            continue
        receipt = _regular_file(plan_path(plan, key), key)
        expected = _digest(plan.get(f"{key}_sha256"), f"{key}_sha256")
        actual = sha256_bytes(receipt.read_bytes())
        if actual != expected:
            raise QueuePlanError(f"{key} hash differs from the frozen plan")
    for key in ("teacher_panel", "coder_arm", "capture_proxy", "admission_smoke"):
        script = _regular_file(_script_path(plan, key), f"scripts.{key}")
        expected_script_hash = (plan.get("script_sha256") or {}).get(key)
        if expected_script_hash is not None and sha256_bytes(script.read_bytes()) != _digest(
            expected_script_hash, f"script_sha256.{key}"
        ):
            raise QueuePlanError(f"scripts.{key} hash differs from the frozen plan")
    challenge_digest = plan.get("challenge_sha256")
    if challenge_digest is not None:
        _digest(challenge_digest, "challenge_sha256")
        if sha256_bytes(plan_path(plan, "challenges").read_bytes()) != challenge_digest:
            raise QueuePlanError("challenge panel hash differs from the frozen plan")
    fallback_value = plan.get("fallback_script")
    if fallback_value is not None:
        fallback = _regular_file(plan_path(plan, "fallback_script"), "fallback_script")
        fallback_digest = plan.get("fallback_script_sha256")
        if fallback_digest is not None and sha256_bytes(fallback.read_bytes()) != _digest(
            fallback_digest, "fallback_script_sha256"
        ):
            raise QueuePlanError("fallback runner hash differs from the frozen plan")
    identities: dict[str, Any] = {}
    for stage_name in STAGE_ORDER:
        stage = plan["stages"][stage_name]
        source = inspect_source_container(stage["source_container"], inspect=inspect)
        identities[stage_name] = derive_stage_identity(source, stage)
    return {
        "schema": SCHEMA,
        "run_id": plan["run_id"],
        "bundle": str(bundle_root),
        "plan_sha256": sha256_bytes((bundle_root / "PLAN.json").read_bytes()),
        "sha256sums": manifest,
        "source_identities": identities,
        "recovery_cohort": recovery,
        "lifecycle_actions": [],
        "query_labels_deployed": False,
        "official_score_claimed": False,
    }


def _common_stage_command(plan: Mapping[str, Any], stage_name: str, base_url: str, output: Path) -> list[str]:
    stage = plan["stages"][stage_name]
    common = [
        str(plan["python"]),
        "-u",
        str(_script_path(plan, "teacher_panel" if stage_name == "teacher27" else "coder_arm")),
        "--runtime",
        str(plan_path(plan, "runtime")),
        "--challenges",
        str(plan_path(plan, "challenges")),
        "--output",
        str(output),
        "--base-url",
        base_url,
        "--model-id",
        str(stage["model_id"]),
        "--opencode-bin",
        str(plan_path(plan, "opencode")),
        "--bwrap-bin",
        str(plan_path(plan, "bwrap")) if plan.get("bwrap") else "/usr/bin/bwrap",
        "--sandbox-network-mode",
        str(plan.get("sandbox_network_mode", "isolated")),
        "--seed",
        str(plan.get("seed", 20260909)),
        "--variant",
        str(plan.get("variant", "xhigh")),
        "--context-size",
        str(plan.get("context_size", 65536)),
        "--output-limit",
        str(plan.get("output_limit", 32768)),
        "--concurrency",
        str(CONCURRENCY),
    ]
    return common


def teacher_command(plan: Mapping[str, Any], base_url: str, output: Path) -> list[str]:
    if plan.get("teacher_mode", "rlm") == "single_call":
        stage = plan["stages"]["teacher27"]
        return [
            str(plan["python"]), "-u", str(_script_path(plan, "teacher_panel")),
            "--challenges", str(plan_path(plan, "challenges")),
            "--output", str(output), "--base-url", base_url,
            "--model-id", str(stage["model_id"]),
            "--model-family", str(stage.get("model_family", stage["model_id"])),
            "--seed", str(plan.get("seed", 20260910)), "--concurrency", str(CONCURRENCY),
            "--context-size", str(plan["context_size"]),
            "--output-limit", str(plan["output_limit"]),
        ]
    command = _common_stage_command(plan, "teacher27", base_url, output)
    stage = plan["stages"]["teacher27"]
    command[command.index("--model-id") + 2 : command.index("--model-id") + 2] = [
        "--model-family",
        str(stage.get("model_family", stage["model_id"])),
    ]
    command.extend(["--board-encoding", str(plan.get("board_encoding", "digits"))])
    return command


def coder_command(plan: Mapping[str, Any], stage_name: str, base_url: str, output: Path, handoff: Path) -> list[str]:
    """Build the stable coder-arm CLI, including all frozen input bindings.

    The coder adapter intentionally has a different CLI from the teacher
    panel.  In particular, it receives the panel and handoff hashes, an
    empty NVARC baseline, and its own scratch root.  Keeping those arguments
    here makes a queued stage reproducible and prevents accidentally invoking
    the teacher's ``--runtime``/``--variant`` interface on the coder wrapper.
    """

    stage = plan["stages"][stage_name]
    bundle = Path(str(plan["_bundle"]))
    challenge_path = plan_path(plan, "challenges")
    handoff = handoff.resolve()
    baseline_key = "nvarc_submission" if plan.get("nvarc_submission") is not None else "empty_baseline"
    baseline_value = plan.get(baseline_key)
    if baseline_value is None:
        baseline_value = "empty_baseline.json"
    baseline = _safe_path(bundle, str(baseline_value), baseline_key)
    fallback_value = plan.get("fallback_script", "scripts/run_nvarc_opencode_fallback.py")
    fallback = _safe_path(bundle, str(fallback_value), "fallback_script")
    panel_sha256 = sha256_bytes(challenge_path.read_bytes())
    handoff_sha256 = sha256_bytes(handoff.read_bytes())
    arm_name = str(stage.get("coder_arm", stage_name))
    command = [
        str(plan["python"]),
        "-u",
        str(_script_path(plan, "coder_arm")),
        "--challenges",
        str(challenge_path),
        "--pseudocode-handoff",
        str(handoff),
        "--panel-sha256",
        panel_sha256,
        "--handoff-sha256",
        handoff_sha256,
        "--nvarc-submission",
        str(baseline),
        "--output",
        str(output),
        "--scratch-root",
        str(output.parent / "scratch"),
        "--base-url",
        base_url,
        "--model-id",
        str(stage["model_id"]),
        "--arm-name",
        arm_name,
        "--fallback-script",
        str(fallback),
        "--python-executable",
        str(plan["python"]),
        "--opencode-bin",
        str(plan_path(plan, "opencode")),
        "--bwrap-bin",
        str(plan_path(plan, "bwrap")) if plan.get("bwrap") else "/usr/bin/bwrap",
        "--board-encoding",
        str(plan.get("board_encoding", "digits")),
        "--seed",
        str(plan.get("seed", 20260909)),
        "--concurrency",
        str(CONCURRENCY),
        "--context-size",
        str(plan.get("context_size", 65536)),
        "--output-limit",
        str(plan.get("output_limit", 32768)),
        "--opencode-variant",
        str(plan.get("variant", "xhigh")),
        "--sandbox-network-mode",
        str(plan.get("sandbox_network_mode", "isolated")),
        "--opencode-sandbox",
    ]
    repo_root = plan.get("repo_root")
    if repo_root:
        command.extend(["--repo-root", str(repo_root)])
    return command


def _gpu_pids(*, query: Callable[[], str] | None = None) -> list[int]:
    if query is None:

        def query() -> str:
            return subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
            )

    raw = query()
    pids: list[int] = []
    for line in raw.splitlines():
        value = line.strip().split(",", 1)[0].strip()
        if value.lower() in {"no running processes found", "no running processes"}:
            continue
        if value:
            if not value.isdigit():
                raise RuntimeError(f"nvidia-smi returned an invalid compute PID: {value!r}")
            pids.append(int(value))
    return pids


def wait_for_empty_gpu(
    output: Path,
    run_id: str,
    *,
    query: Callable[[], str] | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> list[int]:
    """Wait without killing or classifying another owner's process as failure."""

    while True:
        try:
            pids = _gpu_pids(query=query)
        except Exception as exc:
            _status(
                output / "queue_status.json",
                run_id=run_id,
                stage=None,
                state="gpu_observation_error",
                error=f"{type(exc).__name__}: {exc}",
            )
            sleep(5)
            continue
        if not pids:
            _status(
                output / "queue_status.json",
                run_id=run_id,
                stage=None,
                state="gpu_empty",
                pids=[],
                observed_unix=clock(),
            )
            return []
        _status(
            output / "queue_status.json",
            run_id=run_id,
            stage=None,
            state="waiting_for_gpu",
            pids=pids,
            observed_unix=clock(),
        )
        sleep(5)


def _wait_predecessor(plan: Mapping[str, Any], output: Path, sleep: Callable[[float], None] = time.sleep) -> Path:
    predecessor = plan["predecessor"]
    prior = Path(str(predecessor["path"]))
    summary = Path(str(predecessor["summary_path"]))
    while not (prior / predecessor["terminal_marker"]).is_file():
        _status(
            output / "queue_status.json",
            run_id=plan["run_id"],
            stage=None,
            state="waiting_for_predecessor",
            predecessor=str(prior),
        )
        sleep(5)
    if not predecessor_succeeded(prior, predecessor["success_marker"]):
        _status(
            output / "queue_status.json",
            run_id=plan["run_id"],
            stage=None,
            state="blocked_predecessor",
            predecessor=str(prior),
        )
        raise RuntimeError("named predecessor reached terminal state without COMPLETED")
    _regular_file(summary, "predecessor summary")
    return prior


def _owned_container(
    container: str, run_id: str, stage_name: str, *, inspect: Callable[[str], Mapping[str, Any]]
) -> bool:
    state = dict(inspect(container))
    config = state.get("Config") or {}
    labels = config.get("Labels") or {}
    return (
        labels.get("arc.queue.schema") == SCHEMA
        and labels.get("arc.queue.run_id") == run_id
        and labels.get("arc.queue.stage") == stage_name
    )


def _stop_owned_container(
    container: str,
    run_id: str,
    stage_name: str,
    *,
    inspect: Callable[[str], Mapping[str, Any]] = _docker_inspect,
    stop: Callable[[str], Any] | None = None,
) -> None:
    if not _owned_container(container, run_id, stage_name, inspect=inspect):
        raise RuntimeError(f"refusing to stop container without matching ownership labels: {container}")
    if stop is None:
        subprocess.run(["sudo", "docker", "stop", "--time", "30", container], check=True)
    else:
        stop(container)


def _proxy_command(plan: Mapping[str, Any], stage_name: str, output: Path) -> list[str]:
    stage = plan["stages"][stage_name]
    return [
        str(plan["python"]),
        "-u",
        str(_script_path(plan, "capture_proxy")),
        "--listen-host",
        "127.0.0.1",
        "--listen-port",
        str(stage["capture_port"]),
        "--upstream-host",
        "127.0.0.1",
        "--upstream-port",
        str(stage["model_port"]),
        "--capture-root",
        str(output / "http_capture"),
    ]


def _admission_command(plan: Mapping[str, Any], stage_name: str, base_url: str, output: Path) -> list[str]:
    stage = plan["stages"][stage_name]
    return [
        str(plan["python"]),
        "-u",
        str(_script_path(plan, "admission_smoke")),
        "--base-url",
        base_url,
        "--model-id",
        str(stage["model_id"]),
        "--output",
        str(output / "admission"),
    ]


def _read_handoff(plan: Mapping[str, Any], teacher_output: Path) -> tuple[Path, str]:
    handoff = _regular_file(teacher_output / "handoff.json", "teacher handoff")
    raw = handoff.read_bytes()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise QueuePlanError(f"teacher handoff is not valid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise QueuePlanError("teacher handoff must be an object")
    for key in ("query_labels_deployed", "query_outputs_available"):
        if payload.get(key) is not False:
            raise QueuePlanError(f"teacher handoff is not label-safe: {key}")
    if payload.get("schema") != "opencode-rlm-pseudocode-handoff-v1":
        raise QueuePlanError("teacher output is not the expected pseudocode handoff")
    return handoff, sha256_bytes(raw)


def _run_process(command: Sequence[str], *, log: Path, env: Mapping[str, str] | None = None) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(list(command), stdout=stream, stderr=subprocess.STDOUT, env=env, check=False)
    return int(completed.returncode)


def _wait_proxy_ready(
    log: Path, process: subprocess.Popen[Any], *, sleep: Callable[[float], None] = time.sleep
) -> None:
    for _ in range(60):
        if process.poll() is not None:
            raise RuntimeError("capture proxy exited before readiness")
        if log.is_file() and "capture_proxy_ready" in log.read_text(encoding="utf-8", errors="replace"):
            return
        sleep(1)
    raise RuntimeError("capture proxy did not become ready")


def _terminate_process(process: subprocess.Popen[Any]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def _stage_env(plan: Mapping[str, Any]) -> dict[str, str]:
    env = dict(os.environ)
    python = Path(str(plan["python"]))
    env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", "")
    env["ARC_OPENCODE_SAMPLING_SEED"] = str(plan.get("seed", 20260909))
    return env


def run_queue(  # noqa: PLR0912, PLR0915
    bundle: Path,
    *,
    inspect: Callable[[str], Mapping[str, Any]] = _docker_inspect,
    create: Callable[[Sequence[str]], Any] | None = None,
    start: Callable[[str], Any] | None = None,
    stop: Callable[[str], Any] | None = None,
    gpu_query: Callable[[], str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run the three stages; tests inject lifecycle calls and never dispatch."""

    plan = load_plan(bundle)
    validation = validate_bundle(bundle, inspect=inspect)
    output = Path(str(plan["output"]))
    output.mkdir(parents=True, exist_ok=True)
    if (output / "STARTED").exists() or (output / "TERMINAL").exists() or (output / "RESULT.json").exists():
        raise QueuePlanError(f"queue output already has a lifecycle marker: {output}")
    lock = (output / "queue.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise QueuePlanError(f"another queue process owns the output lock: {output}") from exc
    _status(output / "queue_status.json", run_id=plan["run_id"], stage=None, state="queued")
    overall: dict[str, Any] = {
        "schema": SCHEMA,
        "run_id": plan["run_id"],
        "status": "queued",
        "validation": validation,
        "stages": {},
    }
    prestart_phase = "predecessor"
    try:
        _wait_predecessor(plan, output, sleep=sleep)
        prestart_phase = "initial_gpu_wait"
        wait_for_empty_gpu(output, plan["run_id"], query=gpu_query, sleep=sleep)
    except Exception as exc:
        # A polling/observation interruption while the predecessor has no
        # terminal marker is not a run failure.  Leave the queue nonterminal
        # so a supervisor can retry it without misleading successors.
        if prestart_phase == "predecessor" and not _predecessor_terminal_published(plan):
            raise
        _publish_prestart_failure(
            output,
            plan,
            overall,
            phase=prestart_phase,
            error=exc,
        )
        raise
    (output / "STARTED").write_text(str(time.time()), encoding="utf-8")
    overall["status"] = "running"
    recovery = validation.get("recovery_cohort")
    handoff: Path | None = Path(recovery["handoff"]) if recovery else None
    handoff_sha256: str | None = recovery["handoff_sha256"] if recovery else None
    stage_order = ("coder27", "coder9") if recovery else STAGE_ORDER
    if recovery:
        overall["recovery_cohort"] = recovery
        _atomic_json(output / "HANDOFF_FROZEN.json", recovery)
    try:
        for stage_name in stage_order:
            stage = plan["stages"][stage_name]
            stage_output = stage_path(plan, stage_name)
            stage_output.mkdir(parents=True, exist_ok=True)
            _status(stage_output / "STATUS.json", run_id=plan["run_id"], stage=stage_name, state="waiting_for_gpu")
            wait_for_empty_gpu(stage_output, plan["run_id"], query=gpu_query, sleep=sleep)
            container = str(stage["container_name"])
            proxy: subprocess.Popen[Any] | None = None
            container_created = False
            clocks: dict[str, Any] = {
                "stage": stage_name,
                "queued_unix": time.time(),
                "container_name": container,
                "clock_domain": "time.time_unix_seconds",
            }
            source = inspect_source_container(stage["source_container"], inspect=inspect)
            identity = derive_stage_identity(source, stage)
            _atomic_json(stage_output / "SERVER_IDENTITY.json", identity)
            create_command = owned_create_command(plan, stage_name, source, identity)
            _atomic_json(
                stage_output / "SERVER_CREATE_COMMAND.json",
                {"argv": create_command, "sha256": sha256_json(create_command)},
            )
            try:
                clocks["container_create_invoked_unix"] = time.time()
                if create is None:
                    subprocess.run(
                        create_command,
                        check=True,
                        stdout=(stage_output / "container_create.log").open("w"),
                        stderr=subprocess.STDOUT,
                    )
                else:
                    create(create_command)
                container_created = True
                clocks["container_created_unix"] = time.time()
                # Record this before invoking docker start so startup timing
                # includes dispatch overhead and any CLI-side delay.
                clocks["container_start_invoked_unix"] = time.time()
                if start is None:
                    subprocess.run(
                        ["sudo", "docker", "start", container],
                        check=True,
                        stdout=(stage_output / "container_start.log").open("w"),
                        stderr=subprocess.STDOUT,
                    )
                else:
                    start(container)
                clocks["container_started_unix"] = time.time()
                _status(
                    stage_output / "STATUS.json",
                    run_id=plan["run_id"],
                    stage=stage_name,
                    state="waiting_for_model",
                    clocks=clocks,
                )
                base_model = f"http://127.0.0.1:{stage['model_port']}"
                wait_for_model(base_model, container, stage_output, clocks["container_started_unix"])
                clocks["server_ready_unix"] = time.time()
                proxy_command = _proxy_command(plan, stage_name, stage_output)
                _atomic_json(
                    stage_output / "PROXY_COMMAND.json",
                    {
                        "argv": proxy_command,
                        "sha256": sha256_json(proxy_command),
                        "stream_read_mode": "read1",
                    },
                )
                proxy_log = stage_output / "proxy.log"
                proxy = subprocess.Popen(
                    proxy_command, stdout=proxy_log.open("w"), stderr=subprocess.STDOUT, env=_stage_env(plan)
                )
                _wait_proxy_ready(proxy_log, proxy, sleep=sleep)
                clocks["proxy_ready_unix"] = time.time()
                _status(
                    stage_output / "STATUS.json",
                    run_id=plan["run_id"],
                    stage=stage_name,
                    state="admission_preflight",
                    clocks=clocks,
                )
                admission_command = _admission_command(
                    plan, stage_name, f"http://127.0.0.1:{stage['capture_port']}", stage_output
                )
                _atomic_json(
                    stage_output / "ADMISSION_COMMAND.json",
                    {"argv": admission_command, "sha256": sha256_json(admission_command)},
                )
                admission_exit = _run_process(
                    admission_command, log=stage_output / "admission.log", env=_stage_env(plan)
                )
                clocks["admission_finished_unix"] = time.time()
                if admission_exit != 0:
                    raise RuntimeError(f"label-free model admission preflight failed with exit {admission_exit}")
                if stage_name == "teacher27":
                    command = teacher_command(
                        plan, f"http://127.0.0.1:{stage['capture_port']}", stage_output / "output"
                    )
                else:
                    if handoff is None or handoff_sha256 is None:
                        raise RuntimeError("coder stage started without frozen teacher handoff")
                    actual_handoff_sha256 = sha256_bytes(handoff.read_bytes())
                    if actual_handoff_sha256 != handoff_sha256:
                        raise RuntimeError("teacher handoff changed after freeze")
                    command = coder_command(
                        plan, stage_name, f"http://127.0.0.1:{stage['capture_port']}", stage_output / "output", handoff
                    )
                _atomic_json(
                    stage_output / "STAGE_COMMAND.json",
                    {
                        "argv": command,
                        "sha256": sha256_json(command),
                        "query_labels_deployed": False,
                        "official_score_claimed": False,
                    },
                )
                clocks["generation_started_unix"] = time.time()
                _status(
                    stage_output / "STATUS.json",
                    run_id=plan["run_id"],
                    stage=stage_name,
                    state="running",
                    clocks=clocks,
                )
                exit_code = _run_process(command, log=stage_output / "generation.log", env=_stage_env(plan))
                clocks["generation_finished_unix"] = time.time()
                if exit_code != 0:
                    raise RuntimeError(f"{stage_name} launcher failed with exit {exit_code}")
                if stage_name == "teacher27":
                    handoff, handoff_sha256 = _read_handoff(plan, stage_output / "output")
                    _atomic_json(
                        output / "HANDOFF_FROZEN.json",
                        {
                            "path": str(handoff),
                            "sha256": handoff_sha256,
                            "frozen_unix": time.time(),
                            "query_labels_deployed": False,
                            "query_outputs_available": False,
                        },
                    )
                else:
                    if handoff is None or sha256_bytes(handoff.read_bytes()) != handoff_sha256:
                        raise RuntimeError("coder completed against a changed handoff")
                clocks["completed_unix"] = time.time()
                _atomic_json(stage_output / "CLOCK.json", clocks)
                _status(
                    stage_output / "STATUS.json",
                    run_id=plan["run_id"],
                    stage=stage_name,
                    state="completed",
                    outcome="complete",
                    clocks=clocks,
                )
                overall["stages"][stage_name] = {
                    "status": "complete",
                    "clock": clocks,
                    "handoff_sha256": handoff_sha256,
                }
            except Exception as exc:
                clocks["error_unix"] = time.time()
                clocks["error"] = f"{type(exc).__name__}: {exc}"
                _atomic_json(stage_output / "CLOCK.json", clocks)
                _status(
                    stage_output / "STATUS.json",
                    run_id=plan["run_id"],
                    stage=stage_name,
                    state="failed",
                    error=clocks["error"],
                    clocks=clocks,
                )
                overall["stages"][stage_name] = {"status": "failed", "clock": clocks}
                raise
            finally:
                if proxy is not None:
                    _terminate_process(proxy)
                if container_created:
                    _stop_owned_container(container, plan["run_id"], stage_name, inspect=inspect, stop=stop)
                clocks["terminal_unix"] = time.time()
                _atomic_json(stage_output / "CLOCK.json", clocks)
                _status(
                    stage_output / "STATUS.json",
                    run_id=plan["run_id"],
                    stage=stage_name,
                    state="terminal",
                    outcome="failed" if "error" in clocks else "complete",
                    **({"error": clocks["error"]} if "error" in clocks else {}),
                    clocks=clocks,
                )
        overall["status"] = "complete"
        (output / "COMPLETED").write_text(str(time.time()))
        return overall
    except Exception as exc:
        overall["status"] = "failed"
        overall["error"] = f"{type(exc).__name__}: {exc}"
        (output / "FAILED").write_text(overall["error"] + "\n")
        raise
    finally:
        overall["terminal_unix"] = time.time()
        _atomic_json(output / "RESULT.json", overall)
        (output / "TERMINAL").write_text(str(overall["terminal_unix"]))
        _status(
            output / "queue_status.json",
            run_id=plan["run_id"],
            stage=None,
            state="terminal",
            outcome=overall.get("status"),
            **({"error": overall["error"]} if overall.get("error") else {}),
            result=overall,
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate PLAN.json, runtime files, and source identities without creating or starting containers.",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.validate_only:
        print(json.dumps(validate_bundle(args.bundle), indent=2, sort_keys=True))
        return
    result = run_queue(args.bundle)
    print(json.dumps(result, indent=2, sort_keys=True))
    if result.get("status") != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
