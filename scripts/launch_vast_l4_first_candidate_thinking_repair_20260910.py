#!/usr/bin/env python3
"""Bounded retained-instance launcher for the frozen first-candidate arm.

The adapter preserves the frozen public bundle and fallback argv, changing
only L4 runtime paths and sandbox transport. The default is a read-only
plan; --execute is required for provider or SSH actions. One absolute clock
covers setup, generation, archive, and exact-ID/label stop. The named
retained instance is stopped and never destroyed.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request


API_ROOT = "https://console.vast.ai/api/v0"
TARGET_INSTANCE_ID = 50192591
TARGET_LABEL = "arc-l4-deadline-debug-20260907"
FROZEN_RUN_ID = "opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910"
ADAPTER_RUN_ID = "opencode_rlm27_first_candidate_thinking_repair_l4_vast_20260910"
DEFAULT_BUNDLE = Path("/media/jcole75/8T/arc2026-runs") / (
    FROZEN_RUN_ID + "_prepared/bundle"
)
DEFAULT_ARCHIVE = Path("/media/jcole75/8T/arc2026-runs") / ADAPTER_RUN_ID
DEFAULT_REMOTE_BASE = "/workspace/arc2026-runs/" + ADAPTER_RUN_ID
DEFAULT_BUDGET_RECEIPT = Path("eval_out/opencode_vast_budget_guard_20260910.json")
DEFAULT_ENV_FILE = Path(".env")
DEFAULT_SSH_KEY = Path.home() / ".ssh/vast_ai_ed25519"
L4_RUNTIME_COMMAND_RECEIPT = Path(
    "/media/jcole75/8T/arc2026-runs/vast_l4_vllm_v3_20260907/COMMAND.json"
)
L4_RUNTIME_SOURCE_DOC = Path(
    "/home/jcole75/arc2026/docs/experiments/"
    "opencode_l4_solver3_budgeted_launch_plan_20260909.md"
)

MAX_LIFECYCLE_SECONDS = 3600.0
DEFAULT_LIFECYCLE_SECONDS = 3600.0
DEFAULT_ARCHIVE_RESERVE_SECONDS = 300.0
STOPPED_STATES = frozenset({"stopped", "exited", "offline"})
SYNC_EXCLUDES = ("*.part", ".cache/", "node_modules/", "__pycache__/")
EVIDENCE_MANIFEST = "ARCHIVE_EVIDENCE_SHA256SUMS"

L4_MODEL = "/workspace/models/Qwen3.8-27B-NVFP4"
L4_VLLM = "/workspace/vllm-env/bin/vllm"
L4_PYTHON = "/usr/bin/python3"
L4_OPENCODE = "/workspace/arc-runtime/opencode"
L4_BWRAP = "/workspace/arc-runtime/bwrap"
L4_PROOT = "/workspace/arc-runtime/proot-v5.3.0-x86_64-static"
L4_MODEL_ID = "qwen38-nvfp4"
L4_MODEL_PORT = 8042
L4_CAPTURE_PORT = 8043
EXPECTED_GPU_NAME = "L4"
EXPECTED_GPU_COUNT = 4


class AdapterError(RuntimeError):
    pass


def now() -> float:
    return time.time()


def iso(value: float | None = None) -> str:
    return datetime.fromtimestamp(value if value is not None else now(), timezone.utc).isoformat()


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any, *, overwrite: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and path.exists():
        raise AdapterError("refusing to overwrite " + str(path))
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        prefix="." + path.name + ".", suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AdapterError("invalid JSON at " + str(path) + ": " + str(exc)) from exc


def load_env(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def finite(value: Any, name: str, *, positive: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise AdapterError(name + " is not numeric") from exc
    if not math.isfinite(result) or (positive and result <= 0):
        raise AdapterError(name + " must be finite" + (" and positive" if positive else ""))
    return result


def redact(value: Any) -> Any:
    secret_words = ("token", "secret", "password", "api_key", "apikey", "authorization")
    if isinstance(value, dict):
        return {
            str(key): (
                "<redacted>"
                if any(word in str(key).lower() for word in secret_words)
                else redact(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    output: str
    timed_out: bool = False


def command(
    argv: list[str], *, timeout: float, input_text: str | None = None,
    cwd: Path | None = None,
) -> CommandResult:
    try:
        result = subprocess.run(
            argv, input=input_text, cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            timeout=max(0.1, timeout), check=False,
        )
        return CommandResult(result.returncode, result.stdout[-12000:])
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout if isinstance(exc.stdout, str) else ""
        return CommandResult(124, output[-12000:], True)
    except OSError as exc:
        return CommandResult(127, type(exc).__name__ + ": " + str(exc))


@dataclass(frozen=True)
class FrozenBundle:
    path: Path
    plan: dict[str, Any]
    argv: list[str]
    manifest_sha256: str
    plan_sha256: str
    argv_sha256: str
    challenge_sha256: str
    baseline_sha256: str


def validate_bundle(bundle: Path, *, expected_run_id: str = FROZEN_RUN_ID) -> FrozenBundle:
    bundle = bundle.expanduser().resolve()
    if not bundle.is_dir() or bundle.is_symlink():
        raise AdapterError("bundle is not a regular directory: " + str(bundle))
    required = (
        "PLAN.json", "COMMANDS.json", "SHA256SUMS", "challenges.json",
        "empty_baseline.json", "scripts/run_nvarc_opencode_fallback.py",
        "scripts/capture_openai_http_traffic.py",
    )
    for relative in required:
        path = bundle / relative
        if not path.is_file() or path.is_symlink():
            raise AdapterError("missing regular frozen file: " + str(path))
    checked = command(
        ["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, timeout=120
    )
    if checked.returncode != 0 or checked.timed_out:
        raise AdapterError("frozen SHA256SUMS failed: " + checked.output.strip())
    plan = read_json(bundle / "PLAN.json")
    commands = read_json(bundle / "COMMANDS.json")
    if not isinstance(plan, dict) or not isinstance(commands, dict):
        raise AdapterError("PLAN.json and COMMANDS.json must be objects")
    if plan.get("run_id") != expected_run_id:
        raise AdapterError("unexpected frozen run_id: " + repr(plan.get("run_id")))
    argv = commands.get("actual_argv") or commands.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        raise AdapterError("COMMANDS.json has no argv list")
    argv = list(argv)
    required_flags = (
        "--single-code-only", "--prompt-only-test-inputs",
        "--rlm-training-context", "--no-task-timeout",
        "--solver-tool-first", "--max-unmodified-solver-steps",
        "--no-write-rescue-timeout", "--no-write-rescue-disable-thinking",
    )
    missing = [flag for flag in required_flags if flag not in argv]
    if missing:
        raise AdapterError("frozen argv lacks " + repr(missing))
    if "--terminal-artifact-recovery" in argv:
        raise AdapterError("terminal-artifact-recovery is forbidden for this arm")
    if plan.get("query_labels_deployed") is True or plan.get("official_score_claimed") is True:
        raise AdapterError("frozen plan claims query labels or an official score")
    if plan.get("teacher_stage") is True:
        raise AdapterError("teacher stage is forbidden for this arm")
    challenge_sha = sha256_file(bundle / "challenges.json")
    expected_challenge = plan.get("challenge_sha256") or plan.get("public_panel_sha256")
    if expected_challenge and challenge_sha != expected_challenge:
        raise AdapterError("challenge SHA-256 differs from PLAN.json")
    return FrozenBundle(
        path=bundle, plan=plan, argv=argv,
        manifest_sha256=sha256_file(bundle / "SHA256SUMS"),
        plan_sha256=sha256_file(bundle / "PLAN.json"),
        argv_sha256=hashlib.sha256(canonical(argv)).hexdigest(),
        challenge_sha256=challenge_sha,
        baseline_sha256=sha256_file(bundle / "empty_baseline.json"),
    )


def replace_prefix(value: str, old: str, new: str) -> str:
    if value == old:
        return new
    if value.startswith(old + "/"):
        return new + value[len(old):]
    return value


def l4_server_command(
    *, vllm: str = L4_VLLM, model: str = L4_MODEL,
    model_id: str = L4_MODEL_ID, port: int = L4_MODEL_PORT,
    max_num_seqs: int = 15,
) -> list[str]:
    return [
        vllm, "serve", model,
        "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", model_id, "--quantization", "compressed-tensors",
        "--tensor-parallel-size", "4", "--distributed-executor-backend", "mp",
        "--disable-custom-all-reduce", "--reasoning-parser", "qwen3",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
        "--max-model-len", "262144", "--max-num-seqs", str(max_num_seqs),
        "--max-num-batched-tokens", "8192", "--kv-cache-memory-bytes", "8589934592",
        "--enable-prefix-caching", "--speculative-config",
        '{"method":"mtp","num_speculative_tokens":2}', "--no-enable-log-requests",
    ]


def validate_saved_l4_runtime_sources() -> dict[str, Any]:
    """Require the saved v3 command and launch plan before any long start."""
    if not L4_RUNTIME_COMMAND_RECEIPT.is_file() or L4_RUNTIME_COMMAND_RECEIPT.is_symlink():
        raise AdapterError("saved v3 L4 command receipt is missing")
    if not L4_RUNTIME_SOURCE_DOC.is_file() or L4_RUNTIME_SOURCE_DOC.is_symlink():
        raise AdapterError("saved L4 runtime plan is missing")
    saved = read_json(L4_RUNTIME_COMMAND_RECEIPT)
    if isinstance(saved, dict):
        saved = saved.get("argv") or saved.get("command")
    if not isinstance(saved, list) or not all(isinstance(item, str) for item in saved):
        raise AdapterError("saved v3 L4 command receipt has no argv")
    # The saved v3 receipt is historical runtime evidence (its earlier
    # canary used a 65536 context).  Bind the executable/model/TP4 identity
    # to that receipt, while the separate retained-instance plan below binds
    # the 262144 context profile used by this adapter.
    required_server_values = (L4_VLLM, L4_MODEL, "--tensor-parallel-size", "4")
    if any(value not in saved for value in required_server_values):
        raise AdapterError("saved v3 receipt does not match the required TP4 full-context profile")
    source_text = L4_RUNTIME_SOURCE_DOC.read_text(encoding="utf-8")
    if "262144" not in source_text or "--max-model-len" not in source_text:
        raise AdapterError("saved L4 runtime plan lacks the 262144 context profile")
    for path in (L4_OPENCODE, L4_BWRAP, L4_PROOT, L4_PYTHON, L4_MODEL):
        if path not in source_text:
            raise AdapterError("saved L4 runtime plan lacks source path " + path)
    return {
        "command_receipt": str(L4_RUNTIME_COMMAND_RECEIPT),
        "command_receipt_sha256": sha256_file(L4_RUNTIME_COMMAND_RECEIPT),
        "source_doc": str(L4_RUNTIME_SOURCE_DOC),
        "source_doc_sha256": sha256_file(L4_RUNTIME_SOURCE_DOC),
        "command_receipt_profile": {
            "max_model_len": saved[saved.index("--max-model-len") + 1]
            if "--max-model-len" in saved and saved.index("--max-model-len") + 1 < len(saved)
            else None,
            "served_model_name": saved[saved.index("--served-model-name") + 1]
            if "--served-model-name" in saved and saved.index("--served-model-name") + 1 < len(saved)
            else None,
        },
        "required_paths": [L4_VLLM, L4_MODEL, L4_OPENCODE, L4_BWRAP, L4_PROOT, L4_PYTHON],
    }


def set_after(argv: list[str], flag: str, value: str) -> None:
    try:
        position = argv.index(flag)
    except ValueError:
        argv.extend([flag, value])
        return
    if position + 1 >= len(argv):
        raise AdapterError("frozen argv has no value after " + flag)
    argv[position + 1] = value


def adapt_runner_argv(
    frozen: FrozenBundle, *, remote_bundle: str, remote_root: str,
    model_id: str = L4_MODEL_ID, python: str = L4_PYTHON,
    opencode: str = L4_OPENCODE, bwrap: str = L4_BWRAP,
    proot: str = L4_PROOT, capture_port: int = L4_CAPTURE_PORT,
) -> list[str]:
    old_bundle = str(frozen.plan.get("remote_bundle") or "")
    old_root = str(frozen.plan.get("remote_output") or "")
    if not old_bundle.startswith("/") or not old_root.startswith("/"):
        raise AdapterError("frozen remote paths must be absolute")
    result: list[str] = []
    for index, raw in enumerate(frozen.argv):
        value = raw
        if index == 0 or value == str(frozen.plan.get("python") or ""):
            value = python
        value = replace_prefix(value, old_bundle, remote_bundle)
        value = replace_prefix(value, old_root, remote_root)
        result.append(value)
    set_after(result, "--model-id", model_id)
    set_after(result, "--opencode-bin", opencode)
    set_after(result, "--bwrap-bin", bwrap)
    set_after(result, "--base-url", "http://127.0.0.1:" + str(capture_port))
    # RLM needs a host-owned relay. Bare PRoot is an invalid transport for the
    # frozen runner: it rejects every task before inference. The staged runner
    # supports the audited Landlock relay, provided its module is in the bundle.
    if not (frozen.path / "src/modules/landlock_rlm_relay_20260908.py").is_file():
        raise AdapterError("Landlock RLM relay module is not staged")
    set_after(result, "--sandbox-network-mode", "landlock")
    for flag in ("--proot-bin", "--sandbox-python-bin"):
        if flag in result:
            at = result.index(flag)
            del result[at:at + 2]
    for flag in ("--proot-allow-bash", "--proot-rlm-bridge"):
        if flag in result:
            result.remove(flag)
    if "--landlock-rlm-bridge" not in result:
        result.append("--landlock-rlm-bridge")
    if "--terminal-artifact-recovery" in result:
        raise AdapterError("adaptation produced terminal-artifact-recovery")
    if any(old_bundle in item or old_root in item for item in result):
        raise AdapterError("adapted argv retains a GH200 path")
    validate_runner_cli(frozen.path / "scripts/run_nvarc_opencode_fallback.py", result)
    return result


def validate_runner_cli(script: Path, argv: list[str]) -> None:
    """Catch unsupported adaptation flags before renting or loading the model."""
    try:
        full = subprocess.run(
            [sys.executable, str(script), "--help"], capture_output=True,
            text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AdapterError("frozen runner help inspection failed: " + str(exc)) from exc
    if full.returncode != 0:
        raise AdapterError("frozen runner --help failed: " + full.stderr[-1000:])
    unsupported = sorted({flag for flag in argv if flag.startswith("--") and
        re.search(re.escape(flag) + r"(?=[\s=\[]|$)", full.stdout) is None})
    if unsupported:
        raise AdapterError("adapted runner has unsupported flags: " + repr(unsupported))


def validate_budget_receipt(
    path: Path, *, max_age_seconds: float | None,
    now_value: float | None = None, required_compute_reserve: float = 1.28,
) -> dict[str, Any]:
    data = read_json(path)
    if not isinstance(data, dict) or data.get("allowed") is not True:
        raise AdapterError("budget guard is not allowed: " + str(path))
    projected = finite(data.get("projected_dollars"), "projected_dollars")
    if projected > 5.0:
        raise AdapterError("budget projection exceeds $5: " + str(projected))
    compute_reserve = finite(data.get("reserve_dollars"), "reserve_dollars")
    if compute_reserve + 1e-9 < required_compute_reserve:
        raise AdapterError(
            "budget guard reserve_dollars %.6f is below required compute reserve %.6f"
            % (compute_reserve, required_compute_reserve)
        )
    matches: list[dict[str, Any]] = []
    for row in data.get("known_instance_lookups") or []:
        if not isinstance(row, dict):
            continue
        try:
            requested_id = int(row.get("requested_id", -1))
            returned_id = int(row.get("returned_id", -1))
        except (TypeError, ValueError):
            continue
        if (
            requested_id == TARGET_INSTANCE_ID
            and returned_id == TARGET_INSTANCE_ID
            and row.get("verified") is True
            and row.get("actual_status") in STOPPED_STATES
            and row.get("cur_state") in STOPPED_STATES
        ):
            matches.append(row)
    if len(matches) != 1:
        raise AdapterError("guard lacks one verified stopped lookup for 50192591")
    if data.get("active_instances") not in ([], None):
        raise AdapterError("guard reports active instances")
    observed = (data.get("future_utc_storage_reservation") or {}).get("observed_utc")
    if max_age_seconds is not None:
        if not isinstance(observed, str):
            raise AdapterError("guard has no observed_utc timestamp")
        try:
            observed_unix = datetime.fromisoformat(observed).timestamp()
        except ValueError as exc:
            raise AdapterError("guard observed_utc is invalid") from exc
        age = (now_value if now_value is not None else now()) - observed_unix
        if age < -60 or age > max_age_seconds:
            raise AdapterError("guard is stale: %.1fs (limit %.1fs)" % (age, max_age_seconds))
    if matches[0].get("label") not in (None, TARGET_LABEL):
        raise AdapterError("guard target label differs")
    return {
        "path": str(path.resolve()), "projected_dollars": projected,
        "compute_reserve_dollars": compute_reserve,
        "observed_utc": observed, "target_lookup": matches[0],
    }


def instance_from_payload(payload: Any, wanted_id: int) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    candidates: list[Any] = []
    for key in ("instance", "instances"):
        value = payload.get(key)
        if isinstance(value, dict):
            candidates.append(value)
        elif isinstance(value, list):
            candidates.extend(value)
    candidates.append(payload)
    for item in candidates:
        if isinstance(item, dict):
            try:
                if int(item.get("id", -1)) == wanted_id:
                    return item
            except (TypeError, ValueError):
                pass
    return None


def status_of(instance: dict[str, Any]) -> str:
    return str(
        instance.get("actual_status")
        or instance.get("cur_state")
        or instance.get("state")
        or "unknown"
    ).lower()


def require_identity(instance: dict[str, Any]) -> None:
    try:
        actual_id = int(instance.get("id", -1))
    except (TypeError, ValueError) as exc:
        raise AdapterError("provider instance id is invalid") from exc
    if actual_id != TARGET_INSTANCE_ID or instance.get("label") != TARGET_LABEL:
        raise AdapterError(
            "refusing provider mutation: expected 50192591/" + TARGET_LABEL
            + ", got " + repr((actual_id, instance.get("label")))
        )


def validate_provider_shape(
    instance: dict[str, Any], *, max_compute_rate: float,
) -> dict[str, Any]:
    """Validate the exact stopped target's hardware and hourly compute rate."""
    require_identity(instance)
    gpu_name = instance.get("gpu_name") or instance.get("gpu_type")
    if EXPECTED_GPU_NAME.lower() not in str(gpu_name or "").lower():
        raise AdapterError("target GPU is not 4x L4: " + repr(gpu_name))
    raw_count = instance.get("num_gpus")
    if raw_count is None:
        raw_count = instance.get("gpu_count")
    try:
        gpu_count = int(raw_count)
    except (TypeError, ValueError) as exc:
        raise AdapterError("target GPU count is missing or invalid") from exc
    if gpu_count != EXPECTED_GPU_COUNT:
        raise AdapterError("target GPU count is not four: " + repr(gpu_count))
    try:
        compute_rate = float(instance.get("dph_base"))
    except (TypeError, ValueError) as exc:
        raise AdapterError("target dph_base compute rate is missing or invalid") from exc
    if not math.isfinite(compute_rate) or compute_rate <= 0:
        raise AdapterError("target dph_base compute rate is not positive")
    if compute_rate > max_compute_rate + 1e-6:
        raise AdapterError(
            "target compute rate %.6f exceeds reserved %.6f"
            % (compute_rate, max_compute_rate)
        )
    return {
        "gpu_name": str(gpu_name), "gpu_count": gpu_count,
        "dph_base": compute_rate, "max_compute_reserve_dollars": max_compute_rate,
    }


def connection_of(instance: dict[str, Any]) -> tuple[str, int]:
    host = instance.get("ssh_host") or instance.get("public_ipaddr") or instance.get("public_ip")
    port = instance.get("ssh_port")
    ports = instance.get("ports")
    # Vast can update the canonical ssh_port while its generic Docker port
    # mapping still contains the old value. Never override a present SSH port
    # with that stale mapping (observed 32590 versus 40124 on 2026-09-12).
    if not port and isinstance(ports, dict):
        entries = ports.get("22/tcp") or ports.get("tcp/22") or ports.get("22")
        if isinstance(entries, dict):
            entries = [entries]
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                candidate_host = entry.get("HostIp") or entry.get("host_ip") or entry.get("host")
                candidate_port = entry.get("HostPort") or entry.get("host_port") or entry.get("port")
                if candidate_host and str(candidate_host) not in {"0.0.0.0", "127.0.0.1"}:
                    host = candidate_host
                if candidate_port and not port:
                    port = candidate_port
                if host and port:
                    break
    if not host or not port:
        raise AdapterError("exact live provider response has no SSH host/port")
    try:
        port = int(port)
    except (TypeError, ValueError) as exc:
        raise AdapterError("dynamic SSH port is invalid") from exc
    if not 1 <= port <= 65535:
        raise AdapterError("dynamic SSH port is out of range")
    return str(host), port


class VastClient:
    def __init__(self, token: str) -> None:
        if not token:
            raise AdapterError("VAST_API_KEY is missing")
        self.token = token
        self.url = f"{API_ROOT}/instances/{TARGET_INSTANCE_ID}/"
        self.lock = threading.Lock()
        self.transition_attempted = False

    def request(self, method: str = "GET", payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(
            self.url, data=body, method=method,
            headers={
                "Authorization": "Bearer " + self.token,
                "Accept": "application/json", "Content-Type": "application/json",
            },
        )
        try:
            with self.lock:
                with urllib.request.urlopen(req, timeout=30) as response:
                    raw = response.read()
        except urllib.error.HTTPError as exc:
            raise AdapterError("Vast API HTTP %s: %s" % (
                exc.code, exc.read().decode("utf-8", "replace")[-1000:]
            )) from exc
        except (OSError, urllib.error.URLError) as exc:
            raise AdapterError("Vast API request failed: " + str(exc)) from exc
        if not raw:
            return {}
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise AdapterError("Vast API returned non-JSON") from exc
        if not isinstance(value, dict):
            raise AdapterError("Vast API response is not an object")
        return value

    def exact(self) -> dict[str, Any]:
        value = instance_from_payload(self.request(), TARGET_INSTANCE_ID)
        if value is None:
            raise AdapterError("Vast API returned no exact target instance")
        require_identity(value)
        return value

    def transition(self, state: str) -> dict[str, Any]:
        if state not in {"running", "stopped"}:
            raise AdapterError("unsupported provider state")
        before = self.exact()
        self.transition_attempted = True
        response = self.request("PUT", {"state": state})
        if response.get("success") is False:
            cancellation = None
            if state == "running":
                # Vast can queue an unavailable start while the instance still
                # reports stopped. Cancel that queued mutation explicitly.
                cancellation = self.request("PUT", {"state": "stopped"})
            raise AdapterError("provider rejected state transition: " + json.dumps({
                "requested_state": state, "response": response,
                "queued_start_cancellation": cancellation,
            }, sort_keys=True))
        return {"before": redact(before), "response": redact(response), "requested_state": state}


def ssh_args(host: str, port: int, key: Path) -> list[str]:
    if not key.is_file():
        raise AdapterError("SSH key is missing: " + str(key))
    return [
        "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=2", "-o", "IdentitiesOnly=yes",
        "-i", str(key), "-p", str(port), "root@" + host, "bash", "-s",
    ]


def rsync_ssh(host: str, port: int, key: Path) -> str:
    return shlex.join([
        "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=2", "-o", "IdentitiesOnly=yes",
        "-i", str(key), "-p", str(port),
    ])


class RemoteSession:
    def __init__(self, host: str, port: int, key: Path, base: str, archive: Path) -> None:
        self.host, self.port, self.key = host, port, key
        self.base, self.archive_root = base, archive
        self.bundle = base + "/bundle"

    def ssh(self, script: str, timeout: float) -> CommandResult:
        return command(
            ssh_args(self.host, self.port, self.key),
            timeout=timeout, input_text=script,
        )

    def wait_ssh(
        self, timeout: float,
        refresh_endpoint: Callable[[], tuple[str, int]] | None = None,
    ) -> CommandResult:
        """Retry the fresh provider endpoint before spending remote setup time."""
        deadline = time.monotonic() + max(1.0, timeout)
        observations: list[str] = []
        while time.monotonic() < deadline:
            remaining = max(1.0, deadline - time.monotonic())
            result = self.ssh("printf 'SSH_READY=1\\n'", timeout=min(20.0, remaining))
            observations.append(result.output[-1000:])
            if result.returncode == 0 and "SSH_READY=1" in result.output:
                return result
            if refresh_endpoint is not None:
                try:
                    current_host, current_port = refresh_endpoint()
                    if (current_host, current_port) != (self.host, self.port):
                        observations.append(
                            f"SSH_ENDPOINT_CHANGED {self.host}:{self.port} -> "
                            f"{current_host}:{current_port}"
                        )
                        self.host, self.port = current_host, current_port
                except AdapterError as exc:
                    observations.append("SSH_ENDPOINT_REFRESH_ERROR " + str(exc)[-500:])
            time.sleep(min(5.0, max(0.1, deadline - time.monotonic())))
        return CommandResult(
            255,
            "SSH_NOT_READY after bounded retries:\n" + "\n".join(observations[-5:]),
        )

    def preflight(self, timeout: float) -> CommandResult:
        script = f"""
set -eu
test ! -e {shlex.quote(self.base)} || {{ echo remote_base_exists >&2; exit 41; }}
test -x {shlex.quote(L4_VLLM)}
test -x {shlex.quote(L4_OPENCODE)}
test -x {shlex.quote(L4_BWRAP)}
test -x {shlex.quote(L4_PROOT)}
test -x {shlex.quote(L4_PYTHON)}
test -r {shlex.quote(L4_MODEL)}
gpu_rows=$(nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader,nounits)
gpu_count=$(printf '%s\\n' "$gpu_rows" | awk 'NF {{n++}} END {{print n+0}}')
test "$gpu_count" -eq {EXPECTED_GPU_COUNT} || {{
  echo "expected_{EXPECTED_GPU_COUNT}_gpus=$gpu_count" >&2
  printf '%s\\n' "$gpu_rows" >&2
  exit 42
}}
if printf '%s\\n' "$gpu_rows" | awk -F',' 'NF && $1 !~ /L4/ {{bad=1}} END {{exit bad ? 0 : 1}}'; then
  echo expected_l4_gpu_type >&2
  printf '%s\\n' "$gpu_rows" >&2
  exit 42
fi
compute_rows=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits)
if printf '%s\\n' "$compute_rows" | awk 'NF {{found=1}} END {{exit found ? 0 : 1}}'; then
  echo preexisting_compute_ownership >&2
  printf '%s\\n' "$compute_rows" >&2
  exit 43
fi
printf 'REMOTE_PREFLIGHT_OK=1\\n'
printf 'VLLM_VERSION='; {shlex.quote(L4_VLLM)} --version 2>&1 | head -n 1
printf 'GPU_ROWS_BEGIN\\n%s\\nGPU_ROWS_END\\n' "$gpu_rows"
printf 'COMPUTE_ROWS_BEGIN\\n%s\\nCOMPUTE_ROWS_END\\n' "$compute_rows"
"""
        return self.ssh(script, timeout=max(10.0, timeout))

    def make_base(self, timeout: float) -> CommandResult:
        return self.ssh(
            "set -eu; mkdir -p " + shlex.quote(self.base)
            + "; date +%s.%N > " + shlex.quote(self.base + "/ADAPTER_REMOTE_CREATED"),
            timeout=max(10.0, timeout),
        )

    def rlm_sandbox_preflight(self, timeout: float) -> CommandResult:
        """Reject an unusable RLM transport before loading the GPU model."""
        code = (
            "from src.modules.opencode_arc_runner import landlock_abi_version; "
            "from src.modules.landlock_rlm_relay_20260908 import LandlockRLMRelayBridge; "
            "abi = landlock_abi_version(); "
            "assert abi >= 4, f'Landlock ABI {abi} lacks TCP destination rules'; "
            "print(f'LANDLOCK_RLM_READY_ABI={abi}')"
        )
        script = (
            "set -eu; PYTHONPATH=" + shlex.quote(self.bundle)
            + " " + shlex.quote(L4_PYTHON) + " -c " + shlex.quote(code)
        )
        return self.ssh(script, timeout=max(10.0, timeout))

    def write_file(self, relative: str, content: str, timeout: float) -> CommandResult:
        destination = self.base + "/" + relative.lstrip("/")
        encoded = base64.b64encode(content.encode()).decode()
        script = (
            "set -eu; mkdir -p " + shlex.quote(str(Path(destination).parent))
            + "; printf %s " + shlex.quote(encoded)
            + " | base64 -d > " + shlex.quote(destination)
            + "; chmod 700 " + shlex.quote(destination)
        )
        return self.ssh(script, timeout=max(10.0, timeout))

    def sync_bundle(self, bundle: Path, timeout: float) -> CommandResult:
        return command(
            [
                "rsync", "-a", "--partial", "--timeout=30", "-e",
                rsync_ssh(self.host, self.port, self.key),
                str(bundle) + "/", "root@" + self.host + ":" + self.bundle + "/",
            ],
            timeout=max(10.0, timeout),
        )

    def launch(self, name: str, argv: list[str], log_name: str, timeout: float) -> CommandResult:
        rendered = shlex.join(argv)
        pid_path = self.base + "/" + name + ".pid"
        tick_path = self.base + "/" + name + ".pid.start_tick"
        log_path = self.base + "/" + log_name
        script = f"""
set -eu
mkdir -p {shlex.quote(self.base)}
setsid env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 {rendered} > {shlex.quote(log_path)} 2>&1 < /dev/null &
pid=$!
printf '%s\\n' "$pid" > {shlex.quote(pid_path)}
tick=$(awk '{{print $22}}' "/proc/$pid/stat")
test -n "$tick"
printf '%s\\n' "$tick" > {shlex.quote(tick_path)}
printf 'PID=%s START_TICK=%s\\n' "$pid" "$tick"
"""
        return self.ssh(script, timeout=max(10.0, timeout))

    def alive(self, name: str, timeout: float) -> tuple[str, str]:
        pid_path = self.base + "/" + name + ".pid"
        tick_path = self.base + "/" + name + ".pid.start_tick"
        result = self.ssh(
            "set +e; if test ! -f " + shlex.quote(pid_path) + "; then echo PID_MISSING; exit 0; fi; "
            + "pid=$(cat " + shlex.quote(pid_path) + "); case \"$pid\" in ''|*[!0-9]*) echo PID_INVALID; exit 0;; esac; "
            + "if test ! -f " + shlex.quote(tick_path) + "; then echo START_TICK_MISSING; exit 0; fi; "
            + "tick=$(cat " + shlex.quote(tick_path) + "); current=$(awk '{print $22}' \"/proc/$pid/stat\" 2>/dev/null); "
            + "if test \"$current\" != \"$tick\"; then echo PID_REUSED:$pid; exit 0; fi; "
            + "if kill -0 \"$pid\" 2>/dev/null; then echo RUNNING:$pid; else echo STOPPED:$pid; fi",
            timeout=max(5.0, min(30.0, timeout)),
        )
        if result.returncode != 0:
            return "error", "REMOTE_OBSERVATION_ERROR: " + result.output[-2000:]
        output = result.output[-2000:]
        if "RUNNING:" in output:
            return "running", output
        if any(marker in output for marker in ("PID_MISSING", "PID_INVALID", "START_TICK_MISSING", "PID_REUSED:")):
            return "absent", output
        if "STOPPED:" in output:
            return "stopped", output
        return "error", "REMOTE_OBSERVATION_UNRECOGNIZED: " + output

    def stop_processes(self, timeout: float) -> CommandResult:
        script = f"""
set +e
base={shlex.quote(self.base)}
for name in runner proxy vllm; do
  pid=$(cat "$base/$name.pid" 2>/dev/null || true)
  case "$pid" in ''|*[!0-9]*) continue;; esac
  tick=$(cat "$base/$name.pid.start_tick" 2>/dev/null || true)
  current=$(awk '{{print $22}}' "/proc/$pid/stat" 2>/dev/null || true)
  test -n "$tick" && test "$tick" = "$current" || {{ echo "SKIP_NOT_OWNED:$name:$pid"; continue; }}
  kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
done
sleep 3
for name in runner proxy vllm; do
  pid=$(cat "$base/$name.pid" 2>/dev/null || true)
  case "$pid" in ''|*[!0-9]*) continue;; esac
  tick=$(cat "$base/$name.pid.start_tick" 2>/dev/null || true)
  current=$(awk '{{print $22}}' "/proc/$pid/stat" 2>/dev/null || true)
  test -n "$tick" && test "$tick" = "$current" || {{ echo "SKIP_NOT_OWNED:$name:$pid"; continue; }}
  kill -KILL -- -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
done
echo REMOTE_PROCESSES_STOP_REQUESTED=1
"""
        return self.ssh(script, timeout=max(10.0, min(45.0, timeout)))

    def model_ready(self, model_id: str, port: int, timeout: float) -> tuple[bool, str]:
        script = f"""
set -u
python3 - <<'PY'
import json, sys, urllib.request
url = {("http://127.0.0.1:" + str(port) + "/v1/models")!r}
try:
    with urllib.request.urlopen(url, timeout=5) as response:
        data = json.load(response)
    ids = [item.get('id') for item in data.get('data', [])]
    if ids != [{model_id!r}]:
        raise RuntimeError('unexpected model ids: ' + repr(ids))
    print('MODEL_READY=1')
except Exception as exc:
    print('MODEL_NOT_READY=' + type(exc).__name__ + ':' + str(exc))
    sys.exit(2)
PY
"""
        result = self.ssh(script, timeout=max(8.0, min(20.0, timeout)))
        return result.returncode == 0 and "MODEL_READY=1" in result.output, result.output[-4000:]

    def admission(self, model_id: str, port: int, timeout: float) -> CommandResult:
        script = f"""
set -eu
python3 - <<'PY'
import json, urllib.request
payload = {{
  'model': {model_id!r},
  'messages': [{{'role': 'user', 'content': 'Call arc_ready with ready set to true.'}}],
  'tools': [{{'type': 'function', 'function': {{
    'name': 'arc_ready', 'description': 'Record readiness.',
    'parameters': {{'type': 'object', 'properties': {{'ready': {{'type': 'boolean'}}}},
                    'required': ['ready'], 'additionalProperties': False}}
  }}}}],
  'tool_choice': 'auto', 'temperature': 0.0, 'max_tokens': 256,
  'chat_template_kwargs': {{'enable_thinking': False}},
}}
request = urllib.request.Request(
  {("http://127.0.0.1:" + str(port) + "/v1/chat/completions")!r},
  data=json.dumps(payload).encode(), headers={{'Content-Type': 'application/json'}})
with urllib.request.urlopen(request, timeout=60) as response:
    body = json.load(response)
choice = (body.get('choices') or [{{}}])[0]
calls = (choice.get('message') or {{}}).get('tool_calls') or []
if body.get('model') != payload['model'] or choice.get('finish_reason') != 'tool_calls' or not any(
    call.get('function', {{}}).get('name') == 'arc_ready' for call in calls):
    raise SystemExit('tool-schema admission failed')
print(json.dumps({{'ADMISSION': 'passed', 'usage': body.get('usage')}}, sort_keys=True))
PY
"""
        return self.ssh(script, timeout=max(20.0, min(90.0, timeout)))

    def runner_wrapper(self, argv: list[str], python: str, seed: int = 20260910) -> str:
        rendered = shlex.join(argv)
        return f"""#!/bin/bash
set -u
base={shlex.quote(self.base)}
bundle={shlex.quote(self.bundle)}
mkdir -p "$base/text/pilot"
date +%s.%N > "$base/STARTED"
cd "$bundle"
set +e
env ARC_OPENCODE_SAMPLING_SEED={seed} PATH={shlex.quote(str(Path(python).parent))}:$PATH {rendered} > "$base/runner.log" 2>&1
rc=$?
printf '%s\\n' "$rc" > "$base/GENERATION_EXIT_CODE"
printf '%s\\n' "$rc" > "$base/runner.rc"
date +%s.%N > "$base/GENERATION_TERMINAL"
touch "$base/TERMINAL"
if test "$rc" = 0; then touch "$base/COMPLETED"; fi
exit "$rc"
"""

    def archive(self, timeout: float) -> CommandResult:
        self.archive_root.mkdir(parents=True, exist_ok=True)
        argv = ["rsync", "-a", "--partial", "--timeout=30"]
        argv.extend("--exclude=" + item for item in SYNC_EXCLUDES)
        argv.extend([
            "-e", rsync_ssh(self.host, self.port, self.key),
            "root@" + self.host + ":" + self.base + "/",
            str(self.archive_root) + "/",
        ])
        return command(argv, timeout=max(10.0, timeout))


def evidence_manifest(root: Path) -> dict[str, Any]:
    manifest = root / EVIDENCE_MANIFEST
    lines: list[str] = []
    count = 0
    total = 0
    excluded: set[str] = set()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path == manifest:
            continue
        relative = path.relative_to(root)
        if relative.name.endswith(".part"):
            excluded.add("*.part")
            continue
        if any(component in {".cache", "node_modules", "__pycache__"} for component in relative.parts):
            excluded.add("cache directories")
            continue
        lines.append("%s  %s\n" % (sha256_file(path), relative.as_posix()))
        count += 1
        total += path.stat().st_size
    manifest.write_text("".join(lines), encoding="utf-8")
    return {
        "path": str(manifest), "files": count, "bytes": total,
        "excluded_paths": sorted(excluded), "sha256": sha256_file(manifest),
    }


def stop_owned(client: VastClient, timeout_seconds: float = 45.0) -> dict[str, Any]:
    before = client.exact()
    before_status = status_of(before)
    if before_status in STOPPED_STATES:
        return {"status": "already_stopped", "before_status": before_status, "observed_utc": iso()}
    transition = client.transition("stopped")
    deadline = time.monotonic() + timeout_seconds
    observations = []
    while time.monotonic() < deadline:
        current = client.exact()
        state = status_of(current)
        observations.append({"status": state, "observed_utc": iso()})
        if state in STOPPED_STATES:
            return {"status": "stopped", "before_status": before_status,
                    "transition": transition, "observations": observations}
        time.sleep(min(5.0, max(0.1, deadline - time.monotonic())))
    raise AdapterError("target did not reach stopped state: " + repr(observations[-1:]))


class HardStopHelper:
    """Detached helper that survives a launcher crash or SSH timeout."""

    def __init__(self, deadline_unix: float, receipt: Path, env_file: Path, ownership_marker: Path) -> None:
        self.deadline_unix = deadline_unix
        self.receipt = receipt
        self.env_file = env_file
        self.ownership_marker = ownership_marker
        self.process: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        helper_log = self.receipt.with_name("HARD_STOP_HELPER.log")
        argv = [
            sys.executable, str(Path(__file__).resolve()), "--hard-stop-helper",
            "--deadline-unix", str(self.deadline_unix),
            "--helper-receipt", str(self.receipt), "--env-file", str(self.env_file),
            "--ownership-marker", str(self.ownership_marker),
        ]
        with helper_log.open("ab") as handle:
            self.process = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True,
            )
        atomic_json(self.receipt.with_name("HARD_STOP_HELPER.json"), {
            "schema": "vast-l4-hard-stop-helper-v1", "pid": self.process.pid,
            "deadline_unix": self.deadline_unix, "deadline_utc": iso(self.deadline_unix),
            "argv": argv, "survives_launcher_exit": True,
        })

    def cancel_after_stopped(self) -> None:
        process = self.process
        if process is None or process.poll() is not None:
            return
        try:
            process.terminate()
            process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                process.kill()
            except OSError:
                pass


def run_hard_stop_helper(
    deadline_unix: float, receipt: Path, env_file: Path, ownership_marker: Path
) -> int:
    """Run in the detached process; this path performs only exact-ID stop."""
    load_env(env_file)
    client = VastClient(os.environ.get("VAST_API_KEY", "").strip())
    while time.time() < deadline_unix:
        time.sleep(min(30.0, max(0.1, deadline_unix - time.time())))
    payload: dict[str, Any] = {
        "schema": "vast-l4-hard-stop-v1", "instance_id": TARGET_INSTANCE_ID,
        "label": TARGET_LABEL, "trigger": "absolute_lifecycle_deadline",
        "observed_utc": iso(),
    }
    if not ownership_marker.is_file() or ownership_marker.is_symlink():
        payload["status"] = "not_owned"
        atomic_json(receipt, payload)
        return 0
    try:
        payload["stop"] = stop_owned(client)
        payload["status"] = "stopped"
        atomic_json(receipt, payload)
        return 0
    except Exception as exc:
        payload["status"] = "stop_error"
        payload["error"] = type(exc).__name__ + ": " + str(exc)
        atomic_json(receipt, payload)
        return 2


def start_owned(
    client: VastClient, poll_seconds: float, deadline: float, ownership_marker: Path,
    max_compute_rate: float,
) -> dict[str, Any]:
    before = client.exact()
    if status_of(before) not in STOPPED_STATES:
        raise AdapterError("refusing to claim target while it is active")
    provider_shape = validate_provider_shape(before, max_compute_rate=max_compute_rate)
    atomic_json(ownership_marker, {
        "schema": "vast-l4-start-attempt-v1", "instance_id": TARGET_INSTANCE_ID,
        "label": TARGET_LABEL, "observed_utc": iso(), "before_status": status_of(before),
    }, overwrite=False)
    transition = client.transition("running")
    observations = []
    while time.monotonic() < deadline:
        current = client.exact()
        state = status_of(current)
        observations.append({"status": state, "observed_utc": iso()})
        if state not in STOPPED_STATES:
            try:
                host, port = connection_of(current)
                return {
                    "status": "running", "before": redact(before), "transition": transition,
                    "observations": observations, "instance": redact(current),
                    "ssh_host": host, "ssh_port": port, "provider_shape": provider_shape,
                }
            except AdapterError:
                pass
        time.sleep(min(poll_seconds, max(0.1, deadline - time.monotonic())))
    raise AdapterError("target did not become SSH-ready: " + repr(observations[-3:]))


def require_archive(path: Path, *, execute: bool, allow_test_paths: bool) -> None:
    if not execute or allow_test_paths:
        return
    try:
        path.resolve().relative_to(Path("/media/jcole75/8T").resolve())
    except ValueError as exc:
        raise AdapterError("archive must remain on /media/jcole75/8T") from exc


def args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--frozen-run-id", default=FROZEN_RUN_ID)
    parser.add_argument("--adapter-run-id", default=ADAPTER_RUN_ID)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--remote-base", default=DEFAULT_REMOTE_BASE)
    parser.add_argument("--budget-receipt", type=Path, default=DEFAULT_BUDGET_RECEIPT)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--ssh-key", type=Path, default=DEFAULT_SSH_KEY)
    parser.add_argument("--instance-id", type=int, default=TARGET_INSTANCE_ID)
    parser.add_argument("--expected-label", default=TARGET_LABEL)
    parser.add_argument("--lifecycle-seconds", type=float, default=DEFAULT_LIFECYCLE_SECONDS)
    parser.add_argument("--archive-reserve-seconds", type=float, default=DEFAULT_ARCHIVE_RESERVE_SECONDS)
    parser.add_argument("--budget-max-age-seconds", type=float, default=900.0)
    parser.add_argument("--compute-reserve-dollars", type=float, default=1.28)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--model-id", default=L4_MODEL_ID)
    parser.add_argument("--server-max-num-seqs", type=int, default=15)
    parser.add_argument("--model-port", type=int, default=L4_MODEL_PORT)
    parser.add_argument("--capture-port", type=int, default=L4_CAPTURE_PORT)
    parser.add_argument("--vllm-bin", default=L4_VLLM)
    parser.add_argument("--remote-python", default=L4_PYTHON)
    parser.add_argument("--opencode-bin", default=L4_OPENCODE)
    parser.add_argument("--bwrap-bin", default=L4_BWRAP)
    parser.add_argument("--proot-bin", default=L4_PROOT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-stale-budget-receipt", action="store_true")
    parser.add_argument("--hard-stop-helper", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--deadline-unix", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--helper-receipt", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--ownership-marker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--allow-test-paths", action="store_true", help=argparse.SUPPRESS)
    return parser


def make_plan(frozen: FrozenBundle, args: argparse.Namespace, guard: dict[str, Any]) -> dict[str, Any]:
    remote_bundle = args.remote_base + "/bundle"
    runner = adapt_runner_argv(
        frozen, remote_bundle=remote_bundle, remote_root=args.remote_base,
        model_id=args.model_id, python=args.remote_python, opencode=args.opencode_bin,
        bwrap=args.bwrap_bin, proot=args.proot_bin, capture_port=args.capture_port,
    )
    proxy = [
        args.remote_python, "-u", remote_bundle + "/scripts/capture_openai_http_traffic.py",
        "--listen-host", "127.0.0.1", "--listen-port", str(args.capture_port),
        "--upstream-host", "127.0.0.1", "--upstream-port", str(args.model_port),
        "--capture-root", args.remote_base + "/http_capture",
    ]
    server = l4_server_command(
        vllm=args.vllm_bin, model_id=args.model_id, port=args.model_port,
        max_num_seqs=args.server_max_num_seqs,
    )
    return {
        "schema": "vast-l4-first-candidate-adapter-plan-v1",
        "frozen_run_id": frozen.plan["run_id"], "adapter_run_id": args.adapter_run_id,
        "bundle": str(frozen.path), "bundle_manifest_sha256": frozen.manifest_sha256,
        "plan_sha256": frozen.plan_sha256, "frozen_argv_sha256": frozen.argv_sha256,
        "challenge_sha256": frozen.challenge_sha256, "baseline_sha256": frozen.baseline_sha256,
        "instance_id": TARGET_INSTANCE_ID, "expected_label": TARGET_LABEL,
        "remote_base": args.remote_base, "archive_root": str(args.archive),
        "lifecycle_seconds": args.lifecycle_seconds,
        "archive_reserve_seconds": args.archive_reserve_seconds,
        "budget_receipt": str(args.budget_receipt), "budget_guard": guard,
        "compute_reserve_dollars": args.compute_reserve_dollars,
        "budget_semantics": {
            "frozen_solver_cutoff_seconds": frozen.plan.get("external_budget_seconds"),
            "frozen_startup_inclusive_budget_seconds": frozen.plan.get("startup_inclusive_budget_seconds"),
            "launcher_work_deadline_seconds": max(0.0, args.lifecycle_seconds - args.archive_reserve_seconds),
            "startup_inclusive": True,
            "matched_990_warm_run": False,
            "classification": "cold-start-inclusive L4 feasibility; outer launcher deadline governs",
        },
        "l4_runtime": {
            "model_root": L4_MODEL, "vllm": args.vllm_bin, "python": args.remote_python,
            "opencode": args.opencode_bin, "bwrap": args.bwrap_bin,
            "proot": args.proot_bin, "model_id": args.model_id,
            "model_port": args.model_port, "capture_port": args.capture_port,
            "server_command": server, "sandbox_network_mode": "landlock",
            "landlock_rlm_bridge": True,
            "solver_logic_source": "frozen COMMANDS.json; path/runtime adaptation only",
        },
        "proxy_command": proxy, "runner_command": runner,
        "query_labels_deployed": False,
        "provider_mutation": "start exact stopped id/label; stop exact id/label; never DELETE",
    }


def run(args: argparse.Namespace) -> int:
    started = time.monotonic()
    if args.instance_id != TARGET_INSTANCE_ID or args.expected_label != TARGET_LABEL:
        raise AdapterError("adapter is hard-bound to retained instance 50192591 and exact label")
    if not 1 <= args.server_max_num_seqs <= 32:
        raise AdapterError("server-max-num-seqs must be between 1 and 32")
    args.bundle = args.bundle.expanduser().resolve()
    args.archive = args.archive.expanduser().resolve()
    args.budget_receipt = args.budget_receipt.expanduser().resolve()
    args.env_file = args.env_file.expanduser().resolve()
    args.ssh_key = args.ssh_key.expanduser().resolve()
    args.lifecycle_seconds = finite(args.lifecycle_seconds, "lifecycle_seconds", positive=True)
    args.archive_reserve_seconds = finite(args.archive_reserve_seconds, "archive_reserve_seconds", positive=True)
    args.poll_seconds = finite(args.poll_seconds, "poll_seconds", positive=True)
    args.compute_reserve_dollars = finite(args.compute_reserve_dollars, "compute_reserve_dollars")
    if args.compute_reserve_dollars < 0:
        raise AdapterError("compute_reserve_dollars cannot be negative")
    if args.lifecycle_seconds > MAX_LIFECYCLE_SECONDS:
        raise AdapterError("lifecycle_seconds cannot exceed 3600 seconds")
    if args.archive_reserve_seconds >= args.lifecycle_seconds:
        raise AdapterError("archive reserve must be smaller than lifecycle_seconds")
    lifecycle_deadline = started + args.lifecycle_seconds
    require_archive(args.archive, execute=args.execute and not args.dry_run, allow_test_paths=args.allow_test_paths)
    # Resolve and hash the saved L4 runtime receipts before any provider action.
    # This keeps a stale/missing runtime path from surviving into a long remote
    # model start, while leaving the frozen solver bundle untouched.
    runtime_sources = validate_saved_l4_runtime_sources()
    frozen = validate_bundle(args.bundle, expected_run_id=args.frozen_run_id)
    if read_json(args.bundle / "COMMANDS.json").get(
        "must_match_actual_GH200_command_before_L4_dispatch"
    ):
        raise AdapterError(
            "planned GH200 argv is not an actual-run command receipt; "
            "verify the started GH200 command and freeze a new L4 bundle"
        )
    if frozen.plan.get("concurrency") != args.server_max_num_seqs:
        raise AdapterError(
            "L4 server max-num-seqs must match the frozen solver concurrency"
        )
    guard = validate_budget_receipt(
        args.budget_receipt,
        max_age_seconds=None if args.allow_stale_budget_receipt else args.budget_max_age_seconds,
        required_compute_reserve=args.compute_reserve_dollars,
    )
    plan = make_plan(frozen, args, guard)
    plan["runtime_sources"] = runtime_sources
    plan["local_validation_seconds"] = time.monotonic() - started
    if not args.execute or args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if args.archive.exists():
        raise AdapterError("refusing to overwrite archive root: " + str(args.archive))
    args.archive.mkdir(parents=True)
    atomic_json(args.archive / "DISPATCH_INTENT.json", {
        "schema": "vast-l4-first-candidate-dispatch-intent-v1", "created_utc": iso(),
        "instance_id": TARGET_INSTANCE_ID, "expected_label": TARGET_LABEL,
        "lifecycle_seconds": args.lifecycle_seconds,
        "lifecycle_deadline_unix": now() + max(0.0, lifecycle_deadline - time.monotonic()),
        "plan": plan,
        "query_labels_deployed": False, "provider_action": "start_then_stop",
    }, overwrite=False)
    load_env(args.env_file)
    client = VastClient(os.environ.get("VAST_API_KEY", "").strip())
    deadline = lifecycle_deadline
    deadline_unix = now() + max(0.0, deadline - time.monotonic())
    ownership_marker = args.archive / "START_TRANSITION_ATTEMPTED.json"
    hard_stop = HardStopHelper(
        deadline_unix, args.archive / "HARD_STOP_RECEIPT.json", args.env_file,
        ownership_marker,
    )
    start_attempted = False
    stopped_confirmed = False
    remote: RemoteSession | None = None
    state: dict[str, Any] = {"schema": "vast-l4-first-candidate-lifecycle-v1", "status": "starting"}
    atomic_json(args.archive / "STATUS.json", state)
    try:
        hard_stop.start()
        start_attempted = True
        start_receipt = start_owned(
            client, args.poll_seconds, deadline - args.archive_reserve_seconds,
            ownership_marker, max_compute_rate=args.compute_reserve_dollars,
        )
        atomic_json(args.archive / "START_RECEIPT.json", start_receipt)
        host, port = start_receipt["ssh_host"], int(start_receipt["ssh_port"])
        atomic_json(args.archive / "INSTANCE_READY.json", {
            "instance_id": TARGET_INSTANCE_ID, "expected_label": TARGET_LABEL,
            "ssh_host": host, "ssh_port": port, "observed_utc": iso(),
        })
        remote = RemoteSession(host, port, args.ssh_key, args.remote_base, args.archive)
        work_deadline = deadline - args.archive_reserve_seconds
        def refreshed_endpoint() -> tuple[str, int]:
            current = client.exact()
            if status_of(current) in STOPPED_STATES:
                raise AdapterError("owned Vast instance stopped during SSH readiness")
            return connection_of(current)

        ssh_ready = remote.wait_ssh(
            max(10.0, work_deadline - time.monotonic()),
            refresh_endpoint=refreshed_endpoint,
        )
        atomic_json(args.archive / "SSH_READY.json", {
            "returncode": ssh_ready.returncode, "timed_out": ssh_ready.timed_out,
            "output": ssh_ready.output,
            "initial_ssh_host": host, "initial_ssh_port": port,
            "final_ssh_host": remote.host, "final_ssh_port": remote.port,
        })
        if ssh_ready.returncode != 0:
            raise AdapterError("fresh provider SSH endpoint did not become ready: " + ssh_ready.output[-2000:])
        host, port = remote.host, remote.port
        atomic_json(args.archive / "INSTANCE_READY.json", {
            "instance_id": TARGET_INSTANCE_ID, "expected_label": TARGET_LABEL,
            "ssh_host": host, "ssh_port": port, "observed_utc": iso(),
            "endpoint_refreshed_after_start": True,
        })
        preflight = remote.preflight(max(10.0, work_deadline - time.monotonic()))
        atomic_json(args.archive / "REMOTE_PREFLIGHT.json", {
            "returncode": preflight.returncode, "timed_out": preflight.timed_out, "output": preflight.output,
        })
        if preflight.returncode != 0:
            raise AdapterError("remote preflight failed: " + preflight.output[-2000:])
        made = remote.make_base(max(10.0, work_deadline - time.monotonic()))
        if made.returncode != 0:
            raise AdapterError("remote base setup failed: " + made.output[-2000:])
        synced = remote.sync_bundle(args.bundle, max(10.0, work_deadline - time.monotonic()))
        atomic_json(args.archive / "BUNDLE_SYNC.json", {
            "returncode": synced.returncode, "timed_out": synced.timed_out, "output": synced.output,
        })
        if synced.returncode != 0:
            raise AdapterError("bundle transfer failed: " + synced.output[-2000:])
        sandbox_preflight = remote.rlm_sandbox_preflight(
            max(10.0, work_deadline - time.monotonic())
        )
        atomic_json(args.archive / "RLM_SANDBOX_PREFLIGHT.json", {
            "returncode": sandbox_preflight.returncode,
            "timed_out": sandbox_preflight.timed_out,
            "output": sandbox_preflight.output,
        })
        if sandbox_preflight.returncode != 0:
            raise AdapterError("RLM sandbox preflight failed: " + sandbox_preflight.output[-2000:])
        server = l4_server_command(
            vllm=args.vllm_bin, model_id=args.model_id, port=args.model_port,
            max_num_seqs=args.server_max_num_seqs,
        )
        atomic_json(args.archive / "SERVER_COMMAND.json", {
            "argv": server, "sha256": hashlib.sha256(canonical(server)).hexdigest(),
        })
        launched = remote.launch("vllm", server, "vllm_server.log", max(10.0, work_deadline - time.monotonic()))
        if launched.returncode != 0:
            raise AdapterError("vLLM launch failed: " + launched.output[-2000:])
        ready = False
        while time.monotonic() < work_deadline:
            process_state, output = remote.alive("vllm", max(5.0, work_deadline - time.monotonic()))
            if process_state == "error":
                time.sleep(min(5.0, max(0.1, work_deadline - time.monotonic())))
                continue
            if process_state in {"absent", "stopped"}:
                raise AdapterError("vLLM exited before readiness: " + output)
            ready, probe = remote.model_ready(
                args.model_id, args.model_port, max(8.0, work_deadline - time.monotonic())
            )
            if ready:
                atomic_json(args.archive / "SERVER_READY.json", {
                    "observed_utc": iso(), "probe": probe, "model_id": args.model_id,
                })
                break
            time.sleep(min(10.0, max(0.1, work_deadline - time.monotonic())))
        if not ready:
            raise AdapterError("vLLM did not become ready before archive reserve")
        admission = remote.admission(
            args.model_id, args.model_port, max(20.0, work_deadline - time.monotonic())
        )
        atomic_json(args.archive / "SYNTHETIC_ADMISSION.json", {
            "returncode": admission.returncode, "output": admission.output,
        })
        if admission.returncode != 0:
            raise AdapterError("synthetic model admission failed: " + admission.output[-2000:])
        proxy = [
            args.remote_python, "-u", args.remote_base + "/bundle/scripts/capture_openai_http_traffic.py",
            "--listen-host", "127.0.0.1", "--listen-port", str(args.capture_port),
            "--upstream-host", "127.0.0.1", "--upstream-port", str(args.model_port),
            "--capture-root", args.remote_base + "/http_capture",
        ]
        atomic_json(args.archive / "PROXY_COMMAND.json", {
            "argv": proxy, "sha256": hashlib.sha256(canonical(proxy)).hexdigest(),
        })
        proxy_launched = remote.launch(
            "proxy", proxy, "proxy.log", max(10.0, work_deadline - time.monotonic())
        )
        if proxy_launched.returncode != 0:
            raise AdapterError("capture proxy launch failed: " + proxy_launched.output[-2000:])
        proxy_ready = False
        while time.monotonic() < work_deadline:
            process_state, output = remote.alive("proxy", max(5.0, work_deadline - time.monotonic()))
            if process_state == "error":
                time.sleep(min(5.0, max(0.1, work_deadline - time.monotonic())))
                continue
            if process_state in {"absent", "stopped"}:
                raise AdapterError("capture proxy exited: " + output)
            probe = remote.ssh(
                "grep -q capture_proxy_ready " + shlex.quote(args.remote_base + "/proxy.log"),
                timeout=min(15.0, max(5.0, work_deadline - time.monotonic())),
            )
            if probe.returncode == 0:
                proxy_ready = True
                break
            time.sleep(2.0)
        if not proxy_ready:
            raise AdapterError("capture proxy did not become ready")
        runner = adapt_runner_argv(
            frozen, remote_bundle=args.remote_base + "/bundle",
            remote_root=args.remote_base, model_id=args.model_id,
            python=args.remote_python, opencode=args.opencode_bin,
            bwrap=args.bwrap_bin, proot=args.proot_bin, capture_port=args.capture_port,
        )
        atomic_json(args.archive / "RUNNER_COMMAND.json", {
            "argv": runner, "sha256": hashlib.sha256(canonical(runner)).hexdigest(),
            "frozen_argv_sha256": frozen.argv_sha256,
        })
        wrapper = remote.runner_wrapper(
            runner, args.remote_python, seed=int(frozen.plan.get("seed", 20260910))
        )
        wrote = remote.write_file("run_runner.sh", wrapper, max(10.0, work_deadline - time.monotonic()))
        if wrote.returncode != 0:
            raise AdapterError("runner wrapper write failed: " + wrote.output[-2000:])
        started_runner = remote.launch(
            "runner", ["/bin/bash", args.remote_base + "/run_runner.sh"],
            "runner-launch.log", max(10.0, work_deadline - time.monotonic()),
        )
        if started_runner.returncode != 0:
            raise AdapterError("runner launch failed: " + started_runner.output[-2000:])
        state.update({"status": "running", "ssh_host": host, "ssh_port": port})
        atomic_json(args.archive / "STATUS.json", state)
        runner_terminal = False
        while time.monotonic() < work_deadline:
            process_state, output = remote.alive("runner", max(5.0, work_deadline - time.monotonic()))
            if process_state == "error":
                time.sleep(min(5.0, max(0.1, work_deadline - time.monotonic())))
                continue
            if process_state in {"absent", "stopped"}:
                terminal = remote.ssh(
                    "if test -f " + shlex.quote(args.remote_base + "/TERMINAL")
                    + "; then echo TERMINAL_PRESENT; cat " + shlex.quote(args.remote_base + "/GENERATION_EXIT_CODE")
                    + " 2>/dev/null || true; else echo TERMINAL_ABSENT; fi",
                    timeout=min(20.0, max(5.0, work_deadline - time.monotonic())),
                )
                atomic_json(args.archive / "REMOTE_EXIT.json", {
                    "observed_utc": iso(), "probe": terminal.output, "process_probe": output,
                })
                if terminal.returncode == 0 and "TERMINAL_PRESENT" in terminal.output:
                    runner_terminal = True
                    break
                raise AdapterError("runner stopped without terminal receipt: " + output)
            time.sleep(min(10.0, max(0.1, work_deadline - time.monotonic())))
        if not runner_terminal:
            raise AdapterError("runner did not publish a terminal receipt before work deadline")
        cleanup = remote.stop_processes(max(10.0, deadline - time.monotonic()))
        atomic_json(args.archive / "REMOTE_CLEANUP.json", {
            "returncode": cleanup.returncode, "timed_out": cleanup.timed_out, "output": cleanup.output,
        })
        archive_result = remote.archive(max(10.0, deadline - time.monotonic()))
        atomic_json(args.archive / "ARCHIVE_SYNC.json", {
            "returncode": archive_result.returncode, "timed_out": archive_result.timed_out, "output": archive_result.output,
        })
        evidence = None
        if archive_result.returncode == 0:
            evidence = evidence_manifest(args.archive)
            atomic_json(args.archive / "ARCHIVE_EVIDENCE.json", evidence)
        stop_receipt = stop_owned(client, timeout_seconds=45.0)
        stopped_confirmed = True
        atomic_json(args.archive / "STOP_RECEIPT.json", stop_receipt)
        hard_stop.cancel_after_stopped()
        state.update({"status": "stopped", "archive_returncode": archive_result.returncode})
        atomic_json(args.archive / "STATUS.json", state)
        atomic_json(args.archive / "FINAL_RECEIPT.json", {
            "schema": "vast-l4-first-candidate-final-v1", "status": "stopped",
            "observed_utc": iso(), "elapsed_seconds": time.monotonic() - started,
            "stop": stop_receipt, "archive": evidence,
        })
        return 0 if archive_result.returncode == 0 else 2
    except Exception as exc:
        state.update({"status": "failed", "error": type(exc).__name__ + ": " + str(exc)})
        atomic_json(args.archive / "STATUS.json", state)
        if remote is not None:
            try:
                remote.stop_processes(max(10.0, deadline - time.monotonic()))
            except Exception:
                pass
            try:
                archived = remote.archive(max(10.0, deadline - time.monotonic()))
                atomic_json(args.archive / "ARCHIVE_SYNC.json", {
                    "returncode": archived.returncode, "timed_out": archived.timed_out, "output": archived.output,
                })
                if archived.returncode == 0:
                    atomic_json(args.archive / "ARCHIVE_EVIDENCE.json", evidence_manifest(args.archive))
            except Exception as archive_exc:
                atomic_json(args.archive / "ARCHIVE_ERROR.json", {
                    "error": type(archive_exc).__name__ + ": " + str(archive_exc),
                })
        if start_attempted and client.transition_attempted:
            try:
                stop_receipt = stop_owned(client)
                stopped_confirmed = True
                atomic_json(args.archive / "STOP_RECEIPT.json", stop_receipt)
            except Exception as stop_exc:
                atomic_json(args.archive / "STOP_ERROR.json", {
                    "error": type(stop_exc).__name__ + ": " + str(stop_exc),
                })
        if stopped_confirmed:
            hard_stop.cancel_after_stopped()
        atomic_json(args.archive / "FINAL_RECEIPT.json", {
            "schema": "vast-l4-first-candidate-final-v1", "status": "failed",
            "observed_utc": iso(), "elapsed_seconds": time.monotonic() - started,
            "error": type(exc).__name__ + ": " + str(exc),
        })
        raise


def main(argv: list[str] | None = None) -> int:
    args = args_parser().parse_args(argv)
    if args.hard_stop_helper:
        if args.deadline_unix is None or args.helper_receipt is None or args.ownership_marker is None:
            print("hard-stop helper requires deadline, receipt, and ownership marker", file=sys.stderr)
            return 2
        try:
            return run_hard_stop_helper(
                args.deadline_unix, args.helper_receipt, args.env_file.expanduser().resolve(),
                args.ownership_marker.expanduser().resolve(),
            )
        except Exception as exc:
            print("hard-stop helper error: " + str(exc), file=sys.stderr)
            return 2
    if args.dry_run:
        args.execute = False
    try:
        return run(args)
    except AdapterError as exc:
        print("validation_error: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
