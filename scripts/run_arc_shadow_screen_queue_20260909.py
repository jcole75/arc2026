#!/usr/bin/env python3
"""Run the prepared two-seed 27B shadow screen with guarded ownership.

This is intentionally separate from the screen runner.  ``validate-only`` is
read-only.  The ``run`` subcommand is the only path that can create a server
container or issue model requests, and the caller must select it explicitly.
The queue waits for the named importfix2 predecessor to publish TERMINAL and
COMPLETED, then waits for an observed empty GPU.  It uses one owned, read-only
clone of the frozen qwen38 NVFP4 server for the two screen configs, runs the
configs sequentially, and stops/removes only a container whose ownership
labels match this queue.

No query labels are read or deployed.  This module never scores the screen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any


REPO = Path(__file__).resolve().parents[1]
ARCHIVE = Path("/media/jcole75/8T")
SCHEMA = "arc2-shadow-screen-queue-v1"
MODEL_ID = "qwen38-nvfp4"
EXPECTED_PORT = 18040
EXPECTED_SEEDS = (20260909, 20260910)
EXPECTED_REMOTE_HOST = "ubuntu@192.222.56.189"
EXPECTED_REMOTE_KEY = "/home/jcole75/.ssh/tpu_key"
SAFE_ENV_PREFIXES = (
    "VLLM_USE_V1=",
    "VLLM_ATTENTION_BACKEND=",
    "HF_HUB_OFFLINE=",
    "TRANSFORMERS_OFFLINE=",
)

try:
    from run_arc_shadow_screen_20260909 import _validate_config as validate_screen_config
    from run_rlm_vision_pair import predecessor_succeeded, wait_for_empty_gpu, wait_for_model
    from run_rlm_pseudocode_crossmodel_queue import (
        derive_stage_identity,
        inspect_source_container,
        sha256_json,
    )
except ModuleNotFoundError:  # Imports used by the repository test suite.
    sys.path.insert(0, str(REPO / "scripts"))
    from run_arc_shadow_screen_20260909 import _validate_config as validate_screen_config
    from run_rlm_vision_pair import predecessor_succeeded, wait_for_empty_gpu, wait_for_model
    from run_rlm_pseudocode_crossmodel_queue import (
        derive_stage_identity,
        inspect_source_container,
        sha256_json,
    )


class QueueError(ValueError):
    """Raised when the prepared queue cannot be safely admitted."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _regular(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if path.is_symlink() or not path.is_file():
        raise QueueError(f"{label} must be a regular file: {path}")
    return path


def _under_archive(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_relative_to(ARCHIVE.resolve()):
        raise QueueError(f"{label} must be under {ARCHIVE}: {path}")
    return path


def _read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(_regular(path, label).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise QueueError(f"invalid {label}: {path}: {exc}") from exc


def _status(output: Path, plan: Mapping[str, Any], state: str, **fields: Any) -> None:
    _atomic_json(output / "QUEUE_STATUS.json", {
        "schema": SCHEMA,
        "run_id": plan["run_id"],
        "state": state,
        "observed_unix": time.time(),
        **fields,
    })


def _config_entry_paths(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    entries = plan.get("screen_configs")
    if not isinstance(entries, list) or len(entries) != 2:
        raise QueueError("plan must contain exactly two screen_configs")
    result: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    seen_seeds: set[int] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise QueueError("each screen config entry must be an object")
        path = _regular(Path(str(entry.get("path"))), "screen config")
        seed = entry.get("seed")
        if type(seed) is not int or seed not in EXPECTED_SEEDS or seed in seen_seeds:
            raise QueueError("screen configs must contain unique seeds 20260909 and 20260910")
        if str(path) in seen_paths:
            raise QueueError("screen config paths must be unique")
        if sha256_file(path) != entry.get("config_sha256"):
            raise QueueError(f"screen config hash changed: {path}")
        config = _read_json(path, "screen config")
        if not isinstance(config, Mapping):
            raise QueueError(f"screen config is not an object: {path}")
        try:
            validate_screen_config(config, path)
        except Exception as exc:
            raise QueueError(f"screen config fails label-safe validation: {path}: {exc}") from exc
        if config.get("seed") != seed or config.get("model") != MODEL_ID:
            raise QueueError(f"screen config identity changed: {path}")
        if config.get("base_url") not in {
            f"http://127.0.0.1:{EXPECTED_PORT}",
            f"http://127.0.0.1:{EXPECTED_PORT}/v1",
        }:
            raise QueueError(f"screen config must use the local tunnel on port {EXPECTED_PORT}: {path}")
        if config.get("runner_sha256") != plan["runner"]["sha256"]:
            raise QueueError(f"screen config runner binding changed: {path}")
        if config.get("panel_sha256") != plan["panel_sha256"]:
            raise QueueError(f"screen panel binding changed: {path}")
        if config.get("query_outputs_read") is not False or config.get("solver_code_executed") is not False:
            raise QueueError(f"screen config is not label-safe: {path}")
        result.append({"entry": dict(entry), "path": path, "config": dict(config)})
        seen_paths.add(str(path))
        seen_seeds.add(seed)
    result.sort(key=lambda item: item["entry"]["seed"])
    if tuple(item["entry"]["seed"] for item in result) != EXPECTED_SEEDS:
        raise QueueError("screen configs must be ordered by seeds 20260909, 20260910")
    return result


def validate_plan(plan_path: Path, *, check_source: bool = False, inspect: Callable[[str], Mapping[str, Any]] | None = None) -> dict[str, Any]:
    plan_path = _regular(plan_path, "PLAN.json")
    plan = _read_json(plan_path, "PLAN.json")
    if not isinstance(plan, Mapping) or plan.get("schema") != SCHEMA:
        raise QueueError("unknown shadow-screen queue schema")
    plan = dict(plan)
    if plan.get("status") != "prepared":
        raise QueueError("queue plan must remain prepared until explicit run")
    output = _under_archive(Path(str(plan.get("output"))), "queue output")
    if plan.get("screen_config_count") != 2 or plan.get("model") != MODEL_ID:
        raise QueueError("queue plan is not the two-seed qwen38 screen")
    if plan.get("hardware") != "GH200" or plan.get("concurrency") != 15:
        raise QueueError("queue plan hardware/concurrency binding changed")
    remote = plan.get("remote")
    if not isinstance(remote, Mapping):
        raise QueueError("queue plan has no explicit remote GH200 target")
    if remote.get("host") != EXPECTED_REMOTE_HOST or remote.get("ssh_key") != EXPECTED_REMOTE_KEY:
        raise QueueError("queue target must be ubuntu@192.222.56.189 via /home/jcole75/.ssh/tpu_key")
    if remote.get("model_port") != EXPECTED_PORT or remote.get("tunnel_local_port") != EXPECTED_PORT:
        raise QueueError("queue must use remote and local tunnel port 18040")
    if remote.get("checks_and_docker_remote") is not True:
        raise QueueError("GPU, Docker, and predecessor checks must be remote")
    if plan.get("panel_sha256") != "6d8f558ba852863deccdbcec413dae7ec32862efd1e3d32c05b4d1608a070e83":
        raise QueueError("queue panel hash is not the fixed development panel")
    if plan.get("query_labels_deployed") is not False or plan.get("query_outputs_available") is not False:
        raise QueueError("queue plan is not label-safe")
    if plan.get("solver_code_executed") is not False or plan.get("official_score_claimed") is not False:
        raise QueueError("queue plan claims an unavailable operation")
    predecessor = plan.get("predecessor")
    if not isinstance(predecessor, Mapping):
        raise QueueError("queue plan has no predecessor gate")
    if predecessor.get("terminal_marker") != "TERMINAL" or predecessor.get("success_marker") != "COMPLETED":
        raise QueueError("predecessor gate must require TERMINAL then COMPLETED")
    if not Path(str(predecessor.get("path"))).is_absolute():
        raise QueueError("predecessor path must be absolute")
    runner = plan.get("runner")
    if not isinstance(runner, Mapping):
        raise QueueError("queue plan has no runner binding")
    runner_path = _regular(Path(str(runner.get("path"))), "screen runner")
    if sha256_file(runner_path) != runner.get("sha256"):
        raise QueueError("screen runner changed after preparation")
    source_binding = plan.get("source_plan")
    if not isinstance(source_binding, Mapping):
        raise QueueError("queue plan has no frozen source-plan binding")
    source_plan_path = _regular(Path(str(source_binding.get("path"))), "source plan")
    if sha256_file(source_plan_path) != source_binding.get("sha256"):
        raise QueueError("frozen qwen38 source plan changed after preparation")
    if not Path(str(plan["remote"]["ssh_key"])).is_file():
        raise QueueError(f"SSH key is not available: {plan['remote']['ssh_key']}")
    entries = _config_entry_paths(plan)
    server = plan.get("server")
    if not isinstance(server, Mapping):
        raise QueueError("queue plan has no server binding")
    if server.get("model_port") != EXPECTED_PORT or server.get("model_id") != MODEL_ID:
        raise QueueError("server model/port binding changed")
    if server.get("container_name") == server.get("source_container"):
        raise QueueError("owned server container may not equal source container")
    argv = server.get("expected_server_argv")
    if not isinstance(argv, list) or sha256_json(argv) != server.get("expected_server_argv_sha256"):
        raise QueueError("server argv hash does not match frozen fields")
    if check_source:
        if inspect is None:
            raise QueueError("source inspection requires an explicit remote inspector")
        source = inspect_source_container(str(server["source_container"]), inspect=inspect)
        # derive_stage_identity checks image, RO mounts, target argv, MTP, and
        # all frozen server dimensions against the live source container.
        derive_stage_identity(source, server)
    return {"plan": plan, "output": output, "runner": runner_path, "configs": entries}


def _port_is_free(port: int) -> bool:
    sockets: list[socket.socket] = []
    try:
        for family, address in ((socket.AF_INET, ("127.0.0.1", port)), (socket.AF_INET6, ("::1", port))):
            sock = socket.socket(family, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(address)
            sockets.append(sock)
        return True
    except OSError as exc:
        # Some hosts disable IPv6 entirely; that does not make an IPv4-only
        # localhost tunnel unsafe.  Any actual bind conflict still rejects.
        if exc.errno in {97, 99}:  # EAFNOSUPPORT/EADDRNOTAVAIL
            return True
        return False
    finally:
        for sock in sockets:
            sock.close()


def _owned(inspect: Callable[[str], Mapping[str, Any]], container: str, run_id: str) -> bool:
    state = dict(inspect(container))
    labels = ((state.get("Config") or {}).get("Labels") or {})
    return (
        labels.get("arc.shadow_screen.schema") == SCHEMA
        and labels.get("arc.shadow_screen.run_id") == run_id
        and labels.get("arc.shadow_screen.stage") == "qwen38"
    )


def _create_command(plan: Mapping[str, Any], identity: Mapping[str, Any]) -> list[str]:
    server = plan["server"]
    labels = {
        "arc.shadow_screen.schema": SCHEMA,
        "arc.shadow_screen.run_id": plan["run_id"],
        "arc.shadow_screen.stage": "qwen38",
    }
    command = [
        "sudo", "docker", "create", "--name", str(server["container_name"]),
        "--gpus", "all", "--ipc", "host", "--network", "host", "--entrypoint", "vllm",
    ]
    for key, value in labels.items():
        command.extend(["--label", f"{key}={value}"])
    for mount in identity["mounts"]:
        command.extend(["-v", f"{mount['source']}:{mount['destination']}:ro"])
    for env in identity.get("forwarded_env", []):
        if isinstance(env, str) and env.startswith(SAFE_ENV_PREFIXES):
            command.extend(["-e", env])
    command.extend([identity["image_id"], "serve", *identity["server_command_args"]])
    return command


def _container_identity(source: Mapping[str, Any], server: Mapping[str, Any]) -> dict[str, Any]:
    # The queue helper intentionally omits source Config from its identity.
    # Forward and persist only the small allow-list of non-secret runtime
    # flags; never write the source container's complete environment to 8T.
    identity = derive_stage_identity(source, server)
    config = source.get("Config") or {}
    identity["forwarded_env"] = [
        value for value in list(config.get("Env") or [])
        if isinstance(value, str) and value.startswith(SAFE_ENV_PREFIXES)
    ]
    return identity


def _run_screen(entry: Mapping[str, Any], runner: Path, python: str, log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [python, "-u", str(runner), "run", "--config", str(entry["path"])]
    _atomic_json(log.with_suffix(".command.json"), {"argv": command, "sha256": sha256_json(command)})
    with log.open("w", encoding="utf-8") as stream:
        return subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode


def _ssh_base(plan: Mapping[str, Any]) -> list[str]:
    remote = plan["remote"]
    return [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=12",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=2",
        "-o", "IdentitiesOnly=yes",
        "-i", str(remote["ssh_key"]),
        str(remote["host"]),
    ]


def _remote_run(plan: Mapping[str, Any], argv: Sequence[str], *, check: bool = False,
                timeout: float | None = 30.0) -> subprocess.CompletedProcess[str]:
    if not argv or any("\x00" in str(item) for item in argv):
        raise QueueError("remote command contains an invalid argument")
    command = " ".join(shlex.quote(str(item)) for item in argv)
    return subprocess.run(
        _ssh_base(plan) + [command],
        check=check,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _remote_inspect(plan: Mapping[str, Any], container: str) -> dict[str, Any]:
    result = _remote_run(plan, ["sudo", "docker", "inspect", container], check=False)
    if result.returncode != 0:
        combined = (result.stdout + result.stderr).lower()
        if "no such object" in combined or "no such container" in combined:
            raise FileNotFoundError(container)
        raise QueueError(f"remote docker inspect failed for {container}: {result.stderr.strip()}")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise QueueError(f"remote docker inspect was not JSON: {exc}") from exc
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], Mapping):
        raise QueueError(f"remote docker inspect returned an unexpected object for {container}")
    return dict(payload[0])


def _remote_file_exists(plan: Mapping[str, Any], path: str) -> bool:
    if not isinstance(path, str) or not path.startswith("/"):
        raise QueueError("remote marker path must be absolute")
    result = _remote_run(plan, ["test", "-f", path], check=False)
    if result.returncode == 0:
        return True
    if result.returncode == 1 and not result.stderr.strip():
        return False
    raise QueueError(f"remote marker observation failed for {path}: {result.stderr.strip()}")


def _remote_gpu_query(plan: Mapping[str, Any]) -> str:
    result = _remote_run(
        plan,
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        check=False,
    )
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, "remote nvidia-smi", output=result.stdout, stderr=result.stderr)
    return result.stdout


def _remote_port_is_free(plan: Mapping[str, Any], port: int) -> bool:
    result = _remote_run(plan, ["ss", "-ltnH"], check=False)
    if result.returncode != 0:
        raise QueueError(f"remote port observation failed: {result.stderr.strip()}")
    return re.search(rf":{int(port)}\b", result.stdout) is None


def _start_tunnel(plan: Mapping[str, Any], output: Path) -> subprocess.Popen[Any]:
    remote = plan["remote"]
    local_port = int(remote["tunnel_local_port"])
    remote_port = int(remote["model_port"])
    command = _ssh_base(plan)[:-1] + [
        "-o", "ExitOnForwardFailure=yes",
        "-N", "-L", f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}", str(remote["host"]),
    ]
    log = (output / "ssh_tunnel.log").open("w", encoding="utf-8")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    # A tunnel process that exits immediately is a hard failure.  Readiness of
    # the model itself is checked separately through the local forwarded port.
    time.sleep(0.25)
    if process.poll() is not None:
        log.close()
        raise QueueError(f"SSH tunnel exited during startup with {process.returncode}")
    log.close()
    return process


def _terminate_tunnel(process: subprocess.Popen[Any]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def _cleanup_owned(plan: Mapping[str, Any], container: str,
                   inspect: Callable[[str], Mapping[str, Any]],
                   remote_run: Callable[[Sequence[str]], subprocess.CompletedProcess[str]]) -> None:
    if not _owned(inspect, container, plan["run_id"]):
        raise QueueError(f"refusing to clean an unowned remote container: {container}")
    remote_run(["sudo", "docker", "stop", "--time", "30", container])
    # Recheck ownership after stop before removing the exact name.  No -f and
    # no wildcard/container-family cleanup are permitted.
    if not _owned(inspect, container, plan["run_id"]):
        raise QueueError(f"remote container ownership changed before removal: {container}")
    remote_run(["sudo", "docker", "rm", container])


def _wait_predecessor(plan: Mapping[str, Any], output: Path,
                      remote_file: Callable[[str], bool],
                      sleep: Callable[[float], None] = time.sleep) -> None:
    predecessor = plan["predecessor"]
    prior = str(predecessor["path"]).rstrip("/")
    terminal = f"{prior}/{predecessor['terminal_marker']}"
    success = f"{prior}/{predecessor['success_marker']}"
    failed = f"{prior}/FAILED"
    while not remote_file(terminal):
        _status(output, plan, "waiting_for_predecessor", predecessor=prior, checks_remote=True)
        sleep(5)
    if not remote_file(success) or remote_file(failed):
        _status(output, plan, "blocked_predecessor", predecessor=prior, checks_remote=True)
        raise QueueError("predecessor reached TERMINAL without a successful COMPLETED marker")
    _status(output, plan, "predecessor_succeeded", predecessor=prior, checks_remote=True)


def run_queue(plan_path: Path, *, inspect: Callable[[str], Mapping[str, Any]] | None = None,
              gpu_query: Callable[[], str] | None = None,
              sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    # Every Docker, GPU, source-container, and predecessor observation below
    # is routed through the explicit GH200 SSH target.  The local machine is
    # used only for the 8T plan/configs, the screen process, and its tunnel.
    raw_plan = _read_json(_regular(plan_path, "PLAN.json"), "PLAN.json")
    if not isinstance(raw_plan, Mapping):
        raise QueueError("PLAN.json must contain an object")
    remote_plan = dict(raw_plan)
    remote_inspect = lambda container: _remote_inspect(remote_plan, container)
    admission = validate_plan(plan_path, check_source=True, inspect=remote_inspect)
    plan = admission["plan"]
    output = admission["output"]
    if output.exists() and any((output / marker).exists() for marker in ("STARTED", "TERMINAL", "RESULT.json")):
        raise QueueError(f"queue already has lifecycle markers: {output}")
    output.mkdir(parents=True, exist_ok=True)
    _atomic_json(output / "ADMISSION.json", {
        "schema": "arc2-shadow-screen-queue-admission-v1",
        "plan_sha256": sha256_file(plan_path),
        "runner_sha256": admission["runner"].stat().st_size and sha256_file(admission["runner"]),
        "screen_config_count": 2,
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "observed_unix": time.time(),
    })
    remote_file = lambda path: _remote_file_exists(plan, path)
    _wait_predecessor(plan, output, remote_file=remote_file, sleep=sleep)
    wait_for_empty_gpu(output, query=(gpu_query or (lambda: _remote_gpu_query(plan))), sleep=sleep)
    if not _port_is_free(int(plan["model_port"])):
        raise QueueError(f"local tunnel port is already in use: {plan['model_port']}")
    if not _remote_port_is_free(plan, int(plan["model_port"])):
        raise QueueError(f"remote model port is already in use: {plan['model_port']}")
    _atomic_text(output / "STARTED", f"{time.time():.6f}\n")
    _status(output, plan, "starting_owned_server")
    container_created = False
    tunnel: subprocess.Popen[Any] | None = None
    container = str(plan["server"]["container_name"])
    overall: dict[str, Any] = {
        "schema": "arc2-shadow-screen-queue-result-v1",
        "run_id": plan["run_id"],
        "status": "running",
        "screen_results": [],
        "query_labels_deployed": False,
        "query_outputs_available": False,
        "official_score_claimed": False,
    }
    try:
        inspect = remote_inspect
        def remote_checked(argv: Sequence[str], log_name: str) -> subprocess.CompletedProcess[str]:
            result = _remote_run(plan, argv, check=False)
            (output / log_name).write_text(result.stdout + result.stderr, encoding="utf-8")
            if result.returncode != 0:
                raise QueueError(f"remote command failed ({result.returncode}): {' '.join(argv)}")
            return result

        try:
            inspect(container)
        except FileNotFoundError:
            pass
        else:
            raise QueueError(f"owned container name already exists: {container}")
        source = inspect_source_container(str(plan["server"]["source_container"]), inspect=inspect)
        identity = _container_identity(source, plan["server"])
        _atomic_json(output / "SERVER_IDENTITY.json", identity)
        create_command = _create_command(plan, identity)
        _atomic_json(output / "SERVER_CREATE_COMMAND.json", {"argv": create_command, "sha256": sha256_json(create_command)})
        remote_checked(create_command, "container_create.log")
        container_created = True
        remote_checked(["sudo", "docker", "start", container], "container_start.log")
        tunnel = _start_tunnel(plan, output)
        started = time.time()
        wait_for_model(
            f"http://127.0.0.1:{plan['model_port']}", container, output, started,
            # wait_for_model expects the Docker inner State object, while the
            # ownership and source checks intentionally retain full inspect.
            inspect=lambda name: dict(inspect(name).get("State") or {}),
        )
        _status(output, plan, "server_ready", container=container)
        for item in admission["configs"]:
            seed = item["entry"]["seed"]
            _status(output, plan, "running_screen", seed=seed, config=str(item["path"]))
            log = output / f"screen_seed{seed}.log"
            exit_code = _run_screen(item, admission["runner"], str(plan["screen_python"]), log)
            config_root = Path(item["entry"]["output_root"])
            summary_path = config_root / "SUMMARY.json"
            summary = _read_json(summary_path, f"screen seed {seed} summary") if summary_path.exists() else None
            if exit_code != 0 or not isinstance(summary, Mapping) or summary.get("status") != "complete":
                raise QueueError(f"screen seed {seed} failed: exit={exit_code}, summary={summary}")
            overall["screen_results"].append({
                "seed": seed,
                "config": str(item["path"]),
                "config_sha256": item["entry"]["config_sha256"],
                "summary_sha256": sha256_file(summary_path),
                "exit_code": exit_code,
            })
        overall["status"] = "complete"
        return overall
    except Exception as exc:
        overall["status"] = "failed"
        overall["error"] = f"{type(exc).__name__}: {exc}"
        _atomic_text(output / "FAILED", overall["error"] + "\n")
        raise
    finally:
        cleanup_error = None
        if container_created:
            try:
                _cleanup_owned(
                    plan,
                    container,
                    inspect=inspect,
                    remote_run=lambda argv: remote_checked(argv, "cleanup.log"),
                )
            except Exception as exc:
                cleanup_error = f"{type(exc).__name__}: {exc}"
                overall["cleanup_error"] = cleanup_error
                if overall.get("status") == "complete":
                    overall["status"] = "failed"
                    _atomic_text(output / "FAILED", cleanup_error + "\n")
        if tunnel is not None:
            _terminate_tunnel(tunnel)
        if overall.get("status") == "complete" and cleanup_error is None:
            # Publish success only after the owned remote server is gone.  A
            # cleanup failure must never leave both COMPLETED and FAILED.
            _atomic_text(output / "COMPLETED", f"{time.time():.6f}\n")
        elif overall.get("status") != "complete":
            _atomic_text(output / "FAILED", overall.get("error", "queue failed") + "\n")
        overall["terminal_unix"] = time.time()
        _atomic_json(output / "RESULT.json", overall)
        _atomic_text(output / "TERMINAL", f"{overall['terminal_unix']:.6f}\n")
        _status(output, plan, "terminal", outcome=overall.get("status"), result=overall)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate-only", help="read-only plan/config/source validation")
    validate.add_argument("--plan", required=True)
    validate.add_argument("--inspect-source", action="store_true")
    run = sub.add_parser("run", help="wait gates, run both screens, and clean the owned server")
    run.add_argument("--plan", required=True)
    args = parser.parse_args(argv)
    if args.command == "validate-only":
        if args.inspect_source:
            raw = _read_json(_regular(Path(args.plan), "PLAN.json"), "PLAN.json")
            if not isinstance(raw, Mapping):
                raise QueueError("PLAN.json must contain an object")
            result = validate_plan(
                Path(args.plan),
                check_source=True,
                inspect=lambda container: _remote_inspect(dict(raw), container),
            )
        else:
            result = validate_plan(Path(args.plan), check_source=False)
        print(json.dumps({"status": "valid", "plan": str(Path(args.plan).resolve()),
                          "screen_config_count": len(result["configs"]),
                          "gpu_action": False}, sort_keys=True))
        return 0
    result = run_queue(Path(args.plan))
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
