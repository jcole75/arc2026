#!/usr/bin/env python3
"""Own the prepared 9B server/proxy and invoke the status-aware coder arm.

The default is validation-only.  ``--run`` is the sole lifecycle path and is
intended for the parent dispatcher after it has reviewed the prepared bundle.
The controller derives an owned read-only Docker server from the frozen 9B
``server_profile`` and then invokes the prepared coder arm; it never reads or
scores query answers.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request


SCHEMA = "opencode-teacher-analysis-9b-server-controller-v1"
SAFE_ENV_PREFIXES = ("VLLM_", "HF_HUB_OFFLINE=", "TRANSFORMERS_OFFLINE=")


class ControllerError(RuntimeError):
    """Raised when the frozen server/coder contract is not safe to run."""


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha_json(value) -> str:
    return _sha_bytes(_canonical(value))


def _read(path: Path, label: str):
    if path.is_symlink() or not path.is_file():
        raise ControllerError(f"{label} must be a regular file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ControllerError(f"invalid {label}: {exc}") from exc


def load_plan(bundle: Path) -> tuple[dict, dict]:
    bundle = bundle.resolve()
    try:
        subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle,
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ControllerError(f"bundle manifest validation failed: {exc}") from exc
    plan = _read(bundle / "PLAN.json", "PLAN.json")
    if not isinstance(plan, dict) or plan.get("schema") != "opencode-teacher-analysis-to-9b-plan-v1":
        raise ControllerError("unexpected teacher-analysis plan schema")
    if plan.get("status_at_freeze") != "prepared_not_dispatched":
        raise ControllerError("plan is not a prepared, undispatched pilot")
    profile = plan.get("server_profile")
    if not isinstance(profile, dict):
        raise ControllerError("plan has no frozen server profile")
    argv = profile.get("expected_server_argv")
    if not isinstance(argv, list) or _sha_json(argv) != profile.get("expected_server_argv_sha256"):
        raise ControllerError("frozen server argv/hash mismatch")
    if profile.get("model_id") != "qwen35-9b" or profile.get("model_port") != 8006 or profile.get("capture_port") != 8007:
        raise ControllerError("unexpected 9B model or port binding")
    if plan.get("concurrency") != 15 or plan.get("context_size") != 131072 or plan.get("output_limit") != 32768:
        raise ControllerError("coder policy differs from the prepared 9B pilot")
    if plan.get("query_labels_deployed") is not False or plan.get("query_outputs_available") is not False:
        raise ControllerError("plan is not label-safe")
    return plan, profile


def _inspect_source(profile: dict) -> tuple[dict, dict]:
    source_name = profile.get("source_container")
    if not isinstance(source_name, str) or not source_name:
        raise ControllerError("server profile has no source container")
    try:
        raw = subprocess.check_output(["sudo", "docker", "inspect", source_name], text=True)
        objects = json.loads(raw)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        raise ControllerError(f"source container inspection failed: {exc}") from exc
    if not isinstance(objects, list) or len(objects) != 1 or not isinstance(objects[0], dict):
        raise ControllerError("source container inspection is not a single object")
    source = objects[0]
    config = source.get("Config") or {}
    if config.get("Entrypoint") != ["vllm", "serve"] or not isinstance(config.get("Cmd"), list):
        raise ControllerError("source container is not the frozen vLLM server")
    if source.get("Image") != profile.get("expected_image_id"):
        raise ControllerError("source image differs from the frozen server profile")
    mounts = source.get("Mounts")
    if not isinstance(mounts, list) or not mounts or any(
        not isinstance(m, dict) or m.get("Type") != "bind" or m.get("RW") is True or m.get("ReadOnly") is False
        for m in mounts
    ):
        raise ControllerError("source mounts are not read-only bind mounts")
    normalized = [{"source": m["Source"], "destination": m["Destination"], "read_only": True} for m in mounts]
    if _sha_json(normalized) != profile.get("expected_mounts_sha256"):
        raise ControllerError("source mounts differ from the frozen server profile")
    return source, {"mounts": normalized}


def server_create_argv(profile: dict, source: dict, identity: dict, run_id: str) -> list[str]:
    command = ["sudo", "docker", "create", "--name", profile["container_name"], "--gpus", "all",
               "--ipc", "host", "--network", "host", "--entrypoint", "vllm",
               "--label", f"arc.teacher_analysis.run_id={run_id}", "--label", f"arc.teacher_analysis.stage=coder9"]
    for mount in identity["mounts"]:
        command.extend(["-v", f"{mount['source']}:{mount['destination']}:ro"])
    for value in (source.get("Config") or {}).get("Env") or []:
        if isinstance(value, str) and value.startswith(SAFE_ENV_PREFIXES):
            command.extend(["-e", value])
    expected = profile["expected_server_argv"]
    command.extend([profile["expected_image_id"], "serve", *expected[2:]])
    return command


def _wait_health(base: str, *, timeout: float = 1800.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(base + "/health", timeout=2):
                return
        except OSError:
            time.sleep(3)
    raise ControllerError("9B server did not become healthy within the startup bound")


def coder_argv(bundle: Path, plan: dict) -> list[str]:
    root = bundle.parent
    profile = plan["server_profile"]
    return [plan.get("python") or "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
            str(bundle / "scripts/run_teacher_analysis_to_9b_coder.py"),
            "--challenges", str(bundle / "challenges.json"),
            "--teacher-analysis-handoff", str(bundle / "teacher_analysis_handoff.json"),
            "--panel-sha256", plan["challenge_sha256"],
            "--analysis-handoff-sha256", plan["teacher_analysis_handoff_sha256"],
            "--nvarc-submission", str(bundle / "empty_baseline.json"),
            "--output", str(root / "coder9" / "output"),
            "--scratch-root", str(root / "coder9" / "scratch"),
            "--base-url", f"http://127.0.0.1:{profile['capture_port']}",
            "--model-id", profile["model_id"], "--arm-name", "teacher_analysis_to_9b",
            "--fallback-script", str(bundle / "scripts/run_nvarc_opencode_fallback.py"),
            "--python-executable", plan.get("python") or "/lambda/nfs/east-3/arc2026-drm/venv/bin/python",
            "--repo-root", str(bundle), "--opencode-bin", plan.get("opencode") or "/home/ubuntu/.opencode/bin/opencode",
            "--bwrap-bin", plan.get("bwrap") or "/usr/bin/bwrap", "--board-encoding", "digits",
            "--seed", str(plan["seed"]), "--concurrency", "15", "--context-size", "131072",
            "--output-limit", "32768", "--opencode-variant", "xhigh", "--sandbox-network-mode", "isolated",
            "--opencode-sandbox"]


def run(bundle: Path, *, execute: bool) -> dict:
    plan, profile = load_plan(bundle)
    source, identity = _inspect_source(profile)
    create = server_create_argv(profile, source, identity, plan["run_id"])
    arm = coder_argv(bundle.resolve(), plan)
    result = {"schema": SCHEMA, "run_id": plan["run_id"], "prepared_only": not execute,
              "server_create_argv": create, "coder_argv": arm,
              "server_argv_sha256": profile["expected_server_argv_sha256"],
              "source_container": profile["source_container"], "owned_container": profile["container_name"],
              "query_labels_deployed": False, "query_outputs_available": False}
    if not execute:
        return result
    root = (bundle.parent).resolve()
    lock_path = root / "controller.lock"
    root.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ControllerError(f"controller already active: {exc}") from exc
        if (root / "STARTED").exists():
            raise ControllerError("controller output already has STARTED")
        (root / "STARTED").write_text(str(time.time()), encoding="utf-8")
        container = profile["container_name"]
        proxy = None
        created_container = False
        try:
            if subprocess.run(["sudo", "docker", "inspect", container], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode == 0:
                raise ControllerError("owned server container name already exists")
            subprocess.run(create, check=True, stdout=(root / "server_create.log").open("w"))
            created_container = True
            subprocess.run(["sudo", "docker", "start", container], check=True,
                           stdout=(root / "server_start.log").open("w"))
            _wait_health(f"http://127.0.0.1:{profile['model_port']}")
            proxy_cmd = [plan.get("python") or sys.executable, "-u", str(bundle / "scripts/capture_openai_http_traffic.py"),
                         "--listen-host", "127.0.0.1", "--listen-port", str(profile["capture_port"]),
                         "--upstream-host", "127.0.0.1", "--upstream-port", str(profile["model_port"]),
                         "--capture-root", str(root / "coder9" / "http_capture")]
            proxy = subprocess.Popen(proxy_cmd, stdout=(root / "proxy.log").open("w"), stderr=subprocess.STDOUT)
            for _ in range(120):
                if proxy.poll() is not None:
                    raise ControllerError("capture proxy exited during startup")
                if "capture_proxy_ready" in (root / "proxy.log").read_text(encoding="utf-8", errors="replace"):
                    break
                time.sleep(1)
            else:
                raise ControllerError("capture proxy did not become ready")
            result["coder_exit_code"] = subprocess.run(arm, check=False).returncode
            if result["coder_exit_code"] != 0:
                raise ControllerError(f"coder arm exited {result['coder_exit_code']}")
            (root / "COMPLETED").write_text(str(time.time()), encoding="utf-8")
        except Exception as exc:
            result["error"] = str(exc)
            (root / "FAILED").write_text(str(exc) + "\n", encoding="utf-8")
            raise
        finally:
            if proxy is not None:
                proxy.terminate()
                try:
                    proxy.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proxy.kill(); proxy.wait()
            if created_container:
                subprocess.run(["sudo", "docker", "logs", container], stdout=(root / "server.log").open("w"),
                               stderr=subprocess.STDOUT, check=False)
                subprocess.run(["sudo", "docker", "rm", "-f", container], stdout=(root / "server_remove.log").open("w"),
                               stderr=subprocess.STDOUT, check=False)
            (root / "TERMINAL").write_text(str(time.time()), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="perform the explicit server/coder lifecycle")
    args = parser.parse_args()
    try:
        result = run(args.bundle, execute=args.run)
    except (ControllerError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
