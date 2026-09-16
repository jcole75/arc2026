#!/usr/bin/env python3
"""Own the prepared 27B server/proxy and invoke the status-aware coder arm.

The default is validation-only.  ``--run`` is the sole lifecycle path and is
intended for the parent dispatcher after it has reviewed the prepared bundle.
The controller derives an owned read-only Docker server from the frozen source
``server_profile`` and then invokes the prepared coder arm; it never reads or
scores query answers.  The whole coder stage, including server and proxy
startup after ``STARTED``, has one 3600-second global horizon.  Per-task
timeouts remain disabled; a cutoff writes ``BUDGET_RESULT.json`` with
``budget_censored`` and retains the output-first checkpoints.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request


SCHEMA = "opencode-teacher-analysis-27b-server-controller-v1"
SAFE_ENV_PREFIXES = ("VLLM_", "HF_HUB_OFFLINE=", "TRANSFORMERS_OFFLINE=")
CODER_BUDGET_SECONDS = 3600.0
PROCESS_TERM_GRACE_SECONDS = 15.0


class ControllerError(RuntimeError):
    """Raised when the frozen server/coder contract is not safe to run."""


class BudgetExpired(ControllerError):
    """The startup-inclusive coder budget expired before natural completion."""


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


def _write_json(path: Path, value: dict) -> None:
    """Publish a complete status/receipt file without deleting checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_status(root: Path, status: str, **fields) -> None:
    _write_json(root / "STATUS.json", {
        "schema": "opencode-teacher-analysis-27b-status-v1",
        "status": status,
        "observed_unix": time.time(),
        **fields,
    })


def _process_group_exists(pid: int) -> bool:
    try:
        os.killpg(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _proc_info(pid: int) -> dict | None:
    """Read the identity fields needed for a narrow owned-process walk."""
    try:
        raw = (Path("/proc") / str(int(pid)) / "stat").read_text(encoding="utf-8")
        end = raw.rfind(")")
        if end < 0:
            return None
        fields = raw[end + 1 :].strip().split()
        return {
            "pid": int(pid),
            "state": fields[0],
            "ppid": int(fields[1]),
            "pgrp": int(fields[2]),
            "session": int(fields[3]),
            "start_ticks": int(fields[19]),
        }
    except (OSError, ValueError, IndexError):
        return None


def _owned_descendants(root: dict) -> dict[int, dict]:
    """Find descendants by parent identity, including children in new sessions."""
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return {}
    by_parent: dict[int, list[dict]] = {}
    for entry in entries:
        if not entry.name.isdigit():
            continue
        info = _proc_info(int(entry.name))
        if info is not None:
            by_parent.setdefault(info["ppid"], []).append(info)
    found: dict[int, dict] = {}
    pending = [int(root["pid"])]
    while pending:
        parent = pending.pop()
        for info in by_parent.get(parent, []):
            pid = int(info["pid"])
            if pid in found:
                continue
            found[pid] = info
            pending.append(pid)
    return found


def _identity_alive(info: dict) -> bool:
    current = _proc_info(int(info["pid"]))
    return (
        current is not None
        and current["start_ticks"] == info["start_ticks"]
        and current.get("state") != "Z"
    )


def _signal_identity(info: dict, signum: signal.Signals) -> bool:
    """Signal a PID only while its recorded process start identity matches."""
    current = _proc_info(int(info["pid"]))
    if current is None or current["start_ticks"] != info["start_ticks"]:
        return False
    try:
        os.kill(int(info["pid"]), signum)
    except ProcessLookupError:
        return False
    return True


def terminate_owned_process_group(process: subprocess.Popen, *, grace: float = PROCESS_TERM_GRACE_SECONDS) -> dict:
    """Stop an owned session and descendants, including descendants in new sessions."""
    pid = int(process.pid)
    root = _proc_info(pid)
    targets: dict[int, dict] = {pid: root} if root is not None else {}
    if root is not None:
        targets.update(_owned_descendants(root))
    details = {
        "pid": pid,
        "root_start_ticks": root["start_ticks"] if root is not None else None,
        "descendant_pids": sorted(key for key in targets if key != pid),
        "term_sent": False,
        "kill_sent": False,
        "group_gone": False,
        "descendants_gone": False,
    }
    # Signal descendants first.  The direct coder child starts the fallback in
    # its own session, so killpg(root_pid, ...) alone would leave it running.
    for info in list(targets.values()):
        details["term_sent"] = _signal_identity(info, signal.SIGTERM) or details["term_sent"]
    if root is not None and root["pgrp"] == pid:
        try:
            os.killpg(pid, signal.SIGTERM)
            details["term_sent"] = True
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + max(0.0, float(grace))
    while time.monotonic() < deadline:
        if root is not None and _identity_alive(root):
            targets.update(_owned_descendants(root))
        if process.poll() is not None:
            try:
                process.wait(timeout=0)
            except subprocess.TimeoutExpired:
                pass
        if not any(_identity_alive(info) for info in targets.values()):
            break
        time.sleep(0.2)
    if root is not None and root["pgrp"] == pid and _process_group_exists(pid):
        try:
            os.killpg(pid, signal.SIGKILL)
            details["kill_sent"] = True
        except ProcessLookupError:
            pass
    # Rewalk before escalation to catch a child that was still starting when
    # the first snapshot was taken; all targets remain bound to start_ticks.
    if root is not None and _identity_alive(root):
        targets.update(_owned_descendants(root))
    for info in list(targets.values()):
        details["kill_sent"] = _signal_identity(info, signal.SIGKILL) or details["kill_sent"]
    reap_deadline = time.monotonic() + max(1.0, min(5.0, float(grace)))
    while time.monotonic() < reap_deadline:
        if process.poll() is not None:
            try:
                process.wait(timeout=0)
            except subprocess.TimeoutExpired:
                pass
        if not any(_identity_alive(info) for info in targets.values()):
            break
        time.sleep(0.1)
    try:
        process.wait(timeout=max(1.0, min(5.0, float(grace))))
    except subprocess.TimeoutExpired:
        # The group signal above is the ownership boundary.  Keep the receipt
        # truthful if a platform delays reaping the leader.
        pass
    details["returncode"] = process.poll()
    details["group_gone"] = not _process_group_exists(pid)
    details["descendants_gone"] = not any(_identity_alive(info) for info in targets.values() if info["pid"] != pid)
    details["survivor_pids"] = sorted(
        int(info["pid"]) for info in targets.values() if _identity_alive(info)
    )
    return details


def load_plan(bundle: Path) -> tuple[dict, dict]:
    bundle = bundle.resolve()
    try:
        subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle,
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ControllerError(f"bundle manifest validation failed: {exc}") from exc
    plan = _read(bundle / "PLAN.json", "PLAN.json")
    if not isinstance(plan, dict) or plan.get("schema") != "opencode-teacher-analysis-to-27b-plan-v1":
        raise ControllerError("unexpected teacher-analysis plan schema")
    if plan.get("status_at_freeze") != "prepared_not_dispatched":
        raise ControllerError("plan is not a prepared, undispatched pilot")
    profile = plan.get("server_profile")
    if not isinstance(profile, dict):
        raise ControllerError("plan has no frozen server profile")
    argv = profile.get("expected_server_argv")
    if not isinstance(argv, list) or _sha_json(argv) != profile.get("expected_server_argv_sha256"):
        raise ControllerError("frozen server argv/hash mismatch")
    if profile.get("model_id") != "qwen38-nvfp4" or profile.get("model_port") != 8006 or profile.get("capture_port") != 8007:
        raise ControllerError("unexpected 27B model or port binding")
    if plan.get("concurrency") != 15 or plan.get("context_size") != 262144 or plan.get("output_limit") != 32768:
        raise ControllerError("coder policy differs from the prepared 27B control")
    if plan.get("coder_startup_inclusive_budget_seconds") != CODER_BUDGET_SECONDS:
        raise ControllerError("coder startup-inclusive budget differs from the prepared 27B control")
    if plan.get("startup_inclusive_budget_seconds") != CODER_BUDGET_SECONDS:
        raise ControllerError("startup-inclusive budget alias differs from the prepared 27B control")
    if plan.get("no_task_timeout") is not True:
        raise ControllerError("per-task timeout must remain disabled")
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
               "--label", f"arc.teacher_analysis.run_id={run_id}", "--label", f"arc.teacher_analysis.stage=coder27"]
    for mount in identity["mounts"]:
        command.extend(["-v", f"{mount['source']}:{mount['destination']}:ro"])
    for value in (source.get("Config") or {}).get("Env") or []:
        if isinstance(value, str) and value.startswith(SAFE_ENV_PREFIXES):
            command.extend(["-e", value])
    expected = profile["expected_server_argv"]
    command.extend([profile["expected_image_id"], "serve", *expected[2:]])
    return command


def _wait_health(base: str, *, cutoff_unix: float) -> None:
    while time.time() < cutoff_unix:
        try:
            with urllib.request.urlopen(base + "/health", timeout=2):
                return
        except OSError:
            time.sleep(min(3.0, max(0.1, cutoff_unix - time.time())))
    raise BudgetExpired("27B server startup reached the coder budget")


def _wait_proxy(proxy: subprocess.Popen, log_path: Path, *, cutoff_unix: float) -> None:
    while time.time() < cutoff_unix:
        if proxy.poll() is not None:
            raise ControllerError("capture proxy exited during startup")
        try:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            log_text = ""
        if "capture_proxy_ready" in log_text:
            return
        time.sleep(min(1.0, max(0.1, cutoff_unix - time.time())))
    raise BudgetExpired("capture proxy startup reached the coder budget")


def _run_coder_with_budget(arm: list[str], log_path: Path, *, cutoff_unix: float) -> tuple[int | None, dict]:
    """Run the coder in its own session and preserve its incremental outputs on cutoff."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            arm,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        while True:
            returncode = process.poll()
            if returncode is not None:
                return returncode, {
                    "pid": int(process.pid),
                    "returncode": returncode,
                    "budget_censored": False,
                    "process_group_cleanup": {"group_gone": not _process_group_exists(process.pid)},
                }
            if time.time() >= cutoff_unix:
                cleanup = terminate_owned_process_group(process)
                return process.poll(), {
                    "pid": int(process.pid),
                    "returncode": process.poll(),
                    "budget_censored": True,
                    "process_group_cleanup": cleanup,
                }
            time.sleep(min(1.0, max(0.1, cutoff_unix - time.time())))


def coder_argv(bundle: Path, plan: dict) -> list[str]:
    root = bundle.parent
    profile = plan["server_profile"]
    return [plan.get("python") or "/lambda/nfs/east-3/arc2026-drm/venv/bin/python", "-u",
            str(bundle / "scripts/run_teacher_analysis_to_27b_coder.py"),
            "--challenges", str(bundle / "challenges.json"),
            "--teacher-analysis-handoff", str(bundle / "teacher_analysis_handoff.json"),
            "--panel-sha256", plan["challenge_sha256"],
            "--analysis-handoff-sha256", plan["teacher_analysis_handoff_sha256"],
            "--nvarc-submission", str(bundle / "empty_baseline.json"),
            "--output", str(root / "coder27" / "output"),
            "--scratch-root", str(root / "coder27" / "scratch"),
            "--base-url", f"http://127.0.0.1:{profile['capture_port']}",
            "--model-id", profile["model_id"], "--arm-name", "teacher_analysis_to_27b",
            "--fallback-script", str(bundle / "scripts/run_nvarc_opencode_fallback.py"),
            "--python-executable", plan.get("python") or "/lambda/nfs/east-3/arc2026-drm/venv/bin/python",
            "--repo-root", str(bundle), "--opencode-bin", plan.get("opencode") or "/home/ubuntu/.opencode/bin/opencode",
            "--bwrap-bin", plan.get("bwrap") or "/usr/bin/bwrap", "--board-encoding", "digits",
            "--seed", str(plan["seed"]), "--concurrency", "15", "--context-size", "262144",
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
        if any((root / marker).exists() for marker in (
            "STARTED", "COMPLETED", "TERMINAL", "BUDGET_RESULT.json", "BUDGET_CENSORED", "FAILED"
        )):
            raise ControllerError("controller output already contains a terminal or started marker")
        started_unix = time.time()
        cutoff_unix = started_unix + CODER_BUDGET_SECONDS
        (root / "STARTED").write_text(str(started_unix), encoding="utf-8")
        _write_status(root, "starting", run_id=plan["run_id"], started_unix=started_unix,
                      cutoff_unix=cutoff_unix, startup_inclusive_budget_seconds=CODER_BUDGET_SECONDS,
                      no_task_timeout=True)
        container = profile["container_name"]
        proxy = None
        created_container = False
        budget_reason = None
        coder_details = None
        terminal_unix = None
        try:
            if subprocess.run(["sudo", "docker", "inspect", container], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode == 0:
                raise ControllerError("owned server container name already exists")
            _write_status(root, "server_starting", run_id=plan["run_id"], started_unix=started_unix,
                          cutoff_unix=cutoff_unix, startup_inclusive_budget_seconds=CODER_BUDGET_SECONDS,
                          no_task_timeout=True)
            subprocess.run(create, check=True, stdout=(root / "server_create.log").open("w"))
            created_container = True
            subprocess.run(["sudo", "docker", "start", container], check=True,
                           stdout=(root / "server_start.log").open("w"))
            _wait_health(f"http://127.0.0.1:{profile['model_port']}", cutoff_unix=cutoff_unix)
            _write_status(root, "server_ready", run_id=plan["run_id"], started_unix=started_unix,
                          cutoff_unix=cutoff_unix, startup_inclusive_budget_seconds=CODER_BUDGET_SECONDS,
                          no_task_timeout=True)
            proxy_cmd = [plan.get("python") or sys.executable, "-u", str(bundle / "scripts/capture_openai_http_traffic.py"),
                         "--listen-host", "127.0.0.1", "--listen-port", str(profile["capture_port"]),
                         "--upstream-host", "127.0.0.1", "--upstream-port", str(profile["model_port"]),
                         "--capture-root", str(root / "coder27" / "http_capture")]
            proxy = subprocess.Popen(proxy_cmd, stdout=(root / "proxy.log").open("w"),
                                     stderr=subprocess.STDOUT, start_new_session=True)
            _wait_proxy(proxy, root / "proxy.log", cutoff_unix=cutoff_unix)
            _write_status(root, "coder_running", run_id=plan["run_id"], started_unix=started_unix,
                          cutoff_unix=cutoff_unix, startup_inclusive_budget_seconds=CODER_BUDGET_SECONDS,
                          coder_output=str(root / "coder27" / "output"),
                          coder_scratch=str(root / "coder27" / "scratch"), no_task_timeout=True)
            coder_exit_code, coder_details = _run_coder_with_budget(
                arm, root / "coder27" / "coder.log", cutoff_unix=cutoff_unix
            )
            result["coder_exit_code"] = coder_exit_code
            if coder_details.get("budget_censored"):
                budget_reason = "coder_startup_inclusive_budget_cutoff"
            elif coder_exit_code != 0:
                raise ControllerError(f"coder arm exited {coder_exit_code}")
            else:
                (root / "COMPLETED").write_text(str(time.time()), encoding="utf-8")
                _write_status(root, "completed", run_id=plan["run_id"], started_unix=started_unix,
                              cutoff_unix=cutoff_unix, startup_inclusive_budget_seconds=CODER_BUDGET_SECONDS,
                              coder_exit_code=coder_exit_code, no_task_timeout=True)
        except BudgetExpired as exc:
            budget_reason = str(exc)
        except Exception as exc:
            result["error"] = str(exc)
            (root / "FAILED").write_text(str(exc) + "\n", encoding="utf-8")
            _write_status(root, "failed", run_id=plan["run_id"], started_unix=started_unix,
                          cutoff_unix=cutoff_unix, startup_inclusive_budget_seconds=CODER_BUDGET_SECONDS,
                          error=str(exc), no_task_timeout=True)
            raise
        finally:
            if proxy is not None:
                terminate_owned_process_group(proxy, grace=10.0)
            if created_container:
                subprocess.run(["sudo", "docker", "logs", container], stdout=(root / "server.log").open("w"),
                               stderr=subprocess.STDOUT, check=False)
                subprocess.run(["sudo", "docker", "rm", "-f", container], stdout=(root / "server_remove.log").open("w"),
                               stderr=subprocess.STDOUT, check=False)
            terminal_unix = time.time()
            (root / "TERMINAL").write_text(str(terminal_unix), encoding="utf-8")
        if budget_reason is not None:
            budget_result = {
                "schema": "opencode-teacher-analysis-27b-budget-result-v1",
                "status": "budget_censored",
                "run_id": plan["run_id"],
                "plan_sha256": _sha_bytes((bundle / "PLAN.json").read_bytes()),
                "started_unix": started_unix,
                "cutoff_unix": cutoff_unix,
                "terminal_unix": terminal_unix,
                "observed_unix": time.time(),
                "startup_inclusive_budget_seconds": CODER_BUDGET_SECONDS,
                "reason": budget_reason,
                "budget_censored": True,
                "natural_completion": False,
                "completed_marker_observed": (root / "COMPLETED").is_file(),
                "failed_marker_observed": (root / "FAILED").is_file(),
                "coder": coder_details,
                "incremental_output_paths": {
                    "output": str(root / "coder27" / "output"),
                    "scratch": str(root / "coder27" / "scratch"),
                    "http_capture": str(root / "coder27" / "http_capture"),
                },
                "query_labels_deployed": False,
                "query_outputs_available": False,
                "no_task_timeout": True,
            }
            if budget_result["completed_marker_observed"] or budget_result["failed_marker_observed"]:
                raise ControllerError("budget classification collided with completed or failed marker")
            _write_json(root / "BUDGET_RESULT.json", budget_result)
            (root / "BUDGET_CENSORED").write_text(str(terminal_unix), encoding="utf-8")
            _write_status(root, "budget_censored", **{
                key: value for key, value in budget_result.items() if key != "status"
            })
            result.update({"status": "budget_censored", "budget_result": budget_result,
                           "coder_exit_code": (coder_details or {}).get("returncode")})
        else:
            result["status"] = "completed"
            result["terminal_unix"] = terminal_unix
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
