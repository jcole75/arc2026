#!/usr/bin/env python3
"""Dispatch one frozen teacher/coder control after its owned predecessor exits.

Runs on the GH200. No scoring, labels, stopping of workloads, or retries of
inference. Missing live observations cannot trigger a replacement launch.
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time


def write_state(path, **fields):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"observed_unix": time.time(), **fields}, indent=2)+"\n")
    temporary.replace(path)


def acquire_dispatch_lock(lock, state, **fields):
    """Keep a later queued experiment visible while an earlier owner runs."""
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            write_state(state, status="queued", waiting_dispatch_lock=True, **fields)
            time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predecessor", type=Path, required=True)
    parser.add_argument("--predecessor-pid", type=int, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    root = bundle.parent
    state = root / "QUEUE_STATUS.json"
    with (root / ".dispatch-owner.lock").open("a") as owner, (root.parent / ".teacher-control-dispatch.lock").open("a") as lock:
        # One queue process per run; later runs may wait for the shared GPU.
        # Reject a duplicate before it can replace the legitimate queue state.
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            acquire_dispatch_lock(lock, state, run_id=root.name,
                                  predecessor=str(args.predecessor),
                                  predecessor_pid=args.predecessor_pid)
            if (root / "STARTED").exists():
                raise RuntimeError("next run has already started; refusing redispatch")
            raw = (bundle / "PLAN.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != args.plan_sha256:
                raise RuntimeError("next frozen plan hash mismatch")
            commands = json.loads((bundle / "SERVER_COMMAND.json").read_text())
            proc = Path(f"/proc/{args.predecessor_pid}/cmdline")
            while True:
                try:
                    identity = proc.read_bytes()
                except FileNotFoundError:
                    identity = None
                if identity is not None and str(args.predecessor).encode() not in identity:
                    raise RuntimeError("predecessor PID identity changed; review required")
                terminal = (args.predecessor / "TERMINAL").is_file()
                if identity is None and terminal:
                    break
                write_state(state, status="queued", predecessor=str(args.predecessor),
                            predecessor_pid_live=identity is not None,
                            predecessor_terminal=terminal, run_id=root.name)
                time.sleep(15)
            subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=bundle, check=True)
            gpu_pids = subprocess.check_output([
                "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits",
            ], text=True).strip()
            if gpu_pids:
                raise RuntimeError("GPU compute processes remain; refusing conflicting launch")
            subprocess.run(commands["validate_argv"], check=True, stdout=subprocess.DEVNULL)
            write_state(state, status="dispatching", run_id=root.name)
            with (root / "controller.log").open("a") as output:
                child = subprocess.Popen(commands["controller_argv"], stdout=output, stderr=subprocess.STDOUT)
                write_state(state, status="running", run_id=root.name, controller_pid=child.pid,
                            dispatched_unix=time.time())
                result = child.wait()
            write_state(state, status="terminal", run_id=root.name, controller_pid=child.pid,
                        controller_exit_code=result)
        except Exception as exc:
            write_state(state, status="dispatch_failed", run_id=root.name, error=str(exc))
            raise


if __name__ == "__main__":
    main()
