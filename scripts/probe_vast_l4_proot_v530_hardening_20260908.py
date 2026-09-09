#!/usr/bin/env python3
"""Run the repository's PRoot runtime and hidden-path guards on a remote host.

This is a model-free, label-free admission check. It deliberately calls the
same ``build_proot_*`` functions used by the OpenCode evaluator and records
their stdout/stderr, return codes, and the exact PRoot binary hash. It does not
start a model server or launch an ARC task.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run_guard(*, proot: Path, output: Path) -> int:
    from src.modules.opencode_arc_runner import (
        PROOT_NETWORK_POLICY,
        PROOT_RUNTIME_WRITE_DENIED_MARKER,
        build_proot_python_runtime_probe_command,
        build_proot_sandbox_command,
        proot_launcher_env,
    )

    version = subprocess.run(
        [str(proot), "--version"],
        capture_output=True,
        text=True,
        env=proot_launcher_env(),
        check=False,
        timeout=30,
    )
    parent = Path(tempfile.mkdtemp(prefix="proot-v530-hardening-"))
    parent.chmod(0o755)
    scratch = parent / "scratch"
    scratch.mkdir()
    scratch.chmod(0o755)
    canary = parent / "foreign-proc-fd-canary"
    canary.write_text("PROOT_FOREIGN_PROC_FD_CANARY\n", encoding="utf-8")
    canary.chmod(0o644)
    with canary.open("rb") as held:
        foreign_fd = f"/proc/{os.getpid()}/fd/{held.fileno()}"
        runtime_command = build_proot_python_runtime_probe_command(
            scratch_dir=scratch,
            proot_bin=str(proot),
            trusted_python_bin="/usr/bin/python3",
            trusted_python_prefix=None,
            proot_exposes_host_proc=True,
        )
        runtime = subprocess.run(
            runtime_command,
            capture_output=True,
            text=True,
            env=proot_launcher_env(),
            check=False,
            timeout=60,
        )
        hidden_source = (
            "import os\n"
            "from pathlib import Path\n"
            "assert Path('/workspace').is_dir()\n"
            "assert Path('/proc/self/maps').is_file()\n"
            "for hidden in ('/kaggle/input','/home','/root','/media'):\n"
            " assert not Path(hidden).exists(), hidden\n"
            "print('PROOT_HIDDEN_PATHS_BLOCKED=true')\n"
            f"foreign=Path({foreign_fd!r})\n"
            "try:\n"
            " foreign.read_bytes()\n"
            "except PermissionError:\n"
            " pass\n"
            "else:\n"
            " raise AssertionError('foreign proc fd was readable')\n"
            "print('PROOT_FOREIGN_PROC_FD_BLOCKED=true')\n"
        )
        hidden_command = build_proot_sandbox_command(
            scratch_dir=scratch,
            command=["/opt/arc-python/bin/python3", "-c", hidden_source],
            proot_bin=str(proot),
            network_policy=PROOT_NETWORK_POLICY,
            expose_host_proc_to_trusted_command=True,
            trusted_python_bin="/usr/bin/python3",
            trusted_python_prefix=None,
        )
        hidden = subprocess.run(
            hidden_command,
            capture_output=True,
            text=True,
            env=proot_launcher_env(),
            check=False,
            timeout=60,
        )
    receipt = {
        "schema": "vast_l4_proot_v530_hardening_probe.v1",
        "created_unix": time.time(),
        "proot": {
            "path": str(proot),
            "sha256": sha256(proot),
            "version_returncode": version.returncode,
            "version_stdout": version.stdout[-2000:],
            "version_stderr": version.stderr[-2000:],
        },
        "runtime_probe": {
            "returncode": runtime.returncode,
            "stdout": runtime.stdout[-4000:],
            "stderr": runtime.stderr[-4000:],
            "write_denied_marker": PROOT_RUNTIME_WRITE_DENIED_MARKER in runtime.stdout,
        },
        "hidden_probe": {
            "returncode": hidden.returncode,
            "stdout": hidden.stdout[-4000:],
            "stderr": hidden.stderr[-4000:],
            "hidden_paths_blocked": "PROOT_HIDDEN_PATHS_BLOCKED=true" in hidden.stdout,
            "foreign_proc_fd_blocked": "PROOT_FOREIGN_PROC_FD_BLOCKED=true" in hidden.stdout,
        },
        "validation": {
            "runtime_passed": runtime.returncode == 0 and PROOT_RUNTIME_WRITE_DENIED_MARKER in runtime.stdout,
            "hidden_paths_passed": hidden.returncode == 0 and "PROOT_HIDDEN_PATHS_BLOCKED=true" in hidden.stdout,
            "foreign_proc_fd_passed": hidden.returncode == 0 and "PROOT_FOREIGN_PROC_FD_BLOCKED=true" in hidden.stdout,
            "hardening_gate_passed": (
                runtime.returncode == 0
                and PROOT_RUNTIME_WRITE_DENIED_MARKER in runtime.stdout
                and hidden.returncode == 0
                and "PROOT_HIDDEN_PATHS_BLOCKED=true" in hidden.stdout
                and "PROOT_FOREIGN_PROC_FD_BLOCKED=true" in hidden.stdout
            ),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt["validation"], sort_keys=True))
    return 0 if receipt["validation"]["hardening_gate_passed"] else 1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--proot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    return run_guard(proot=args.proot, output=args.output)


if __name__ == "__main__":
    raise SystemExit(main())
