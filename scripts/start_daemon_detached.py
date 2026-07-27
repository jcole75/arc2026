#!/usr/bin/env python3
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PYTHON_BIN = ROOT_DIR / ".venv" / "bin" / "python"
DAEMON_SCRIPT = ROOT_DIR / "scripts" / "run_10k_daemon.py"
LOG_FILE = ROOT_DIR / "daemon.log"

with open(LOG_FILE, "a") as logf:
    proc = subprocess.Popen(
        [str(PYTHON_BIN), "-u", str(DAEMON_SCRIPT)],
        stdout=logf,
        stderr=subprocess.STDOUT,
        cwd=str(ROOT_DIR),
        start_new_session=True
    )

print(f"✅ Daemon process successfully launched in detached session (PID: {proc.pid})")
