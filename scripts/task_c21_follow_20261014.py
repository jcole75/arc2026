#!/usr/bin/env python3
"""Export the dedicated C21 contract's weight-free timing receipts while live."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    state = root / "state"
    prefix = [sys.executable, str(Path(__file__).with_name("task_c19_ssh_20261014.py"))]
    shared = ["--direct", "--state-dir", str(state), "--timeout", "60"]
    last_export = 0
    previous_phase = None
    while not (state / "finished.json").exists() and not (state / "attempt1/destroyed.json").exists():
        started = time.time()
        try:
            r = subprocess.run(prefix + ["run", *shared,
                "python3 /root/task_c10/task_c21_remote_20261014.py status"],
                capture_output=True, text=True, timeout=65, check=True)
            status = json.loads(r.stdout)
            with (root / "evidence/progress.jsonl").open("a") as out:
                out.write(json.dumps(status) + "\n")
            phase = json.dumps({child:{key:sorted(value) for key,value in status[child].items()}
                                for child in ("runs", "servers")}, sort_keys=True)
            terminal = "finished.json" in status or "failure.json" in status
            receipt = json.loads((state / "attempt1/rental.json").read_text())
            if terminal or phase != previous_phase or time.time()-last_export >= 240 or time.time()>receipt["destroy_by_unix"]-240:
                subprocess.run(prefix + ["run", *shared,
                    "python3 /root/task_c10/task_c21_remote_20261014.py archive"],
                    capture_output=True, text=True, timeout=65, check=True)
                temporary = root / "evidence/current_remote_artifacts.tmp.tgz"
                subprocess.run(prefix + ["pull", *shared, "/root/task_c10/artifacts.tgz", str(temporary)],
                    capture_output=True, text=True, timeout=65, check=True)
                with tarfile.open(temporary) as archive:
                    for member in archive.getmembers():
                        path = Path(member.name)
                        if (not member.isfile() or path.is_absolute() or ".." in path.parts
                                or path.parts[0] not in ("evidence", "servers", "runs")
                                or "model" in path.parts or "cache" in path.parts
                                or path.suffix in (".safetensors", ".pt", ".ckpt", ".gguf")):
                            raise RuntimeError("receipt archive contains a non-allowlisted member")
                    archive.extractall(root / "evidence/remote", filter="data")
                temporary.replace(root / "evidence/current_remote_artifacts.tgz")
                last_export = time.time()
            print(json.dumps(dict(unix=status["unix"], model_bytes=status["model_bytes"],
                                  runs=list(status["runs"]), terminal=terminal)), flush=True)
            previous_phase = phase
            if terminal:
                return
        except Exception as error:
            print(json.dumps(dict(unix=time.time(), error=type(error).__name__, detail=str(error)[:250])), flush=True)
        time.sleep(max(1,45-(time.time()-started)))


if __name__ == "__main__":
    main()
