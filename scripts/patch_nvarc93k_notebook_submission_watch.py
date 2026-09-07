#!/usr/bin/env python3
"""Add atomic partial-submission refreshes to the frozen NVARC93k notebook."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import textwrap


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb"
EXPECTED_SOURCE_SHA256 = "adf0ba845614ef5c830e7a8cdf0c7f4d6e28caa1aecc33cb2bc77ec8d5893b2f"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if sha256(NOTEBOOK) != EXPECTED_SOURCE_SHA256:
        raise SystemExit("notebook source hash drift")
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cell = notebook["cells"][8]
    source = "".join(cell["source"])
    source = source.replace("import subprocess\n", "import os\n\nimport subprocess\n", 1)
    old = textwrap.dedent(
        '''\
        result = subprocess.run([sys.executable, "starter.py", "--end-time", str(end_time)], check=False)
        print(f"starter.py exited with return code {result.returncode}")
        '''
    )
    new = textwrap.dedent(
        '''\
        def output_signature():
            try:
                entries = []
                for name in sorted(os.listdir(CFG.OUTPUT_DIR)):
                    if name.startswith(".") or name.endswith((".tmp", ".lock")):
                        continue
                    path = os.path.join(CFG.OUTPUT_DIR, name)
                    try:
                        stat = os.stat(path)
                    except OSError:
                        continue
                    if os.path.isfile(path):
                        entries.append((name, stat.st_size, stat.st_mtime_ns))
                return tuple(entries)
            except OSError:
                return ()

        process = subprocess.Popen([sys.executable, "starter.py", "--end-time", str(end_time)])
        last_signature = None
        while process.poll() is None:
            signature = output_signature()
            if signature != last_signature:
                refresh = subprocess.run([sys.executable, "make_submission.py"], check=False)
                print(f"partial submission refresh return code: {refresh.returncode}")
                last_signature = signature
            time.sleep(10)
        result_code = process.wait()
        subprocess.run([sys.executable, "make_submission.py"], check=False)
        print(f"starter.py exited with return code {result_code}")
        '''
    )
    if old not in source:
        raise SystemExit("run_all launch block drift")
    source = source.replace(old, new, 1)
    cell["source"] = source.splitlines(keepends=True)
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
