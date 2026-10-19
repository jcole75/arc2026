#!/usr/bin/env python3
"""Wait for the queued LOO screen, analyze it, and publish a small status receipt."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "eval_out/qwen27_loo_code_screen_public30_20260919_v1"
STATUS = ROOT / "POSTPROCESS_STATUS.json"


def write(status: str, **extra: object) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"status": status, "updated_unix": time.time(), **extra}, indent=2)
        + "\n"
    )
    temporary.replace(STATUS)


def main() -> None:
    summary = ROOT / "screen/summary.json"
    while not summary.is_file():
        if (ROOT / "FAILED").is_file():
            write("screen_failed")
            raise SystemExit(1)
        write("waiting_for_screen")
        time.sleep(15)
    write("analyzing")
    subprocess.run(
        [
            "python3",
            str(REPO / "scripts/analyze_qwen27_loo_code_screen_public30_20260919.py"),
            "--screen",
            str(summary),
            "--output",
            str(ROOT / "RESULT.json"),
            "--markdown",
            str(ROOT / "RESULT.md"),
        ],
        cwd=REPO,
        check=True,
    )
    write("complete", result=str(ROOT / "RESULT.json"))


if __name__ == "__main__":
    main()
