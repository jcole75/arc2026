#!/usr/bin/env python3
"""Submit exact OpenCode v24 Kaggle version 3 after a clean visible run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"
KERNEL = "jcole75/opencode-qwen3-8-l4x4-v24-visible-cap"
VERSION = "3"
COMPETITION = "arc-prize-2026-arc-agi-2"
EXPECTED_CELL_SHA = "e458111b08a5a29511d1f2a01dbd0cb6cec7b16363bf3cd11494ff136162319b"
OUT = ROOT / "eval_out/opencode_v23_kaggle_submission_20260906"
MESSAGE = "OpenCode Qwen3.8 L4x4 v24 visible-cap 20260906"


def run(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [str(PYTHON), "-m", "kaggle", *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and result.returncode:
        raise RuntimeError(f"command failed: {args!r}\n{result.stdout}\n{result.stderr}")
    return result


def write_json(name: str, value: object) -> None:
    path = OUT / name
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def status() -> tuple[str, str]:
    result = run("kernels", "status", KERNEL)
    raw = (result.stdout + "\n" + result.stderr).strip()
    match = re.search(r"KernelWorkerStatus\.([A-Z_]+)", raw)
    if not match:
        raise RuntimeError(f"unrecognized kernel status: {raw}")
    return match.group(1), raw


def cell_sha(notebook: dict) -> str:
    source = "".join(
        "".join(cell.get("source") or [])
        if isinstance(cell.get("source"), list)
        else str(cell.get("source") or "")
        for cell in notebook.get("cells") or []
    )
    return hashlib.sha256(source.encode()).hexdigest()


def valid_grid(value: object) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(row, list) and bool(row) for row in value)
        and len({len(row) for row in value}) == 1
        and all(
            isinstance(cell, int) and not isinstance(cell, bool) and 0 <= cell <= 9
            for row in value
            for cell in row
        )
    )


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    history = []
    deadline = time.monotonic() + 43_200
    while True:
        current, raw = status()
        history.append({"observed_unix": time.time(), "status": current, "raw": raw})
        write_json("status_history.json", history)
        print(time.strftime("%FT%TZ", time.gmtime()), current, flush=True)
        if current == "COMPLETE":
            break
        if current in {"ERROR", "FAILED", "CANCELLED", "CANCEL_ACKNOWLEDGED"}:
            raise RuntimeError(f"kernel ended without a submission: {current}")
        if time.monotonic() >= deadline:
            raise RuntimeError("kernel did not complete before the 12-hour monitor deadline")
        time.sleep(60)

    source = OUT / "remote_source"
    output = OUT / "kernel_output"
    source.mkdir(exist_ok=True)
    output.mkdir(exist_ok=True)
    run("kernels", "pull", KERNEL, "-p", str(source), "-m")
    metadata = json.loads((source / "kernel-metadata.json").read_text())
    notebook = json.loads((source / metadata["code_file"]).read_text())
    kaggle = notebook.get("metadata", {}).get("kaggle", {})
    observed_cell_sha = cell_sha(notebook)
    if not (
        metadata.get("id") == KERNEL
        and metadata.get("machine_shape") == "NvidiaL4"
        and metadata.get("is_private") is True
        and metadata.get("enable_internet") is False
        and kaggle.get("accelerator") == "nvidiaL4"
        and kaggle.get("isInternetEnabled") is False
        and observed_cell_sha == EXPECTED_CELL_SHA
    ):
        raise RuntimeError("saved version identity or L4x4/offline/private metadata changed")

    run("kernels", "output", KERNEL, "-p", str(output))
    submission_path = output / "submission.json"
    submission = json.loads(submission_path.read_text())
    challenges = json.loads((ROOT / "data/arc-agi-2_evaluation_challenges.json").read_text())
    if set(submission) != set(challenges):
        raise RuntimeError("submission task coverage does not match the 120 public-evaluation tasks")
    for task_id, task in challenges.items():
        rows = submission.get(task_id)
        if not isinstance(rows, list) or len(rows) != len(task.get("test") or []):
            raise RuntimeError(f"wrong query count for {task_id}")
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"attempt_1", "attempt_2"}:
                raise RuntimeError(f"wrong attempt structure for {task_id}")
            if not valid_grid(row["attempt_1"]) or not valid_grid(row["attempt_2"]):
                raise RuntimeError(f"invalid grid for {task_id}")

    submit = run(
        "competitions", "submit", COMPETITION,
        "-f", "submission.json", "-k", KERNEL, "-v", VERSION, "-m", MESSAGE,
    )
    receipt = {
        "competition": COMPETITION,
        "kernel": KERNEL,
        "version": int(VERSION),
        "message": MESSAGE,
        "submitted_unix": time.time(),
        "cell_source_sha256": observed_cell_sha,
        "machine_shape": metadata.get("machine_shape"),
        "stdout": submit.stdout.strip(),
        "stderr": submit.stderr.strip(),
        "submission_sha256": hashlib.sha256(submission_path.read_bytes()).hexdigest(),
        "task_count": len(submission),
    }
    write_json("SUBMISSION_RECEIPT.json", receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
