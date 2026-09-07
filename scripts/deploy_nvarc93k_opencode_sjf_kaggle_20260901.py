#!/usr/bin/env python3
"""Fail-closed one-time deployment for the 2026-09-01 ARC-2 candidate."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any
from zoneinfo import ZoneInfo

from push_kaggle_kernel import _pull_remote_kernel_metadata


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"
KAGGLE = ROOT / ".venv/bin/kaggle"
COMPETITION = "arc-prize-2026-arc-agi-2"
# Kaggle normalizes the title-derived slug by retaining "plus". The original
# visible v1 was canceled because it spent four-L4 quota on a long smoke. The
# exact v2 keeps the hidden rerun unchanged and completes the visible path fast.
KERNEL_ID = "jcole75/nvarc93k-plus-opencode-sjf-l4x4-20260901"
KERNEL_TITLE = "NVARC93K plus OpenCode SJF L4x4 20260901"
DESCRIPTION = "NVARC93K_OPENCODE_SJF_L4X4_20260901"
WINDOW = datetime(2026, 9, 1, 19, 0, tzinfo=ZoneInfo("America/Chicago"))

NOTEBOOK = ROOT / "notebooks/arc2026-nvarc-opencode-qwen38-l4x4-kaggle.ipynb"
NOTEBOOK_SHA256 = "aef39ac836ba5aad7613e9e81143515222a13ebaa6c4d9687ea866ab9ed52470"
FREEZE = ROOT / "docs/experiments/nvarc93k_opencode_lpt_bounded_candidate_freeze_20260901.json"
FREEZE_SHA256 = "3e39677608fc0f462b3c9c19ce92be5ccfaa18c44688d70fd1817b48f4d1ce7e"
BUNDLE = ROOT / "dist/kaggle-kernels/nvarc93k-opencode-sjf-l4x4-20260901"
RECEIPT_ROOT = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "nvarc93k-opencode-sjf-kaggle-submission-20260901"
)
RECEIPT = RECEIPT_ROOT / "submission_receipt.json"
LOCK = Path("/run/user") / str(Path("/proc/self").stat().st_uid) / (
    "arc-nvarc93k-opencode-sjf-kaggle-20260901.lock"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run(*parts: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(part) for part in parts],
        check=check,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def quota_snapshot() -> dict[str, Any]:
    code = (
        "import json,sys; sys.path.insert(0,'scripts'); "
        "from push_kaggle_kernel import _fetch_gpu_quota_snapshot; "
        "print(json.dumps(_fetch_gpu_quota_snapshot(), sort_keys=True))"
    )
    result = run(PYTHON, "-c", code, check=True)
    return json.loads(result.stdout)


def submissions() -> list[dict[str, str]]:
    result = run(
        KAGGLE,
        "competitions",
        "submissions",
        "-c",
        COMPETITION,
        "--csv",
    )
    return list(csv.DictReader(result.stdout.splitlines()))


def matching_submission() -> dict[str, str] | None:
    matches = [row for row in submissions() if row.get("description") == DESCRIPTION]
    if len(matches) > 1:
        raise RuntimeError(f"duplicate exact submission descriptions: {len(matches)}")
    return matches[0] if matches else None


def kernel_exists() -> bool:
    result = run(KAGGLE, "kernels", "status", KERNEL_ID, check=False)
    return result.returncode == 0


def verify_local() -> dict[str, Any]:
    exact = {NOTEBOOK: NOTEBOOK_SHA256, FREEZE: FREEZE_SHA256}
    for path, expected in exact.items():
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"hash drift: {path}: {actual} != {expected}")
    notebook = json.loads(NOTEBOOK.read_text())
    kaggle = notebook.get("metadata", {}).get("kaggle", {})
    expected_metadata = {
        "accelerator": "nvidiaL4",
        "isGpuEnabled": True,
        "isInternetEnabled": False,
    }
    for key, expected in expected_metadata.items():
        if kaggle.get(key) != expected:
            raise RuntimeError(f"notebook metadata drift: {key}")
    return {
        "notebook_sha256": NOTEBOOK_SHA256,
        "freeze_sha256": FREEZE_SHA256,
        "kernel_id": KERNEL_ID,
        "kernel_version": 2,
    }


def push_command() -> list[str]:
    return [
        str(PYTHON),
        str(ROOT / "scripts/push_nvarc_opencode_kernel.py"),
        "--source",
        str(NOTEBOOK),
        "--kernel-id",
        KERNEL_ID,
        "--title",
        KERNEL_TITLE,
        "--no-regenerate",
        "--timeout",
        "43200",
        "--min-remaining-gpu-hours",
        "1.0",
    ]


def receipt_payload(
    row: dict[str, str],
    quota: dict[str, Any],
    remote_verification: dict[str, Any],
    visible_output: dict[str, Any],
) -> dict[str, Any]:
    return {
        "competition": COMPETITION,
        "kernel": KERNEL_ID,
        "kernel_version": 2,
        "submission_ref": int(row["ref"]),
        "description": DESCRIPTION,
        "status_at_receipt": row.get("status"),
        "date": row.get("date"),
        "notebook_sha256": NOTEBOOK_SHA256,
        "freeze_sha256": FREEZE_SHA256,
        "quota_before_push": quota,
        "canceled_visible_version": 1,
        "remote_version2_verification": remote_verification,
        "visible_version2_output": visible_output,
        "public_kernel_cancellation_required": False,
        "created_at": datetime.now(tz=WINDOW.tzinfo).isoformat(),
    }


def main() -> int:  # noqa: PLR0912
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Cross the external write boundary after the submission window opens.",
    )
    args = parser.parse_args()

    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("w", encoding="utf-8") as lock_handle:
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another exact deployment process holds the lock")
            return 0

        evidence = verify_local()
        quota = quota_snapshot()
        row = matching_submission()
        preflight = {
            **evidence,
            "window": WINDOW.isoformat(),
            "current_time": datetime.now(tz=WINDOW.tzinfo).isoformat(),
            "quota": quota,
            "matching_submission": row,
            "kernel_exists": kernel_exists(),
            "push_command": push_command(),
        }
        if not args.execute:
            print(json.dumps(preflight, indent=2, sort_keys=True))
            return 0

        now = datetime.now(tz=WINDOW.tzinfo)
        if now < WINDOW:
            raise SystemExit(
                f"refusing external writes before {WINDOW.isoformat()}; current={now.isoformat()}"
            )
        if RECEIPT.exists():
            print(f"exact submission receipt already exists: {RECEIPT}")
            return 0
        if row is not None:
            raise RuntimeError("matching submission exists without the immutable local receipt")
        if float(quota["remaining_unreserved_gpu_hours"]) < 1.0:
            raise RuntimeError(f"insufficient unreserved Kaggle GPU quota: {quota}")

        if not preflight["kernel_exists"]:
            raise RuntimeError("expected the canceled version-1 kernel to exist")
        subprocess.run(push_command(), check=True, cwd=ROOT)
        if sha256(NOTEBOOK) != NOTEBOOK_SHA256:
            raise RuntimeError("notebook changed during exact push")
        remote, notebook_accelerator = _pull_remote_kernel_metadata(KERNEL_ID)
        remote_verification = {
            "remote_id": remote.get("id"),
            "remote_title": remote.get("title"),
            "remote_machine_shape": remote.get("machine_shape"),
            "remote_code_file": remote.get("code_file"),
            "notebook_accelerator": notebook_accelerator,
        }

        terminal_status = None
        for _ in range(120):
            status_result = run(KAGGLE, "kernels", "status", KERNEL_ID, check=True)
            status_text = status_result.stdout.strip()
            if "KernelWorkerStatus.COMPLETE" in status_text:
                terminal_status = "COMPLETE"
                break
            if any(
                marker in status_text
                for marker in (
                    "KernelWorkerStatus.ERROR",
                    "KernelWorkerStatus.CANCEL",
                    "KernelWorkerStatus.FAILED",
                )
            ):
                raise RuntimeError(f"fast visible v2 failed: {status_text}")
            time.sleep(10)
        if terminal_status != "COMPLETE":
            raise RuntimeError("fast visible v2 did not complete within 20 minutes")

        visible_output = None
        for _ in range(30):
            with tempfile.TemporaryDirectory(prefix="arc-kaggle-v2-output-") as temp:
                output_result = run(
                    KAGGLE,
                    "kernels",
                    "output",
                    KERNEL_ID,
                    "-p",
                    temp,
                    check=False,
                )
                submission_path = Path(temp) / "submission.json"
                if output_result.returncode == 0 and submission_path.is_file():
                    submission = json.loads(submission_path.read_text())
                    if not isinstance(submission, dict) or not submission:
                        raise RuntimeError("visible v2 submission.json is empty")
                    query_count = 0
                    for rows in submission.values():
                        if not isinstance(rows, list):
                            raise RuntimeError("visible v2 submission rows are invalid")
                        for row_value in rows:
                            query_count += 1
                            if set(row_value) != {"attempt_1", "attempt_2"}:
                                raise RuntimeError("visible v2 attempt keys are invalid")
                    visible_output = {
                        "task_count": len(submission),
                        "query_count": query_count,
                        "sha256": sha256(submission_path),
                    }
                    break
            time.sleep(10)
        if visible_output is None:
            raise RuntimeError("fast visible v2 completed without submission.json")

        subprocess.run(
            [
                str(KAGGLE),
                "competitions",
                "submit",
                COMPETITION,
                "-f",
                "submission.json",
                "-k",
                KERNEL_ID,
                "-v",
                "2",
                "-m",
                DESCRIPTION,
            ],
            check=True,
            cwd=ROOT,
        )
        for _ in range(30):
            row = matching_submission()
            if row is not None:
                break
            time.sleep(10)
        if row is None:
            raise RuntimeError("exact submission was not visible after five minutes")

        RECEIPT_ROOT.mkdir(parents=True, exist_ok=True)
        atomic_json(
            RECEIPT,
            receipt_payload(
                row,
                quota,
                remote_verification,
                visible_output,
            ),
        )
        (RECEIPT_ROOT / "SHA256SUMS").write_text(
            f"{sha256(RECEIPT)}  {RECEIPT.name}\n"
            f"{sha256(FREEZE)}  {FREEZE}\n"
            f"{sha256(NOTEBOOK)}  {NOTEBOOK}\n",
            encoding="utf-8",
        )
        print(f"exact version-2 submission accepted once: {RECEIPT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
