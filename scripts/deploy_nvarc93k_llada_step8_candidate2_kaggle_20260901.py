#!/usr/bin/env python3
"""Idempotently upload, push, and submit the frozen NVARC+LLaDA candidate once."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"
KAGGLE = ROOT / ".venv/bin/kaggle"
COMPETITION = "arc-prize-2026-arc-agi-2"
KERNEL_ID = "jcole75/nvarc93k-plus-llada-step8-candidate2-l4x4"
DESCRIPTION = "NVARC93K_LLADA_STEP8_CANDIDATE2_BATCH2_20260901"
WINDOW = datetime(2026, 9, 1, 19, 0, tzinfo=ZoneInfo("America/Chicago"))

NOTEBOOK = ROOT / "notebooks/arc2026-nvarc93k-llada-missing-only-kaggle.ipynb"
NOTEBOOK_SHA256 = "b9c01186a9e31cc804d6626de95be8f76a74ebdcc2a96cb9ff1e37a69c29b351"
FREEZE_RECEIPT = (
    ROOT / "docs/experiments/nvarc93k_llada_step8_candidate2_kaggle_freeze_20260901.json"
)
FREEZE_RECEIPT_SHA256 = "45da62d3097af9c5ff0a52004e636e20f7437096cbbe9a5eb47f261e6332d5d6"
STAGE = Path(
    "/media/jcole75/8T/arc2026-kaggle-staging/"
    "architects-llada-recursive-nvarc-v2-seed20260901-step8"
)
PACKAGE_MANIFEST_SHA256 = "e93617ee0417cf5eb6ecae589d1f6bec9e2b280f95ae8908aa98548ed6c2eef7"
PACKAGE_SUMS_SHA256 = "4c3d307caac1a3e460108426cd2fca0fe4b607e2dd607a957433578e54b2ef62"
DATASET_REF = "jcole75/architects-llada-recursive-nvarc-v2-seed20260901-step8"
DATASET_TITLE = "Architects LLaDA Recursive NVARC v2 Seed20260901 Step8"
ADAPTER_MANIFEST_SHA256 = "7840aebbd8e67ce472b180993655ba8a84951e48fb57e57cceb4646ef3ec00d1"
ADAPTER_SOURCE = "rebuilt balanced NVARC-v2 seed20260901 persistent step8 rsLoRA"
PACKAGE_PURPOSE = (
    "exact private offline Kaggle package for the independently replicated LLaDA "
    "seed20260901 step8 adapter and label-safe per-task TTT"
)
RECEIPT_ROOT = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "nvarc93k-llada-step8-candidate2-kaggle-submission-20260901"
)
RECEIPT = RECEIPT_ROOT / "submission_receipt.json"
LOCK = Path("/run/user") / str(Path("/proc/self").stat().st_uid) / (
    "arc-nvarc93k-llada-step8-candidate2-kaggle-20260901.lock"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def command(*parts: str) -> list[str]:
    return [str(part) for part in parts]


def package_command(*, upload: bool) -> list[str]:
    result = command(
        PYTHON,
        ROOT / "scripts/stage_upload_architects_llada_kaggle_artifacts.py",
        "--stage-dir",
        STAGE,
        "--adapter-manifest-sha256",
        ADAPTER_MANIFEST_SHA256,
        "--adapter-source",
        ADAPTER_SOURCE,
        "--dataset-ref",
        DATASET_REF,
        "--dataset-title",
        DATASET_TITLE,
        "--purpose",
        PACKAGE_PURPOSE,
    )
    if upload:
        result.append("--upload")
    return result


def push_command() -> list[str]:
    return command(
        PYTHON,
        ROOT / "scripts/push_nvarc_llada_missing_only_kernel.py",
        "--checkpoint",
        "0",
        "--llada-reserve-seconds",
        "2400",
        "--inference-batch-size",
        "2",
        "--merge-policy",
        "fixed-second-llada2",
        "--min-remaining-gpu-hours",
        "4.5",
        "--timeout",
        "43200",
    )


def submission_rows() -> list[dict[str, str]]:
    result = subprocess.run(
        command(KAGGLE, "competitions", "submissions", "-c", COMPETITION, "--csv"),
        check=True,
        capture_output=True,
        text=True,
    )
    return list(csv.DictReader(result.stdout.splitlines()))


def matching_submission() -> dict[str, str] | None:
    matches = [row for row in submission_rows() if row.get("description") == DESCRIPTION]
    if len(matches) > 1:
        raise RuntimeError(f"duplicate submission descriptions already exist: {len(matches)}")
    return matches[0] if matches else None


def quota_snapshot() -> dict[str, Any]:
    code = (
        "import json; from push_kaggle_kernel import _fetch_gpu_quota_snapshot; "
        "print(json.dumps(_fetch_gpu_quota_snapshot(), sort_keys=True))"
    )
    result = subprocess.run(
        command(PYTHON, "-c", code),
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT / "scripts",
    )
    return json.loads(result.stdout)


def verify_local() -> dict[str, Any]:
    exact = {
        NOTEBOOK: NOTEBOOK_SHA256,
        FREEZE_RECEIPT: FREEZE_RECEIPT_SHA256,
        STAGE / "PACKAGE_MANIFEST.json": PACKAGE_MANIFEST_SHA256,
        STAGE / "SHA256SUMS": PACKAGE_SUMS_SHA256,
    }
    for path, expected in exact.items():
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"hash drift: {path}: {actual} != {expected}")
    if not (STAGE / "READY").is_file():
        raise RuntimeError("private dataset package is not READY")
    subprocess.run(package_command(upload=False), check=True)
    return {
        "notebook_sha256": NOTEBOOK_SHA256,
        "freeze_receipt_sha256": FREEZE_RECEIPT_SHA256,
        "package_manifest_sha256": PACKAGE_MANIFEST_SHA256,
        "package_sha256sums_sha256": PACKAGE_SUMS_SHA256,
        "dataset_ref": DATASET_REF,
    }


def receipt_payload(row: dict[str, str], *, recovered: bool) -> dict[str, Any]:
    return {
        "competition": COMPETITION,
        "kernel": KERNEL_ID,
        "version": 1,
        "submission_ref": int(row["ref"]),
        "description": DESCRIPTION,
        "status_at_receipt": row.get("status"),
        "date": row.get("date"),
        "notebook_sha256": NOTEBOOK_SHA256,
        "freeze_receipt_sha256": FREEZE_RECEIPT_SHA256,
        "dataset_ref": DATASET_REF,
        "recovered_existing_submission": recovered,
        "public_kernel_cancellation_required": True,
        "created_at": datetime.now(tz=ZoneInfo("America/Chicago")).isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Cross the external write boundary.")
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
            "dataset_upload_command": package_command(upload=True),
            "kernel_push_command": push_command(),
        }
        if not args.execute:
            print(json.dumps(preflight, indent=2, sort_keys=True))
            return 0

        now = datetime.now(tz=WINDOW.tzinfo)
        if now < WINDOW:
            raise SystemExit(f"refusing external writes before {WINDOW.isoformat()}; current={now.isoformat()}")
        RECEIPT_ROOT.mkdir(parents=True, exist_ok=True)
        if RECEIPT.is_file():
            print(f"submission receipt already exists: {RECEIPT}")
            return 0
        if row is not None:
            atomic_json(RECEIPT, receipt_payload(row, recovered=True))
            print(f"recovered existing exact submission receipt: {RECEIPT}")
            return 0
        if float(quota["remaining_unreserved_gpu_hours"]) < 4.5:
            raise RuntimeError(f"insufficient unreserved GPU quota: {quota}")

        subprocess.run(package_command(upload=True), check=True)
        subprocess.run(push_command(), check=True)
        if sha256(NOTEBOOK) != NOTEBOOK_SHA256:
            raise RuntimeError("notebook changed during exact push")
        subprocess.run(
            command(
                KAGGLE,
                "competitions",
                "submit",
                COMPETITION,
                "-f",
                "submission.json",
                "-k",
                KERNEL_ID,
                "-v",
                "1",
                "-m",
                DESCRIPTION,
            ),
            check=True,
        )
        for _ in range(30):
            row = matching_submission()
            if row is not None:
                break
            time.sleep(10)
        if row is None:
            raise RuntimeError("exact Kaggle submission was not visible after five minutes")
        atomic_json(RECEIPT, receipt_payload(row, recovered=False))
        sums = RECEIPT_ROOT / "SHA256SUMS"
        sums.write_text(
            f"{sha256(RECEIPT)}  {RECEIPT.name}\n"
            f"{sha256(FREEZE_RECEIPT)}  {FREEZE_RECEIPT}\n"
            f"{sha256(NOTEBOOK)}  {NOTEBOOK}\n",
            encoding="utf-8",
        )
        print(f"exact submission accepted once: {RECEIPT}")
        print("cancel the public kernel only after the hidden rerun is secured")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
