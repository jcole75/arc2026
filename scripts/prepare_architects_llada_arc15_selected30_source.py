#!/usr/bin/env python3
"""Build the frozen, label-free LLaDA ARC-1.5 task_51-task_80 source."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any


DEV_TASKS = [f"task_{index}" for index in range(51, 61)]
CONFIRM_TASKS = [f"task_{index}" for index in range(61, 81)]
TASKS = DEV_TASKS + CONFIRM_TASKS
SELECTED_ARM = "ttt16_r4_a8_b2"
SELECTED_STEP = 16


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_archive(path: Path) -> None:
    if not (path / "AUDIT_COMPLETE").is_file():
        raise ValueError(f"archive is not audited: {path}")
    subprocess.run(
        ["sha256sum", "-c", "--quiet", "SHA256SUMS"],
        cwd=path,
        check=True,
    )


def validate_submission(
    submission: dict[str, list[dict[str, Any]]], task_ids: list[str]
) -> None:
    for task_id in task_ids:
        rows = submission.get(task_id)
        if not isinstance(rows, list) or len(rows) != 1:
            raise ValueError(f"{task_id}: expected exactly one query")
        if set(rows[0]) != {"attempt_1", "attempt_2"}:
            raise ValueError(f"{task_id}: malformed attempt slots")


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def seal(root: Path) -> None:
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.name not in {"SHA256SUMS", "AUDIT_COMPLETE"}
    )
    (root / "SHA256SUMS").write_text(
        "".join(f"{digest(path)}  {path.relative_to(root)}\n" for path in files),
        encoding="utf-8",
    )
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=root, check=True)
    write_json(
        root / "AUDIT_COMPLETE",
        {"sha256sums_sha256": digest(root / "SHA256SUMS"), "status": "audited"},
    )
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(0o444)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-archive", type=Path, required=True)
    parser.add_argument("--confirm-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite: {args.output}")
    verify_archive(args.dev_archive)
    verify_archive(args.confirm_archive)

    dev_summary_path = args.dev_archive / "run/summary.json"
    dev_summary = load(dev_summary_path)
    winner = dev_summary.get("winner") or {}
    if (
        dev_summary.get("status") != "complete"
        or dev_summary.get("label_safe") is not True
        or winner.get("arm") != SELECTED_ARM
        or winner.get("step") != SELECTED_STEP
    ):
        raise SystemExit("development selection contract mismatch")

    confirm_summary_path = args.confirm_archive / "run/summary.json"
    confirm_summary = load(confirm_summary_path)
    frozen = confirm_summary.get("settings_frozen_from_dev") or {}
    if (
        confirm_summary.get("status") != "complete"
        or confirm_summary.get("label_safe") is not True
        or frozen.get("arm") != SELECTED_ARM
        or frozen.get("step") != SELECTED_STEP
        or confirm_summary.get("confirmation_did_not_reselect_settings") is not True
    ):
        raise SystemExit("confirmation freeze contract mismatch")

    dev_submission_path = (
        args.dev_archive
        / f"run/grid/arms/{SELECTED_ARM}/submission_step_{SELECTED_STEP}.json"
    )
    confirm_submission_path = (
        args.confirm_archive / f"run/run/submission_step_{SELECTED_STEP}.json"
    )
    dev_submission = load(dev_submission_path)
    confirm_submission = load(confirm_submission_path)
    validate_submission(dev_submission, DEV_TASKS)
    validate_submission(confirm_submission, CONFIRM_TASKS)
    combined = {
        task_id: (dev_submission if task_id in DEV_TASKS else confirm_submission)[task_id]
        for task_id in TASKS
    }

    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    temporary.mkdir(parents=True)
    run = temporary / "run"
    run.mkdir()
    write_json(run / f"submission_step_{SELECTED_STEP}.json", combined)
    plan = {
        "format_version": 1,
        "protocol": "architects-llada-arc15-selected30-source-v1",
        "status": "complete",
        "panel": {"task_ids": TASKS, "task_count": 30, "query_count": 30},
        "selection": {
            "development_task_ids": DEV_TASKS,
            "confirmation_task_ids": CONFIRM_TASKS,
            "arm": SELECTED_ARM,
            "step": SELECTED_STEP,
            "confirmation_did_not_reselect_settings": True,
        },
        "label_safety": {
            "query_labels_used_for_training": False,
            "query_labels_used_for_generation": False,
            "package_contains_query_labels": False,
        },
        "provenance": {
            "dev_archive": str(args.dev_archive),
            "dev_sha256sums_sha256": digest(args.dev_archive / "SHA256SUMS"),
            "dev_summary_sha256": digest(dev_summary_path),
            "dev_submission_sha256": digest(dev_submission_path),
            "confirm_archive": str(args.confirm_archive),
            "confirm_sha256sums_sha256": digest(args.confirm_archive / "SHA256SUMS"),
            "confirm_summary_sha256": digest(confirm_summary_path),
            "confirm_submission_sha256": digest(confirm_submission_path),
        },
    }
    write_json(run / "plan.json", plan)
    write_json(temporary / "SOURCE_PROVENANCE.json", plan["provenance"])
    (temporary / "COMPLETE").touch()
    seal(temporary)
    os.replace(temporary, args.output)
    print(json.dumps({"output": str(args.output), "task_count": 30}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
