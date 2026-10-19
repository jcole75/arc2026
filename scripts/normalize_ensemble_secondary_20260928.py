#!/usr/bin/env python3
"""Seal a secondary submission using authoritative kept/empty slot metadata."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any


try:
    from analyze_ensemble_candidates_20260928 import (  # type: ignore
        _validate_challenges,
        _validate_slot_report,
        _validate_submission,
    )
except ModuleNotFoundError:  # package import from the repository root
    from scripts.analyze_ensemble_candidates_20260928 import (
        _validate_challenges,
        _validate_slot_report,
        _validate_submission,
    )


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(
    challenges_path: Path,
    raw_submission_path: Path,
    slot_report_path: Path,
    output_path: Path,
    sidecar_path: Path,
) -> dict[str, Any]:
    challenges = _validate_challenges(_read(challenges_path))
    raw = _validate_submission(
        _read(raw_submission_path), challenges, name="raw_submission", allow_empty=False
    )
    report = _read(slot_report_path)
    if isinstance(report, dict) and isinstance(report.get("slots"), dict):
        report_for_validation = report
        slots = report["slots"]
    elif isinstance(report, dict):
        report_for_validation = {"slots": report}
        slots = report
    else:
        raise ValueError("slot report must be an object")
    missing = _validate_slot_report(report_for_validation, raw, challenges)

    sealed = copy.deepcopy(raw)
    zeroed: list[str] = []
    for task_id, rows in slots.items():
        for query_index, _row in enumerate(rows):
            for attempt in ("attempt_1", "attempt_2"):
                if f"{task_id}::{query_index}::{attempt}" in missing:
                    sealed[task_id][query_index][attempt] = []
                    zeroed.append(f"{task_id}::{query_index}::{attempt}")

    if output_path.exists() or sidecar_path.exists() or output_path.resolve() == sidecar_path.resolve():
        raise FileExistsError("normalization outputs must be separate new files")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_bytes = (json.dumps(sealed, sort_keys=True, separators=(",", ":")) + "\n").encode()
    with output_path.open("xb") as stream:
        stream.write(output_bytes)
    sidecar = {
        "schema_version": "ensemble-secondary-normalization-20260928-v1",
        "raw_submission_path": str(raw_submission_path),
        "raw_submission_sha256": _sha(raw_submission_path),
        "slot_report_path": str(slot_report_path),
        "slot_report_sha256": _sha(slot_report_path),
        "challenge_path": str(challenges_path),
        "challenge_sha256": _sha(challenges_path),
        "output_path": str(output_path),
        "output_sha256": hashlib.sha256(output_bytes).hexdigest(),
        "zeroed_slot_keys": zeroed,
    }
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    with sidecar_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
    return sidecar


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", dest="challenges_path", type=Path, required=True)
    parser.add_argument("--raw-submission", dest="raw_submission_path", type=Path, required=True)
    parser.add_argument("--slot-report", dest="slot_report_path", type=Path, required=True)
    parser.add_argument("--output", dest="output_path", type=Path, required=True)
    parser.add_argument("--sidecar", dest="sidecar_path", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(normalize(**vars(args)), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
