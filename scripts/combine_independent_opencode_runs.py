#!/usr/bin/env python3
"""Combine independent task-grouped OpenCode runs into Kaggle's two slots.

This tool is deliberately label-free.  It validates each source as an atomic
task rollout, assigns replica candidates in a fixed order, and then fills only
the slots classified as empty in the supplied primary submission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules.nvarc_opencode_ensemble import (  # noqa: E402
    atomic_write_json,
    classify_nvarc_slots,
    combine_independent_opencode_records,
    merge_nvarc_with_opencode,
)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _records(path: Path) -> list[dict[str, Any]]:
    payload = _load(path)
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise SystemExit(f"records file is not a list or records payload: {path}")
    return records


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--primary-submission", type=Path, required=True)
    parser.add_argument("--records", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--combined-records-output", type=Path, required=True)
    parser.add_argument("--stats-output", type=Path, required=True)
    parser.add_argument(
        "--allow-unclean-protocol",
        action="store_true",
        help="Diagnostic only: allow source rows whose audit is not protocol-clean.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if len(args.records) < 2:
        raise SystemExit("at least two independent --records inputs are required")
    challenges = _load(args.challenges)
    primary = _load(args.primary_submission)
    if not isinstance(challenges, dict) or not isinstance(primary, dict):
        raise SystemExit("challenges and primary submission must be JSON objects")
    source_records = [_records(path) for path in args.records]
    slots = classify_nvarc_slots(primary, challenges)
    combined, pair_stats = combine_independent_opencode_records(
        source_records,
        challenges,
        slots,
        require_clean_protocol=not args.allow_unclean_protocol,
    )
    submission, merge_stats = merge_nvarc_with_opencode(
        primary,
        combined,
        challenges,
        slots,
        require_clean_protocol=not args.allow_unclean_protocol,
    )
    provenance = {
        "format_version": 1,
        "protocol": "independent-opencode-task-bundle-pair-v1",
        "label_free": True,
        "challenge_sha256": _sha256(args.challenges),
        "primary_submission_sha256": _sha256(args.primary_submission),
        "source_records": [
            {
                "path": str(path),
                "sha256": _sha256(path),
                "record_count": len(records),
            }
            for path, records in zip(args.records, source_records, strict=True)
        ],
        "pair_stats": pair_stats,
        "merge_stats": merge_stats,
    }
    atomic_write_json(args.output, submission)
    atomic_write_json(
        args.combined_records_output,
        {"metadata": provenance, "records": combined},
    )
    atomic_write_json(args.stats_output, provenance)
    print(json.dumps(provenance, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
