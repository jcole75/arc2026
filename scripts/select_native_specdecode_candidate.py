#!/usr/bin/env python3
"""Select the fastest fully promoted native L4 speculative-decoding arm."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


CANDIDATES = {
    "dflash2_k7": {
        "draft_tokens": 7,
        "spec_args": [
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", "7",
            "--spec-draft-ngl", "999",
            "--spec-draft-type-k", "q8_0",
            "--spec-draft-type-v", "q8_0",
        ],
    },
    "mtp1": {
        "draft_tokens": 1,
        "spec_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"],
    },
    "dflash2_k4": {
        "draft_tokens": 4,
        "spec_args": [
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", "4",
            "--spec-draft-ngl", "999",
            "--spec-draft-type-k", "q8_0",
            "--spec-draft-type-v", "q8_0",
        ],
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(paths: dict[str, Path]) -> dict[str, Any]:
    evaluated: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    for candidate_id, path in paths.items():
        report = json.loads(path.read_text())
        row = {
            "candidate_id": candidate_id,
            "report_path": str(path),
            "report_sha256": _sha256(path),
            "promoted": bool(report.get("promoted")),
            "throughput_speedup": float(report.get("throughput_speedup") or 0.0),
            "wall_speedup": float(report.get("wall_speedup") or 0.0),
            "draft_tokens": CANDIDATES[candidate_id]["draft_tokens"],
        }
        row["eligible"] = bool(
            row["promoted"]
            and row["throughput_speedup"] >= 1.10
            and row["wall_speedup"] >= 1.10
        )
        evaluated.append(row)
        if row["eligible"]:
            eligible.append(row)

    eligible.sort(
        key=lambda row: (
            -row["throughput_speedup"],
            -row["wall_speedup"],
            row["draft_tokens"],
            row["candidate_id"],
        )
    )
    selected = eligible[0] if eligible else None
    result: dict[str, Any] = {
        "format_version": 1,
        "evaluated": evaluated,
        "selected": None,
        "retain_mtp2": selected is None,
    }
    if selected is not None:
        result["selected"] = {
            **selected,
            "spec_args": CANDIDATES[selected["candidate_id"]]["spec_args"],
            "requires_dflash_model": selected["candidate_id"].startswith("dflash2_"),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dflash-k7", type=Path, required=True)
    parser.add_argument("--mtp1", type=Path, required=True)
    parser.add_argument("--dflash-k4", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = select(
        {
            "dflash2_k7": args.dflash_k7,
            "mtp1": args.mtp1,
            "dflash2_k4": args.dflash_k4,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
