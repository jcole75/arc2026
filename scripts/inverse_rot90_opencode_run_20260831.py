#!/usr/bin/env python3
"""Inverse-project a rot90 OpenCode submission and its scored record fields."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PLACEHOLDER = [[0]]


def rot270(grid: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in zip(*grid, strict=False)][::-1]


def grid(value: Any) -> list[list[int]] | None:
    if not isinstance(value, list) or not value:
        return None
    width: int | None = None
    rows: list[list[int]] = []
    for row in value:
        if not isinstance(row, list) or not row:
            return None
        if width is None:
            width = len(row)
        elif len(row) != width:
            return None
        if any(isinstance(cell, bool) or not isinstance(cell, int) for cell in row):
            return None
        rows.append([int(cell) for cell in row])
    return rows


def inverse(value: Any) -> Any:
    normalized = grid(value)
    if normalized is None or normalized == PLACEHOLDER:
        return value
    return rot270(normalized)


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-in", type=Path, required=True)
    parser.add_argument("--records-in", type=Path, required=True)
    parser.add_argument("--submission-out", type=Path, required=True)
    parser.add_argument("--records-out", type=Path, required=True)
    args = parser.parse_args()

    submission = json.loads(args.submission_in.read_text())
    for rows in submission.values():
        for row in rows:
            for field in ("attempt_1", "attempt_2"):
                row[field] = inverse(row.get(field))

    records = json.loads(args.records_in.read_text())
    for row in records.get("records") or []:
        for field in ("attempt_1", "attempt_2"):
            row[field] = inverse(row.get(field))
        audit = dict(row.get("audit") or {})
        audit.update(
            {
                "generation_view": "rot90",
                "candidate_inverse_view": "rot270",
                "inverse_projection_applied_host_side": True,
            }
        )
        row["audit"] = audit
    metadata = dict(records.get("metadata") or {})
    metadata.update(
        {
            "generation_view": "rot90",
            "candidate_inverse_view": "rot270",
            "inverse_projection_applied_host_side": True,
        }
    )
    records["metadata"] = metadata
    write(args.submission_out, submission)
    write(args.records_out, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
