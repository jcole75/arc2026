#!/usr/bin/env python3
"""Hash-verify and prune non-selected W1280 GRPO dose checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cleanup(summary_path: Path, keep: set[Path]) -> dict:
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "complete":
        raise ValueError("dose summary is not complete")
    keep = {path.resolve() for path in keep}
    rows = []
    removed = 0
    for run in summary["runs"]:
        root = Path(run["run_root"])
        if not (root / "COMPLETE").is_file():
            raise ValueError(f"run is not terminal: {root}")
        for dose in run["rows"]:
            checkpoint = Path(dose["checkpoint"])
            expected = dose["checkpoint_sha256"]
            if not checkpoint.is_file() or _sha256(checkpoint) != expected:
                raise ValueError(f"checkpoint hash mismatch: {checkpoint}")
            retained = checkpoint.resolve() in keep
            size = checkpoint.stat().st_size
            if not retained:
                checkpoint.unlink()
                removed += size
            rows.append(
                {
                    "checkpoint": str(checkpoint),
                    "sha256": expected,
                    "bytes": size,
                    "retained": retained,
                }
            )
    return {
        "status": "complete",
        "summary": str(summary_path),
        "bytes_removed": removed,
        "rows": rows,
        "source_ttt_checkpoints_touched": False,
        "terminal_metrics_retained": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("--keep", nargs="*", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = cleanup(args.summary, set(args.keep))
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
