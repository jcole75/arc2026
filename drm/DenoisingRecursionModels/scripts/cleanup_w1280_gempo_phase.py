#!/usr/bin/env python3
"""Prune redundant W1280 RL payloads after terminal summaries are verified."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cleanup(run_roots: list[Path], output: Path) -> dict:
    rows = []
    total = 0
    for root in run_roots:
        if not (root / "COMPLETE").is_file():
            raise ValueError(f"run is not terminal: {root}")
        summary = json.loads((root / "summary.json").read_text())
        model = Path(summary["result"]["checkpoint"])
        expected = summary["result"]["checkpoint_sha256"]
        if not model.is_file() or sha256(model) != expected:
            raise ValueError(f"checkpoint hash mismatch: {model}")
        size = model.stat().st_size
        model.unlink()
        total += size
        rows.append({"run_root": str(root), "checkpoint": str(model), "sha256": expected, "bytes_removed": size})
    result = {
        "status": "complete",
        "rows": rows,
        "bytes_removed": total,
        "terminal_metrics_retained": True,
        "source_ttt_checkpoints_touched": False,
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_roots", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(cleanup(args.run_roots, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
