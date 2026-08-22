#!/usr/bin/env python3
"""Retain one selected exact-action RL arm after terminal AIRV evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


ARMS = ("normalized", "exact_augmented", "exact_augmented_dispo")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cleanup(run: Path, *, delete: bool = True) -> dict[str, Any]:
    if not (run / "EXACT_ACTION_RL_TERMINAL").is_file():
        raise ValueError("exact-action run is not terminal")
    if (run / "BLOCKED").exists():
        raise ValueError("exact-action run has a blocked marker")

    rows: list[dict[str, Any]] = []
    for arm in ARMS:
        arm_root = run / "arms" / arm
        if not arm_root.is_dir():
            if arm == "exact_augmented_dispo":
                continue
            raise FileNotFoundError(f"missing required arm: {arm_root}")
        checkpoint = arm_root / "step_100"
        metrics_path = run / "evals" / arm / "airv8" / "step_100" / "metrics.json"
        activity = arm_root / "activity_audit.json"
        metadata = arm_root / "rl_run.json"
        for artifact in (checkpoint, metrics_path, activity, metadata):
            if not artifact.is_file():
                raise FileNotFoundError(f"missing terminal arm artifact: {artifact}")
        audit = json.loads(activity.read_text())
        if audit.get("status") != "pass":
            raise ValueError(f"training-activity audit did not pass: {arm}")
        metrics = json.loads(metrics_path.read_text())["metrics"]
        rows.append(
            {
                "arm": arm,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": _sha256(checkpoint),
                "checkpoint_bytes": checkpoint.stat().st_size,
                "combined": {
                    f"pass@{k}": float(metrics[f"ARC/pass@{k}"])
                    for k in (1, 2, 5, 8)
                },
                "arc15_hard20": {
                    f"pass@{k}": float(metrics[f"ARC/arc15_hard20/pass@{k}"])
                    for k in (1, 2, 5, 8)
                },
                "arc2_holdout30": {
                    f"pass@{k}": float(metrics[f"ARC/arc2_holdout30/pass@{k}"])
                    for k in (1, 2, 5, 8)
                },
                "cell_accuracy": float(metrics["all"]["accuracy"]),
            }
        )
    if len(rows) < 2:
        raise ValueError("fewer than two completed exact-action arms")

    # Preserve the launcher's preregistered combined-suite gate.  ARC split
    # metrics remain explicit in the record so the weak split cannot be hidden.
    def selection_key(row: dict[str, Any]) -> tuple[float, float, float, float]:
        return (
            row["combined"]["pass@2"],
            row["combined"]["pass@8"],
            row["cell_accuracy"],
            row["combined"]["pass@1"],
        )

    winner = max(rows, key=selection_key)
    losers = [row for row in rows if row is not winner]
    payload = {
        "status": "ready" if delete else "dry_run",
        "selection_uses_query_labels": True,
        "selection": "combined pass@2, then pass@8, cell accuracy, pass@1",
        "winner": winner,
        "rows": rows,
        "deleted": [],
        "bytes_reclaimed": 0,
    }
    if delete:
        for row in losers:
            checkpoint = Path(row["checkpoint"])
            checkpoint.unlink()
            if checkpoint.exists():
                raise RuntimeError(f"failed to delete losing checkpoint: {checkpoint}")
            payload["deleted"].append(
                {
                    "arm": row["arm"],
                    "checkpoint": row["checkpoint"],
                    "checkpoint_sha256": row["checkpoint_sha256"],
                    "checkpoint_bytes": row["checkpoint_bytes"],
                    "reason": "nonwinning terminal AIRV-8 arm",
                }
            )
        payload["bytes_reclaimed"] = sum(
            int(row["checkpoint_bytes"]) for row in losers
        )
        payload["status"] = "complete"
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run = args.run_root.resolve()
    output = args.output or run / "postselection_checkpoint_cleanup.json"
    payload = cleanup(run, delete=not args.dry_run)
    _atomic_json(output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
