#!/usr/bin/env python3
"""Audit support-loss behavior around factorized-ID freezing without labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def summarize(run_dir: Path, window: int) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    require(window > 0, "window must be positive")
    for name in ("COMPLETE", "config.json", "result.json", "prediction_audit.json"):
        require((run_dir / name).exists(), f"missing {name}")
    require(not (run_dir / "FAILED").exists(), "run has failure marker")
    _config = json.loads((run_dir / "config.json").read_text())
    result = json.loads((run_dir / "result.json").read_text())
    audit = json.loads((run_dir / "prediction_audit.json").read_text())
    require(audit.get("status") == "verified_prediction_only", "prediction audit failed")
    require(audit.get("score_state") is None, "prediction audit contains score")
    require(audit.get("config_sha256") == sha256(run_dir / "config.json"), "config hash drift")
    require(audit.get("result_sha256") == sha256(run_dir / "result.json"), "result hash drift")
    require(result.get("score") is None and result.get("score_receipt") is None, "inline score found")
    require(result.get("mode") == "factorized" and result.get("prompt_enabled") is True, "not factorized ID")
    groups = result.get("group_reports", [])
    require(len(groups) == 1, "expected one group")
    losses = groups[0].get("losses")
    require(isinstance(losses, list) and len(losses) == int(result["steps_per_group"]), "loss history drift")
    prompt_steps = int(result["prompt_steps"])
    require(window <= prompt_steps and prompt_steps + window <= len(losses), "freeze windows unavailable")

    before = [float(value) for value in losses[prompt_steps - window : prompt_steps]]
    after = [float(value) for value in losses[prompt_steps : prompt_steps + window]]
    late = [float(value) for value in losses[-window:]]
    before_mean, after_mean, late_mean = fmean(before), fmean(after), fmean(late)
    return {
        "schema": "nvarc-factorized-prompt-freeze-transition-audit-v1",
        "status": "verified_prediction_only_support_loss",
        "score_state": None,
        "run_dir": str(run_dir),
        "prompt_steps": prompt_steps,
        "total_steps": len(losses),
        "window": window,
        "pre_freeze": {"mean_loss": before_mean, "first_loss": before[0], "last_loss": before[-1]},
        "post_freeze": {"mean_loss": after_mean, "first_loss": after[0], "last_loss": after[-1]},
        "late": {"mean_loss": late_mean, "first_loss": late[0], "last_loss": late[-1]},
        "post_to_pre_mean_ratio": after_mean / before_mean,
        "late_to_pre_mean_ratio": late_mean / before_mean,
        "config_sha256": sha256(run_dir / "config.json"),
        "result_sha256": sha256(run_dir / "result.json"),
        "prediction_audit_sha256": sha256(run_dir / "prediction_audit.json"),
    }


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = summarize(args.run_dir, args.window)
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
