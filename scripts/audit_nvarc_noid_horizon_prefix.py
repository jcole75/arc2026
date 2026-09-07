#!/usr/bin/env python3
"""Audit that a longer no-ID TTT arm is an exact prefix-matched horizon extension."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean
from typing import Any


ALLOWED_CONFIG_DIFFERENCES = {"steps_per_group", "training_examples_per_task"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_json(path: Path) -> Any:
    require(path.is_file(), f"missing {path.name}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def verified_arm(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    require((run_dir / "COMPLETE").is_file(), f"completion marker missing: {run_dir}")
    require(not (run_dir / "FAILED").exists(), f"failure marker exists: {run_dir}")
    config = load_json(run_dir / "config.json")
    result = load_json(run_dir / "result.json")
    submission = load_json(run_dir / "submission.json")
    audit = load_json(run_dir / "prediction_audit.json")
    require(audit.get("status") == "verified_prediction_only", f"prediction-only audit invalid: {run_dir}")
    require(audit.get("score_state") is None, f"prediction audit contains a score: {run_dir}")
    require(result.get("status") == "complete", f"result incomplete: {run_dir}")
    require(result.get("score") is None and result.get("score_receipt") is None, f"result was scored: {run_dir}")
    require(audit.get("config_sha256") == sha256(run_dir / "config.json"), f"config hash mismatch: {run_dir}")
    require(audit.get("result_sha256") == sha256(run_dir / "result.json"), f"result hash mismatch: {run_dir}")
    require(audit.get("submission_sha256") == sha256(run_dir / "submission.json"), f"submission hash mismatch: {run_dir}")
    require(len(result.get("group_reports", [])) == 1, f"expected exactly one group: {run_dir}")
    require(result.get("prompt_enabled") is False, f"arm is not no-ID: {run_dir}")
    require(result.get("prompt_optimizer_steps", 0) == 0, f"unexpected top-level prompt updates: {run_dir}")
    group = result["group_reports"][0]
    require(group.get("prompt_optimizer_steps") == 0, f"unexpected prompt updates: {run_dir}")
    return config, result, submission


def candidate_agreement(short: dict[str, Any], long: dict[str, Any]) -> dict[str, int]:
    require(short.keys() == long.keys(), "submission task coverage differs")
    attempt_1 = full_pair = any_overlap = query_count = 0
    for task_id in short:
        require(len(short[task_id]) == len(long[task_id]), f"query coverage differs: {task_id}")
        for short_query, long_query in zip(short[task_id], long[task_id], strict=True):
            query_count += 1
            a = [short_query["attempt_1"], short_query["attempt_2"]]
            b = [long_query["attempt_1"], long_query["attempt_2"]]
            attempt_1 += a[0] == b[0]
            full_pair += short_query == long_query
            any_overlap += any(x == y for x in a for y in b)
    return {
        "query_count": query_count,
        "attempt_1_identical": attempt_1,
        "two_attempt_record_identical": full_pair,
        "any_candidate_overlap": any_overlap,
    }


def audit(short_dir: Path, long_dir: Path) -> dict[str, Any]:
    short_dir, long_dir = short_dir.resolve(), long_dir.resolve()
    short_config, short_result, short_submission = verified_arm(short_dir)
    long_config, long_result, long_submission = verified_arm(long_dir)

    all_config_keys = set(short_config) | set(long_config)
    differences = {
        key: {"short": short_config.get(key), "long": long_config.get(key)}
        for key in sorted(all_config_keys)
        if short_config.get(key) != long_config.get(key)
    }
    require(set(differences) == ALLOWED_CONFIG_DIFFERENCES, f"unexpected config differences: {sorted(differences)}")

    short_steps = int(short_config["steps_per_group"])
    long_steps = int(long_config["steps_per_group"])
    require(0 < short_steps < long_steps, "horizons are not strictly increasing")
    require(short_config["training_examples_per_task"] == short_steps, "short example horizon mismatch")
    require(long_config["training_examples_per_task"] == long_steps, "long example horizon mismatch")
    short_group = short_result["group_reports"][0]
    long_group = long_result["group_reports"][0]
    short_losses = short_group.get("losses")
    long_losses = long_group.get("losses")
    require(isinstance(short_losses, list) and len(short_losses) == short_steps, "short loss history mismatch")
    require(isinstance(long_losses, list) and len(long_losses) == long_steps, "long loss history mismatch")
    require(short_losses == long_losses[:short_steps], "loss prefix differs at full JSON precision")
    for field in ("group_seed", "initial_loss", "physical_batch_size", "task_ids"):
        require(short_group.get(field) == long_group.get(field), f"group prefix contract differs: {field}")

    tail = long_losses[short_steps:]
    return {
        "schema": "nvarc-noid-horizon-prefix-audit-v1",
        "status": "verified_exact_horizon_extension",
        "score_state": None,
        "short_run_dir": str(short_dir),
        "long_run_dir": str(long_dir),
        "short_steps": short_steps,
        "long_steps": long_steps,
        "exact_loss_prefix_length": short_steps,
        "allowed_config_differences": differences,
        "tail": {
            "steps": len(tail),
            "mean_loss": fmean(tail),
            "min_loss": min(tail),
            "max_loss": max(tail),
            "final_loss": tail[-1],
        },
        "submission_agreement": candidate_agreement(short_submission, long_submission),
        "short": {
            "config_sha256": sha256(short_dir / "config.json"),
            "result_sha256": sha256(short_dir / "result.json"),
            "submission_sha256": sha256(short_dir / "submission.json"),
        },
        "long": {
            "config_sha256": sha256(long_dir / "config.json"),
            "result_sha256": sha256(long_dir / "result.json"),
            "submission_sha256": sha256(long_dir / "submission.json"),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-dir", type=Path, required=True)
    parser.add_argument("--long-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    receipt = audit(args.short_dir, args.long_dir)
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
