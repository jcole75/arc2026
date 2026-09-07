#!/usr/bin/env python3
"""Select a verified grouped-TTT horizon across the sealed lower and upper frontiers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def quality(record: dict[str, Any]) -> tuple[int, float]:
    return int(record["exact_task_count"]), float(record["macro_best_attempt_cell_accuracy"])


def selection_key(record: dict[str, Any]) -> tuple[float, ...]:
    return (
        -int(record["exact_task_count"]),
        -float(record["macro_best_attempt_cell_accuracy"]),
        float(record["ttt_seconds"]),
        int(record["steps"]),
    )


def endpoint_requires_extension(records: list[dict[str, Any]]) -> bool:
    by_steps = {int(record["steps"]): record for record in records}
    require(512 in by_steps and 1024 in by_steps, "upper endpoint records are missing")
    return quality(by_steps[1024]) > quality(by_steps[512])


def find_record(records: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    matches = [record for record in records if record["arm"] == arm]
    require(len(matches) == 1, f"arm record coverage drift: {arm}")
    return matches[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-root", type=Path, required=True)
    parser.add_argument("--lower-root", type=Path, required=True)
    parser.add_argument("--upper-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parent, lower, upper = args.parent_root.resolve(), args.lower_root.resolve(), args.upper_root.resolve()
    required = (
        parent / "VERIFY_COMPLETE",
        parent / "verification.json",
        lower / "VERIFY_COMPLETE",
        lower / "verification.json",
        lower / "analysis.json",
        upper / "VERIFY_COMPLETE",
        upper / "verification.json",
        upper / "analysis.json",
    )
    for path in required:
        require(path.is_file(), f"required verified artifact missing: {path}")
    parent_verification = load(parent / "verification.json")
    lower_verification = load(lower / "verification.json")
    upper_verification = load(upper / "verification.json")
    lower_analysis = load(lower / "analysis.json")
    upper_analysis = load(upper / "analysis.json")
    require(parent_verification.get("status") == "verified_complete", "parent frontier is not verified")
    for name, receipt in (("lower", lower_verification), ("upper", upper_verification)):
        require(receipt.get("status") == "verified", f"{name} frontier is not verified")
    task_ids = parent_verification["task_ids"]
    solutions_sha = parent_verification["solutions_sha256"]
    for name, receipt in (("lower", lower_verification), ("upper", upper_verification)):
        require(receipt.get("task_ids") == task_ids, f"{name} task panel drift")
        require(receipt.get("solutions_sha256") == solutions_sha, f"{name} solution receipt drift")
    require(lower_verification["analysis_sha256"] == sha256(lower / "analysis.json"), "lower analysis hash drift")
    require(upper_verification["analysis_sha256"] == sha256(upper / "analysis.json"), "upper analysis hash drift")

    records = []
    parent_record = parent_verification["factorized_control"]
    records.append(
        {
            "arm": parent_record["arm"],
            "steps": int(parent_record["global_optimizer_updates"]),
            "prompt_steps": int(parent_record["prompt_steps"]),
            "lora_learning_rate": float(parent_record["lora_learning_rate"]),
            "prompt_learning_rate": float(parent_record["prompt_learning_rate"]),
            "exact_task_count": int(parent_record["score"]["exact_task_count"]),
            "exact_tasks": parent_record["score"]["exact_tasks"],
            "macro_best_attempt_cell_accuracy": float(parent_record["score"]["macro_best_attempt_cell_accuracy"]),
            "ttt_seconds": float(parent_record["ttt_seconds"]),
            "decode_seconds": float(parent_record["decode_seconds"]),
            "source": "parent",
        }
    )
    for source, verification, analysis in (
        ("lower", lower_verification, lower_analysis),
        ("upper", upper_verification, upper_analysis),
    ):
        analyzed = {record["arm"]: record for record in analysis["records"]}
        require(set(analyzed) == set(verification["scores"]), f"{source} analysis arm drift")
        for arm, score in verification["scores"].items():
            analyzed_record = analyzed[arm]
            require(analyzed_record["score"] == score, f"{source} score drift: {arm}")
            records.append(
                {
                    "arm": arm,
                    "steps": int(analyzed_record["steps_per_group"]),
                    "prompt_steps": int(analyzed_record["prompt_steps"]),
                    "lora_learning_rate": float(analyzed_record["lora_learning_rate"]),
                    "prompt_learning_rate": float(analyzed_record["prompt_learning_rate"]),
                    "exact_task_count": int(score["exact_task_count"]),
                    "exact_tasks": score["exact_tasks"],
                    "macro_best_attempt_cell_accuracy": float(score["macro_best_attempt_cell_accuracy"]),
                    "ttt_seconds": float(analyzed_record["ttt_seconds"]),
                    "decode_seconds": float(analyzed_record["decode_seconds"]),
                    "source": source,
                }
            )
    require({record["steps"] for record in records} == {32, 48, 64, 256, 512, 1024}, "horizon coverage drift")
    selected = min(records, key=selection_key)
    extend = endpoint_requires_extension(records)
    receipt = {
        "schema": "nvarc-qwen2b-groupwise-horizon-selection-v1",
        "status": "needs_extension" if extend else "verified",
        "selection_policy": "exact tasks, macro cell accuracy, TTT seconds, fewer steps",
        "endpoint_policy": "extend when 1024 is lexicographically better in exact count then macro cell than 512",
        "endpoint_extension_required": extend,
        "selected_arm": selected["arm"],
        "selected_steps": selected["steps"],
        "selected_prompt_steps": selected["prompt_steps"],
        "selected_lora_learning_rate": selected["lora_learning_rate"],
        "selected_prompt_learning_rate": selected["prompt_learning_rate"],
        "task_ids": task_ids,
        "solutions_sha256": solutions_sha,
        "records": sorted(records, key=lambda record: record["steps"]),
        "source_hashes": {
            "parent_verification_sha256": sha256(parent / "verification.json"),
            "lower_verification_sha256": sha256(lower / "verification.json"),
            "lower_analysis_sha256": sha256(lower / "analysis.json"),
            "upper_verification_sha256": sha256(upper / "verification.json"),
            "upper_analysis_sha256": sha256(upper / "analysis.json"),
        },
    }
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
