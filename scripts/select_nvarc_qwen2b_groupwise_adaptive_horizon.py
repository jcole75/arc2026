#!/usr/bin/env python3
"""Emit the final transferable grouped-TTT horizon after adaptive extension."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def selection_key(record: dict[str, Any]) -> tuple[float, ...]:
    return (-int(record["exact_task_count"]), -float(record["macro_best_attempt_cell_accuracy"]), float(record["ttt_seconds"]), int(record["steps"]))


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upper-root", type=Path, required=True)
    parser.add_argument("--adaptive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    upper, adaptive = args.upper_root.resolve(), args.adaptive_root.resolve()
    upper_path = upper / "horizon_selection.json"
    require((upper / "VERIFY_COMPLETE").is_file() and upper_path.is_file(), "upper selection is incomplete")
    base = load(upper_path)
    require(base.get("status") in {"verified", "needs_extension"}, "upper selection status drift")
    records = list(base["records"])
    source_hashes = {"upper_selection_sha256": sha256(upper_path)}
    endpoint_bracketed = base.get("status") == "verified"
    if not endpoint_bracketed:
        verification_path, analysis_path = adaptive / "verification.json", adaptive / "analysis.json"
        require((adaptive / "VERIFY_COMPLETE").is_file(), "adaptive verification is incomplete")
        verification, analysis = load(verification_path), load(analysis_path)
        require(verification.get("status") == "verified", "adaptive verification status drift")
        require(verification.get("final_analysis_sha256") == sha256(analysis_path), "adaptive analysis hash drift")
        analyzed = {row["arm"]: row for row in analysis["records"]}
        require(set(analyzed) == set(verification["scores"]), "adaptive arm coverage drift")
        for arm, score in verification["scores"].items():
            row = analyzed[arm]
            require(row["score"] == score, f"adaptive score drift: {arm}")
            records.append({
                "arm": arm,
                "steps": int(row["steps_per_group"]),
                "prompt_steps": int(row["prompt_steps"]),
                "lora_learning_rate": float(row["lora_learning_rate"]),
                "prompt_learning_rate": float(row["prompt_learning_rate"]),
                "exact_task_count": int(score["exact_task_count"]),
                "exact_tasks": score["exact_tasks"],
                "macro_best_attempt_cell_accuracy": float(score["macro_best_attempt_cell_accuracy"]),
                "ttt_seconds": float(row["ttt_seconds"]),
                "decode_seconds": float(row["decode_seconds"]),
                "source": "adaptive",
            })
        endpoint_bracketed = bool(verification["endpoint_bracketed"])
        source_hashes.update({"adaptive_verification_sha256": sha256(verification_path), "adaptive_analysis_sha256": sha256(analysis_path)})
    selected = min(records, key=selection_key)
    receipt = {
        "schema": "nvarc-qwen2b-groupwise-adaptive-horizon-selection-v1",
        "status": "verified" if endpoint_bracketed else "unbracketed_at_4096",
        "endpoint_bracketed": endpoint_bracketed,
        "selection_policy": "exact tasks, macro cell accuracy, TTT seconds, fewer steps",
        "selected_arm": selected["arm"],
        "selected_steps": int(selected["steps"]),
        "selected_prompt_steps": int(selected["prompt_steps"]),
        "selected_lora_learning_rate": float(selected["lora_learning_rate"]),
        "selected_prompt_learning_rate": float(selected["prompt_learning_rate"]),
        "task_ids": base["task_ids"],
        "solutions_sha256": base["solutions_sha256"],
        "records": sorted(records, key=lambda row: int(row["steps"])),
        "source_hashes": source_hashes,
    }
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
