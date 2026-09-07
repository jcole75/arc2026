#!/usr/bin/env python3
"""Seal the verified local no-ID/shared-ID/factorized-ID evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def compact(row: dict[str, Any]) -> dict[str, Any]:
    score = row.get("score", row)
    return {
        "arm": row["arm"],
        "mode": row.get("mode"),
        "exact_task_count": int(score.get("exact_task_count", score.get("task_hits"))),
        "task_count": int(score.get("task_count", score.get("total_tasks"))),
        "macro_best_attempt_cell_accuracy": float(score["macro_best_attempt_cell_accuracy"]),
        "exact_tasks": score["exact_tasks"],
        "ttt_seconds": float(row["ttt_seconds"]),
        "decode_seconds": float(row["decode_seconds"]),
        "prompt_steps": int(row.get("prompt_steps") or 0),
        "prompt_learning_rate": row.get("prompt_learning_rate"),
        "lora_learning_rate": row.get("lora_learning_rate"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id-stop-verification", type=Path, required=True)
    parser.add_argument("--id-stop-selection", type=Path, required=True)
    parser.add_argument("--shared-airv128-verification", type=Path, required=True)
    parser.add_argument("--groupwise-full30-verification", type=Path, required=True)
    parser.add_argument("--groupwise-replication-verification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {
        "id_stop_verification": args.id_stop_verification.resolve(),
        "id_stop_selection": args.id_stop_selection.resolve(),
        "shared_airv128_verification": args.shared_airv128_verification.resolve(),
        "groupwise_full30_verification": args.groupwise_full30_verification.resolve(),
        "groupwise_replication_verification": args.groupwise_replication_verification.resolve(),
    }
    require(all(path.is_file() for path in paths.values()), "local evidence source missing")
    values = {name: load(path) for name, path in paths.items()}
    require(values["id_stop_verification"].get("status") == "verified_complete", "ID-stop frontier is not verified")
    require(values["id_stop_selection"].get("status") == "complete", "ID-stop selection is incomplete")
    shared = values["shared_airv128_verification"]
    require(shared.get("status") == "verified_complete" and shared.get("schema") == "nvarc-qwen2b-shared-id-lr-stop-airv128-verification-v1", "shared AIRV128 verification drift")
    require(len(shared.get("records", [])) == 22 and set(shared.get("controls", {})) == {"none", "factorized"}, "shared AIRV128 arm coverage drift")
    require(shared.get("training_stream_receipts_verified") is True and shared.get("decode_view_count") == 128, "shared AIRV128 protocol drift")
    full = values["groupwise_full30_verification"]
    require(full.get("status") == "verified_complete" and full.get("schema") == "nvarc-qwen2b-groupwise-shared-airv128-group30-verification-v1", "groupwise full30 verification drift")
    require(len(full.get("task_ids", [])) == 30 and full.get("task_group_size") == 30 and full.get("physical_batch_size") == 30, "groupwise full30 scope drift")
    replication = values["groupwise_replication_verification"]
    require(replication.get("status") == "verified_complete" and replication.get("schema") == "nvarc-qwen2b-groupwise-shared-airv128-disjoint10-verification-v1", "groupwise replication drift")
    require(replication.get("development_panel_disjoint") is True and len(replication.get("task_ids", [])) == 10, "groupwise replication panel drift")
    selected = values["id_stop_selection"]
    task_local = {
        "no_id": compact(selected["best_no_id_control"]),
        "shared_id": compact(selected["best_shared_id"]),
        "factorized_id": compact(selected["best_factorized_id"]),
    }
    task_local_airv128 = {
        "no_id": compact(shared["controls"]["none"]),
        "shared_id": compact(shared["best_shared_id"]),
        "factorized_id": compact(shared["controls"]["factorized"]),
    }
    groupwise_full30 = {
        "no_id": compact(full["best_no_id"]),
        "shared_id": compact(full["best_shared_id"]),
        "factorized_id": compact(full["factorized_control"]),
    }
    bundle = {
        "schema": "nvarc-qwen2b-local-taskid-evidence-bundle-v1",
        "status": "verified_complete",
        "sources": {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()},
        "task_local_airv4_selected": task_local,
        "task_local_airv128_selected": task_local_airv128,
        "groupwise_full30_airv128": groupwise_full30,
        "groupwise_disjoint10_airv128_best_shared": compact(replication["best_shared_id"]),
        "label_safety": {
            "all_source_receipts_verified_before_sealing": True,
            "source_solution_hashes_preserved": True,
            "no_predictions_or_scores_recomputed": True,
        },
        "sealer_sha256": sha256(Path(__file__).resolve()),
    }
    atomic_json(args.output.resolve(), bundle)
    print(json.dumps(bundle, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
