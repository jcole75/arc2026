#!/usr/bin/env python3
"""Fail closed on the corrected online leave-one-out TTT source contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_online_ttt_source(path: Path, *, minimum_examples: int) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("status") != "complete":
        raise ValueError("online TTT source is not complete")
    if record.get("protocol") != "dynamic_online_complete_group_leave_one_out":
        raise ValueError("online TTT source has the wrong protocol")
    if int(record.get("effective_examples", -1)) < minimum_examples:
        raise ValueError("online TTT source has insufficient effective exposure")
    if record.get("ema") is not True or abs(float(record.get("ema_rate", -1.0)) - 0.999) > 1e-12:
        raise ValueError("online TTT source lacks the required EMA inference contract")
    required_true = (
        "held_target_excluded_from_support_context",
        "complete_task_groups_are_atomic",
    )
    required_false = ("stored_augmented_replay", "query_labels_loaded_by_ttt")
    if any(record.get(key) is not True for key in required_true):
        raise ValueError("online TTT source lacks a required leave-one-out invariant")
    if any(record.get(key) is not False for key in required_false):
        raise ValueError("online TTT source violates replay or label-separation invariants")
    if record.get("task_shared_augmentation_components") != [
        "dihedral",
        "color_permutation",
    ]:
        raise ValueError("online TTT source lacks the task-shared augmentation contract")
    if record.get("pair_shared_augmentation_components") != [
        "input_output_translation"
    ]:
        raise ValueError("online TTT source lacks pair-aligned translation")

    checkpoint = Path(record["checkpoint"])
    implementation = Path(record["augmentation_implementation"])
    separation = Path(record["ttt_data_separation_audit"])
    for artifact in (checkpoint, implementation, separation):
        if not artifact.is_file():
            raise FileNotFoundError(f"missing online TTT provenance artifact: {artifact}")
    expected_hashes = {
        checkpoint: record["checkpoint_sha256"],
        implementation: record["augmentation_implementation_sha256"],
        separation: record["ttt_data_separation_audit_sha256"],
    }
    for artifact, expected in expected_hashes.items():
        actual = _sha256(artifact)
        if actual != expected:
            raise ValueError(f"online TTT provenance hash mismatch: {artifact}")

    audit = json.loads(separation.read_text(encoding="utf-8"))
    if not (
        audit.get("status") == "pass"
        and audit.get("adaptation_split") == "train"
        and audit.get("adaptation_test_set_mode") is False
        and int(audit.get("train_rows", -1)) == 174
        and int(audit.get("test_query_rows", -1)) == 70
        and audit.get("query_labels_loaded_by_adaptation") is False
    ):
        raise ValueError("online TTT data-separation audit is invalid")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_json", type=Path)
    parser.add_argument("--minimum-examples", type=int, default=100_000)
    args = parser.parse_args()
    record = validate_online_ttt_source(
        args.source_json.resolve(), minimum_examples=args.minimum_examples
    )
    print(json.dumps({
        "status": "pass",
        "checkpoint": record["checkpoint"],
        "effective_examples": int(record["effective_examples"]),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
