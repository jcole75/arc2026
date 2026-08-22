#!/usr/bin/env python3
"""Validate a label-disclosed, exposure-bounded raw/EMA TTT source."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_short_horizon_ttt_source(
    path: Path, *, minimum_examples: int = 24_000, maximum_examples: int = 27_000
) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("status") != "complete":
        raise ValueError("short-horizon TTT source is not complete")
    if record.get("protocol") != "dynamic_online_complete_group_leave_one_out":
        raise ValueError("short-horizon TTT source has the wrong protocol")
    exposure = int(record.get("effective_examples", -1))
    if not minimum_examples <= exposure <= maximum_examples:
        raise ValueError("short-horizon TTT exposure is outside the allowed range")
    if int(record.get("optimizer_steps", -1)) != 400:
        raise ValueError("short-horizon TTT source has the wrong update horizon")

    variant = record.get("weight_variant")
    if variant == "ema996":
        if record.get("ema") is not True or not math.isclose(
            float(record.get("ema_rate", -1)), 0.996, abs_tol=1e-12
        ):
            raise ValueError("EMA-0.996 source contract mismatch")
    elif variant == "raw":
        if record.get("ema") is not False or record.get("ema_rate") is not None:
            raise ValueError("raw source contract mismatch")
    else:
        raise ValueError("unknown short-horizon weight variant")

    for key in ("held_target_excluded_from_support_context", "complete_task_groups_are_atomic"):
        if record.get(key) is not True:
            raise ValueError(f"missing required invariant: {key}")
    for key in ("stored_augmented_replay", "query_labels_loaded_by_ttt"):
        if record.get(key) is not False:
            raise ValueError(f"invalid short-horizon invariant: {key}")
    if record.get("task_shared_augmentation_components") != ["dihedral", "color_permutation"]:
        raise ValueError("task-shared augmentation contract mismatch")
    if record.get("pair_shared_augmentation_components") != ["input_output_translation"]:
        raise ValueError("pair-shared augmentation contract mismatch")
    if record.get("selection_uses_query_labels") is not True:
        raise ValueError("source-selection disclosure is missing")

    artifacts = {
        Path(record["checkpoint"]): record["checkpoint_sha256"],
        Path(record["augmentation_implementation"]): record["augmentation_implementation_sha256"],
        Path(record["ttt_data_separation_audit"]): record["ttt_data_separation_audit_sha256"],
    }
    for artifact, expected in artifacts.items():
        if not artifact.is_file():
            raise FileNotFoundError(f"missing short-horizon provenance artifact: {artifact}")
        if _sha256(artifact) != expected:
            raise ValueError(f"short-horizon provenance hash mismatch: {artifact}")

    audit = json.loads(Path(record["ttt_data_separation_audit"]).read_text(encoding="utf-8"))
    if not (
        audit.get("status") == "pass"
        and audit.get("adaptation_split") == "train"
        and audit.get("adaptation_test_set_mode") is False
        and int(audit.get("train_rows", -1)) == 174
        and int(audit.get("test_query_rows", -1)) == 70
        and audit.get("query_labels_loaded_by_adaptation") is False
    ):
        raise ValueError("short-horizon data-separation audit is invalid")

    summary = json.loads(Path(record["selection_summary"]).read_text(encoding="utf-8"))
    if not (
        summary.get("status") == "complete"
        and summary.get("selection_uses_query_labels") is True
        and summary["winner"]["tag"] == variant
        and summary["winner"]["checkpoint"] == record["checkpoint"]
        and summary["winner"]["checkpoint_sha256"] == record["checkpoint_sha256"]
    ):
        raise ValueError("short-horizon selection summary mismatch")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_json", type=Path)
    parser.add_argument("--minimum-examples", type=int, default=24_000)
    parser.add_argument("--maximum-examples", type=int, default=27_000)
    args = parser.parse_args()
    record = validate_short_horizon_ttt_source(
        args.source_json.resolve(),
        minimum_examples=args.minimum_examples,
        maximum_examples=args.maximum_examples,
    )
    print(json.dumps({
        "status": "pass", "checkpoint": record["checkpoint"],
        "effective_examples": int(record["effective_examples"]),
        "weight_variant": record["weight_variant"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
