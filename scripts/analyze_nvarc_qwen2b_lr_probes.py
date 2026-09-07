#!/usr/bin/env python3
"""Select matched model and ID learning rates from terminal NVARC probes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> int:
    args = parse_args()
    records: list[dict[str, Any]] = []
    for result_path in sorted(args.root.resolve().glob("*/result.json")):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("status") != "complete":
            continue
        trace_path = result_path.parent / "loss_trace.json"
        trace = (
            json.loads(trace_path.read_text(encoding="utf-8"))
            if trace_path.is_file()
            else {}
        )
        records.append(
            {
                "arm": result_path.parent.name,
                "mode": result["mode"],
                "batch_size": result["batch_size"],
                "steps": result["steps"],
                "completed_steps": result["completed_steps"],
                "pairs_per_instance": result["pairs_per_instance"],
                "data_rows": result["data_rows"],
                "data_index": result["data_index"],
                "data_files_sha256": canonical_sha256(result["data_files"]),
                "family_sha256": result["family_sha256"],
                "stream_contract": result["stream_contract"],
                "prompt_contract": result["prompt_contract"],
                "max_length": result["max_length"],
                "max_sequence_length_seen": result["max_sequence_length_seen"],
                "warmup_steps": result["warmup_steps"],
                "seed": result["seed"],
                "model": result["model"],
                "examples_seen_total": result["examples_seen_total"],
                "tokens_seen_total": result["tokens_seen_total"],
                "loss_count_total": result["loss_count_total"],
                "augmentation_instance_count": result["augmentation_instance_count"],
                "virtual_tokens": result["virtual_tokens"],
                "model_learning_rate": result["model_learning_rate"],
                "task_learning_rate": result.get("task_learning_rate"),
                "view_learning_rate": result.get("view_learning_rate"),
                "initial_loss": result["initial_loss_since_resume"],
                "final_loss": result["final_loss"],
                "last_20_mean_loss": result["last_20_mean_loss"],
                "mean_loss": result["mean_loss_since_resume"],
                "examples_per_second": (
                    result["examples_seen_total"] / result["elapsed_seconds_since_resume"]
                ),
                "peak_reserved_bytes": result["peak_reserved_bytes"],
                "loss_trace_sha256": result["loss_trace_sha256"],
                "loss_trace_path": str(trace_path),
                "loss_trace_file_sha256": (
                    file_sha256(trace_path) if trace_path.is_file() else None
                ),
                "_losses": trace.get("losses_since_resume", []),
                "_trace_start_step": trace.get("start_step"),
                "_trace_completed_steps": trace.get("completed_steps"),
                "result_path": str(result_path),
            }
        )
    no_id = {record["model_learning_rate"]: record for record in records if record["mode"] == "none"}
    factorized: dict[float, list[dict[str, Any]]] = {}
    for record in records:
        if record["mode"] == "factorized":
            factorized.setdefault(record["model_learning_rate"], []).append(record)
    expected_model_lrs = {1e-6, 3e-6, 1e-5}
    expected_id_lrs = {3e-5, 1e-4, 3e-4}
    missing_probe_configs = []
    for model_lr in sorted(expected_model_lrs):
        if model_lr not in no_id:
            missing_probe_configs.append({"mode": "none", "model_learning_rate": model_lr})
        observed_id_lrs = {
            float(record["task_learning_rate"])
            for record in factorized.get(model_lr, [])
            if record["task_learning_rate"] is not None
        }
        for id_lr in sorted(expected_id_lrs - observed_id_lrs):
            missing_probe_configs.append(
                {
                    "mode": "factorized",
                    "model_learning_rate": model_lr,
                    "id_learning_rate": id_lr,
                }
            )
    parity_errors = []
    probe_contract_errors: list[dict[str, Any]] = []
    invalid_loss_records = []
    common_keys = (
        "batch_size",
        "steps",
        "completed_steps",
        "pairs_per_instance",
        "data_rows",
        "data_index",
        "data_files_sha256",
        "family_sha256",
        "stream_contract",
        "prompt_contract",
        "max_length",
        "max_sequence_length_seen",
        "warmup_steps",
        "seed",
        "model",
        "examples_seen_total",
        "tokens_seen_total",
        "loss_count_total",
    )
    expected_contract = {
        "steps": 100,
        "completed_steps": 100,
        "pairs_per_instance": 4,
        "data_rows": 3_000_000,
        "max_length": 2048,
        "warmup_steps": 10,
        "seed": 42,
        "prompt_contract": "one input board only; assistant target only in loss",
    }
    reference = records[0] if records else None
    for record in records:
        if not all(
            math.isfinite(float(record[key]))
            for key in ("initial_loss", "final_loss", "last_20_mean_loss", "mean_loss")
        ):
            invalid_loss_records.append(record["arm"])
        if record["mode"] == "factorized":
            control = no_id.get(record["model_learning_rate"])
            if (
                control is None
                or record["task_learning_rate"] != record["view_learning_rate"]
                or abs(float(control["initial_loss"]) - float(record["initial_loss"])) > 1e-6
            ):
                parity_errors.append(record["arm"])
        mismatches = {}
        if reference is not None:
            mismatches.update(
                {
                    key: {"expected": reference[key], "actual": record[key]}
                    for key in common_keys
                    if record[key] != reference[key]
                }
            )
        mismatches.update(
            {
                key: {"expected": expected, "actual": record[key]}
                for key, expected in expected_contract.items()
                if record[key] != expected
            }
        )
        trace_mismatches = {
            "loss_trace_file_sha256": {
                "expected": record["loss_trace_sha256"],
                "actual": record["loss_trace_file_sha256"],
            }
            if record["loss_trace_file_sha256"] != record["loss_trace_sha256"]
            else None,
            "loss_trace_start_step": {
                "expected": 0,
                "actual": record["_trace_start_step"],
            }
            if record["_trace_start_step"] != 0
            else None,
            "loss_trace_completed_steps": {
                "expected": record["completed_steps"],
                "actual": record["_trace_completed_steps"],
            }
            if record["_trace_completed_steps"] != record["completed_steps"]
            else None,
            "loss_trace_length": {
                "expected": record["loss_count_total"],
                "actual": len(record["_losses"]),
            }
            if len(record["_losses"]) != record["loss_count_total"]
            else None,
        }
        mismatches.update(
            {key: value for key, value in trace_mismatches.items() if value is not None}
        )
        expected_mode_contract = (
            {"augmentation_instance_count": 0, "virtual_tokens": 0}
            if record["mode"] == "none"
            else {
                "augmentation_instance_count": record["data_rows"],
                "virtual_tokens": 1,
            }
        )
        mismatches.update(
            {
                key: {"expected": expected, "actual": record[key]}
                for key, expected in expected_mode_contract.items()
                if record[key] != expected
            }
        )
        if mismatches:
            probe_contract_errors.append({"arm": record["arm"], "mismatches": mismatches})
    for record in records:
        if record["mode"] != "factorized":
            continue
        control = no_id.get(record["model_learning_rate"])
        if control is None or len(record["_losses"]) != len(control["_losses"]):
            continue
        deltas = [
            float(actual) - float(baseline)
            for actual, baseline in zip(
                record["_losses"], control["_losses"], strict=True
            )
        ]
        record["paired_no_id_loss_delta"] = {
            "mean": statistics.fmean(deltas),
            "last_20_mean": statistics.fmean(deltas[-20:]),
            "max_absolute": max(map(abs, deltas)),
            "id_lower_loss_steps": sum(delta < 0 for delta in deltas),
            "exact_equal_steps": sum(delta == 0 for delta in deltas),
            "paired_steps": len(deltas),
        }
    candidates = []
    for model_lr in sorted(set(no_id) & set(factorized)):
        best_id = min(factorized[model_lr], key=lambda item: item["last_20_mean_loss"])
        initial_delta = abs(no_id[model_lr]["initial_loss"] - best_id["initial_loss"])
        candidates.append(
            {
                "model_learning_rate": model_lr,
                "best_id_learning_rate": best_id["task_learning_rate"],
                "no_id_last_20_mean_loss": no_id[model_lr]["last_20_mean_loss"],
                "factorized_last_20_mean_loss": best_id["last_20_mean_loss"],
                "combined_last_20_mean_loss": (
                    no_id[model_lr]["last_20_mean_loss"] + best_id["last_20_mean_loss"]
                )
                / 2,
                "zero_init_initial_loss_delta": initial_delta,
            }
        )
    valid = [
        candidate
        for candidate in candidates
        if candidate["zero_init_initial_loss_delta"] <= 1e-6
        and not missing_probe_configs
        and not parity_errors
        and not invalid_loss_records
        and not probe_contract_errors
    ]
    selected = min(valid, key=lambda item: item["combined_last_20_mean_loss"]) if valid else None
    batches = {record["batch_size"] for record in records}
    for record in records:
        record.pop("_losses")
        record.pop("_trace_start_step")
        record.pop("_trace_completed_steps")
    summary = {
        "status": "complete" if selected is not None and len(batches) == 1 else "insufficient",
        "analyzer_sha256": file_sha256(Path(__file__).resolve()),
        "batch_size": next(iter(batches)) if len(batches) == 1 else None,
        "records": records,
        "expected_model_learning_rates": sorted(expected_model_lrs),
        "expected_id_learning_rates": sorted(expected_id_lrs),
        "missing_probe_configs": missing_probe_configs,
        "zero_init_parity_errors": parity_errors,
        "invalid_loss_records": invalid_loss_records,
        "probe_contract_errors": probe_contract_errors,
        "matched_probe_keys": list(common_keys),
        "model_lr_candidates": candidates,
        "selection": selected,
        "selection_policy": (
            "lowest mean of matched no-ID and best factorized last-20 loss, with exact "
            "zero-init initial-loss parity required"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
