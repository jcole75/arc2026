#!/usr/bin/env python3
"""Independently score, audit, and seal a local LLaDA-mix QLoRA curve."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from finalize_local_lladamix_4bit_gate import _independent_score


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dataset-receipt", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    args = parser.parse_args()

    if not (args.root / "COMPLETE").is_file():
        raise SystemExit("run is not complete")
    plan = _load(args.plan)
    protocol = _load(args.root / "protocol.json")
    run = _load(args.root / "run.json")
    receipt = _load(args.dataset_receipt)
    solutions = _load(args.solutions)
    task_ids = [str(value) for value in plan["evaluation"]["task_ids"]]
    checkpoints = [int(value) for value in plan["training"]["evaluation_checkpoints"]]
    scores: dict[str, Any] = {}
    adapters: dict[str, Any] = {}
    for step in checkpoints:
        submission_path = args.root / f"submission_step_{step}.json"
        checkpoint = args.root / f"checkpoint-{step:06d}"
        score = _independent_score(_load(submission_path), solutions, task_ids)
        scores[str(step)] = score
        adapter_model = checkpoint / "adapter_model.safetensors"
        adapter_config = checkpoint / "adapter_config.json"
        checkpoint_receipt = checkpoint / "checkpoint_receipt.json"
        if not all(path.is_file() for path in (adapter_model, adapter_config, checkpoint_receipt)):
            raise SystemExit(f"incomplete checkpoint {step}")
        adapters[str(step)] = {
            "adapter_model_bytes": adapter_model.stat().st_size,
            "adapter_model_sha256": _sha256(adapter_model),
            "adapter_config_sha256": _sha256(adapter_config),
            "checkpoint_receipt_sha256": _sha256(checkpoint_receipt),
        }

    training_metrics = _load(args.root / "training_metrics.json")
    finite = all(
        math.isfinite(float(row["loss"]))
        and math.isfinite(float(row["masked_token_accuracy"]))
        for row in training_metrics
    )
    hashes = {
        "plan_sha256": _sha256(args.plan),
        "dataset_sha256": _sha256(args.dataset),
        "dataset_receipt_sha256": _sha256(args.dataset_receipt),
        "challenges_sha256": _sha256(args.challenges),
        "solutions_sha256": _sha256(args.solutions),
        "runner_sha256": _sha256(args.runner),
    }
    expected = {
        "dataset_sha256": plan["dataset"]["sample_sha256"],
        "runner_sha256": plan["runtime"]["runner_sha256"],
    }
    expected_model_hashes = {
        key: plan["model"][key]
        for key in (
            "model_safetensors_sha256",
            "config_json_sha256",
            "wrapper_modeling_sha256",
            "wrapper_configuration_sha256",
        )
    }
    hash_clean = (
        hashes["dataset_sha256"] == expected["dataset_sha256"]
        and hashes["runner_sha256"] == expected["runner_sha256"]
        and receipt["output_sha256"] == expected["dataset_sha256"]
        and protocol.get("plan_sha256") == hashes["plan_sha256"]
        and protocol.get("dataset_sha256") == hashes["dataset_sha256"]
        and protocol.get("dataset_receipt_sha256") == hashes["dataset_receipt_sha256"]
        and protocol.get("challenges_sha256") == hashes["challenges_sha256"]
        and protocol.get("runtime_versions") == plan["runtime"]["package_versions"]
        and protocol.get("model_hashes") == expected_model_hashes
    )
    label_safe = (
        protocol.get("solution_file_argument_supported") is False
        and protocol.get("test_outputs_used_for_training") is False
        and protocol.get("test_outputs_used_for_generation") is False
        and run.get("query_labels_used_for_training") is False
    )
    baseline = scores[str(checkpoints[0])]
    final = scores[str(checkpoints[-1])]
    best_step = max(
        checkpoints,
        key=lambda step: (
            scores[str(step)]["official_top2_points"],
            len(scores[str(step)]["exact_top2_task_ids"]),
            scores[str(step)]["query_hits_top2"],
            -step,
        ),
    )
    best = scores[str(best_step)]
    no_regression = (
        final["official_top2_points"] >= baseline["official_top2_points"]
        and len(final["exact_top2_task_ids"]) >= len(baseline["exact_top2_task_ids"])
    )
    quality_gain = (
        best["official_top2_points"] > baseline["official_top2_points"]
        or len(best["exact_top2_task_ids"]) > len(baseline["exact_top2_task_ids"])
    )
    audit = {
        "status": "AUDITED",
        "difficulty_selected_panel": True,
        "unbiased_holdout_estimate": False,
        "label_safe": label_safe,
        "hash_clean": hash_clean,
        "finite_training_metrics": finite,
        "checkpoints": checkpoints,
        "scores": scores,
        "adapters": adapters,
        "training_metrics": training_metrics,
        "cuda_peak_allocated_bytes": int(run["cuda_peak_allocated_bytes"]),
        "cuda_peak_reserved_bytes": int(run["cuda_peak_reserved_bytes"]),
        "wall_seconds": float(run["wall_seconds"]),
        "no_final_quality_regression": no_regression,
        "best_checkpoint": best_step,
        "best_quality_gain": quality_gain,
        "approved_for_longer_curve": bool(label_safe and hash_clean and finite and no_regression),
        "approved_for_kaggle_integration": bool(label_safe and hash_clean and finite and quality_gain),
        "hashes": hashes,
    }
    _atomic(args.root / "AUDIT.json", json.dumps(audit, indent=2, sort_keys=True) + "\n")
    files = sorted(
        path
        for path in args.root.rglob("*")
        if path.is_file() and path.name not in {"SHA256SUMS", "AUDIT_COMPLETE"}
    )
    lines = [f"{_sha256(path)}  {path.relative_to(args.root)}" for path in files]
    _atomic(args.root / "SHA256SUMS", "\n".join(lines) + "\n")
    _atomic(args.root / "AUDIT_COMPLETE", _sha256(args.root / "AUDIT.json") + "\n")
    decision = {
        key: audit[key]
        for key in ("approved_for_longer_curve", "approved_for_kaggle_integration")
    }
    print(json.dumps(decision, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
