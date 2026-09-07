#!/usr/bin/env python3
"""Independently score a development-only LLaDA-mix QLoRA curve."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from finalize_local_lladamix_4bit_gate import _independent_score


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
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
    plan = load(args.plan)
    protocol = load(args.root / "protocol.json")
    run = load(args.root / "run.json")
    receipt = load(args.dataset_receipt)
    solutions = load(args.solutions)
    task_ids = [str(value) for value in plan["evaluation"]["task_ids"]]
    checkpoints = [int(value) for value in plan["training"]["evaluation_checkpoints"]]

    scores: dict[str, Any] = {}
    adapters: dict[str, Any] = {}
    for step in checkpoints:
        score = _independent_score(load(args.root / f"submission_step_{step}.json"), solutions, task_ids)
        scores[str(step)] = score
        checkpoint = args.root / f"checkpoint-{step:06d}"
        adapter_model = checkpoint / "adapter_model.safetensors"
        adapter_config = checkpoint / "adapter_config.json"
        checkpoint_receipt = checkpoint / "checkpoint_receipt.json"
        if not all(path.is_file() for path in (adapter_model, adapter_config, checkpoint_receipt)):
            raise SystemExit(f"incomplete checkpoint {step}")
        adapters[str(step)] = {
            "adapter_model_sha256": sha256(adapter_model),
            "adapter_config_sha256": sha256(adapter_config),
            "checkpoint_receipt_sha256": sha256(checkpoint_receipt),
        }

    metrics = load(args.root / "training_metrics.json")
    finite = all(
        math.isfinite(float(row["loss"])) and math.isfinite(float(row["masked_token_accuracy"])) for row in metrics
    )
    hashes = {
        "plan_sha256": sha256(args.plan),
        "dataset_sha256": sha256(args.dataset),
        "dataset_receipt_sha256": sha256(args.dataset_receipt),
        "challenges_sha256": sha256(args.challenges),
        "solutions_sha256": sha256(args.solutions),
        "runner_sha256": sha256(args.runner),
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
        hashes["dataset_sha256"] == plan["dataset"]["sample_sha256"]
        and hashes["runner_sha256"] == plan["runtime"]["runner_sha256"]
        and receipt["output_sha256"] == plan["dataset"]["sample_sha256"]
        and receipt["dataset_manifest_sha256"] == plan["dataset"]["manifest_sha256"]
        and receipt["holdout"] == plan["dataset"]["holdout"]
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

    def rank(step: int) -> tuple[float, int, int, int]:
        score = scores[str(step)]
        return (
            float(score["official_top2_points"]),
            len(score["exact_top2_task_ids"]),
            int(score["query_hits_top2"]),
            -step,
        )

    selected = max(checkpoints, key=rank)
    base = scores[str(checkpoints[0])]
    winner = scores[str(selected)]
    strict_gain = (
        winner["official_top2_points"] > base["official_top2_points"]
        or len(winner["exact_top2_task_ids"]) > len(base["exact_top2_task_ids"])
        or winner["query_hits_top2"] > base["query_hits_top2"]
    )
    decision = (
        "ADVANCE_ONE_CHECKPOINT_TO_ARC15_CONFIRM20"
        if label_safe and hash_clean and finite and strict_gain
        else "REJECT_LONGER_GLOBAL_QLORA_AT_LR2E5"
    )
    audit = {
        "status": "AUDITED",
        "panel_role": plan["evaluation"]["panel_role"],
        "unbiased_holdout_estimate": False,
        "label_safe": label_safe,
        "hash_clean": hash_clean,
        "finite_training_metrics": finite,
        "scores": scores,
        "adapters": adapters,
        "selected_checkpoint": selected,
        "strict_development_gain": strict_gain,
        "decision": decision,
        "promotion_approved": False,
        "confirmation_required": True,
        "confirmation_task_ids": plan["confirmation"]["task_ids"],
        "training_metrics": metrics,
        "wall_seconds": float(run["wall_seconds"]),
        "cuda_peak_allocated_bytes": int(run["cuda_peak_allocated_bytes"]),
        "cuda_peak_reserved_bytes": int(run["cuda_peak_reserved_bytes"]),
        "hashes": hashes,
    }
    atomic_json(args.root / "AUDIT.json", audit)
    files = sorted(
        path for path in args.root.rglob("*") if path.is_file() and path.name not in {"SHA256SUMS", "AUDIT_COMPLETE"}
    )
    lines = [f"{sha256(path)}  {path.relative_to(args.root)}" for path in files]
    (args.root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.root / "AUDIT_COMPLETE").write_text(sha256(args.root / "AUDIT.json") + "\n", encoding="utf-8")
    print(json.dumps({"decision": decision, "selected_checkpoint": selected}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
