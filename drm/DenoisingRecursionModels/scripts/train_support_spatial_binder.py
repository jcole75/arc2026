#!/usr/bin/env python3
"""Train the preregistered support-grounded spatial binder."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.support_spatial_binder import SupportSpatialBinder
from support_spatial_data import (
    Component,
    SpatialRecords,
    build_spatial_records,
    component_features,
    eligible_tasks,
    load_arc_tasks,
    locked_task_ids,
    permute_tasks,
    position_role,
    record_keys,
)


MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parents[1]
RAW_ARC = REPO_ROOT / "data" / "arc-agi-1_training_challenges.json"
ROLE_MANIFEST = (
    MODEL_ROOT / "results" / "support_role_binder_20260810_v1" / "manifest.json"
)
PROTOCOL = (
    REPO_ROOT
    / "drm"
    / "experiments_to_do"
    / "support_grounded_spatial_recovery_program.md"
)
SYNTHETIC_ROOT = MODEL_ROOT / "results" / "factorized_typed_workspace_20260810_v1"
SYNTHETIC_SEEDS = (52, 53, 54)
TRAINING_SEEDS = {52: 9162, 53: 9163, 54: 9164}
PERMUTATION = (0, 4, 7, 2, 9, 1, 8, 3, 6, 5)
EXPECTED_TRAIN_TASKS = {
    "0e206a2e", "31aa019c", "3631a71a", "363442ee", "54d9e175",
    "6c434453", "ae3edfdc", "b8825c91", "d687bc17", "dc433765",
    "e26a3af2", "ecdecbb3",
}
EXPECTED_VALIDATION_TASKS = {
    "1caeab9d", "1f642eb9", "5168d44c", "6d0160f0", "a1570a43",
    "a48eeaf7",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _binary_metrics(
    labels: torch.Tensor, predictions: torch.Tensor, sizes: torch.Tensor
) -> dict[str, float]:
    labels = labels.bool()
    predictions = predictions.bool()
    true_positive = int((labels & predictions).sum())
    true_negative = int((~labels & ~predictions).sum())
    false_positive = int((~labels & predictions).sum())
    false_negative = int((labels & ~predictions).sum())
    positive = int(labels.sum())
    negative = int((~labels).sum())
    positive_recall = true_positive / max(positive, 1)
    negative_recall = true_negative / max(negative, 1)
    balanced = (positive_recall + negative_recall) / 2
    f1 = 2 * true_positive / max(
        2 * true_positive + false_positive + false_negative, 1
    )
    intersection = int(sizes[labels & predictions].sum())
    union = int(sizes[labels | predictions].sum())
    return {
        "selection_balanced_accuracy": balanced,
        "selection_f1": f1,
        "cell_mask_iou": intersection / max(union, 1),
        "selected_records": positive,
        "unselected_records": negative,
    }


@torch.no_grad()
def evaluate(
    model: SupportSpatialBinder,
    records: SpatialRecords,
    device: torch.device,
    batch_size: int = 2048,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    model.eval()
    selection: list[torch.Tensor] = []
    direct: list[torch.Tensor] = []
    source: list[torch.Tensor] = []
    target: list[torch.Tensor] = []
    for start in range(0, len(records), batch_size):
        output = model(records.features[start : start + batch_size].to(device))
        selection.append((output["selection_logits"].sigmoid() >= 0.5).cpu())
        direct.append(output["direct_position_logits"].argmax(-1).cpu())
        source.append(output["source_bottleneck_logits"].argmax(-1).cpu())
        target.append(output["target_bottleneck_logits"].argmax(-1).cpu())
    predictions = {
        "selection": torch.cat(selection),
        "direct": torch.cat(direct),
        "source": torch.cat(source),
        "target": torch.cat(target),
    }
    metrics: dict[str, Any] = _binary_metrics(
        records.selected_labels, predictions["selection"], records.component_sizes
    )
    metrics.update(
        {
            "direct_position_accuracy": float(
                (predictions["direct"] == records.source_position_roles).float().mean()
            ),
            "source_bottleneck_accuracy": float(
                (predictions["source"] == records.source_position_roles).float().mean()
            ),
            "target_bottleneck_accuracy": float(
                (predictions["target"] == records.target_position_roles).float().mean()
            ),
            "records": len(records),
        }
    )
    family_metrics: dict[str, dict[str, float]] = {}
    for family in sorted(set(records.families)):
        indices = torch.tensor(
            [index for index, value in enumerate(records.families) if value == family]
        )
        family_binary = _binary_metrics(
            records.selected_labels[indices],
            predictions["selection"][indices],
            records.component_sizes[indices],
        )
        family_binary.update(
            {
                "records": int(indices.numel()),
                "source_bottleneck_accuracy": float(
                    (
                        predictions["source"][indices]
                        == records.source_position_roles[indices]
                    ).float().mean()
                ),
                "target_bottleneck_accuracy": float(
                    (
                        predictions["target"][indices]
                        == records.target_position_roles[indices]
                    ).float().mean()
                ),
            }
        )
        family_metrics[family] = family_binary
    metrics["families"] = family_metrics
    return metrics, predictions


def deterministic_baseline(records: SpatialRecords) -> dict[str, float]:
    predictions = records.features[:, 0] >= 0.5
    return _binary_metrics(records.selected_labels, predictions, records.component_sizes)


def translation_audit() -> dict[str, float | int]:
    original = Component(1, ((2, 2),), 1, 1, 1, "point", False, 2.0, 2.0)
    translated = Component(1, ((4, 4),), 1, 1, 1, "point", False, 4.0, 4.0)
    left = component_features(
        original, [original], height=8, width=8, color_role=1,
        support_values=[True, True],
    )
    right = component_features(
        translated, [translated], height=8, width=8, color_role=1,
        support_values=[True, True],
    )
    expected = list(left)
    expected[7] += 2 / 7
    expected[8] += 2 / 7
    error = max(abs(value - target) for value, target in zip(right, expected))
    return {
        "max_feature_error": error,
        "source_role": position_role(original, 8, 8),
        "translated_role": position_role(translated, 8, 8),
        "expected_translated_role": 10,
    }


def seed_gate(report: dict[str, Any]) -> dict[str, Any]:
    validation = report["validation"]
    conditions = {
        "selection_balanced_accuracy": validation["selection_balanced_accuracy"] >= 0.90,
        "selection_f1": validation["selection_f1"] >= 0.90,
        "cell_mask_iou": validation["cell_mask_iou"] >= 0.85,
        "direct_position_accuracy": validation["direct_position_accuracy"] >= 0.97,
        "source_bottleneck_accuracy": validation["source_bottleneck_accuracy"] >= 0.95,
        "target_bottleneck_accuracy": validation["target_bottleneck_accuracy"] >= 0.95,
        "permutation_feature_error": report["permutation"]["max_feature_error"] <= 1e-7,
        "permutation_labels_equal": report["permutation"]["labels_equal"],
        "permutation_predictions_equal": report["permutation"]["predictions_equal"],
        "translation_error": report["translation"]["max_feature_error"] <= 1e-7,
        "translation_role": report["translation"]["translated_role"]
        == report["translation"]["expected_translated_role"],
        "families": all(
            metrics["selection_balanced_accuracy"] >= 0.80
            and metrics["cell_mask_iou"] >= 0.75
            and metrics["source_bottleneck_accuracy"] >= 0.90
            and metrics["target_bottleneck_accuracy"] >= 0.90
            for metrics in validation["families"].values()
        ),
        "frozen_core": report["frozen_core_audit"]["exact"],
    }
    return {"conditions": conditions, "passed": all(conditions.values())}


def preflight() -> tuple[
    dict[str, dict], list[Any], SpatialRecords, SpatialRecords, SpatialRecords
]:
    tasks = load_arc_tasks(RAW_ARC)
    exclusions = locked_task_ids(ROLE_MANIFEST)
    if len(exclusions) != 186:
        raise SystemExit(f"locked exclusion count changed: {len(exclusions)}")
    eligibility = eligible_tasks(tasks, exclusions)
    train_ids = {item.task_id for item in eligibility if item.split == "train"}
    validation_ids = {
        item.task_id for item in eligibility if item.split == "validation"
    }
    if train_ids != EXPECTED_TRAIN_TASKS or validation_ids != EXPECTED_VALIDATION_TASKS:
        raise SystemExit(
            f"spatial membership changed: train={sorted(train_ids)} "
            f"validation={sorted(validation_ids)}"
        )
    train_families = {item.family for item in eligibility if item.split == "train"}
    validation_families = {
        item.family for item in eligibility if item.split == "validation"
    }
    if train_ids & validation_ids or train_families & validation_families:
        raise SystemExit("spatial train/validation overlap")
    train_records = build_spatial_records(tasks, eligibility, "train")
    validation_records = build_spatial_records(tasks, eligibility, "validation")
    if (len(train_records), int(train_records.selected_labels.sum())) != (1466, 239):
        raise SystemExit("training spatial coverage changed")
    if (len(validation_records), int(validation_records.selected_labels.sum())) != (179, 126):
        raise SystemExit("validation spatial coverage changed")
    selected_tasks = {item.task_id: tasks[item.task_id] for item in eligibility}
    permuted_tasks = permute_tasks(selected_tasks, PERMUTATION)
    permuted_validation = build_spatial_records(
        permuted_tasks, eligibility, "validation"
    )
    return tasks, eligibility, train_records, validation_records, permuted_validation


def manifest_payload(args: argparse.Namespace, eligibility: list[Any]) -> dict[str, Any]:
    checkpoints = {
        str(seed): {
            "path": str((SYNTHETIC_ROOT / f"seed{seed}" / "workspace.pt").resolve()),
            "sha256": sha256(SYNTHETIC_ROOT / f"seed{seed}" / "workspace.pt"),
        }
        for seed in SYNTHETIC_SEEDS
    }
    source_files = [
        Path(__file__),
        MODEL_ROOT / "models" / "support_spatial_binder.py",
        MODEL_ROOT / "support_spatial_data.py",
        MODEL_ROOT / "tests" / "test_support_spatial_binder.py",
        PROTOCOL,
    ]
    return {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "user replied Go to support-grounded spatial-operations goal",
        "arguments": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "device": args.device,
            "smoke": args.smoke,
        },
        "synthetic_seeds": list(SYNTHETIC_SEEDS),
        "training_seeds": TRAINING_SEEDS,
        "raw_arc": {"path": str(RAW_ARC.resolve()), "sha256": sha256(RAW_ARC)},
        "role_manifest": {
            "path": str(ROLE_MANIFEST.resolve()),
            "sha256": sha256(ROLE_MANIFEST),
        },
        "locked_exclusion_count": len(locked_task_ids(ROLE_MANIFEST)),
        "eligible_tasks": [item.__dict__ for item in eligibility],
        "coverage": {
            split: {
                "tasks": sum(item.split == split for item in eligibility),
                "families": sorted(
                    {item.family for item in eligibility if item.split == split}
                ),
                "records": sum(
                    item.records for item in eligibility if item.split == split
                ),
                "selected_records": sum(
                    item.selected_records
                    for item in eligibility
                    if item.split == split
                ),
                "selected_cells": sum(
                    item.selected_cells for item in eligibility if item.split == split
                ),
                "unselected_cells": sum(
                    item.unselected_cells for item in eligibility if item.split == split
                ),
            }
            for split in ("train", "validation")
        },
        "synthetic_checkpoints": checkpoints,
        "source_sha256": {
            os.path.relpath(path, REPO_ROOT): sha256(path) for path in source_files
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
            ),
            "platform": platform.platform(),
        },
    }


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    normalized = dict(payload)
    normalized.pop("created_at_utc", None)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        existing.pop("created_at_utc", None)
        if existing != normalized:
            raise SystemExit(f"spatial-binder manifest mismatch: {path}")
        return
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def train_seed(
    *,
    synthetic_seed: int,
    checkpoint: Path,
    train_records: SpatialRecords,
    validation_records: SpatialRecords,
    permuted_validation: SpatialRecords,
    args: argparse.Namespace,
    output_root: Path,
) -> dict[str, Any]:
    training_seed = TRAINING_SEEDS[synthetic_seed]
    random.seed(training_seed)
    torch.manual_seed(training_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training_seed)
    device = torch.device(args.device)
    model = SupportSpatialBinder(checkpoint).to(device)
    initial_core = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.factorized_core.state_dict().items()
    }
    trainable_names = model.trainable_parameter_names()
    if not trainable_names or any(
        name.startswith("factorized_core.") for name in trainable_names
    ):
        raise RuntimeError(f"invalid trainable parameters: {trainable_names}")
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    positives = int(train_records.selected_labels.sum())
    negatives = len(train_records) - positives
    positive_weight = torch.tensor(negatives / positives, device=device)
    generator = torch.Generator().manual_seed(training_seed + 1000)
    start = time.perf_counter()
    final_loss = math.nan
    model.train()
    for step in range(1, args.steps + 1):
        indices = torch.randint(
            len(train_records), (args.batch_size,), generator=generator
        )
        features = train_records.features[indices].to(device)
        selected = train_records.selected_labels[indices].float().to(device)
        source = train_records.source_position_roles[indices].to(device)
        target = train_records.target_position_roles[indices].to(device)
        output = model(features)
        selection_loss = F.binary_cross_entropy_with_logits(
            output["selection_logits"], selected, pos_weight=positive_weight
        )
        direct_loss = F.cross_entropy(output["direct_position_logits"], source)
        source_loss = F.cross_entropy(output["source_bottleneck_logits"], source)
        target_loss = F.cross_entropy(output["target_bottleneck_logits"], target)
        loss = selection_loss + 0.5 * direct_loss + source_loss + target_loss
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"nonfinite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            1.0,
        )
        optimizer.step()
        final_loss = float(loss.detach())
        if step == 1 or step % 250 == 0 or step == args.steps:
            print(
                f"synthetic_seed={synthetic_seed} step={step}/{args.steps} "
                f"loss={final_loss:.6f}"
            )
    elapsed = time.perf_counter() - start
    validation, predictions = evaluate(model, validation_records, device)
    permuted_metrics, permuted_predictions = evaluate(
        model, permuted_validation, device
    )
    if record_keys(validation_records) != record_keys(permuted_validation):
        raise RuntimeError("color permutation changed record identity/order")
    max_feature_error = float(
        (validation_records.features - permuted_validation.features).abs().max()
    )
    final_core = model.factorized_core.state_dict()
    changed_core = [
        name
        for name in initial_core
        if not torch.equal(initial_core[name], final_core[name].cpu())
    ]
    report: dict[str, Any] = {
        "synthetic_seed": synthetic_seed,
        "training_seed": training_seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "final_loss": final_loss,
        "elapsed_seconds": elapsed,
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "trainable_parameter_names": trainable_names,
        "validation": validation,
        "deterministic_baseline": deterministic_baseline(validation_records),
        "permutation": {
            "max_feature_error": max_feature_error,
            "labels_equal": torch.equal(
                validation_records.selected_labels,
                permuted_validation.selected_labels,
            ),
            "metrics": permuted_metrics,
            "predictions_equal": all(
                torch.equal(predictions[name], permuted_predictions[name])
                for name in predictions
            ),
        },
        "translation": translation_audit(),
        "frozen_core_audit": {
            "exact": not changed_core,
            "changed_tensors": changed_core,
            "initial_digest": tensor_digest(initial_core),
            "final_digest": tensor_digest(
                {name: tensor.detach().cpu() for name, tensor in final_core.items()}
            ),
        },
    }
    report["gate"] = seed_gate(report)
    seed_root = output_root / f"seed{synthetic_seed}"
    seed_root.mkdir(parents=True, exist_ok=True)
    binder_state = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
        if not name.startswith("factorized_core.")
    }
    torch.save(
        {
            "format_version": 1,
            "synthetic_seed": synthetic_seed,
            "training_seed": training_seed,
            "binder_state": binder_state,
            "trainable_parameter_names": trainable_names,
        },
        seed_root / "binder.pt",
    )
    (seed_root / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def write_summary(output_root: Path, reports: list[dict[str, Any]]) -> None:
    passing = sum(report["gate"]["passed"] for report in reports)
    summary = {
        "format_version": 1,
        "reports": reports,
        "program_gate": {
            "required_passing_seeds": 2,
            "passing_seeds": passing,
            "passed": passing >= 2,
            "decision": (
                "eligible for separately registered selective-operation transfer"
                if passing >= 2
                else "stop before selective-operation transfer"
            ),
        },
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Support-grounded spatial recovery",
        "",
        "| Seed | Selection balanced | Selection F1 | Cell IoU | Direct position | Source bottleneck | Target bottleneck | Gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for report in reports:
        value = report["validation"]
        lines.append(
            f"| {report['synthetic_seed']} | "
            f"{value['selection_balanced_accuracy']:.6f} | "
            f"{value['selection_f1']:.6f} | "
            f"{value['cell_mask_iou']:.6f} | "
            f"{value['direct_position_accuracy']:.6f} | "
            f"{value['source_bottleneck_accuracy']:.6f} | "
            f"{value['target_bottleneck_accuracy']:.6f} | "
            f"{'PASS' if report['gate']['passed'] else 'fail'} |"
        )
    lines.extend(
        (
            "",
            f"Decision: **{summary['program_gate']['decision']}** "
            f"({passing}/2 passing seeds).",
            "",
        )
    )
    (output_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--authorized", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if not args.authorized:
        raise SystemExit("support-grounded spatial recovery requires --authorized")
    if args.smoke and args.steps > 20:
        raise SystemExit("registered smoke is limited to 20 steps")
    if not args.smoke and (
        args.steps != 1000
        or args.batch_size != 512
        or args.learning_rate != 0.001
        or args.weight_decay != 0.0001
    ):
        raise SystemExit("full run arguments differ from frozen protocol")
    _, eligibility, train_records, validation_records, permuted_validation = preflight()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    write_manifest(output_root / "manifest.json", manifest_payload(args, eligibility))
    reports = []
    seeds = SYNTHETIC_SEEDS[:1] if args.smoke else SYNTHETIC_SEEDS
    for synthetic_seed in seeds:
        reports.append(
            train_seed(
                synthetic_seed=synthetic_seed,
                checkpoint=SYNTHETIC_ROOT / f"seed{synthetic_seed}" / "workspace.pt",
                train_records=train_records,
                validation_records=validation_records,
                permuted_validation=permuted_validation,
                args=args,
                output_root=output_root,
            )
        )
    write_summary(output_root, reports)
    print((output_root / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
