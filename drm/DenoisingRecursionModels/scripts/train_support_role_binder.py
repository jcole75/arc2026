#!/usr/bin/env python3
"""Train the preregistered support-grounded role binder."""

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

from models.support_role_binder import SupportRoleBinder
from support_role_data import (
    PRIOR_COHORTS,
    RoleRecords,
    build_role_records,
    eligible_tasks,
    excluded_task_ids,
    load_arc_tasks,
    permute_tasks,
    record_keys,
)


MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parents[1]
RAW_ARC = REPO_ROOT / "data" / "arc-agi-1_training_challenges.json"
PROTOCOL = (
    REPO_ROOT
    / "drm"
    / "experiments_to_do"
    / "support_grounded_role_binding_program.md"
)
SYNTHETIC_ROOT = (
    MODEL_ROOT / "results" / "factorized_typed_workspace_20260810_v1"
)
SYNTHETIC_SEEDS = (52, 53, 54)
TRAINING_SEEDS = {52: 7152, 53: 7153, 54: 7154}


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


def _metrics_from_predictions(
    records: RoleRecords,
    direct_roles: torch.Tensor,
    bottleneck_roles: torch.Tensor,
    change_predictions: torch.Tensor,
) -> dict[str, Any]:
    direct_colors = records.role_colors.gather(1, direct_roles[:, None]).squeeze(1)
    bottleneck_colors = records.role_colors.gather(
        1, bottleneck_roles[:, None]
    ).squeeze(1)
    change_mask = records.change_mask
    correspondence = records.correspondence_mask

    truth = records.change_labels[change_mask].bool()
    predicted = change_predictions[change_mask].bool()
    true_positive = int((truth & predicted).sum())
    true_negative = int((~truth & ~predicted).sum())
    false_positive = int((~truth & predicted).sum())
    false_negative = int((truth & ~predicted).sum())
    recalls = []
    if true_positive + false_negative:
        recalls.append(true_positive / (true_positive + false_negative))
    if true_negative + false_positive:
        recalls.append(true_negative / (true_negative + false_positive))
    balanced_accuracy = sum(recalls) / len(recalls)
    f1_denominator = 2 * true_positive + false_positive + false_negative
    f1 = 2 * true_positive / f1_denominator if f1_denominator else 1.0

    direct_accuracy = float(
        (direct_colors[correspondence] == records.target_colors[correspondence])
        .float()
        .mean()
    )
    bottleneck_accuracy = float(
        (
            bottleneck_colors[correspondence]
            == records.target_colors[correspondence]
        )
        .float()
        .mean()
    )

    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, (task_id, query_index, scored) in enumerate(
        zip(
            records.task_ids,
            records.query_indices.tolist(),
            correspondence.tolist(),
        )
    ):
        if scored:
            groups[(task_id, query_index)].append(index)
    pairs: set[tuple[int, int]] = set()
    for indices in groups.values():
        if len(indices) < 2:
            continue
        for offset, first in enumerate(indices):
            second = indices[(offset + 1) % len(indices)]
            pairs.add(tuple(sorted((first, second))))
            if offset:
                pairs.add(tuple(sorted((indices[0], first))))
    equality_correct = 0
    for first, second in pairs:
        true_equal = bool(records.target_colors[first] == records.target_colors[second])
        predicted_equal = bool(
            bottleneck_colors[first] == bottleneck_colors[second]
        )
        equality_correct += int(true_equal == predicted_equal)
    equality_accuracy = equality_correct / len(pairs) if pairs else 0.0
    return {
        "records": len(records),
        "change_scored": int(change_mask.sum()),
        "correspondence_scored": int(correspondence.sum()),
        "change_balanced_accuracy": balanced_accuracy,
        "change_f1": f1,
        "change_confusion": {
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
        },
        "direct_target_accuracy": direct_accuracy,
        "bottleneck_target_accuracy": bottleneck_accuracy,
        "equality_pairs": len(pairs),
        "equality_accuracy": equality_accuracy,
    }


@torch.no_grad()
def evaluate(
    model: SupportRoleBinder,
    records: RoleRecords,
    device: torch.device,
    *,
    chunk_size: int = 4096,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    model.eval()
    direct: list[torch.Tensor] = []
    bottleneck: list[torch.Tensor] = []
    changed: list[torch.Tensor] = []
    for start in range(0, len(records), chunk_size):
        stop = min(start + chunk_size, len(records))
        output = model(
            records.candidate_features[start:stop].to(device),
            records.change_features[start:stop].to(device),
            records.active_roles[start:stop].to(device),
        )
        direct.append(output["direct_logits"].argmax(-1).cpu())
        bottleneck.append(output["bottleneck_logits"].argmax(-1).cpu())
        changed.append((output["change_logits"].sigmoid() >= 0.5).cpu())
    predictions = {
        "direct_roles": torch.cat(direct),
        "bottleneck_roles": torch.cat(bottleneck),
        "change_predictions": torch.cat(changed),
    }
    metrics = _metrics_from_predictions(records, **predictions)
    family_metrics: dict[str, dict[str, Any]] = {}
    for family in sorted(set(records.families)):
        indices = torch.tensor(
            [index for index, value in enumerate(records.families) if value == family],
            dtype=torch.long,
        )
        subset = records.subset(indices)
        family_metrics[family] = _metrics_from_predictions(
            subset,
            direct_roles=predictions["direct_roles"][indices],
            bottleneck_roles=predictions["bottleneck_roles"][indices],
            change_predictions=predictions["change_predictions"][indices],
        )
    metrics["families"] = family_metrics
    return metrics, predictions


def baseline_metrics(records: RoleRecords) -> dict[str, Any]:
    direct_roles = records.candidate_features[:, :, 1].argmax(-1)
    change_predictions = records.change_features[:, 0] >= 0.5
    return _metrics_from_predictions(
        records,
        direct_roles=direct_roles,
        bottleneck_roles=direct_roles,
        change_predictions=change_predictions,
    )


def gate(report: dict[str, Any]) -> dict[str, Any]:
    validation = report["validation"]
    conditions = {
        "change_balanced_accuracy": validation["change_balanced_accuracy"] >= 0.90,
        "change_f1": validation["change_f1"] >= 0.80,
        "direct_target_accuracy": validation["direct_target_accuracy"] >= 0.95,
        "bottleneck_target_accuracy": validation["bottleneck_target_accuracy"] >= 0.95,
        "equality_accuracy": validation["equality_accuracy"] >= 0.98,
        "permutation_feature_error": report["permutation"]["max_feature_error"] <= 1e-7,
        "permutation_direct_equal": report["permutation"]["direct_accuracy_equal"],
        "permutation_bottleneck_equal": report["permutation"]["bottleneck_accuracy_equal"],
        "family_strata": all(
            item["change_balanced_accuracy"] >= 0.80
            and item["bottleneck_target_accuracy"] >= 0.85
            for item in validation["families"].values()
        ),
        "frozen_core_exact": report["frozen_core_audit"]["exact"],
    }
    return {"conditions": conditions, "passed": all(conditions.values())}


def manifest_payload(
    args: argparse.Namespace,
    eligibility: list,
    train_records: RoleRecords,
    validation_records: RoleRecords,
    excluded: set[str],
) -> dict[str, Any]:
    checkpoints = {
        seed: SYNTHETIC_ROOT / f"seed{seed}" / "workspace.pt"
        for seed in SYNTHETIC_SEEDS
    }
    exclusion_paths = {
        cohort: MODEL_ROOT / "data" / cohort / "identifiers.json"
        for cohort in PRIOR_COHORTS
    }
    source_paths = (
        Path(__file__).resolve(),
        MODEL_ROOT / "models" / "support_role_binder.py",
        MODEL_ROOT / "support_role_data.py",
        PROTOCOL,
    )
    return {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "user replied Go to support-grounded role-binding goal",
        "arguments": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "device": str(args.device),
            "smoke": args.smoke,
        },
        "synthetic_seeds": list(SYNTHETIC_SEEDS),
        "training_seeds": {
            str(seed): training_seed
            for seed, training_seed in TRAINING_SEEDS.items()
        },
        "raw_arc": {"path": str(RAW_ARC.resolve()), "sha256": sha256(RAW_ARC)},
        "excluded_task_ids": sorted(excluded),
        "exclusion_manifests": {
            cohort: {"path": str(path.resolve()), "sha256": sha256(path)}
            for cohort, path in exclusion_paths.items()
        },
        "synthetic_checkpoints": {
            str(seed): {"path": str(path.resolve()), "sha256": sha256(path)}
            for seed, path in checkpoints.items()
        },
        "eligible_tasks": [item.__dict__ for item in eligibility],
        "coverage": {
            "train_tasks": sum(item.split == "train" for item in eligibility),
            "validation_tasks": sum(item.split == "validation" for item in eligibility),
            "train_families": sorted(
                {item.family for item in eligibility if item.split == "train"}
            ),
            "validation_families": sorted(
                {item.family for item in eligibility if item.split == "validation"}
            ),
            "train_records": len(train_records),
            "validation_records": len(validation_records),
            "train_change_labels": int(train_records.change_mask.sum()),
            "validation_change_labels": int(validation_records.change_mask.sum()),
            "train_correspondence_labels": int(train_records.correspondence_mask.sum()),
            "validation_correspondence_labels": int(
                validation_records.correspondence_mask.sum()
            ),
        },
        "source_sha256": {
            str(path.relative_to(REPO_ROOT)): sha256(path) for path in source_paths
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
            "platform": platform.platform(),
        },
    }


def validate_coverage(coverage: dict[str, Any]) -> None:
    conditions = {
        "train_tasks": coverage["train_tasks"] >= 50,
        "validation_tasks": coverage["validation_tasks"] >= 20,
        "total_families": len(coverage["train_families"])
        + len(coverage["validation_families"])
        >= 10,
        "validation_families": len(coverage["validation_families"]) >= 4,
        "train_change_labels": coverage["train_change_labels"] >= 10000,
        "validation_change_labels": coverage["validation_change_labels"] >= 3000,
        "train_correspondence_labels": coverage["train_correspondence_labels"]
        >= 10000,
        "validation_correspondence_labels": coverage[
            "validation_correspondence_labels"
        ]
        >= 3000,
    }
    failures = [name for name, passed in conditions.items() if not passed]
    if failures:
        raise SystemExit(f"registered label-coverage gate failed: {failures}")


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        old.pop("created_at_utc", None)
        comparable = dict(payload)
        comparable.pop("created_at_utc", None)
        if old != comparable:
            raise SystemExit(f"role-binder manifest mismatch: {path}")
        return
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def train_seed(
    *,
    synthetic_seed: int,
    checkpoint: Path,
    train_records: RoleRecords,
    validation_records: RoleRecords,
    permuted_validation: RoleRecords,
    args: argparse.Namespace,
    output_root: Path,
) -> dict[str, Any]:
    training_seed = TRAINING_SEEDS[synthetic_seed]
    random.seed(training_seed)
    torch.manual_seed(training_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training_seed)
    device = torch.device(args.device)
    model = SupportRoleBinder(checkpoint).to(device)
    initial_core = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.factorized_core.state_dict().items()
    }
    trainable_names = model.trainable_parameter_names()
    if not trainable_names or any(name.startswith("factorized_core.") for name in trainable_names):
        raise RuntimeError(f"invalid trainable parameters: {trainable_names}")
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    generator = torch.Generator().manual_seed(training_seed + 1000)
    start_time = time.perf_counter()
    final_loss = math.nan
    model.train()
    for step in range(1, args.steps + 1):
        indices = torch.randint(
            len(train_records), (args.batch_size,), generator=generator
        )
        candidate = train_records.candidate_features[indices].to(device)
        change = train_records.change_features[indices].to(device)
        active = train_records.active_roles[indices].to(device)
        target = train_records.target_roles[indices].to(device)
        correspondence = train_records.correspondence_mask[indices].to(device)
        change_target = train_records.change_labels[indices].to(device)
        change_mask = train_records.change_mask[indices].to(device)
        output = model(candidate, change, active)
        known = correspondence & (target >= 0)
        direct_loss = F.cross_entropy(output["direct_logits"][known], target[known])
        bottleneck_loss = F.cross_entropy(
            output["bottleneck_logits"][known], target[known]
        )
        change_loss = F.binary_cross_entropy_with_logits(
            output["change_logits"][change_mask], change_target[change_mask]
        )
        loss = 0.5 * direct_loss + bottleneck_loss + change_loss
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

    elapsed = time.perf_counter() - start_time
    validation, predictions = evaluate(model, validation_records, device)
    permuted_metrics, permuted_predictions = evaluate(
        model, permuted_validation, device
    )
    if record_keys(validation_records) != record_keys(permuted_validation):
        raise RuntimeError("permutation changed validation record identity/order")
    feature_errors = (
        (validation_records.candidate_features - permuted_validation.candidate_features)
        .abs()
        .max(),
        (validation_records.change_features - permuted_validation.change_features)
        .abs()
        .max(),
        (
            validation_records.active_roles.to(torch.int8)
            - permuted_validation.active_roles.to(torch.int8)
        )
        .abs()
        .max(),
    )
    max_feature_error = max(float(value) for value in feature_errors)
    final_core = model.factorized_core.state_dict()
    changed_core = [
        name for name in initial_core if not torch.equal(initial_core[name], final_core[name].cpu())
    ]
    report: dict[str, Any] = {
        "synthetic_seed": synthetic_seed,
        "training_seed": training_seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "final_loss": final_loss,
        "elapsed_seconds": elapsed,
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "trainable_parameter_names": trainable_names,
        "validation": validation,
        "deterministic_baseline": baseline_metrics(validation_records),
        "permutation": {
            "max_feature_error": max_feature_error,
            "direct_accuracy": permuted_metrics["direct_target_accuracy"],
            "bottleneck_accuracy": permuted_metrics[
                "bottleneck_target_accuracy"
            ],
            "direct_accuracy_equal": permuted_metrics["direct_target_accuracy"]
            == validation["direct_target_accuracy"],
            "bottleneck_accuracy_equal": permuted_metrics[
                "bottleneck_target_accuracy"
            ]
            == validation["bottleneck_target_accuracy"],
            "direct_predictions_equal": torch.equal(
                predictions["direct_roles"], permuted_predictions["direct_roles"]
            ),
            "bottleneck_predictions_equal": torch.equal(
                predictions["bottleneck_roles"],
                permuted_predictions["bottleneck_roles"],
            ),
        },
        "frozen_core_audit": {
            "exact": not changed_core,
            "changed_tensors": changed_core,
            "initial_digest": tensor_digest(initial_core),
            "final_digest": tensor_digest(
                {name: tensor.detach().cpu() for name, tensor in final_core.items()}
            ),
        },
    }
    report["gate"] = gate(report)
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
                "eligible for separately registered terminal transfer"
                if passing >= 2
                else "stop before terminal transfer"
            ),
        },
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Support-grounded role binding",
        "",
        "| Synthetic seed | Change balanced | Change F1 | Direct role | Bottleneck role | Equality | Permutation error | Gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for report in reports:
        validation = report["validation"]
        lines.append(
            f"| {report['synthetic_seed']} | "
            f"{validation['change_balanced_accuracy']:.6f} | "
            f"{validation['change_f1']:.6f} | "
            f"{validation['direct_target_accuracy']:.6f} | "
            f"{validation['bottleneck_target_accuracy']:.6f} | "
            f"{validation['equality_accuracy']:.6f} | "
            f"{report['permutation']['max_feature_error']:.2e} | "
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
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if not args.authorized:
        raise SystemExit("support-grounded role binding requires --authorized")
    if args.steps <= 0 or args.batch_size <= 0:
        raise SystemExit("steps and batch size must be positive")
    if args.smoke and args.steps > 20:
        raise SystemExit("registered smoke is limited to 20 steps")
    if not args.smoke and (
        args.steps != 2000
        or args.batch_size != 2048
        or args.learning_rate != 0.001
        or args.weight_decay != 0.0001
    ):
        raise SystemExit("full run arguments differ from frozen protocol")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")

    required = [RAW_ARC, PROTOCOL]
    required.extend(
        SYNTHETIC_ROOT / f"seed{seed}" / "workspace.pt"
        for seed in SYNTHETIC_SEEDS
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit(f"missing role-binding input: {missing}")
    tasks = load_arc_tasks(RAW_ARC)
    excluded = excluded_task_ids(MODEL_ROOT)
    eligibility = eligible_tasks(tasks, excluded)
    train_records = build_role_records(tasks, eligibility, "train")
    validation_records = build_role_records(tasks, eligibility, "validation")
    permuted_validation = build_role_records(
        permute_tasks(tasks), eligibility, "validation"
    )
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    payload = manifest_payload(
        args, eligibility, train_records, validation_records, excluded
    )
    validate_coverage(payload["coverage"])
    write_manifest(output_root / "manifest.json", payload)
    print(json.dumps(payload["coverage"], indent=2))
    seeds = SYNTHETIC_SEEDS[:1] if args.smoke else SYNTHETIC_SEEDS
    reports = []
    for seed in seeds:
        reports.append(
            train_seed(
                synthetic_seed=seed,
                checkpoint=SYNTHETIC_ROOT / f"seed{seed}" / "workspace.pt",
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
