#!/usr/bin/env python3
"""Run the preregistered deterministic support-program recovery gate."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.deterministic_support_program_compiler import (
    DeterministicSupportProgramCompiler,
)
from scripts.train_support_spatial_binder import _binary_metrics, translation_audit
from support_program_compiler_data import (
    build_color_records,
    build_component_records,
    eligible_tasks,
    load_arc_tasks,
    locked_task_ids,
    permute_tasks,
)
from support_spatial_data import record_keys


MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parents[1]
RAW_ARC = REPO_ROOT / "data" / "arc-agi-1_training_challenges.json"
ROLE_MANIFEST = MODEL_ROOT / "results/support_role_binder_20260810_v1/manifest.json"
SPATIAL_MANIFEST = MODEL_ROOT / "results/support_spatial_binder_20260810_v1/manifest.json"
SYNTHETIC_ROOT = MODEL_ROOT / "results/factorized_typed_workspace_20260810_v1"
PROTOCOL = REPO_ROOT / "drm/experiments_to_do/deterministic_support_program_compiler_recovery_program.md"
SYNTHETIC_SEEDS = (52, 53, 54)
PERMUTATION = (0, 4, 7, 2, 9, 1, 8, 3, 6, 5)
EXPECTED_TRAIN_TASKS = {
    "0a938d79", "0ca9ddb6", "178fcbfb", "22233c11", "2281f1f4",
    "228f6490", "253bf280", "29ec7d0e", "484b58aa", "56ff96f3",
    "5c0a986e", "63613498", "73251a56", "794b24be", "913fb3ed",
    "952a094c", "95990924", "97999447", "9edfc990", "a2fd1cf0",
    "b27ca6d3", "d22278a0", "d4a91cb9", "d89b689b", "dc1df850",
    "e9614598", "f35d900a", "fcc82909",
}
EXPECTED_VALIDATION_TASKS = {
    "11852cab", "1f876c06", "22eb0ac0", "40853293", "72322fa7",
    "91714a58", "928ad970", "9d9215db", "a699fb00", "af902bf9",
    "d364b489", "d43fd935", "d9f24cd1", "ded97339", "e21d9049",
    "f15e1fac",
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
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def preflight() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    tasks = load_arc_tasks(RAW_ARC)
    exclusions = locked_task_ids(ROLE_MANIFEST, SPATIAL_MANIFEST)
    if len(exclusions) != 204:
        raise SystemExit(f"locked exclusion count changed: {len(exclusions)}")
    eligibility = eligible_tasks(tasks, exclusions)
    train_ids = {item.task_id for item in eligibility if item.split == "train"}
    validation_ids = {item.task_id for item in eligibility if item.split == "validation"}
    if train_ids != EXPECTED_TRAIN_TASKS or validation_ids != EXPECTED_VALIDATION_TASKS:
        raise SystemExit(
            f"compiler membership changed: train={sorted(train_ids)} "
            f"validation={sorted(validation_ids)}"
        )
    train_families = {item.family for item in eligibility if item.split == "train"}
    validation_families = {item.family for item in eligibility if item.split == "validation"}
    if train_ids & validation_ids or train_families & validation_families:
        raise SystemExit("compiler task/family overlap")
    train_components = build_component_records(tasks, eligibility, "train")
    validation_components = build_component_records(tasks, eligibility, "validation")
    train_colors = build_color_records(tasks, eligibility, "train")
    validation_colors = build_color_records(tasks, eligibility, "validation")
    if (len(train_components), int(train_components.selected_labels.sum())) != (2629, 35):
        raise SystemExit("compiler training coverage changed")
    if (len(validation_components), int(validation_components.selected_labels.sum())) != (444, 209):
        raise SystemExit("compiler validation coverage changed")
    if len(train_colors) != 16 or len(validation_colors) != 164:
        raise SystemExit("compiler color coverage changed")
    chosen = {item.task_id: tasks[item.task_id] for item in eligibility}
    permuted = permute_tasks(chosen, PERMUTATION)
    perm_components = build_component_records(permuted, eligibility, "validation")
    perm_colors = build_color_records(permuted, eligibility, "validation")
    return (
        eligibility,
        train_components,
        validation_components,
        train_colors,
        validation_colors,
        perm_components,
        perm_colors,
    )


def exact_binary_metrics(labels: torch.Tensor, prediction: torch.Tensor, sizes: torch.Tensor) -> dict[str, float]:
    metrics = _binary_metrics(labels, prediction, sizes)
    metrics["selection_accuracy"] = float((labels == prediction).float().mean())
    return metrics


def permutation_gate(permutation: dict[str, Any]) -> bool:
    return (
        permutation["component_feature_error"] <= 1e-7
        and permutation["record_keys_equal"]
        and permutation["component_labels_equal"]
        and permutation["position_roles_equal"]
        and permutation["color_task_order_equal"]
        and permutation["color_roles_equal"]
        and permutation["compiled_outputs_equal"]
    )


@torch.no_grad()
def evaluate_seed(
    seed: int,
    components: Any,
    colors: Any,
    perm_components: Any,
    perm_colors: Any,
) -> dict[str, Any]:
    compiler = DeterministicSupportProgramCompiler(
        SYNTHETIC_ROOT / f"seed{seed}/workspace.pt"
    )
    initial = {
        name: tensor.detach().cpu().clone()
        for name, tensor in compiler.factorized_core.state_dict().items()
    }
    output = compiler.compile(
        components.features,
        components.source_position_roles,
        colors.predicted_roles,
    )
    selection = output["selection"]
    source = output["source_position_logits"].argmax(-1)
    target = output["target_position_logits"].argmax(-1)
    value = output["value_bottleneck_logits"].argmax(-1)
    metrics: dict[str, Any] = exact_binary_metrics(
        components.selected_labels, selection, components.component_sizes
    )
    metrics.update(
        {
            "direct_position_accuracy": float(
                (output["direct_position_roles"] == components.source_position_roles).float().mean()
            ),
            "source_bottleneck_accuracy": float(
                (source == components.source_position_roles).float().mean()
            ),
            "target_bottleneck_accuracy": float(
                (target == components.target_position_roles).float().mean()
            ),
            "direct_color_accuracy": float(
                (colors.predicted_roles == colors.actual_roles).float().mean()
            ),
            "value_bottleneck_accuracy": float(
                (value == colors.actual_roles).float().mean()
            ),
            "component_records": len(components),
            "color_cells": len(colors),
        }
    )
    family_metrics: dict[str, dict[str, float]] = {}
    for family in sorted(set(components.families)):
        component_indices = torch.tensor(
            [i for i, value_name in enumerate(components.families) if value_name == family]
        )
        family = str(family)
        item = exact_binary_metrics(
            components.selected_labels[component_indices],
            selection[component_indices],
            components.component_sizes[component_indices],
        )
        item.update(
            {
                "position_accuracy": float(
                    (source[component_indices] == components.source_position_roles[component_indices]).float().mean()
                ),
                "component_records": int(component_indices.numel()),
            }
        )
        color_indices = torch.tensor(
            [i for i, value_name in enumerate(colors.families) if value_name == family]
        )
        item["color_cells"] = int(color_indices.numel())
        item["color_accuracy"] = (
            float((value[color_indices] == colors.actual_roles[color_indices]).float().mean())
            if color_indices.numel()
            else None
        )
        family_metrics[family] = item
    metrics["families"] = family_metrics

    perm_output = compiler.compile(
        perm_components.features,
        perm_components.source_position_roles,
        perm_colors.predicted_roles,
    )
    permutation = {
        "record_keys_equal": record_keys(components) == record_keys(perm_components),
        "component_feature_error": float(
            (components.features - perm_components.features).abs().max()
        ),
        "component_labels_equal": torch.equal(
            components.selected_labels, perm_components.selected_labels
        ),
        "position_roles_equal": torch.equal(
            components.source_position_roles, perm_components.source_position_roles
        ),
        "color_task_order_equal": colors.task_ids == perm_colors.task_ids,
        "color_roles_equal": torch.equal(
            colors.predicted_roles, perm_colors.predicted_roles
        ) and torch.equal(colors.actual_roles, perm_colors.actual_roles),
        "compiled_outputs_equal": all(
            torch.equal(output[name], perm_output[name])
            for name in (
                "selection", "direct_position_roles", "source_position_logits",
                "target_position_logits", "direct_color_roles", "value_bottleneck_logits",
            )
        ),
    }
    final = compiler.factorized_core.state_dict()
    changed = [name for name in initial if not torch.equal(initial[name], final[name].cpu())]
    report: dict[str, Any] = {
        "synthetic_seed": seed,
        "trainable_parameters": sum(
            parameter.numel() for parameter in compiler.parameters() if parameter.requires_grad
        ),
        "validation": metrics,
        "permutation": permutation,
        "translation": translation_audit(),
        "frozen_core_audit": {
            "exact": not changed,
            "changed_tensors": changed,
            "initial_digest": tensor_digest(initial),
            "final_digest": tensor_digest({name: tensor.cpu() for name, tensor in final.items()}),
        },
    }
    conditions = {
        "selection_accuracy": metrics["selection_accuracy"] == 1.0,
        "selection_balanced_accuracy": metrics["selection_balanced_accuracy"] == 1.0,
        "selection_f1": metrics["selection_f1"] == 1.0,
        "cell_mask_iou": metrics["cell_mask_iou"] == 1.0,
        "direct_position": metrics["direct_position_accuracy"] == 1.0,
        "source_position": metrics["source_bottleneck_accuracy"] == 1.0,
        "target_position": metrics["target_bottleneck_accuracy"] == 1.0,
        "direct_color": metrics["direct_color_accuracy"] == 1.0,
        "value_bottleneck": metrics["value_bottleneck_accuracy"] == 1.0,
        "families": all(
            item["selection_accuracy"] == 1.0
            and item["position_accuracy"] == 1.0
            and (item["color_accuracy"] is None or item["color_accuracy"] == 1.0)
            for item in family_metrics.values()
        ),
        "permutation": permutation_gate(permutation),
        "translation": report["translation"]["max_feature_error"] <= 1e-7
        and report["translation"]["translated_role"]
        == report["translation"]["expected_translated_role"],
        "zero_trainable_parameters": report["trainable_parameters"] == 0,
        "frozen_core": report["frozen_core_audit"]["exact"],
    }
    report["gate"] = {"conditions": conditions, "passed": all(conditions.values())}
    return report


def manifest_payload(args: argparse.Namespace, eligibility: Any) -> dict[str, Any]:
    sources = [
        Path(__file__),
        MODEL_ROOT / "models/deterministic_support_program_compiler.py",
        MODEL_ROOT / "support_program_compiler_data.py",
        MODEL_ROOT / "tests/test_deterministic_support_program_compiler.py",
        PROTOCOL,
    ]
    return {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "user replied go to deterministic support-program compiler goal",
        "device": args.device,
        "synthetic_seeds": list(SYNTHETIC_SEEDS),
        "raw_arc": {"path": str(RAW_ARC.resolve()), "sha256": sha256(RAW_ARC)},
        "locked_manifests": {
            "role": {"path": str(ROLE_MANIFEST.resolve()), "sha256": sha256(ROLE_MANIFEST)},
            "spatial": {"path": str(SPATIAL_MANIFEST.resolve()), "sha256": sha256(SPATIAL_MANIFEST)},
        },
        "locked_exclusion_count": 204,
        "eligible_tasks": [item.__dict__ for item in eligibility],
        "coverage": {
            split: {
                "tasks": sum(item.split == split for item in eligibility),
                "families": sorted({item.family for item in eligibility if item.split == split}),
                "components": sum(item.component_records for item in eligibility if item.split == split),
                "selected": sum(item.selected_records for item in eligibility if item.split == split),
                "unselected": sum(item.unselected_records for item in eligibility if item.split == split),
                "color_cells": sum(item.color_cells for item in eligibility if item.split == split),
            }
            for split in ("train", "validation")
        },
        "synthetic_checkpoints": {
            str(seed): {
                "path": str((SYNTHETIC_ROOT / f"seed{seed}/workspace.pt").resolve()),
                "sha256": sha256(SYNTHETIC_ROOT / f"seed{seed}/workspace.pt"),
            }
            for seed in SYNTHETIC_SEEDS
        },
        "source_sha256": {os.path.relpath(path, REPO_ROOT): sha256(path) for path in sources},
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "platform": platform.platform(),
        },
    }


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    comparison = dict(payload)
    comparison.pop("created_at_utc", None)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        existing.pop("created_at_utc", None)
        if existing != comparison:
            raise SystemExit(f"compiler manifest mismatch: {path}")
        return
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_summary(output_root: Path, reports: list[dict[str, Any]]) -> None:
    passing = sum(report["gate"]["passed"] for report in reports)
    summary = {
        "format_version": 1,
        "reports": reports,
        "program_gate": {
            "required_passing_cores": 2,
            "passing_cores": passing,
            "passed": passing >= 2,
            "decision": (
                "eligible for separately registered localized terminal transfer"
                if passing >= 2
                else "stop before terminal transfer"
            ),
        },
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# Deterministic support-program compiler recovery",
        "",
        "| Core | Selection | Cell IoU | Source position | Target position | Direct color | Value bottleneck | Gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for report in reports:
        value = report["validation"]
        lines.append(
            f"| {report['synthetic_seed']} | {value['selection_accuracy']:.6f} | "
            f"{value['cell_mask_iou']:.6f} | {value['source_bottleneck_accuracy']:.6f} | "
            f"{value['target_bottleneck_accuracy']:.6f} | {value['direct_color_accuracy']:.6f} | "
            f"{value['value_bottleneck_accuracy']:.6f} | "
            f"{'PASS' if report['gate']['passed'] else 'fail'} |"
        )
    lines.extend(("", f"Decision: **{summary['program_gate']['decision']}** ({passing}/2 passing cores).", ""))
    (output_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--authorized", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.authorized:
        raise SystemExit("deterministic compiler recovery requires --authorized")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    eligibility, _, validation_components, _, validation_colors, perm_components, perm_colors = preflight()
    write_manifest(output_root / "manifest.json", manifest_payload(args, eligibility))
    reports = [
        evaluate_seed(seed, validation_components, validation_colors, perm_components, perm_colors)
        for seed in SYNTHETIC_SEEDS
    ]
    for report in reports:
        seed_root = output_root / f"seed{report['synthetic_seed']}"
        seed_root.mkdir(parents=True, exist_ok=True)
        (seed_root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    write_summary(output_root, reports)
    print((output_root / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
