#!/usr/bin/env python3
"""Run the preregistered support-only applicability and gradient gates."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from applicability_support_compiler_data import (
    COLOR_PERMUTATION,
    PARTITIONS,
    RULE_LEVELS,
    ApplicabilityEligibility,
    QueryCompilation,
    compilation_digest,
    compile_leave_one_out,
    compile_test_queries,
    component_metrics,
    eligible_tasks,
    locked_task_ids,
    permute_task,
    query_coverage,
    transform_grid,
    transform_task,
)
from models.support_role_terminal_prior import SupportRoleTerminalPrior


MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parents[1]
CHALLENGES = REPO_ROOT / "data" / "arc-agi-1_training_challenges.json"
ROLE_ROOT = MODEL_ROOT / "results" / "support_role_binder_20260810_v1"
SPATIAL_ROOT = MODEL_ROOT / "results" / "support_spatial_binder_20260810_v1"
COMPILER_ROOT = MODEL_ROOT / "results" / "deterministic_support_program_compiler_20260810_v2"
TERMINAL_ROOT = MODEL_ROOT / "results" / "deterministic_compiler_terminal_20260810_v1"
SYNTHETIC_ROOT = MODEL_ROOT / "results" / "factorized_typed_workspace_20260810_v1"
PROTOCOL = REPO_ROOT / "drm" / "experiments_to_do" / "applicability_first_support_compiler_program.md"
SYNTHETIC_SEEDS = (52, 53, 54)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _partition_items(
    eligibility: Sequence[ApplicabilityEligibility], partition: str
) -> list[ApplicabilityEligibility]:
    return [item for item in eligibility if item.partition == partition]


def _compile_records(
    tasks: Mapping[str, Mapping],
    items: Sequence[ApplicabilityEligibility],
) -> list[tuple[QueryCompilation, tuple[bool, ...], tuple[int, ...]]]:
    return sum((compile_leave_one_out(tasks[item.task_id], item) for item in items), [])


def _compile_queries(
    tasks: Mapping[str, Mapping],
    items: Sequence[ApplicabilityEligibility],
) -> list[QueryCompilation]:
    return sum((compile_test_queries(tasks[item.task_id], item) for item in items), [])


def _family_metrics(
    records: Sequence[tuple[QueryCompilation, tuple[bool, ...], tuple[int, ...]]]
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list] = defaultdict(list)
    for record in records:
        grouped[record[0].family].append(record)
    return {family: component_metrics(values) for family, values in sorted(grouped.items())}


def _partition_summary(
    eligibility: Sequence[ApplicabilityEligibility], partition: str
) -> dict[str, Any]:
    items = _partition_items(eligibility, partition)
    return {
        "tasks": len(items),
        "families": len({item.family for item in items}),
        "task_ids": [item.task_id for item in items],
        "family_names": sorted({item.family for item in items}),
        "demonstrations": sum(item.demonstrations for item in items),
        "queries": sum(item.queries for item in items),
        "components": sum(item.components for item in items),
    }


def _equivariance_audit(
    tasks: Mapping[str, Mapping],
    items: Sequence[ApplicabilityEligibility],
) -> dict[str, Any]:
    color_equal = True
    d4_equal = True
    checked_queries = 0
    for item in items:
        task = tasks[item.task_id]
        original = compile_test_queries(task, item)
        permuted = compile_test_queries(permute_task(task, COLOR_PERMUTATION), item)
        color_equal &= [value.mask for value in original] == [value.mask for value in permuted]
        color_equal &= [
            [decision.selected for decision in value.decisions] for value in original
        ] == [
            [decision.selected for decision in value.decisions] for value in permuted
        ]
        for transform_id in range(8):
            transformed = compile_test_queries(transform_task(task, transform_id), item)
            expected_masks = [
                tuple(tuple(row) for row in transform_grid(value.mask, transform_id))
                for value in original
            ]
            d4_equal &= expected_masks == [value.mask for value in transformed]
        checked_queries += len(original)
    return {
        "queries": checked_queries,
        "color_permutation_exact": bool(color_equal),
        "d4_exact": bool(d4_equal),
    }


def _grid_tokens(grid: Sequence[Sequence[int]]) -> torch.Tensor:
    output = torch.zeros(30, 30, dtype=torch.long)
    height = len(grid)
    width = len(grid[0]) if height else 0
    output[:height, :width] = torch.tensor(grid, dtype=torch.long) + 2
    return output.reshape(-1)


def _gradient_rows(
    tasks: Mapping[str, Mapping],
    items: Sequence[ApplicabilityEligibility],
) -> list[dict[str, torch.Tensor]]:
    rows = []
    for item in items:
        task = tasks[item.task_id]
        for compilation, _, _ in compile_leave_one_out(task, item):
            mask = torch.zeros(30, 30, dtype=torch.bool)
            mask[: compilation.height, : compilation.width] = torch.tensor(
                compilation.mask, dtype=torch.bool
            )
            if not bool(mask.any()):
                continue
            query_index = compilation.query_index
            query = task["train"][query_index]
            support = [
                pair for index, pair in enumerate(task["train"]) if index != query_index
            ][:8]
            support_inputs = torch.zeros(8, 900, dtype=torch.long)
            support_labels = torch.zeros(8, 900, dtype=torch.long)
            support_mask = torch.zeros(8, dtype=torch.bool)
            for support_index, pair in enumerate(support):
                support_inputs[support_index] = _grid_tokens(pair["input"])
                support_labels[support_index] = _grid_tokens(pair["output"])
                support_mask[support_index] = True
            rows.append(
                {
                    "query_inputs": _grid_tokens(query["input"]),
                    "query_labels": _grid_tokens(query["output"]),
                    "support_inputs": support_inputs,
                    "support_labels": support_labels,
                    "support_mask": support_mask,
                    "compiled_mask": mask.reshape(-1),
                }
            )
    return rows


@torch.no_grad()
def _gradient_once(
    seed: int,
    rows: Sequence[dict[str, torch.Tensor]],
    device: torch.device,
) -> float:
    if not rows:
        return 0.0
    prior = SupportRoleTerminalPrior(
        hidden_size=256,
        vocab_size=13,
        mask_token_id=12,
        synthetic_checkpoint=SYNTHETIC_ROOT / f"seed{seed}" / "workspace.pt",
        binder_checkpoint=ROLE_ROOT / f"seed{seed}" / "binder.pt",
        mask_mode="dense",
    ).to(device)
    prior.support_role_terminal_gain.copy_(
        torch.atanh(torch.tensor(0.25, device=device))
    )
    derivatives: list[torch.Tensor] = []
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        query_inputs = torch.stack([row["query_inputs"] for row in batch]).to(device)
        query_labels = torch.stack([row["query_labels"] for row in batch]).to(device)
        support_inputs = torch.stack([row["support_inputs"] for row in batch]).to(device)
        support_labels = torch.stack([row["support_labels"] for row in batch]).to(device)
        support_mask = torch.stack([row["support_mask"] for row in batch]).to(device)
        compiled_mask = torch.stack([row["compiled_mask"] for row in batch]).to(device)
        hidden = torch.zeros(
            len(batch), 900, 256, device=device, dtype=torch.float32
        )
        delta, diagnostics = prior.logit_delta(
            hidden,
            query_inputs,
            support_inputs,
            support_labels,
            support_mask,
        )
        if not math.isclose(float(diagnostics["effective_gain"]), 1.0, abs_tol=1e-6):
            raise RuntimeError("gradient audit prior does not have unit effective gain")
        selected = compiled_mask & (query_labels >= 2) & (query_labels < 12)
        target_delta = delta.gather(2, query_labels.clamp(0, 12).unsqueeze(-1)).squeeze(-1)
        derivatives.append(-target_delta[selected].double().sum().cpu())
    selected_cells = sum(int(row["compiled_mask"].sum()) for row in rows)
    return float(torch.stack(derivatives).sum() / max(selected_cells, 1))


def _gradient_audit(
    tasks: Mapping[str, Mapping],
    items: Sequence[ApplicabilityEligibility],
    device: torch.device,
) -> dict[str, Any]:
    rows = _gradient_rows(tasks, items)
    reports = {}
    for seed in SYNTHETIC_SEEDS:
        first = _gradient_once(seed, rows, device)
        second = _gradient_once(seed, rows, device)
        reports[str(seed)] = {
            "first": first,
            "second": second,
            "finite": math.isfinite(first) and math.isfinite(second),
            "nonzero": abs(first) > 1e-8 and abs(second) > 1e-8,
            "same_direction": (first > 0) == (second > 0),
            "absolute_replay_error": abs(first - second),
        }
    return {
        "rows": len(rows),
        "selected_cells": sum(int(row["compiled_mask"].sum()) for row in rows),
        "cores": reports,
    }


def _manifest_payload(
    eligibility: Sequence[ApplicabilityEligibility],
    excluded: set[str],
    device: torch.device,
) -> dict[str, Any]:
    source_files = (
        Path(__file__).resolve(),
        MODEL_ROOT / "applicability_support_compiler_data.py",
        MODEL_ROOT / "tests" / "test_applicability_support_compiler.py",
        PROTOCOL,
    )
    return {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "user replied Go to applicability-first support compiler goal",
        "stage": "support-only; ARC query solutions unopened",
        "partition_salt": "applicability-compiler-v1-1",
        "partitions": list(PARTITIONS),
        "rule_levels": list(RULE_LEVELS),
        "minimum_support_demonstrations": 2,
        "thresholds": {
            "partition_tasks": 6,
            "partition_families": 2,
            "balanced_accuracy": 0.80,
            "f1": 0.75,
            "cell_mask_iou": 0.65,
            "family_balanced_accuracy": 0.65,
            "query_positive_task_fraction": 0.20,
            "query_positive_families": 2,
            "query_selected_components": 20,
            "query_unselected_components": 20,
            "query_selected_cell_density_min": 0.005,
            "query_selected_cell_density_max": 0.60,
            "training_positive_row_fraction": 0.10,
            "training_selected_components": 20,
            "training_positive_families": 2,
            "gradient_absolute": 1e-8,
        },
        "raw_arc": {
            "path": str(CHALLENGES.resolve()),
            "sha256": sha256(CHALLENGES),
            "solutions_loaded": False,
        },
        "locked_results": {
            "role_manifest": sha256(ROLE_ROOT / "manifest.json"),
            "spatial_manifest": sha256(SPATIAL_ROOT / "manifest.json"),
            "compiler_manifest": sha256(COMPILER_ROOT / "manifest.json"),
            "terminal_manifest": sha256(TERMINAL_ROOT / "manifest.json"),
            "terminal_summary": sha256(TERMINAL_ROOT / "summary.json"),
        },
        "excluded_task_count": len(excluded),
        "excluded_task_ids": sorted(excluded),
        "eligible_tasks": [
            {
                "task_id": item.task_id,
                "family": item.family,
                "partition": item.partition,
                "demonstrations": item.demonstrations,
                "queries": item.queries,
                "components": item.components,
            }
            for item in eligibility
        ],
        "partition_summary": {
            partition: _partition_summary(eligibility, partition)
            for partition in PARTITIONS
        },
        "synthetic_checkpoints": {
            str(seed): sha256(SYNTHETIC_ROOT / f"seed{seed}" / "workspace.pt")
            for seed in SYNTHETIC_SEEDS
        },
        "binder_checkpoints": {
            str(seed): sha256(ROLE_ROOT / f"seed{seed}" / "binder.pt")
            for seed in SYNTHETIC_SEEDS
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "source_sha256": {
            str(path.relative_to(REPO_ROOT)): sha256(path) for path in source_files
        },
    }


def _write_immutable(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        existing = _read(path)
        existing.pop("created_at_utc", None)
        comparison = dict(payload)
        comparison.pop("created_at_utc", None)
        if existing != comparison:
            raise SystemExit(f"support-only manifest mismatch: {path}")
        return
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _gate(
    eligibility: Sequence[ApplicabilityEligibility],
    development_metrics: dict[str, Any],
    coverage_metrics: dict[str, Any],
    coverage_families: dict[str, dict[str, Any]],
    query_reports: dict[str, dict[str, Any]],
    equivariance: dict[str, dict[str, Any]],
    deterministic: bool,
    train_demo: dict[str, Any],
    gradient: dict[str, Any],
) -> dict[str, Any]:
    partition_reports = {
        partition: _partition_summary(eligibility, partition) for partition in PARTITIONS
    }
    family_floors = [
        value["balanced_accuracy"] >= 0.65
        for value in coverage_families.values()
        if value["selected_records"] > 0 and value["unselected_records"] > 0
    ]
    conditions: dict[str, bool] = {
        "locked_exclusions": True,
        "partition_minima": all(
            value["tasks"] >= 6 and value["families"] >= 2
            for value in partition_reports.values()
        ),
        "development_both_classes": development_metrics["selected_records"] > 0
        and development_metrics["unselected_records"] > 0,
        "development_balanced_accuracy": development_metrics["balanced_accuracy"] >= 0.80,
        "development_f1": development_metrics["f1"] >= 0.75,
        "development_cell_iou": development_metrics["cell_mask_iou"] >= 0.65,
        "coverage_both_classes": coverage_metrics["selected_records"] > 0
        and coverage_metrics["unselected_records"] > 0,
        "coverage_balanced_accuracy": coverage_metrics["balanced_accuracy"] >= 0.80,
        "coverage_f1": coverage_metrics["f1"] >= 0.75,
        "coverage_cell_iou": coverage_metrics["cell_mask_iou"] >= 0.65,
        "coverage_family_floors": bool(family_floors) and all(family_floors),
        "query_coverage_confirmation": _query_gate(query_reports["coverage"]),
        "query_scalar_training": _query_gate(query_reports["scalar_train"]),
        "color_equivariance": all(value["color_permutation_exact"] for value in equivariance.values()),
        "d4_equivariance": all(value["d4_exact"] for value in equivariance.values()),
        "deterministic_replay": deterministic,
        "train_demo_positive_rows": train_demo["positive_row_fraction"] >= 0.10,
        "train_demo_selected_components": train_demo["selected_components"] >= 20,
        "train_demo_positive_families": len(train_demo["positive_families"]) >= 2,
        "gradient_rows": gradient["rows"] > 0 and gradient["selected_cells"] > 0,
        "gradient_all_cores": all(
            value["finite"] and value["nonzero"] and value["same_direction"]
            for value in gradient["cores"].values()
        ),
    }
    return {"conditions": conditions, "passed": all(conditions.values())}


def _query_gate(report: dict[str, Any]) -> bool:
    return (
        report["positive_task_fraction"] >= 0.20
        and len(report["positive_families"]) >= 2
        and report["selected_components"] >= 20
        and report["unselected_components"] >= 20
        and 0.005 <= report["selected_cell_density"] <= 0.60
    )


def _train_demo_coverage(
    records: Sequence[tuple[QueryCompilation, tuple[bool, ...], tuple[int, ...]]]
) -> dict[str, Any]:
    positive = [
        record for record in records if any(decision.selected is True for decision in record[0].decisions)
    ]
    return {
        "rows": len(records),
        "positive_rows": len(positive),
        "positive_row_fraction": len(positive) / max(len(records), 1),
        "selected_components": sum(
            decision.selected is True for record in records for decision in record[0].decisions
        ),
        "unselected_components": sum(
            decision.selected is False for record in records for decision in record[0].decisions
        ),
        "positive_families": sorted({record[0].family for record in positive}),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--authorized", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.authorized:
        raise SystemExit("applicability-first compiler requires --authorized")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("requested CUDA device is unavailable")
    terminal_summary = _read(TERMINAL_ROOT / "summary.json")
    if terminal_summary["program_gate"]["passing_seeds"] != 0:
        raise SystemExit("locked compiler-terminal outcome is not the registered 0/3 result")
    tasks = _read(CHALLENGES)
    excluded = locked_task_ids(
        ROLE_ROOT / "manifest.json",
        SPATIAL_ROOT / "manifest.json",
        COMPILER_ROOT / "manifest.json",
    )
    if len(excluded) != 248:
        raise SystemExit(f"expected exactly 248 locked task IDs, found {len(excluded)}")
    eligibility = eligible_tasks(tasks, excluded)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    _write_immutable(
        output_root / "manifest.json",
        _manifest_payload(eligibility, excluded, device),
    )

    development_items = _partition_items(eligibility, "development")
    coverage_items = _partition_items(eligibility, "coverage")
    scalar_items = _partition_items(eligibility, "scalar_train")
    development_records = _compile_records(tasks, development_items)
    coverage_records = _compile_records(tasks, coverage_items)
    scalar_records = _compile_records(tasks, scalar_items)
    development_metrics = component_metrics(development_records)
    coverage_metrics = component_metrics(coverage_records)
    coverage_families = _family_metrics(coverage_records)
    coverage_queries = _compile_queries(tasks, coverage_items)
    scalar_queries = _compile_queries(tasks, scalar_items)
    query_reports = {
        "coverage": query_coverage(coverage_queries),
        "scalar_train": query_coverage(scalar_queries),
    }
    equivariance = {
        "coverage": _equivariance_audit(tasks, coverage_items),
        "scalar_train": _equivariance_audit(tasks, scalar_items),
    }
    deterministic = (
        compilation_digest(coverage_queries)
        == compilation_digest(_compile_queries(tasks, coverage_items))
        and compilation_digest(scalar_queries)
        == compilation_digest(_compile_queries(tasks, scalar_items))
    )
    train_demo = _train_demo_coverage(scalar_records)
    gradient = _gradient_audit(tasks, scalar_items, device)
    gate = _gate(
        eligibility,
        development_metrics,
        coverage_metrics,
        coverage_families,
        query_reports,
        equivariance,
        deterministic,
        train_demo,
        gradient,
    )
    rule_counts = Counter(
        decision.rule_level or "abstain"
        for compilation in coverage_queries + scalar_queries
        for decision in compilation.decisions
    )
    summary = {
        "format_version": 1,
        "data_access": {
            "challenges_loaded": True,
            "query_solutions_loaded": False,
        },
        "partition_summary": {
            partition: _partition_summary(eligibility, partition)
            for partition in PARTITIONS
        },
        "development": development_metrics,
        "coverage_confirmation": coverage_metrics,
        "coverage_family_metrics": coverage_families,
        "query_coverage": query_reports,
        "equivariance": equivariance,
        "deterministic_replay": deterministic,
        "rule_level_counts": dict(sorted(rule_counts.items())),
        "scalar_training_demonstration_coverage": train_demo,
        "gradient_audit": gradient,
        "gate": gate,
        "program_decision": (
            "eligible for separately manifested terminal target materialization"
            if gate["passed"]
            else "stop before query-solution loading, terminal optimization, causal actions, or RL"
        ),
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Applicability-first support-only gate",
        "",
        "| Partition | Tasks | Families | Queries |",
        "|---|---:|---:|---:|",
    ]
    for partition, value in summary["partition_summary"].items():
        lines.append(f"| {partition} | {value['tasks']} | {value['families']} | {value['queries']} |")
    lines.extend(
        (
            "",
            "| Audit | Balanced | F1 | Cell IoU |",
            "|---|---:|---:|---:|",
            f"| development | {development_metrics['balanced_accuracy']:.6f} | {development_metrics['f1']:.6f} | {development_metrics['cell_mask_iou']:.6f} |",
            f"| coverage confirmation | {coverage_metrics['balanced_accuracy']:.6f} | {coverage_metrics['f1']:.6f} | {coverage_metrics['cell_mask_iou']:.6f} |",
            "",
        )
    )
    for partition, value in query_reports.items():
        lines.append(
            f"- {partition}: {value['positive_tasks']}/{value['tasks']} positive tasks, "
            f"{len(value['positive_families'])} positive families, "
            f"{value['selected_components']} selected components, density "
            f"{value['selected_cell_density']:.6f}."
        )
    failed = [name for name, passed in gate["conditions"].items() if not passed]
    lines.extend(
        (
            "",
            f"Gate: **{'PASS' if gate['passed'] else 'FAIL'}**.",
            f"Failed conditions: {', '.join(failed) if failed else 'none'}.",
            f"Decision: **{summary['program_decision']}**.",
            "",
        )
    )
    (output_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print((output_root / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
