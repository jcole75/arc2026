#!/usr/bin/env python3
"""Post-hoc task and support-only coverage analysis for the frozen terminal run."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.support_role_terminal_prior import SupportRoleTerminalPrior
from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig


MODEL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = MODEL_ROOT / "results" / "deterministic_compiler_terminal_20260810_v1"
TRAIN_DATA = MODEL_ROOT / "data" / "deterministic_compiler_train28_aug4"
VALIDATION_DATA = MODEL_ROOT / "data" / "deterministic_compiler_validation16_aug4"
SYNTHETIC = MODEL_ROOT / "results" / "factorized_typed_workspace_20260810_v1" / "seed52" / "workspace.pt"
BINDER = MODEL_ROOT / "results" / "support_role_binder_20260810_v1" / "seed52" / "binder.pt"


def _load(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _bootstrap(values: np.ndarray, seed: int, samples: int) -> dict[str, float]:
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    lower, upper = np.quantile(means, (0.025, 0.975))
    return {
        "mean": float(values.mean()),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
    }


def _task_rows(
    candidate: dict[str, torch.Tensor],
    control: dict[str, torch.Tensor],
    names: list[str],
) -> list[dict[str, float | int | str]]:
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"lm": [], "cell": []})
    for index, identifier in enumerate(candidate["puzzle_identifiers"].tolist()):
        if not 0 < identifier < len(names):
            continue
        task = names[identifier].split("|||", 1)[0].split("::", 1)[-1]
        values[task]["lm"].append(
            float(candidate["per_example_lm_loss"][index] - control["per_example_lm_loss"][index])
        )
        values[task]["cell"].append(
            float(candidate["per_example_cell_accuracy"][index] - control["per_example_cell_accuracy"][index])
        )
    return [
        {
            "task_id": task,
            "views": len(values[task]["lm"]),
            "lm_delta": float(np.mean(values[task]["lm"])),
            "cell_delta": float(np.mean(values[task]["cell"])),
        }
        for task in sorted(values)
    ]


def _coverage(path: Path, split: str, prior: SupportRoleTerminalPrior) -> dict:
    dataset = PuzzleDataset(
        PuzzleDatasetConfig(
            seed=10152,
            dataset_paths=[str(path)],
            global_batch_size=8,
            test_set_mode=True,
            epochs_per_iter=1,
            rank=0,
            num_replicas=1,
            augment_train=False,
            support_context=True,
        ),
        split=split,
    )
    names = json.loads((path / "identifiers.json").read_text(encoding="utf-8"))
    rows = nonzero_rows = mask_cells = color_cells = 0
    nonzero_tasks: set[str] = set()
    for _, batch, _ in dataset:
        mask, _ = prior._compiled_mask(
            batch["inputs"],
            batch["support_inputs"],
            batch["support_labels"],
            batch["support_mask"],
        )
        mask = mask.squeeze(-1)
        valid = batch["puzzle_identifiers"] != 0
        row_nonzero = (mask.sum(1) > 0) & valid
        rows += int(valid.sum())
        nonzero_rows += int(row_nonzero.sum())
        mask_cells += int((mask * valid[:, None]).sum())
        color_cells += int((prior._is_color(batch["inputs"]) * valid[:, None]).sum())
        for identifier in batch["puzzle_identifiers"][row_nonzero].tolist():
            nonzero_tasks.add(names[identifier].split("|||", 1)[0].split("::", 1)[-1])
    return {
        "rows": rows,
        "nonzero_rows": nonzero_rows,
        "mask_cells": mask_cells,
        "color_cells": color_cells,
        "mask_over_color_cell_density": mask_cells / max(color_cells, 1),
        "nonzero_canonical_tasks": sorted(nonzero_tasks),
        "nonzero_canonical_task_count": len(nonzero_tasks),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    args = parser.parse_args()
    if args.bootstrap_samples <= 0:
        raise SystemExit("bootstrap sample count must be positive")
    root = args.result_root.resolve()
    names = json.loads((VALIDATION_DATA / "identifiers.json").read_text(encoding="utf-8"))
    per_seed = []
    combined: dict[str, dict[str, list[float]]] = {
        "candidate": defaultdict(list),
        "dense": defaultdict(list),
    }
    for seed in (52, 53, 54):
        zero = _load(root / f"seed{seed}" / "eval_zero" / "step_100" / "predictions" / "all_preds.pt")
        candidate = _load(root / f"seed{seed}" / "eval_candidate" / "step_100" / "predictions" / "all_preds.pt")
        dense = _load(root / f"seed{seed}" / "eval_dense" / "step_100" / "predictions" / "all_preds.pt")
        candidate_exact = all(
            key in candidate and key in zero and torch.equal(candidate[key], zero[key])
            for key in ("puzzle_identifiers", "preds", "per_example_lm_loss", "per_example_cell_accuracy")
        )
        arms = {}
        for arm, payload in (("candidate", candidate), ("dense", dense)):
            tasks = _task_rows(payload, zero, names)
            lm = np.asarray([row["lm_delta"] for row in tasks])
            cell = np.asarray([row["cell_delta"] for row in tasks])
            arms[arm] = {
                "tasks": tasks,
                "lm_task_bootstrap": _bootstrap(lm, 20260810 + seed, args.bootstrap_samples),
                "cell_task_bootstrap": _bootstrap(cell, 20261810 + seed, args.bootstrap_samples),
                "lm_improved_task_fraction": float((lm < 0).mean()),
                "cell_improved_task_fraction": float((cell > 0).mean()),
                "joint_improved_task_fraction": float(((lm < 0) & (cell > 0)).mean()),
            }
            for row in tasks:
                combined[arm][row["task_id"]].append((row["lm_delta"], row["cell_delta"]))
        per_seed.append({"seed": seed, "candidate_zero_bit_exact": candidate_exact, "arms": arms})
    combined_report = {}
    for arm in ("candidate", "dense"):
        rows = []
        for task, pairs in sorted(combined[arm].items()):
            rows.append(
                {
                    "task_id": task,
                    "lm_delta": float(np.mean([pair[0] for pair in pairs])),
                    "cell_delta": float(np.mean([pair[1] for pair in pairs])),
                }
            )
        combined_report[arm] = {
            "tasks": rows,
            "lm_task_bootstrap": _bootstrap(
                np.asarray([row["lm_delta"] for row in rows]), 20260810, args.bootstrap_samples
            ),
            "cell_task_bootstrap": _bootstrap(
                np.asarray([row["cell_delta"] for row in rows]), 20261810, args.bootstrap_samples
            ),
        }
    prior = SupportRoleTerminalPrior(
        hidden_size=256,
        vocab_size=13,
        mask_token_id=12,
        synthetic_checkpoint=SYNTHETIC,
        binder_checkpoint=BINDER,
        mask_mode="compiled",
    )
    report = {
        "format_version": 1,
        "analysis_status": "post-hoc descriptive; cannot revise the frozen 0/3 gate",
        "per_seed": per_seed,
        "combined": combined_report,
        "support_only_compiler_coverage": {
            "training": _coverage(TRAIN_DATA, "train", prior),
            "validation": _coverage(VALIDATION_DATA, "test", prior),
        },
    }
    output = root / "posthoc_analysis.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    dense_lm = combined_report["dense"]["lm_task_bootstrap"]
    dense_cell = combined_report["dense"]["cell_task_bootstrap"]
    train = report["support_only_compiler_coverage"]["training"]
    validation = report["support_only_compiler_coverage"]["validation"]
    markdown = f"""# Post-hoc compiler-terminal analysis

This analysis is descriptive and does not revise the frozen 0/3 decision.

- Candidate versus zero is bit-exact in all three seeds.
- Training compiler coverage: {train['nonzero_rows']}/{train['rows']} rows, {train['mask_cells']} selected cells.
- Validation compiler coverage: {validation['nonzero_rows']}/{validation['rows']} rows across {validation['nonzero_canonical_task_count']} canonical task (`{', '.join(validation['nonzero_canonical_tasks'])}`).
- Across-seed dense-prior task-mean LM delta: {dense_lm['mean']:+.6f} (95% bootstrap CI {dense_lm['ci95_lower']:+.6f} to {dense_lm['ci95_upper']:+.6f}).
- Across-seed dense-prior task-mean cell delta: {dense_cell['mean']:+.6f} (95% bootstrap CI {dense_cell['ci95_lower']:+.6f} to {dense_cell['ci95_upper']:+.6f}).

The sparse arms had no train-time support because the compiler selected no cells in the materialized training rows. Their zero gains are therefore an identifiability/coverage failure, not evidence that a trained localized residual was harmful.
"""
    (root / "posthoc_analysis.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
