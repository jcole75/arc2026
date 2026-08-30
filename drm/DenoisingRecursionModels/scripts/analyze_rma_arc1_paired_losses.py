#!/usr/bin/env python3
"""Measure per-task correct-versus-shuffled ARC-1 memory-code losses.

The ordinary evaluator reports only a cohort mean.  This diagnostic replays
the same held-out AIRV32 rows while saving per-example LM losses and puzzle
identifiers, then forms paired correct/shuffled differences for each task.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
ARCH = "drm_support_w256_c4_rma_static_carrier_router"
CONFIG_NAME = "cfg_rma_arc1_router_screen"
FORMAT_VERSION = 1

sys.path.insert(0, str(ROOT))

from scripts.run_rma_composition_screen import _run_logged  # noqa: E402


@dataclass(frozen=True)
class Branch:
    name: str
    checkpoint: Path
    step: int


def paired_loss_summary(
    correct: torch.Tensor,
    shuffled: torch.Tensor,
    identifiers: torch.Tensor,
    identifier_names: Sequence[str],
    *,
    bootstrap_samples: int = 20_000,
    seed: int = 42,
    blank_identifier_id: int = 0,
) -> dict[str, Any]:
    """Aggregate paired shuffled-minus-correct losses by base ARC task."""

    if correct.ndim != 1 or shuffled.shape != correct.shape:
        raise ValueError("paired losses must have matching one-dimensional shapes")
    if identifiers.shape != correct.shape:
        raise ValueError("identifiers must have one value per paired loss")
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    valid = identifiers != blank_identifier_id
    correct = correct[valid]
    shuffled = shuffled[valid]
    identifiers = identifiers[valid]
    if correct.numel() == 0:
        raise ValueError("paired losses contain no nonblank ARC rows")
    names = [
        str(identifier_names[int(identifier)]).split("|||", 1)[0].split("::", 1)[-1]
        for identifier in identifiers.tolist()
    ]
    gaps = (shuffled - correct).to(torch.float64)
    task_ids = list(dict.fromkeys(names))
    by_task: dict[str, Any] = {}
    task_gaps: list[float] = []
    for task_id in task_ids:
        mask = torch.tensor([name == task_id for name in names])
        task_correct = correct[mask].to(torch.float64)
        task_shuffled = shuffled[mask].to(torch.float64)
        task_delta = task_shuffled - task_correct
        mean_gap = float(task_delta.mean())
        task_gaps.append(mean_gap)
        by_task[task_id] = {
            "views": int(mask.sum()),
            "correct_lm_loss": float(task_correct.mean()),
            "shuffled_lm_loss": float(task_shuffled.mean()),
            "shuffled_minus_correct": mean_gap,
            "fraction_views_correct_better": float(
                (task_delta > 0).to(torch.float64).mean()
            ),
        }

    task_gap_array = np.asarray(task_gaps, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        task_gap_array.size,
        size=(bootstrap_samples, task_gap_array.size),
    )
    bootstrap = task_gap_array[indices].mean(axis=1)
    return {
        "rows": int(correct.numel()),
        "tasks": len(task_ids),
        "correct_lm_loss": float(correct.to(torch.float64).mean()),
        "shuffled_lm_loss": float(shuffled.to(torch.float64).mean()),
        "shuffled_minus_correct": float(gaps.mean()),
        "fraction_rows_correct_better": float(
            (gaps > 0).to(torch.float64).mean()
        ),
        "tasks_correct_better": int((task_gap_array > 0).sum()),
        "task_bootstrap_probability_gap_positive": float(
            (bootstrap > 0).mean()
        ),
        "task_bootstrap_95_interval": [
            float(value) for value in np.quantile(bootstrap, (0.025, 0.975))
        ],
        "by_task": by_task,
    }


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "arc1_router_holdout8_aug32_interleaved",
    )
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        default=(
            ROOT
            / "checkpoints"
            / "rma_arc1_smallest20_heads8_seed42"
            / "m0_joint"
            / "joint"
            / "step_800"
        ),
    )
    parser.add_argument(
        "--control-checkpoint",
        type=Path,
        default=(
            ROOT
            / "checkpoints"
            / "rma_arc1_router_seed42"
            / "compute_control"
            / "step_400"
        ),
    )
    parser.add_argument(
        "--router-checkpoint",
        type=Path,
        default=(
            ROOT
            / "checkpoints"
            / "rma_arc1_router_seed42"
            / "regularized_router"
            / "step_400"
        ),
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=ROOT / "results" / "rma_arc1_router_seed42" / "paired_losses",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=4_242)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument(
        "--only",
        action="append",
        choices=("source", "compute_control", "regularized_router"),
        default=[],
    )
    return parser.parse_args(argv)


def _predictions_path(root: Path, branch: str, condition: str, step: int) -> Path:
    return root / f"{branch}_{condition}" / f"step_{step}" / "predictions" / "all_preds.pt"


def _evaluate_condition(
    args: argparse.Namespace,
    branch: Branch,
    condition: str,
    env: dict[str, str],
) -> Path:
    output_dir = args.result_root / f"{branch.name}_{condition}"
    predictions = _predictions_path(
        args.result_root, branch.name, condition, branch.step
    )
    if predictions.is_file():
        return predictions
    overrides = [
        f"arch={ARCH}",
        "arch.num_heads=8",
        "arch.refinement_memory_freeze_updates_at_eval=true",
        "arch.refinement_memory_suppress_support_prefix=true",
        f"global_batch_size={args.batch_size}",
        f"data_paths=[{args.data.as_posix()}]",
        f"data_paths_test=[{args.data.as_posix()}]",
        f"seed={args.seed}",
        f"eval_seed={args.eval_seed}",
        "eval_save_outputs=[per_example_lm_loss,puzzle_identifiers]",
    ]
    if condition == "shuffled":
        overrides.append("arch.refinement_memory_shuffle_code_at_eval=true")
    command = [
        sys.executable,
        str(ROOT / "evaluate_checkpoint.py"),
        "--config-path",
        str(CONFIG_DIR),
        "--config-name",
        CONFIG_NAME,
        "--checkpoint",
        str(branch.checkpoint),
        "--output-dir",
        str(output_dir),
        "--step",
        str(branch.step),
        "--skip-evaluators",
        *overrides,
    ]
    _run_logged(
        command,
        log_path=output_dir / "eval.log",
        env=env,
    )
    if not predictions.is_file():
        raise RuntimeError(f"paired-loss evaluation did not save {predictions}")
    return predictions


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    for name in (
        "data",
        "source_checkpoint",
        "control_checkpoint",
        "router_checkpoint",
        "result_root",
    ):
        setattr(args, name, getattr(args, name).resolve())
    if not torch.cuda.is_available():
        raise RuntimeError("paired ARC-1 loss analysis requires CUDA")
    branches = {
        "source": Branch("source", args.source_checkpoint, 800),
        "compute_control": Branch(
            "compute_control", args.control_checkpoint, 400
        ),
        "regularized_router": Branch(
            "regularized_router", args.router_checkpoint, 400
        ),
    }
    selected = args.only or list(branches)
    args.result_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "DISABLE_COMPILE": "1",
            "PYTHONPATH": str(ROOT),
            "PYTHONUNBUFFERED": "1",
            "DRM_ALLOW_ADAMW_FALLBACK": "1",
        }
    )
    identifiers = json.loads(
        (args.data / "identifiers.json").read_text(encoding="utf-8")
    )
    summaries: dict[str, Any] = {}
    for branch_name in selected:
        branch = branches[branch_name]
        paths = {
            condition: _evaluate_condition(args, branch, condition, env)
            for condition in ("correct", "shuffled")
        }
        correct_payload = torch.load(
            paths["correct"], map_location="cpu", weights_only=True
        )
        shuffled_payload = torch.load(
            paths["shuffled"], map_location="cpu", weights_only=True
        )
        if not torch.equal(
            correct_payload["puzzle_identifiers"],
            shuffled_payload["puzzle_identifiers"],
        ):
            raise ValueError(f"{branch_name} paired rows have different identifiers")
        summaries[branch_name] = paired_loss_summary(
            correct_payload["per_example_lm_loss"],
            shuffled_payload["per_example_lm_loss"],
            correct_payload["puzzle_identifiers"],
            identifiers,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed + 10_007 * len(summaries),
        )

    comparisons: dict[str, Any] = {}
    if "compute_control" in summaries and "regularized_router" in summaries:
        control = summaries["compute_control"]["by_task"]
        router = summaries["regularized_router"]["by_task"]
        lifts = {
            task_id: (
                router[task_id]["shuffled_minus_correct"]
                - control[task_id]["shuffled_minus_correct"]
            )
            for task_id in control
        }
        comparisons["regularized_router_minus_compute_control_gap"] = {
            "mean_task_gap_lift": float(np.mean(list(lifts.values()))),
            "tasks_with_positive_gap_lift": sum(value > 0 for value in lifts.values()),
            "by_task": lifts,
        }
    payload = {
        "format_version": FORMAT_VERSION,
        "experiment": "rma_arc1_heldout_paired_losses",
        "data": str(args.data),
        "eval_seed": args.eval_seed,
        "branches": summaries,
        "comparisons": comparisons,
    }
    output = args.result_root.parent / "paired_loss_analysis.json"
    _write_json(output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"[rma-paired-loss] output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
