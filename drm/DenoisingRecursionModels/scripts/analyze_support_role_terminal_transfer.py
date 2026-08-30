#!/usr/bin/env python3
"""Descriptive paired task analysis for support-role terminal transfer."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch


MODEL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = MODEL_ROOT / "results" / "support_role_terminal_20260810_v2"
IDENTIFIERS = (
    MODEL_ROOT / "data" / "support_role_family_validation37_aug4" / "identifiers.json"
)


def _load(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _task(identifier: str) -> str:
    return identifier.split("|||", 1)[0].split("::", 1)[-1]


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    args = parser.parse_args()
    if args.bootstrap_samples <= 0:
        raise SystemExit("bootstrap sample count must be positive")
    root = args.result_root.resolve()
    identifiers = json.loads(IDENTIFIERS.read_text(encoding="utf-8"))
    source = _load(root / "all_halt_source" / "step_250" / "predictions" / "all_preds.pt")
    reports = []
    combined_lm: dict[str, list[float]] = defaultdict(list)
    combined_cell: dict[str, list[float]] = defaultdict(list)
    for seed in (52, 53, 54):
        candidate = _load(
            root / f"seed{seed}" / "candidate" / "step_100" / "predictions" / "all_preds.pt"
        )
        zero = _load(
            root / f"seed{seed}" / "zero_binder" / "step_100" / "predictions" / "all_preds.pt"
        )
        if not torch.equal(candidate["puzzle_identifiers"], zero["puzzle_identifiers"]):
            raise SystemExit(f"candidate/zero identifier mismatch for seed {seed}")
        if not torch.equal(zero["puzzle_identifiers"], source["puzzle_identifiers"]):
            raise SystemExit(f"zero/source identifier mismatch for seed {seed}")
        if not torch.equal(zero["per_example_lm_loss"], source["per_example_lm_loss"]):
            raise SystemExit(f"zero/source per-example LM mismatch for seed {seed}")
        if not torch.equal(
            zero["per_example_cell_accuracy"], source["per_example_cell_accuracy"]
        ):
            raise SystemExit(f"zero/source per-example cell mismatch for seed {seed}")
        by_task: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: {"lm": [], "cell": []}
        )
        for index, puzzle_index in enumerate(candidate["puzzle_identifiers"].tolist()):
            if not 0 < puzzle_index < len(identifiers):
                continue
            task_id = _task(identifiers[puzzle_index])
            by_task[task_id]["lm"].append(
                float(
                    candidate["per_example_lm_loss"][index]
                    - zero["per_example_lm_loss"][index]
                )
            )
            by_task[task_id]["cell"].append(
                float(
                    candidate["per_example_cell_accuracy"][index]
                    - zero["per_example_cell_accuracy"][index]
                )
            )
        task_rows = []
        for task_id in sorted(by_task):
            lm_delta = float(np.mean(by_task[task_id]["lm"]))
            cell_delta = float(np.mean(by_task[task_id]["cell"]))
            task_rows.append(
                {
                    "task_id": task_id,
                    "views": len(by_task[task_id]["lm"]),
                    "lm_delta": lm_delta,
                    "cell_delta": cell_delta,
                }
            )
            combined_lm[task_id].append(lm_delta)
            combined_cell[task_id].append(cell_delta)
        lm_values = np.array([row["lm_delta"] for row in task_rows])
        cell_values = np.array([row["cell_delta"] for row in task_rows])
        reports.append(
            {
                "seed": seed,
                "tasks": len(task_rows),
                "lm_task_bootstrap": _bootstrap(
                    lm_values, 20260810 + seed, args.bootstrap_samples
                ),
                "cell_task_bootstrap": _bootstrap(
                    cell_values, 20261810 + seed, args.bootstrap_samples
                ),
                "lm_improved_task_fraction": float((lm_values < 0).mean()),
                "cell_improved_task_fraction": float((cell_values > 0).mean()),
                "joint_improved_task_fraction": float(
                    ((lm_values < 0) & (cell_values > 0)).mean()
                ),
                "per_task": task_rows,
            }
        )
    task_ids = sorted(combined_lm)
    mean_lm = np.array([np.mean(combined_lm[task_id]) for task_id in task_ids])
    mean_cell = np.array([np.mean(combined_cell[task_id]) for task_id in task_ids])
    summary = {
        "format_version": 1,
        "analysis_type": "descriptive paired task bootstrap; not a promotion override",
        "bootstrap_samples": args.bootstrap_samples,
        "zero_source_per_example_exact": True,
        "seeds": reports,
        "across_seed_task_mean": {
            "tasks": len(task_ids),
            "lm_task_bootstrap": _bootstrap(
                mean_lm, 20260810, args.bootstrap_samples
            ),
            "cell_task_bootstrap": _bootstrap(
                mean_cell, 20260811, args.bootstrap_samples
            ),
            "lm_improved_task_fraction": float((mean_lm < 0).mean()),
            "cell_improved_task_fraction": float((mean_cell > 0).mean()),
            "joint_improved_task_fraction": float(
                ((mean_lm < 0) & (mean_cell > 0)).mean()
            ),
        },
    }
    (root / "paired_analysis.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    combined = summary["across_seed_task_mean"]
    lines = [
        "# Paired task analysis",
        "",
        "This analysis is descriptive and cannot override the registered gate.",
        "",
        "| Scope | Task-mean LM delta [95% bootstrap CI] | Task-mean cell delta [95% bootstrap CI] | LM improved | Cell improved | Joint improved |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        lm = report["lm_task_bootstrap"]
        cell = report["cell_task_bootstrap"]
        lines.append(
            f"| Seed {report['seed']} | {lm['mean']:+.6f} "
            f"[{lm['ci95_lower']:+.6f}, {lm['ci95_upper']:+.6f}] | "
            f"{cell['mean']:+.6f} [{cell['ci95_lower']:+.6f}, "
            f"{cell['ci95_upper']:+.6f}] | "
            f"{report['lm_improved_task_fraction']:.1%} | "
            f"{report['cell_improved_task_fraction']:.1%} | "
            f"{report['joint_improved_task_fraction']:.1%} |"
        )
    lm = combined["lm_task_bootstrap"]
    cell = combined["cell_task_bootstrap"]
    lines.append(
        f"| Across-seed task mean | {lm['mean']:+.6f} "
        f"[{lm['ci95_lower']:+.6f}, {lm['ci95_upper']:+.6f}] | "
        f"{cell['mean']:+.6f} [{cell['ci95_lower']:+.6f}, "
        f"{cell['ci95_upper']:+.6f}] | "
        f"{combined['lm_improved_task_fraction']:.1%} | "
        f"{combined['cell_improved_task_fraction']:.1%} | "
        f"{combined['joint_improved_task_fraction']:.1%} |"
    )
    lines.extend(("", "Zero-binder and source per-example outputs are bit-exact.", ""))
    (root / "paired_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print((root / "paired_analysis.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
