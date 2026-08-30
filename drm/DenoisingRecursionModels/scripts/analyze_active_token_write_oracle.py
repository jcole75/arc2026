#!/usr/bin/env python3
"""Analyze localized writes against an aligned no-write baseline."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch


SITE_PATTERN = re.compile(r"write_c(?P<call>\d+)_m(?P<microstep>\d+)_t(?P<token>\d+)")


def _load(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "per_example_lm_loss",
        "per_example_cell_accuracy",
        "puzzle_identifiers",
    }
    missing = required - set(payload)
    if missing:
        raise ValueError(f"{path} is missing {sorted(missing)}")
    return {key: payload[key].reshape(-1) for key in required}


def _bootstrap(values: np.ndarray, samples: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return {
        "samples": samples,
        "mean": float(values.mean()),
        "95_interval": [float(value) for value in np.quantile(means, (0.025, 0.975))],
        "probability_positive": float((means > 0).mean()),
    }


def _task_name(identifier: int, names: list[str]) -> str:
    if not 0 <= identifier < len(names):
        raise ValueError(f"unknown puzzle identifier {identifier}")
    return names[identifier].split("::")[-1]


def analyze(
    root: Path,
    *,
    step: int,
    margin: float,
    bootstrap_samples: int,
) -> dict[str, Any]:
    manifest = json.loads((root / "oracle_manifest.json").read_text(encoding="utf-8"))
    names = json.loads(
        (Path(manifest["data_path"]) / "identifiers.json").read_text(encoding="utf-8")
    )
    baseline_path = root / "no_write" / f"step_{step}" / "predictions" / "all_preds.pt"
    baseline = _load(baseline_path)
    valid = baseline["puzzle_identifiers"].to(torch.long) != 0
    identifiers = baseline["puzzle_identifiers"].to(torch.long)[valid]
    baseline_loss = baseline["per_example_lm_loss"].to(torch.float64)[valid]
    baseline_cell = baseline["per_example_cell_accuracy"].to(torch.float64)[valid]
    rows = []
    for path in sorted(root.glob(f"write_*/step_{step}/predictions/all_preds.pt")):
        match = SITE_PATTERN.fullmatch(path.parents[2].name)
        if match is None:
            continue
        candidate = _load(path)
        candidate_ids = candidate["puzzle_identifiers"].to(torch.long)
        if not torch.equal(candidate_ids, baseline["puzzle_identifiers"].to(torch.long)):
            raise ValueError(f"unaligned puzzle identifiers: {path}")
        loss_gain = baseline_loss - candidate["per_example_lm_loss"].to(torch.float64)[valid]
        cell_gain = candidate["per_example_cell_accuracy"].to(torch.float64)[valid] - baseline_cell
        task_lm: dict[str, list[float]] = {}
        task_cell: dict[str, list[float]] = {}
        for identifier, lm_value, cell_value in zip(
            identifiers.tolist(), loss_gain.tolist(), cell_gain.tolist()
        ):
            task = _task_name(identifier, names)
            task_lm.setdefault(task, []).append(float(lm_value))
            task_cell.setdefault(task, []).append(float(cell_value))
        by_task = {
            task: {
                "views": len(values),
                "lm_gain": float(np.mean(values)),
                "cell_accuracy_gain": float(np.mean(task_cell[task])),
            }
            for task, values in sorted(task_lm.items())
        }
        task_values = np.asarray([row["lm_gain"] for row in by_task.values()])
        mean_lm_gain = float(loss_gain.mean())
        mean_cell_gain = float(cell_gain.mean())
        metrics_path = path.parents[1] / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]["all"]
        row = {
            "name": path.parents[2].name,
            "call": int(match.group("call")),
            "microstep": int(match.group("microstep")),
            "token": int(match.group("token")),
            "views": int(valid.sum()),
            "tasks": len(by_task),
            "mean_lm_gain": mean_lm_gain,
            "mean_cell_accuracy_gain": mean_cell_gain,
            "positive_view_fraction": float((loss_gain > margin).to(torch.float64).mean()),
            "positive_task_fraction": float((task_values > margin).mean()),
            "task_lm_bootstrap": _bootstrap(
                task_values, bootstrap_samples, 20260810 + len(rows)
            ),
            "residual_rms": metrics.get(
                "routed_loop_controller_active_token_residual_rms"
            ),
            "oracle_write_rate": metrics.get(
                "routed_loop_controller_active_token_oracle_write_rate"
            ),
            "by_task": by_task,
        }
        row["screen_gate"] = {
            "mean_lm_gain_at_least_margin": mean_lm_gain >= margin,
            "positive_task_fraction_at_least_0_2": row["positive_task_fraction"] >= 0.2,
            "nonnegative_cell_accuracy": mean_cell_gain >= 0,
            "nonzero_residual": row["residual_rms"] is not None and row["residual_rms"] > 0,
        }
        row["screen_gate"]["passed"] = all(row["screen_gate"].values())
        rows.append(row)
    if not rows:
        raise ValueError(f"no localized write evaluations found under {root}")
    rows.sort(key=lambda row: row["mean_lm_gain"], reverse=True)
    passing = [row["name"] for row in rows if row["screen_gate"]["passed"]]
    return {
        "format_version": 1,
        "root": str(root.resolve()),
        "step": step,
        "eval_seed": manifest["eval_seed"],
        "max_eval_batches": manifest["max_eval_batches"],
        "gain_convention": "positive means localized write improves over no-write",
        "screen_margin": margin,
        "candidates": rows,
        "screen_decision": {
            "passed": bool(passing),
            "passing_candidates": passing,
            "top_candidate": passing[0] if passing else rows[0]["name"],
            "decision": "confirm top sites" if passing else "stop write-policy branch",
        },
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Conservative active-token write-oracle screen",
        "",
        "Positive gains favor the localized write over the no-write baseline.",
        "",
        "| Rank | Site | LM gain | Cell-accuracy gain | Positive tasks | 95% task interval | Gate |",
        "|---:|---|---:|---:|---:|---|---|",
    ]
    for index, row in enumerate(summary["candidates"], 1):
        interval = row["task_lm_bootstrap"]["95_interval"]
        lines.append(
            f"| {index} | `{row['name']}` | {row['mean_lm_gain']:+.6f} | "
            f"{row['mean_cell_accuracy_gain']:+.6f} | {row['positive_task_fraction']:.1%} | "
            f"[{interval[0]:+.6f}, {interval[1]:+.6f}] | "
            f"{'PASS' if row['screen_gate']['passed'] else 'fail'} |"
        )
    decision = summary["screen_decision"]
    lines.extend(
        [
            "",
            f"Decision: **{decision['decision']}**; top candidate: `{decision['top_candidate']}`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--step", type=int, default=250)
    parser.add_argument("--margin", type=float, default=0.002)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    args = parser.parse_args()
    if not math.isfinite(args.margin) or args.margin < 0:
        raise SystemExit("margin must be finite and nonnegative")
    summary = analyze(
        args.root.resolve(),
        step=args.step,
        margin=args.margin,
        bootstrap_samples=args.bootstrap_samples,
    )
    json_path = args.root / "write_oracle_summary.json"
    markdown_path = args.root / "write_oracle_summary.md"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps(summary["screen_decision"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
