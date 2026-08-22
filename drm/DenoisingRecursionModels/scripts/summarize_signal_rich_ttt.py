#!/usr/bin/env python3
"""Validate and summarize the full-suite signal-rich TTT experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.summarize_conjoint_full_eval import _paired_task_bootstrap, _row


GROUPS = ("arc15_hard100", "arc2_full120")
EXPECTED = {
    625: {"uniform", "middle", "high"},
    3500: {"uniform", "high"},
    6250: {"uniform", "high"},
}
WINDOWS = {
    "uniform": (0.0, 1.0),
    "middle": (0.45, 0.55),
    "high": (0.5, 1.0),
}


def _read(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _comparison(
    treatment: dict[str, Any],
    control: dict[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {"comparison": label, "groups": {}}
    for group in GROUPS:
        treatment_tasks = treatment["_task_pass_scores"][group]
        control_tasks = control["_task_pass_scores"][group]
        if set(treatment_tasks) != set(control_tasks):
            raise ValueError(f"paired task mismatch for {label} {group}")
        group_result: dict[str, Any] = {}
        for metric in ("pass@1", "pass@2", "pass@5", "pass@10", "pass@max"):
            task_names = sorted(treatment_tasks)
            group_result[metric] = _paired_task_bootstrap(
                [treatment_tasks[name][metric] for name in task_names],
                [control_tasks[name][metric] for name in task_names],
                seed_label=f"signal-rich-ttt:{label}:{group}:{metric}",
            )
        result["groups"][group] = group_result
    result["cell_accuracy_delta"] = (
        treatment["cell_accuracy"] - control["cell_accuracy"]
    )
    treatment_shape = treatment["shape_accuracy"]
    control_shape = control["shape_accuracy"]
    result["shape_accuracy_delta"] = (
        None
        if treatment_shape is None or control_shape is None
        else treatment_shape - control_shape
    )
    return result


def collect(run_root: Path) -> dict[str, Any]:  # noqa: PLR0912
    rows: list[dict[str, Any]] = []
    for metrics_path in sorted(
        (run_root / "evals").glob("step*/*/airv32/step_*/metrics.json")
    ):
        row = _row(metrics_path)
        stage_step = int(row["stage"].removeprefix("step"))
        if row["step"] != stage_step:
            raise ValueError(f"stage/checkpoint step mismatch: {metrics_path}")
        if row["airv_views"] != 32:
            raise ValueError(f"unexpected AIRV count: {metrics_path}")
        row["ttt_step"] = stage_step
        rows.append(row)

    observed: dict[int, set[str]] = {}
    indexed: dict[tuple[int, str], dict[str, Any]] = {}
    for row in rows:
        step = int(row["ttt_step"])
        arm = str(row["arm"])
        if (step, arm) in indexed:
            raise ValueError(f"duplicate result row: step={step} arm={arm}")
        observed.setdefault(step, set()).add(arm)
        indexed[step, arm] = row
    if observed != EXPECTED:
        raise ValueError(f"result matrix mismatch: observed={observed}")

    reports: dict[str, Any] = {}
    for arm, (minimum, maximum) in WINDOWS.items():
        report = _read(run_root / "ttt" / arm / "finetune_report.json")
        adaptation = report["adaptation"]
        config = adaptation["config"]
        arch = config["arch"]
        expected_step = 625 if arm == "middle" else 6250
        if int(adaptation["optimizer_steps"]) != expected_step:
            raise ValueError(f"wrong final optimizer step for {arm}")
        if float(arch["diffusion_training_timestep_min_fraction"]) != minimum:
            raise ValueError(f"wrong minimum timestep fraction for {arm}")
        if float(arch["diffusion_training_timestep_max_fraction"]) != maximum:
            raise ValueError(f"wrong maximum timestep fraction for {arm}")
        if int(config["global_batch_size"]) != 16:
            raise ValueError(f"wrong TTT batch for {arm}")
        if config["optimizer"] != "adam_atan2" or float(config["lr"]) != 3e-5:
            raise ValueError(f"wrong optimizer settings for {arm}")
        for key in (
            "augment_train",
            "augment_dihedral",
            "augment_color",
            "augment_translate",
        ):
            if config[key] is not True:
                raise ValueError(f"dynamic augmentation disabled for {arm}: {key}")
        reports[arm] = {
            "final_step": expected_step,
            "window": [minimum, maximum],
            "source_checkpoint": str(report["source"]["checkpoint"]),
        }

    comparisons = [
        _comparison(
            indexed[625, "middle"],
            indexed[625, "uniform"],
            label="middle-minus-uniform@625",
        ),
        *[
            _comparison(
                indexed[step, "high"],
                indexed[step, "uniform"],
                label=f"high-minus-uniform@{step}",
            )
            for step in (625, 3500, 6250)
        ],
    ]

    public_rows = []
    for row in rows:
        public = dict(row)
        public.pop("_task_pass_scores")
        public_rows.append(public)
    return {
        "status": "complete",
        "design": (
            "prespecified full-suite dynamic-online TTT comparison of uniform, "
            "middle signal-rich, and generative high-noise mask-time windows"
        ),
        "query_labels_used_for_ttt": False,
        "query_labels_used_for_arm_continuation": False,
        "airv_views": 32,
        "reports": reports,
        "rows": public_rows,
        "paired_task_comparisons": comparisons,
    }


def _pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Signal-rich mask-time TTT results",
        "",
        "All arms use the same width-2048 step-1.6M source, Adam-Atan2, "
        "batch 16, dynamic online complete augmentations, and AIRV-32. The "
        "uniform and high-noise arms are continued by design; query labels do "
        "not select which arm continues.",
        "",
        "| TTT steps | Window | ARC1.5 p1 | p2 | p5 | ARC2 p1 | p2 | p5 | Cell | Shape |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(summary["rows"], key=lambda item: (item["ttt_step"], item["arm"])):
        a = row["arc15_hard100"]
        b = row["arc2_full120"]
        shape = row["shape_accuracy"]
        lines.append(
            f"| {row['ttt_step']} | {row['arm']} | {_pct(a['pass@1'])} | "
            f"{_pct(a['pass@2'])} | {_pct(a['pass@5'])} | {_pct(b['pass@1'])} | "
            f"{_pct(b['pass@2'])} | {_pct(b['pass@5'])} | "
            f"{_pct(row['cell_accuracy'])} | "
            f"{'n/a' if shape is None else _pct(shape)} |"
        )
    lines.extend(["", "Paired task bootstrap intervals are in `summary.json`.", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    summary = collect(args.run_root)
    (args.run_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.run_root / "summary.md").write_text(
        render_markdown(summary),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
