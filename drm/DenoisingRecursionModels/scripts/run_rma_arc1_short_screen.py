#!/usr/bin/env python3
"""Run a resumable RMA screen on the ARC-AGI-1 smallest-20 subset.

The source is the established width-256 C4 checkpoint trained only on the
query-solution-blind ARC-AGI-1 training slice.  Its eight-head layout is a
checked protocol invariant because the generic four-head width-256 config is
tensor-shape compatible but behaviorally different.  B0 receives full-weight
continuation steps.  The primary M0-joint arm receives a short selective
memory warm-up followed by joint continuation for the same total optimizer
steps.  Exact candidates are evaluated with the historical AIRV-32,
16-denoising-step protocol, and training starts only after the source exactly
reproduces its archived metrics and candidate ranks.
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
FORMAT_VERSION = 2
PASS_KS = (1, 2, 4, 8, 16, 32)
SOURCE_NUM_HEADS = 8
PROTOCOL_OVERRIDES = (f"arch.num_heads={SOURCE_NUM_HEADS}",)
HISTORICAL_SOURCE_CELL_ACCURACY = 0.5349298119544983
HISTORICAL_SOURCE_TASK_RANKS = {
    "9565186b": 2,
    "c8f0f002": 3,
    "e9afcf9a": 14,
}

sys.path.insert(0, str(ROOT))

from scripts.run_rma_composition_screen import (  # noqa: E402
    _paired_bootstrap,
    _run_logged,
    _validate_source_checkpoint,
)


@dataclass(frozen=True)
class Arm:
    name: str
    arch: str
    selective: bool
    description: str
    recurrent: bool = False
    memory: bool = False
    staged: bool = False


ARMS = {
    "b0": Arm(
        "b0",
        "drm_support_w256_c4",
        False,
        "dense full-weight continuation control",
    ),
    "m0": Arm(
        "m0",
        "drm_support_w256_c4_rma_static_carrier",
        True,
        "selectively trained static carrier-forced functional memory",
        memory=True,
    ),
    "m0_joint": Arm(
        "m0_joint",
        "drm_support_w256_c4_rma_static_carrier_gentle",
        False,
        (
            "static carrier memory with selective warm-up and joint "
            "continuation"
        ),
        memory=True,
        staged=True,
    ),
    "m1": Arm(
        "m1",
        "drm_support_w256_c4_rma_recurrent_carrier",
        True,
        "selectively trained carrier memory with amortized updates",
        recurrent=True,
        memory=True,
    ),
}
DEFAULT_ARMS = ("b0", "m0_joint")


@dataclass(frozen=True)
class Evaluation:
    name: str
    source_arm: str
    arch: str
    checkpoint: Path
    step: int
    overrides: tuple[str, ...] = ()
    description: str = ""


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _rate(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed < 1.0:
        raise argparse.ArgumentTypeError("must be in [0, 1)")
    return parsed


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-data",
        type=Path,
        default=ROOT / "data" / "arc1_smallest20_aug4",
    )
    parser.add_argument(
        "--eval-data",
        type=Path,
        default=ROOT / "data" / "arc1_smallest20_aug32",
    )
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        default=(
            ROOT
            / "checkpoints"
            / "arc1_smallest20_xs_10xexamples_seed42"
            / "w256_r4"
            / "step_5610"
        ),
    )
    parser.add_argument(
        "--adapt-root",
        type=Path,
        default=(
            ROOT / "checkpoints" / "rma_arc1_smallest20_heads8_seed42"
        ),
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=ROOT / "results" / "rma_arc1_smallest20_heads8_seed42",
    )
    parser.add_argument(
        "--config-name",
        default="cfg_rma_arc1_short_screen",
    )
    parser.add_argument("--steps", type=_positive_int, default=1_000)
    parser.add_argument(
        "--memory-warmup-steps",
        type=_nonnegative_int,
        default=200,
        help=(
            "Selective warm-up steps inside a staged memory arm; the "
            "remaining --steps are joint continuation."
        ),
    )
    parser.add_argument("--adapt-epochs", type=_positive_int, default=10_000)
    parser.add_argument("--batch-size", type=_positive_int, default=16)
    parser.add_argument("--eval-batch-size", type=_positive_int, default=64)
    parser.add_argument("--log-every", type=_positive_int, default=25)
    parser.add_argument("--ema-rate", type=_rate, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=4_242)
    parser.add_argument("--bootstrap-samples", type=_positive_int, default=20_000)
    parser.add_argument(
        "--only",
        action="append",
        choices=tuple(ARMS),
        default=[],
        help="Run only this arm; repeat to retain multiple arms in the summary.",
    )
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument(
        "--allow-source-drift",
        action="store_true",
        help="Do not require the historical source metrics and exact ranks.",
    )
    return parser.parse_args(argv)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _validate_data(path: Path, *, expected_examples: int) -> dict[str, Any]:
    required = (
        path / "train" / "dataset.json",
        path / "test" / "dataset.json",
        path / "test_puzzles.json",
    )
    for item in required:
        if not item.is_file():
            raise FileNotFoundError(item)
    metadata = _load_json(path / "test" / "dataset.json")
    if int(metadata["total_puzzles"]) != expected_examples:
        raise ValueError(
            f"{path} has {metadata['total_puzzles']} test examples; "
            f"expected {expected_examples}"
        )
    puzzles = _load_json(path / "test_puzzles.json")
    if len(puzzles) != 20:
        raise ValueError(f"{path} must contain exactly 20 ARC tasks")
    if not all(task_id.startswith("arc1_smallest20::") for task_id in puzzles):
        raise ValueError(f"{path} is not the ARC-1 smallest-20 task slice")
    return {
        "path": str(path.resolve()),
        "tasks": len(puzzles),
        "test_examples": int(metadata["total_puzzles"]),
        "support_counts": {
            task_id.split("::", 1)[1]: len(puzzle["train"])
            for task_id, puzzle in puzzles.items()
        },
    }


def _training_complete(output_dir: Path, steps: int) -> bool:
    checkpoint = output_dir / f"step_{steps}"
    report_path = output_dir / "finetune_report.json"
    if not checkpoint.is_file() or not report_path.is_file():
        return False
    report = _load_json(report_path)
    adaptation = report.get("adaptation", {})
    arch = adaptation.get("config", {}).get("arch", {})
    return (
        int(adaptation.get("optimizer_steps", -1)) == steps
        and int(arch.get("hidden_size", -1)) == 256
        and int(arch.get("num_heads", -1)) == SOURCE_NUM_HEADS
        and int(arch.get("L_cycles", -1)) == 4
    )


def _train_stage(
    args: argparse.Namespace,
    arm: Arm,
    env: dict[str, str],
    *,
    source: Path,
    output_dir: Path,
    steps: int,
    selective: bool,
    stage_name: str,
) -> Path:
    checkpoint = output_dir / f"step_{steps}"
    if _training_complete(output_dir, steps):
        print(
            f"[rma-arc1] reuse training arm={arm.name} "
            f"stage={stage_name} checkpoint={checkpoint}",
            flush=True,
        )
        return checkpoint
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"partial training stage exists; inspect or resume it: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(ROOT / "finetune_checkpoint.py"),
        "--config-path",
        str(CONFIG_DIR),
        "--config-name",
        args.config_name,
        "--checkpoint",
        str(source),
        "--data-path",
        str(args.train_data),
        "--output-dir",
        str(output_dir),
        "--adapt-epochs",
        str(args.adapt_epochs),
        "--max-steps",
        str(steps),
        "--log-every",
        str(args.log_every),
        "--checkpoint-every",
        str(steps + 1),
        "--ema-rate",
        str(args.ema_rate),
        "--timing-warmup-steps",
        str(min(5, steps - 1)),
        "--record-step-timings",
    ]
    if selective:
        command.extend(
            (
                "--trainable-parameter-substring",
                "refinement_memory_atoms",
                "--trainable-parameter-substring",
                "support_encoder.project.2",
            )
        )
    command.extend(
        (
            f"arch={arm.arch}",
            *PROTOCOL_OVERRIDES,
            f"global_batch_size={args.batch_size}",
            f"seed={args.seed}",
        )
    )
    print(
        f"[rma-arc1] train arm={arm.name} stage={stage_name} "
        f"steps={steps} selective={selective}",
        flush=True,
    )
    _run_logged(
        command,
        log_path=args.result_root / arm.name / f"train_{stage_name}.log",
        env=env,
    )
    if not _training_complete(output_dir, steps):
        raise RuntimeError(f"training did not produce {checkpoint}")
    return checkpoint


def _train_arm(
    args: argparse.Namespace,
    arm: Arm,
    env: dict[str, str],
) -> Path:
    if not arm.staged:
        return _train_stage(
            args,
            arm,
            env,
            source=args.source_checkpoint,
            output_dir=args.adapt_root / arm.name,
            steps=args.steps,
            selective=arm.selective,
            stage_name="selective" if arm.selective else "joint",
        )

    warmup_steps = int(args.memory_warmup_steps)
    if not 0 < warmup_steps < args.steps:
        raise ValueError(
            "staged memory training requires 0 < --memory-warmup-steps "
            "< --steps"
        )
    joint_steps = args.steps - warmup_steps
    arm_root = args.adapt_root / arm.name
    warmup_checkpoint = _train_stage(
        args,
        arm,
        env,
        source=args.source_checkpoint,
        output_dir=arm_root / "selective",
        steps=warmup_steps,
        selective=True,
        stage_name="selective",
    )
    return _train_stage(
        args,
        arm,
        env,
        source=warmup_checkpoint,
        output_dir=arm_root / "joint",
        steps=joint_steps,
        selective=False,
        stage_name="joint",
    )


def _evaluation_specs(
    args: argparse.Namespace,
    selected_arms: Sequence[Arm],
    checkpoints: dict[str, Path],
) -> list[Evaluation]:
    specs = [
        Evaluation(
            "source",
            "source",
            "drm_support_w256_c4",
            args.source_checkpoint,
            args.source_step,
            PROTOCOL_OVERRIDES,
            description="established step-5610 dense source checkpoint",
        )
    ]
    for arm in selected_arms:
        checkpoint = checkpoints[arm.name]
        specs.append(
            Evaluation(
                arm.name,
                arm.name,
                arm.arch,
                checkpoint,
                args.steps,
                PROTOCOL_OVERRIDES,
                description=arm.description,
            )
        )
        if args.skip_ablations or not arm.memory:
            continue
        specs.append(
            Evaluation(
                f"{arm.name}_c0_only",
                arm.name,
                arm.arch,
                checkpoint,
                args.steps,
                PROTOCOL_OVERRIDES + (
                    "arch.refinement_memory_freeze_updates_at_eval=true",
                    "arch.refinement_memory_suppress_support_prefix=true",
                ),
                "strict compact-memory execution with support prefix hidden",
            )
        )
        specs.append(
            Evaluation(
                f"{arm.name}_c0_shuffled",
                arm.name,
                arm.arch,
                checkpoint,
                args.steps,
                PROTOCOL_OVERRIDES
                + (
                    "arch.refinement_memory_freeze_updates_at_eval=true",
                    "arch.refinement_memory_suppress_support_prefix=true",
                    "arch.refinement_memory_shuffle_code_at_eval=true",
                ),
                (
                    "strict compact-memory execution with codes rolled "
                    "across evaluation rows"
                ),
            )
        )
        specs.append(
            Evaluation(
                f"{arm.name}_c0_no_read",
                arm.name,
                arm.arch,
                checkpoint,
                args.steps,
                PROTOCOL_OVERRIDES
                + (
                    "arch.refinement_memory_freeze_updates_at_eval=true",
                    "arch.refinement_memory_suppress_support_prefix=true",
                    "arch.refinement_memory_disable_read_at_eval=true",
                ),
                "strict compact-memory execution with the atom read disabled",
            )
        )
        if arm.recurrent:
            specs.append(
                Evaluation(
                    f"{arm.name}_freeze_updates",
                    arm.name,
                    arm.arch,
                    checkpoint,
                    args.steps,
                    PROTOCOL_OVERRIDES
                    + ("arch.refinement_memory_freeze_updates_at_eval=true",),
                    "same checkpoint with amortized code updates frozen",
                )
            )
        if arm.name == "m0":
            specs.extend(
                (
                    Evaluation(
                        "m0_energy_refine",
                        arm.name,
                        arm.arch,
                        checkpoint,
                        args.steps,
                        PROTOCOL_OVERRIDES + (
                            "arch.refinement_memory_update_mode=carrier_grounded",
                            "arch.refinement_memory_suppress_support_prefix=true",
                            "arch.refinement_memory_grounded_step_scale=0.2",
                        ),
                        "full-support c0 refined by carrier energy",
                    ),
                    Evaluation(
                        "m0_c0_one_support",
                        arm.name,
                        arm.arch,
                        checkpoint,
                        args.steps,
                        PROTOCOL_OVERRIDES + (
                            "arch.refinement_memory_freeze_updates_at_eval=true",
                            "arch.refinement_memory_suppress_support_prefix=true",
                            "arch.refinement_memory_c0_support_limit_at_eval=1",
                        ),
                        "c0 compiled from one support with refinement frozen",
                    ),
                    Evaluation(
                        "m0_energy_one_to_full",
                        arm.name,
                        arm.arch,
                        checkpoint,
                        args.steps,
                        PROTOCOL_OVERRIDES + (
                            "arch.refinement_memory_update_mode=carrier_grounded",
                            "arch.refinement_memory_suppress_support_prefix=true",
                            "arch.refinement_memory_c0_support_limit_at_eval=1",
                            "arch.refinement_memory_grounded_step_scale=0.2",
                        ),
                        "one-support c0 reconciled against all ARC supports",
                    ),
                )
            )
    return specs


def _evaluation_complete(output_dir: Path, spec: Evaluation) -> bool:
    directory = output_dir / f"step_{spec.step}"
    marker_path = output_dir / "evaluation_spec.json"
    metrics_path = directory / "metrics.json"
    diagnostics_path = directory / "evaluators" / "ARC" / "candidate_diagnostics.json"
    if not all(path.is_file() for path in (marker_path, metrics_path, diagnostics_path)):
        return False
    marker = _load_json(marker_path)
    metrics = _load_json(metrics_path)
    recorded = Path(str(metrics.get("checkpoint", "")))
    if not recorded.is_absolute():
        recorded = (ROOT / recorded).resolve()
    return (
        recorded == spec.checkpoint.resolve()
        and marker.get("source_arm") == spec.source_arm
        and marker.get("arch") == spec.arch
        and marker.get("overrides") == list(spec.overrides)
        and int(marker.get("step", -1)) == spec.step
    )


def _evaluate(
    args: argparse.Namespace,
    spec: Evaluation,
    env: dict[str, str],
) -> None:
    output_dir = args.result_root / spec.name
    if _evaluation_complete(output_dir, spec):
        print(f"[rma-arc1] reuse evaluation={spec.name}", flush=True)
        return
    if output_dir.exists() and any(output_dir.iterdir()):
        marker = output_dir / "evaluation_spec.json"
        if marker.is_file():
            raise FileExistsError(
                f"stale evaluation exists for changed spec: {output_dir}"
            )
    command = [
        sys.executable,
        str(ROOT / "evaluate_checkpoint.py"),
        "--config-path",
        str(CONFIG_DIR),
        "--config-name",
        args.config_name,
        "--checkpoint",
        str(spec.checkpoint),
        "--output-dir",
        str(output_dir),
        "--step",
        str(spec.step),
        f"arch={spec.arch}",
        f"global_batch_size={args.eval_batch_size}",
        f"data_paths=[{args.eval_data.as_posix()}]",
        f"data_paths_test=[{args.eval_data.as_posix()}]",
        f"seed={args.seed}",
        f"eval_seed={args.eval_seed}",
        *spec.overrides,
    ]
    print(f"[rma-arc1] evaluate={spec.name} step={spec.step}", flush=True)
    _run_logged(
        command,
        log_path=output_dir / "eval.log",
        env=env,
    )
    _write_json(
        output_dir / "evaluation_spec.json",
        {
            "source_arm": spec.source_arm,
            "arch": spec.arch,
            "overrides": list(spec.overrides),
            "step": spec.step,
            "checkpoint": str(spec.checkpoint.resolve()),
        },
    )
    if not _evaluation_complete(output_dir, spec):
        raise RuntimeError(f"evaluation did not complete: {spec.name}")


def _candidate_row(diagnostics: dict[str, Any]) -> dict[str, Any]:
    queries = diagnostics["queries"]
    task_ranks = {
        str(query["task_name"]).split("::", 1)[-1]: (
            int(query["correct_rank"])
            if query.get("correct_rank") is not None
            else None
        )
        for query in queries
    }
    return {
        "query_count": len(queries),
        "pass_at": {
            str(k): float(
                np.mean(
                    [
                        rank is not None and rank <= k
                        for rank in task_ranks.values()
                    ]
                )
            )
            for k in PASS_KS
        },
        "correct_candidates": [
            {"task": task, "rank": rank}
            for task, rank in task_ranks.items()
            if rank is not None
        ],
        "task_ranks": task_ranks,
    }


def _candidate_set_comparison(
    candidate: dict[str, Any],
    control: dict[str, Any],
) -> dict[str, Any]:
    """Measure behavioral sensitivity beyond sparse exact-match outcomes."""

    candidate_queries = {
        str(query["task_name"]).split("::", 1)[-1]: query
        for query in candidate["queries"]
    }
    control_queries = {
        str(query["task_name"]).split("::", 1)[-1]: query
        for query in control["queries"]
    }
    if set(candidate_queries) != set(control_queries):
        raise ValueError("candidate diagnostics contain different ARC tasks")
    task_rows: dict[str, Any] = {}
    for task_id in candidate_queries:
        candidate_hashes = [
            str(row["prediction_hash"])
            for row in candidate_queries[task_id]["ranked_candidates"]
        ]
        control_hashes = [
            str(row["prediction_hash"])
            for row in control_queries[task_id]["ranked_candidates"]
        ]
        intersection = set(candidate_hashes) & set(control_hashes)
        union = set(candidate_hashes) | set(control_hashes)
        task_rows[task_id] = {
            "candidate_count": len(candidate_hashes),
            "control_count": len(control_hashes),
            "intersection_count": len(intersection),
            "union_count": len(union),
            "jaccard": len(intersection) / len(union) if union else 1.0,
            "top1_same": bool(
                candidate_hashes
                and control_hashes
                and candidate_hashes[0] == control_hashes[0]
            ),
        }
    rows = list(task_rows.values())
    return {
        "tasks": len(rows),
        "mean_candidate_jaccard": float(
            np.mean([row["jaccard"] for row in rows])
        ),
        "mean_candidate_intersection": float(
            np.mean([row["intersection_count"] for row in rows])
        ),
        "top1_same_fraction": float(
            np.mean([row["top1_same"] for row in rows])
        ),
        "identical_candidate_set_tasks": sum(
            row["jaccard"] == 1.0 for row in rows
        ),
        "by_task": task_rows,
    }
def _evaluation_row(args: argparse.Namespace, spec: Evaluation) -> dict[str, Any]:
    directory = args.result_root / spec.name / f"step_{spec.step}"
    report = _load_json(directory / "metrics.json")
    diagnostics = _load_json(
        directory / "evaluators" / "ARC" / "candidate_diagnostics.json"
    )
    metrics = report["metrics"]
    candidate = _candidate_row(diagnostics)
    return {
        "description": spec.description,
        "checkpoint": str(spec.checkpoint.resolve()),
        "step": spec.step,
        "overrides": list(spec.overrides),
        "cell_accuracy": float(metrics["all"]["accuracy"]),
        "view_exact_accuracy": float(metrics["all"]["exact_accuracy"]),
        "lm_loss": float(metrics["all"]["lm_loss"]),
        "pass_at": candidate["pass_at"],
        "correct_candidates": candidate["correct_candidates"],
        "task_ranks": candidate["task_ranks"],
        "mechanism_metrics": {
            name: float(value)
            for name, value in metrics["all"].items()
            if name.startswith("refinement_memory_")
        },
        "evaluation_seconds": report["benchmark"]["evaluation_seconds"],
        "peak_allocated_gib": report["benchmark"].get(
            "cuda_peak_allocated_gib"
        ),
        "metrics_path": str((directory / "metrics.json").resolve()),
        "candidate_diagnostics_path": str(
            (
                directory
                / "evaluators"
                / "ARC"
                / "candidate_diagnostics.json"
            ).resolve()
        ),
    }


def _source_reproduction_audit(
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    observed_ranks = {
        task_id: int(rank)
        for task_id, rank in evaluation["task_ranks"].items()
        if rank is not None
    }
    observed_accuracy = float(evaluation["cell_accuracy"])
    accuracy_matches = bool(
        np.isclose(
            observed_accuracy,
            HISTORICAL_SOURCE_CELL_ACCURACY,
            rtol=0.0,
            atol=1e-9,
        )
    )
    ranks_match = observed_ranks == HISTORICAL_SOURCE_TASK_RANKS
    return {
        "passed": accuracy_matches and ranks_match,
        "expected_num_heads": SOURCE_NUM_HEADS,
        "expected_cell_accuracy": HISTORICAL_SOURCE_CELL_ACCURACY,
        "observed_cell_accuracy": observed_accuracy,
        "cell_accuracy_matches": accuracy_matches,
        "expected_task_ranks": HISTORICAL_SOURCE_TASK_RANKS,
        "observed_task_ranks": observed_ranks,
        "task_ranks_match": ranks_match,
    }


def _require_source_reproduction(
    evaluation: dict[str, Any],
    *,
    allow_drift: bool,
) -> dict[str, Any]:
    audit = _source_reproduction_audit(evaluation)
    if not audit["passed"] and not allow_drift:
        raise RuntimeError(
            "source checkpoint failed the historical eight-head AIRV32 "
            f"reproduction gate: {audit}"
        )
    audit["enforced"] = not allow_drift
    return audit


def _training_row(args: argparse.Namespace, arm: Arm) -> dict[str, Any]:
    if arm.staged:
        stage_specs = (
            (
                "selective",
                args.adapt_root / arm.name / "selective",
                args.memory_warmup_steps,
                True,
            ),
            (
                "joint",
                args.adapt_root / arm.name / "joint",
                args.steps - args.memory_warmup_steps,
                False,
            ),
        )
    else:
        stage_specs = (
            (
                "selective" if arm.selective else "joint",
                args.adapt_root / arm.name,
                args.steps,
                arm.selective,
            ),
        )
    stages: dict[str, Any] = {}
    reports: list[dict[str, Any]] = []
    for stage_name, directory, expected_steps, selective in stage_specs:
        report = _load_json(directory / "finetune_report.json")
        reports.append(report)
        timing = report["timing_window"]
        stages[stage_name] = {
            "selective": selective,
            "optimizer_steps": expected_steps,
            "checkpoint": str(
                (directory / f"step_{expected_steps}").resolve()
            ),
            "trainable_parameters": report["adaptation"][
                "trainable_parameter_count"
            ],
            "training_seconds": report["runtime_seconds"][
                "training_loop_including_interval_saves"
            ],
            "cuda_step_median_ms": timing.get("cuda_step_median_ms"),
            "cuda_step_p90_ms": timing.get("cuda_step_p90_ms"),
            "peak_allocated_gib": report["memory"].get(
                "cuda_peak_allocated_gib"
            ),
            "last_train_metrics": report["adaptation"].get(
                "last_train_metrics", {}
            ),
        }
    final_report = reports[-1]
    final_timing = final_report["timing_window"]
    peaks = [
        report["memory"].get("cuda_peak_allocated_gib")
        for report in reports
    ]
    peaks = [value for value in peaks if value is not None]
    return {
        "description": arm.description,
        "arch": arm.arch,
        "strategy": "selective_then_joint" if arm.staged else (
            "selective" if arm.selective else "joint"
        ),
        "optimizer_steps": args.steps,
        "trainable_parameters": final_report["adaptation"][
            "trainable_parameter_count"
        ],
        "training_seconds": sum(
            report["runtime_seconds"][
                "training_loop_including_interval_saves"
            ]
            for report in reports
        ),
        "cuda_step_median_ms": final_timing.get("cuda_step_median_ms"),
        "cuda_step_p90_ms": final_timing.get("cuda_step_p90_ms"),
        "peak_allocated_gib": max(peaks) if peaks else None,
        "last_train_metrics": final_report["adaptation"].get(
            "last_train_metrics", {}
        ),
        "stages": stages,
    }


def _paired_exact_comparison(
    candidate: dict[str, Any],
    control: dict[str, Any],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    task_ids = list(candidate["task_ranks"])
    if set(task_ids) != set(control["task_ranks"]):
        raise ValueError("candidate diagnostics contain different ARC tasks")
    comparison = {}
    for index, k in enumerate(PASS_KS):
        candidate_scores = {
            task_id: float(
                candidate["task_ranks"][task_id] is not None
                and candidate["task_ranks"][task_id] <= k
            )
            for task_id in task_ids
        }
        control_scores = {
            task_id: float(
                control["task_ranks"][task_id] is not None
                and control["task_ranks"][task_id] <= k
            )
            for task_id in task_ids
        }
        comparison[f"pass@{k}"] = _paired_bootstrap(
            candidate_scores,
            control_scores,
            task_ids,
            samples=samples,
            seed=seed + 1_009 * index,
        )
    candidate_solved = {
        task_id
        for task_id, rank in candidate["task_ranks"].items()
        if rank is not None and rank <= 32
    }
    control_solved = {
        task_id
        for task_id, rank in control["task_ranks"].items()
        if rank is not None and rank <= 32
    }
    comparison["pass@32_unique_candidate"] = sorted(
        candidate_solved - control_solved
    )
    comparison["pass@32_unique_control"] = sorted(
        control_solved - candidate_solved
    )
    comparison["pass@32_union"] = sorted(candidate_solved | control_solved)
    return comparison


def _build_summary(
    args: argparse.Namespace,
    source_info: dict[str, Any],
    source_reproduction: dict[str, Any],
    train_info: dict[str, Any],
    eval_info: dict[str, Any],
    selected_arms: Sequence[Arm],
    specs: Sequence[Evaluation],
) -> dict[str, Any]:
    evaluations = {spec.name: _evaluation_row(args, spec) for spec in specs}
    pairs = [
        ("b0", "source"),
        ("m0_energy_refine", "m0_c0_only"),
        ("m0_energy_one_to_full", "m0_c0_one_support"),
        ("m0_c0_only", "m0_c0_one_support"),
        ("m1", "b0"),
        ("m1", "m1_freeze_updates"),
        ("m1", "m1_c0_only"),
    ]
    for memory_name in ("m0", "m0_joint"):
        pairs.extend(
            (
                (memory_name, "source"),
                (memory_name, "b0"),
                (f"{memory_name}_c0_only", "b0"),
                (memory_name, f"{memory_name}_c0_only"),
                (
                    f"{memory_name}_c0_only",
                    f"{memory_name}_c0_shuffled",
                ),
                (
                    f"{memory_name}_c0_only",
                    f"{memory_name}_c0_no_read",
                ),
            )
        )
    comparisons = {
        f"{candidate}_minus_{control}": _paired_exact_comparison(
            evaluations[candidate],
            evaluations[control],
            samples=args.bootstrap_samples,
            seed=args.seed + 100_003 * pair_index,
        )
        for pair_index, (candidate, control) in enumerate(pairs)
        if candidate in evaluations and control in evaluations
    }
    spec_by_name = {spec.name: spec for spec in specs}
    candidate_set_pairs: list[tuple[str, str]] = []
    for memory_name in ("m0", "m0_joint"):
        compact = f"{memory_name}_c0_only"
        candidate_set_pairs.extend(
            (
                (compact, f"{memory_name}_c0_shuffled"),
                (compact, f"{memory_name}_c0_no_read"),
            )
        )

    def diagnostics(name: str) -> dict[str, Any]:
        spec = spec_by_name[name]
        return _load_json(
            args.result_root
            / name
            / f"step_{spec.step}"
            / "evaluators"
            / "ARC"
            / "candidate_diagnostics.json"
        )

    candidate_set_comparisons = {
        f"{candidate}_minus_{control}": _candidate_set_comparison(
            diagnostics(candidate),
            diagnostics(control),
        )
        for candidate, control in candidate_set_pairs
        if candidate in evaluations and control in evaluations
    }

    def pass32(name: str) -> float | None:
        if name not in evaluations:
            return None
        return float(evaluations[name]["pass_at"]["32"])

    primary_memory = next(
        (name for name in ("m0_joint", "m0") if name in evaluations),
        None,
    )
    gates: dict[str, Any] = {
        "primary_memory_arm": primary_memory,
        "primary_memory_not_worse_than_compute_matched_b0_at_pass32": None,
        "primary_memory_adds_a_pass32_task_over_b0": None,
        "primary_memory_c0_retains_80_percent_of_full_pass32": None,
        "primary_memory_correct_c0_beats_shuffled_at_pass32": None,
        "primary_memory_c0_beats_no_read_at_pass32": None,
        "carrier_energy_does_not_reduce_full_c0_pass32": None,
        "one_to_full_energy_adds_a_pass32_task": None,
        "m1_updates_add_a_pass32_task_over_frozen": None,
    }
    if primary_memory is not None and pass32("b0") is not None:
        gates[
            "primary_memory_not_worse_than_compute_matched_b0_at_pass32"
        ] = (
            pass32(primary_memory) >= pass32("b0")
        )
        comparison = comparisons[f"{primary_memory}_minus_b0"]
        gates["primary_memory_adds_a_pass32_task_over_b0"] = bool(
            comparison["pass@32_unique_candidate"]
        )
    compact_memory = (
        f"{primary_memory}_c0_only" if primary_memory is not None else None
    )
    if compact_memory is not None and pass32(compact_memory) is not None:
        denominator = pass32(primary_memory)
        retention = (
            pass32(compact_memory) / denominator
            if denominator and denominator > 0
            else None
        )
        gates["primary_memory_c0_pass32_retention_ratio"] = retention
        gates["primary_memory_c0_retains_80_percent_of_full_pass32"] = (
            retention is not None and retention >= 0.8
        )
        shuffled_memory = f"{primary_memory}_c0_shuffled"
        if pass32(shuffled_memory) is not None:
            shuffle_comparison = comparisons[
                f"{compact_memory}_minus_{shuffled_memory}"
            ]
            gates[
                "primary_memory_correct_c0_beats_shuffled_at_pass32"
            ] = bool(
                pass32(compact_memory) > pass32(shuffled_memory)
                or shuffle_comparison["pass@32_unique_candidate"]
            )
        no_read_memory = f"{primary_memory}_c0_no_read"
        if pass32(no_read_memory) is not None:
            no_read_comparison = comparisons[
                f"{compact_memory}_minus_{no_read_memory}"
            ]
            gates["primary_memory_c0_beats_no_read_at_pass32"] = bool(
                pass32(compact_memory) > pass32(no_read_memory)
                or no_read_comparison["pass@32_unique_candidate"]
            )
    if pass32("m0_energy_refine") is not None:
        gates["carrier_energy_does_not_reduce_full_c0_pass32"] = (
            pass32("m0_energy_refine") >= pass32("m0_c0_only")
        )
    if "m0_energy_one_to_full_minus_m0_c0_one_support" in comparisons:
        gates["one_to_full_energy_adds_a_pass32_task"] = bool(
            comparisons[
                "m0_energy_one_to_full_minus_m0_c0_one_support"
            ]["pass@32_unique_candidate"]
        )
    if "m1_minus_m1_freeze_updates" in comparisons:
        gates["m1_updates_add_a_pass32_task_over_frozen"] = bool(
            comparisons["m1_minus_m1_freeze_updates"][
                "pass@32_unique_candidate"
            ]
        )
    return {
        "format_version": FORMAT_VERSION,
        "experiment": "rma_arc1_smallest20_exact_screen",
        "scope": (
            "bounded single-seed ARC-AGI-1 training-task screen; exact "
            "candidates are diagnostic, not held-out ARC leaderboard evidence"
        ),
        "protocol": {
            "selection": (
                "query-solution-blind 20 shortest ARC-AGI-1 training tasks"
            ),
            "train": train_info,
            "evaluation": eval_info,
            "source": source_info,
            "source_reproduction": source_reproduction,
            "seed": args.seed,
            "eval_seed": args.eval_seed,
            "optimizer_steps_per_arm": args.steps,
            "selective_memory_warmup_steps": args.memory_warmup_steps,
            "train_batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "AIRV_views_per_task": 33,
            "diffusion_inference_steps": 16,
            "bootstrap_samples": args.bootstrap_samples,
        },
        "training": {
            arm.name: _training_row(args, arm)
            for arm in selected_arms
        },
        "evaluations": evaluations,
        "paired_exact_comparisons": comparisons,
        "candidate_set_comparisons": candidate_set_comparisons,
        "gates": gates,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    args.train_data = args.train_data.resolve()
    args.eval_data = args.eval_data.resolve()
    args.source_checkpoint = args.source_checkpoint.resolve()
    args.adapt_root = args.adapt_root.resolve()
    args.result_root = args.result_root.resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("the ARC-1 RMA screen requires a CUDA GPU")
    source_info = _validate_source_checkpoint(args.source_checkpoint)
    args.source_step = int(source_info["step"])
    train_info = _validate_data(args.train_data, expected_examples=100)
    eval_info = _validate_data(args.eval_data, expected_examples=660)
    selected_names = args.only or list(DEFAULT_ARMS)
    selected_arms = [ARMS[name] for name in selected_names]
    if any(arm.staged for arm in selected_arms) and not (
        0 < args.memory_warmup_steps < args.steps
    ):
        raise ValueError(
            "staged memory training requires 0 < --memory-warmup-steps "
            "< --steps"
        )
    args.adapt_root.mkdir(parents=True, exist_ok=True)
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
    checkpoints: dict[str, Path] = {}
    failures: dict[str, str] = {}
    source_spec = _evaluation_specs(args, (), {})[0]
    if args.skip_eval:
        source_reproduction: dict[str, Any] = {
            "passed": None,
            "enforced": False,
            "reason": "evaluation skipped",
        }
    else:
        try:
            _evaluate(args, source_spec, env)
            source_reproduction = _require_source_reproduction(
                _evaluation_row(args, source_spec),
                allow_drift=args.allow_source_drift,
            )
            print(
                "[rma-arc1] source reproduction gate "
                f"passed={source_reproduction['passed']}",
                flush=True,
            )
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            subprocess.CalledProcessError,
        ) as exc:
            failures["source_reproduction"] = (
                f"{type(exc).__name__}: {exc}"
            )
            summary = {
                "format_version": FORMAT_VERSION,
                "experiment": "rma_arc1_smallest20_exact_screen",
                "protocol": {
                    "source": source_info,
                    "train": train_info,
                    "evaluation": eval_info,
                },
                "failures": failures,
            }
            summary_path = args.result_root / "summary.json"
            _write_json(summary_path, summary)
            print(
                f"[rma-arc1] FAILED source reproduction: {exc}",
                flush=True,
            )
            print(f"[rma-arc1] summary={summary_path}", flush=True)
            return 1
    for arm in selected_arms:
        try:
            checkpoints[arm.name] = _train_arm(args, arm, env)
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            failures[f"train:{arm.name}"] = f"{type(exc).__name__}: {exc}"
            print(f"[rma-arc1] FAILED train arm={arm.name}: {exc}", flush=True)
    specs = _evaluation_specs(
        args,
        [arm for arm in selected_arms if arm.name in checkpoints],
        checkpoints,
    )
    if not args.skip_eval:
        for spec in specs:
            if spec.name == "source":
                continue
            try:
                _evaluate(args, spec, env)
            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.CalledProcessError,
            ) as exc:
                failures[f"eval:{spec.name}"] = f"{type(exc).__name__}: {exc}"
                print(f"[rma-arc1] FAILED eval={spec.name}: {exc}", flush=True)
    try:
        summary = _build_summary(
            args,
            source_info,
            source_reproduction,
            train_info,
            eval_info,
            [arm for arm in selected_arms if arm.name in checkpoints],
            specs if not args.skip_eval else (),
        )
    except (OSError, ValueError, KeyError) as exc:
        failures["summary"] = f"{type(exc).__name__}: {exc}"
        summary = {
            "format_version": FORMAT_VERSION,
            "experiment": "rma_arc1_smallest20_exact_screen",
            "protocol": {
                "source": source_info,
                "train": train_info,
                "evaluation": eval_info,
            },
        }
    summary["failures"] = failures
    summary_path = args.result_root / "summary.json"
    _write_json(summary_path, summary)
    print(f"[rma-arc1] summary={summary_path}", flush=True)
    print(
        json.dumps(summary, indent=2, sort_keys=True, default=_json_default),
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
