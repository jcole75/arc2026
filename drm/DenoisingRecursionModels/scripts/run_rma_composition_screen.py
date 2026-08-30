#!/usr/bin/env python3
"""Run the controlled local-GPU RMA-DRM compositional-memory screen.

The baseline and carrier-forcing screens share one dense source checkpoint and
one deterministic episode stream.  Baseline arms are:

* b0: existing C4 support-conditioned DRM;
* b1: conservative C5 recurrence/overcompute control;
* m0: static support-compiled low-rank atoms;
* m1: atoms plus one gated code consolidation per macrocycle.

Memory arms can first receive a selective warm-up of only the RMA parameters
and the support encoder's last projection.  Every arm then receives the same
fresh full-weight step budget.  Carrier mode replaces M0/M1 with versions
trained under post-c0 support-prefix dropout and a code-only task
reconstruction loss.  Evaluation is paired task-by-task and includes frozen,
strict c0-only, shuffled-code, and shuffled-c0 interventions by default.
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

sys.path.insert(0, str(ROOT))

from scripts.build_rma_composition_dataset import apply_rule, build_datasets


@dataclass(frozen=True)
class Arm:
    name: str
    arch: str
    memory: bool
    description: str
    recurrent: bool = False
    carrier: bool = False


ARMS = {
    "b0": Arm(
        "b0",
        "drm_support_w256_c4",
        False,
        "existing C4 support-conditioned DRM",
    ),
    "b1": Arm(
        "b1",
        "drm_support_w256_c5",
        False,
        "C5 conservative recurrence/overcompute control",
    ),
    "m0": Arm(
        "m0",
        "drm_support_w256_c4_rma_static",
        True,
        "static support-compiled functional atoms",
    ),
    "m1": Arm(
        "m1",
        "drm_support_w256_c4_rma_recurrent",
        True,
        "macrocycle-refined functional atoms",
        True,
    ),
    "m0_carrier": Arm(
        "m0_carrier",
        "drm_support_w256_c4_rma_static_carrier",
        True,
        "carrier-forced static support-compiled functional atoms",
        False,
        True,
    ),
    "m1_carrier": Arm(
        "m1_carrier",
        "drm_support_w256_c4_rma_recurrent_carrier",
        True,
        "carrier-forced macrocycle-refined functional atoms",
        True,
        True,
    ),
    "m2_grounded": Arm(
        "m2_grounded",
        "drm_support_w256_c4_rma_grounded_carrier",
        True,
        "support-energy-gradient refinement over a carrier-forced atom code",
        True,
        True,
    ),
}

BASELINE_ARM_NAMES = ("b0", "b1", "m0", "m1")
CARRIER_ARM_NAMES = ("b0", "m0_carrier", "m1_carrier", "m2_grounded")


@dataclass(frozen=True)
class Evaluation:
    name: str
    source_arm: str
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
        "--screen",
        choices=("baseline", "carrier"),
        default="baseline",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data" / "rma_composition_binary_seed20260808",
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
        default=None,
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--config-name",
        default="cfg_rma_composition_screen",
    )
    parser.add_argument("--dataset-seed", type=int, default=20_260_808)
    parser.add_argument("--palette-size", type=_positive_int, default=1)
    parser.add_argument("--train-episodes", type=_positive_int, default=2_048)
    parser.add_argument(
        "--eval-episodes-per-cohort",
        type=_positive_int,
        default=256,
    )
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=_positive_int, default=500)
    parser.add_argument(
        "--memory-warmup-steps",
        type=_nonnegative_int,
        default=100,
    )
    parser.add_argument("--adapt-epochs", type=_positive_int, default=10_000)
    parser.add_argument("--batch-size", type=_positive_int, default=16)
    parser.add_argument("--eval-batch-size", type=_positive_int, default=16)
    parser.add_argument("--eval-inference-steps", type=_positive_int, default=4)
    parser.add_argument("--log-every", type=_positive_int, default=25)
    parser.add_argument("--ema-rate", type=_rate, default=0.99)
    parser.add_argument("--warmup-ema-rate", type=_rate, default=0.9)
    parser.add_argument(
        "--only",
        action="append",
        choices=tuple(ARMS),
        default=[],
        help="Run only this training arm; may be repeated.",
    )
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--bootstrap-samples", type=_positive_int, default=20_000)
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


def _run_logged(
    command: list[str],
    *,
    log_path: Path,
    env: dict[str, str],
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def _expected_dataset_manifest(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "format_version": 3,
        "seed": args.dataset_seed,
        "canvas_side": 10,
        "grid_side_range": [6, 9],
        "support_examples": 3,
        "palette_size": args.palette_size,
        "episode_counts": {
            "train": args.train_episodes,
            "id": args.eval_episodes_per_cohort,
            "ood_pair": args.eval_episodes_per_cohort,
            "ood_triple": args.eval_episodes_per_cohort,
        },
    }


def _manifest_matches(
    actual: dict[str, Any],
    expected: dict[str, Any],
) -> bool:
    return all(actual.get(key) == value for key, value in expected.items())


def _prepare_data(args: argparse.Namespace) -> dict[str, Any]:
    train = args.data_root / "train_dataset"
    evaluation = args.data_root / "evaluation_dataset"
    source = args.data_root / "source"
    manifest_path = source / "manifest.json"
    expected = _expected_dataset_manifest(args)
    if manifest_path.is_file() and not args.rebuild_data:
        manifest = _load_json(manifest_path)
        if not _manifest_matches(manifest, expected):
            raise ValueError(
                "existing dataset manifest does not match the requested scale; "
                "use --rebuild-data or a different --data-root"
            )
        print(f"[rma-screen] reuse dataset {args.data_root}", flush=True)
    else:
        print(
            "[rma-screen] build dataset "
            f"train={args.train_episodes} "
            f"eval_per_cohort={args.eval_episodes_per_cohort}",
            flush=True,
        )
        manifest = build_datasets(
            train_output=train,
            eval_output=evaluation,
            source_output=source,
            seed=args.dataset_seed,
            train_episodes=args.train_episodes,
            eval_episodes_per_cohort=args.eval_episodes_per_cohort,
            support_examples=3,
            canvas_side=10,
            min_grid_side=6,
            max_grid_side=9,
            palette_size=args.palette_size,
        )
    for required in (
        train / "train" / "dataset.json",
        evaluation / "train" / "dataset.json",
        evaluation / "test" / "dataset.json",
        evaluation / "test_puzzles.json",
    ):
        if not required.is_file():
            raise FileNotFoundError(required)
    args.train_data = train.resolve()
    args.eval_data = evaluation.resolve()
    args.source_data = source.resolve()
    return manifest


def _validate_source_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError("source checkpoint is not a DRM payload")
    config = payload.get("config", {})
    arch = config.get("arch", {}) if isinstance(config, dict) else {}
    expected = {
        "hidden_size": 256,
        "num_heads": 8,
        "L_cycles": 4,
        "puzzle_emb_ndim": 0,
    }
    mismatches = {
        key: (arch.get(key), value)
        for key, value in expected.items()
        if arch.get(key) != value
    }
    if mismatches or not arch.get("support_context", False):
        raise ValueError(
            "source checkpoint is not the expected w256-C4 support model: "
            f"{mismatches}"
        )
    return {
        "path": str(path.resolve()),
        "step": int(payload.get("step", 0)),
        "bytes": path.stat().st_size,
        "arch": expected | {"support_context": True},
    }


def _training_complete(output_dir: Path, steps: int) -> bool:
    checkpoint = output_dir / f"step_{steps}"
    report_path = output_dir / "finetune_report.json"
    if not checkpoint.is_file() or not report_path.is_file():
        return False
    report = _load_json(report_path)
    return int(report.get("adaptation", {}).get("optimizer_steps", -1)) == steps


def _train_stage(
    args: argparse.Namespace,
    arm: Arm,
    *,
    source: Path,
    output_dir: Path,
    steps: int,
    ema_rate: float,
    selective: bool,
    env: dict[str, str],
) -> Path:
    checkpoint = output_dir / f"step_{steps}"
    if _training_complete(output_dir, steps):
        print(
            f"[rma-screen] reuse {'warmup' if selective else 'joint'} "
            f"arm={arm.name} checkpoint={checkpoint}",
            flush=True,
        )
        return checkpoint
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"partial training stage exists; inspect or resume it: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    timing_warmup = min(5, steps - 1)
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
        str(ema_rate),
        "--timing-warmup-steps",
        str(timing_warmup),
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
            f"global_batch_size={args.batch_size}",
            f"seed={args.seed}",
        )
    )
    stage = "memory-warmup" if selective else "joint"
    print(
        f"[rma-screen] train stage={stage} arm={arm.name} steps={steps}",
        flush=True,
    )
    _run_logged(
        command,
        log_path=args.result_root / arm.name / f"train_{stage}.log",
        env=env,
    )
    if not _training_complete(output_dir, steps):
        raise RuntimeError(f"training stage did not produce {checkpoint}")
    return checkpoint


def _train_arm(
    args: argparse.Namespace,
    arm: Arm,
    env: dict[str, str],
) -> Path:
    source = args.source_checkpoint
    if arm.memory and args.memory_warmup_steps:
        warmup_dir = args.adapt_root / "_memory_warmup" / arm.name
        source = _train_stage(
            args,
            arm,
            source=source,
            output_dir=warmup_dir,
            steps=args.memory_warmup_steps,
            ema_rate=args.warmup_ema_rate,
            selective=True,
            env=env,
        )
    return _train_stage(
        args,
        arm,
        source=source,
        output_dir=args.adapt_root / arm.name,
        steps=args.steps,
        ema_rate=args.ema_rate,
        selective=False,
        env=env,
    )


def _evaluation_specs(
    selected_arms: Sequence[Arm],
    *,
    skip_ablations: bool,
) -> list[Evaluation]:
    specs = [
        Evaluation(
            arm.name,
            arm.name,
            description=arm.description,
        )
        for arm in selected_arms
    ]
    for arm in selected_arms:
        if skip_ablations:
            continue
        if arm.recurrent:
            specs.append(
                Evaluation(
                    f"{arm.name}_freeze_updates",
                    arm.name,
                    ("arch.refinement_memory_freeze_updates_at_eval=true",),
                    "same checkpoint with c fixed at c0 and prefix retained",
                )
            )
        if arm.recurrent or arm.carrier:
            specs.extend(
                (
                Evaluation(
                    f"{arm.name}_c0_only",
                    arm.name,
                    (
                        "arch.refinement_memory_freeze_updates_at_eval=true",
                        "arch.refinement_memory_suppress_support_prefix=true",
                    ),
                    "strict c0-only execution: updates frozen and prefix hidden",
                ),
                Evaluation(
                    f"{arm.name}_code_shuffle",
                    arm.name,
                    (
                        "arch.refinement_memory_shuffle_code_at_eval=true",
                    ),
                    "compact codes cyclically permuted across eval examples",
                ),
                Evaluation(
                    f"{arm.name}_c0_shuffled",
                    arm.name,
                    (
                        "arch.refinement_memory_freeze_updates_at_eval=true",
                        "arch.refinement_memory_suppress_support_prefix=true",
                        "arch.refinement_memory_shuffle_code_at_eval=true",
                    ),
                    "strict c0-only execution with cross-task shuffled codes",
                ),
                )
            )
            if arm.recurrent:
                specs.append(
                    Evaluation(
                        f"{arm.name}_shuffled_recovery",
                        arm.name,
                        (
                            "arch.refinement_memory_suppress_support_prefix=true",
                            "arch.refinement_memory_shuffle_code_at_eval=true",
                        ),
                        "shuffled code and hidden prefix with updates enabled",
                    )
                )
        if arm.name == "m0_carrier" and not skip_ablations:
            specs.extend(
                (
                    Evaluation(
                        "m0_carrier_energy_refine",
                        arm.name,
                        (
                            "arch.refinement_memory_update_mode=carrier_grounded",
                            "arch.refinement_memory_suppress_support_prefix=true",
                        ),
                        "correct c0 refined by its task-reconstruction energy",
                    ),
                    Evaluation(
                        "m0_carrier_energy_recovery",
                        arm.name,
                        (
                            "arch.refinement_memory_update_mode=carrier_grounded",
                            "arch.refinement_memory_suppress_support_prefix=true",
                            "arch.refinement_memory_shuffle_code_at_eval=true",
                        ),
                        "shuffled c0 repaired by task-reconstruction energy",
                    ),
                )
            )
            for label, scale in (
                ("s010", 0.10),
                ("s020", 0.20),
                ("s040", 0.40),
            ):
                specs.append(
                    Evaluation(
                        f"m0_carrier_energy_recovery_{label}",
                        arm.name,
                        (
                            "arch.refinement_memory_update_mode=carrier_grounded",
                            "arch.refinement_memory_suppress_support_prefix=true",
                            "arch.refinement_memory_shuffle_code_at_eval=true",
                            (
                                "arch.refinement_memory_grounded_step_scale="
                                f"{scale}"
                            ),
                        ),
                        f"carrier-energy recovery with step scale {scale}",
                    )
                )
            specs.extend(
                (
                    Evaluation(
                        "m0_carrier_c0_only_i8",
                        arm.name,
                        (
                            "arch.refinement_memory_freeze_updates_at_eval=true",
                            "arch.refinement_memory_suppress_support_prefix=true",
                            "arch.halt_max_steps=8",
                            "arch.diffusion_num_inference_steps=8",
                        ),
                        "correct c0 control over eight inference steps",
                    ),
                    Evaluation(
                        "m0_carrier_c0_shuffled_i8",
                        arm.name,
                        (
                            "arch.refinement_memory_freeze_updates_at_eval=true",
                            "arch.refinement_memory_suppress_support_prefix=true",
                            "arch.refinement_memory_shuffle_code_at_eval=true",
                            "arch.halt_max_steps=8",
                            "arch.diffusion_num_inference_steps=8",
                        ),
                        "frozen shuffled c0 over eight inference steps",
                    ),
                    Evaluation(
                        "m0_carrier_energy_recovery_s020_i8",
                        arm.name,
                        (
                            "arch.refinement_memory_update_mode=carrier_grounded",
                            "arch.refinement_memory_suppress_support_prefix=true",
                            "arch.refinement_memory_shuffle_code_at_eval=true",
                            "arch.refinement_memory_grounded_step_scale=0.2",
                            "arch.halt_max_steps=8",
                            "arch.diffusion_num_inference_steps=8",
                        ),
                        "scale-0.2 carrier repair over eight inference steps",
                    ),
                    Evaluation(
                        "m0_carrier_c0_one_support_i8",
                        arm.name,
                        (
                            "arch.refinement_memory_freeze_updates_at_eval=true",
                            "arch.refinement_memory_suppress_support_prefix=true",
                            "arch.refinement_memory_c0_support_limit_at_eval=1",
                            "arch.halt_max_steps=8",
                            "arch.diffusion_num_inference_steps=8",
                        ),
                        (
                            "c0 compiled from one support with refinement frozen "
                            "over eight inference steps"
                        ),
                    ),
                    Evaluation(
                        "m0_carrier_energy_one_to_full_i8",
                        arm.name,
                        (
                            "arch.refinement_memory_update_mode=carrier_grounded",
                            "arch.refinement_memory_suppress_support_prefix=true",
                            "arch.refinement_memory_c0_support_limit_at_eval=1",
                            "arch.refinement_memory_grounded_step_scale=0.2",
                            "arch.halt_max_steps=8",
                            "arch.diffusion_num_inference_steps=8",
                        ),
                        (
                            "one-support c0 reconciled against the full support "
                            "carrier over eight inference steps"
                        ),
                    ),
                )
            )
    return specs


def _evaluation_complete(
    output_dir: Path,
    checkpoint: Path,
    step: int,
    spec: Evaluation,
) -> bool:
    metrics_path = output_dir / f"step_{step}" / "metrics.json"
    submission_path = (
        output_dir
        / f"step_{step}"
        / "evaluators"
        / "ARC"
        / "submission.json"
    )
    marker_path = output_dir / "evaluation_spec.json"
    if (
        not metrics_path.is_file()
        or not submission_path.is_file()
        or not marker_path.is_file()
    ):
        return False
    metrics = _load_json(metrics_path)
    recorded = Path(str(metrics.get("checkpoint", "")))
    if not recorded.is_absolute():
        recorded = (ROOT / recorded).resolve()
    marker = _load_json(marker_path)
    return (
        recorded == checkpoint.resolve()
        and marker.get("source_arm") == spec.source_arm
        and marker.get("overrides") == list(spec.overrides)
        and int(marker.get("step", -1)) == step
    )


def _evaluate(
    args: argparse.Namespace,
    spec: Evaluation,
    checkpoint: Path,
    env: dict[str, str],
) -> None:
    output_dir = args.result_root / spec.name
    if _evaluation_complete(output_dir, checkpoint, args.steps, spec):
        print(f"[rma-screen] reuse evaluation={spec.name}", flush=True)
        return
    arm = ARMS[spec.source_arm]
    command = [
        sys.executable,
        str(ROOT / "evaluate_checkpoint.py"),
        "--config-path",
        str(CONFIG_DIR),
        "--config-name",
        args.config_name,
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(output_dir),
        "--step",
        str(args.steps),
        f"arch={arm.arch}",
        f"global_batch_size={args.eval_batch_size}",
        f"data_paths=[{args.eval_data.as_posix()}]",
        f"data_paths_test=[{args.eval_data.as_posix()}]",
        f"seed={args.seed}",
        f"eval_seed={args.seed + 10_000}",
        f"arch.halt_max_steps={args.eval_inference_steps}",
        f"arch.diffusion_num_inference_steps={args.eval_inference_steps}",
        *spec.overrides,
    ]
    print(
        f"[rma-screen] evaluate={spec.name} "
        f"inference_steps={args.eval_inference_steps}",
        flush=True,
    )
    _run_logged(
        command,
        log_path=output_dir / "eval.log",
        env=env,
    )
    _write_json(
        output_dir / "evaluation_spec.json",
        {
            "source_arm": spec.source_arm,
            "overrides": list(spec.overrides),
            "step": args.steps,
            "checkpoint": str(checkpoint.resolve()),
        },
    )
    if not _evaluation_complete(
        output_dir,
        checkpoint,
        args.steps,
        spec,
    ):
        raise RuntimeError(f"evaluation did not complete: {spec.name}")


def _cohort(task_id: str) -> str:
    for name in ("id", "ood_pair", "ood_triple"):
        if task_id.startswith(f"rma_{name}::"):
            return name
    raise ValueError(f"unrecognized task cohort: {task_id}")


def _task_exact_scores(
    submission: dict[str, Any],
    puzzles: dict[str, Any],
) -> dict[str, float]:
    if set(submission) != set(puzzles):
        missing = sorted(set(puzzles) - set(submission))
        extra = sorted(set(submission) - set(puzzles))
        raise ValueError(
            f"submission task mismatch missing={missing[:3]} extra={extra[:3]}"
        )
    scores: dict[str, float] = {}
    for task_id, puzzle in puzzles.items():
        predictions = submission[task_id]
        if len(predictions) != len(puzzle["test"]):
            raise ValueError(f"query count mismatch for {task_id}")
        correct = []
        for prediction, target in zip(predictions, puzzle["test"]):
            correct.append(
                np.array_equal(
                    np.asarray(prediction["attempt_1"]),
                    np.asarray(target["output"]),
                )
            )
        scores[task_id] = float(np.mean(correct))
    return scores


def _task_prediction_diagnostics(
    submission: dict[str, Any],
    puzzles: dict[str, Any],
) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    for task_id, puzzle in puzzles.items():
        prediction = np.asarray(
            submission[task_id][0]["attempt_1"],
            dtype=np.int16,
        )
        target = np.asarray(
            puzzle["test"][0]["output"],
            dtype=np.int16,
        )
        aligned = np.full(target.shape, -1, dtype=np.int16)
        if prediction.ndim == 2:
            height = min(prediction.shape[0], target.shape[0])
            width = min(prediction.shape[1], target.shape[1])
            aligned[:height, :width] = prediction[:height, :width]
        correct = aligned == target
        foreground = target != 0
        background = ~foreground
        rows[task_id] = {
            "shape_accuracy": float(prediction.shape == target.shape),
            "target_cell_accuracy": float(correct.mean()),
            "foreground_color_accuracy": float(correct[foreground].mean()),
            "background_accuracy": float(correct[background].mean()),
            "prediction_foreground_fraction": float(
                np.count_nonzero(prediction) / prediction.size
                if prediction.size
                else 0.0
            ),
        }
    return rows


def _prediction_diagnostics(
    submission: dict[str, Any],
    puzzles: dict[str, Any],
) -> dict[str, Any]:
    task_rows = _task_prediction_diagnostics(submission, puzzles)

    def aggregate(selected: Sequence[dict[str, float]]) -> dict[str, float]:
        metric_names = (
            "shape_accuracy",
            "target_cell_accuracy",
            "foreground_color_accuracy",
            "background_accuracy",
            "prediction_foreground_fraction",
        )
        return {
            name: float(np.mean([float(row[name]) for row in selected]))
            for name in metric_names
        }

    return {
        "all": aggregate(list(task_rows.values())),
        "by_cohort": {
            cohort: aggregate(
                [
                    task_rows[task_id]
                    for task_id in puzzles
                    if _cohort(task_id) == cohort
                ]
            )
            for cohort in ("id", "ood_pair", "ood_triple")
        },
    }


def _code_roll_counterfactual_puzzles(
    puzzles: dict[str, Any],
    task_rules: dict[str, Sequence[str]],
    *,
    batch_size: int,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Apply each rolled-in memory's rule to the receiving query input.

    ``refinement_memory_shuffle_code_at_eval`` rolls codes by one row within
    every evaluation batch.  Test iteration is sequential, so row zero gets
    the final code in its batch and every other row gets its predecessor's.
    """
    if batch_size <= 0:
        raise ValueError("counterfactual batch_size must be positive")
    task_ids = list(puzzles)
    missing_rules = [task_id for task_id in task_ids if task_id not in task_rules]
    if missing_rules:
        raise ValueError(
            f"counterfactual task rules missing for {missing_rules[:3]}"
        )
    counterfactual: dict[str, Any] = {}
    source_tasks: dict[str, str] = {}
    for start in range(0, len(task_ids), batch_size):
        receiving = task_ids[start : start + batch_size]
        source = receiving[-1:] + receiving[:-1]
        for task_id, source_task_id in zip(receiving, source):
            tests = puzzles[task_id]["test"]
            if len(tests) != 1:
                raise ValueError(
                    "counterfactual rule transfer requires one query per task"
                )
            query = tests[0]
            output = apply_rule(
                np.asarray(query["input"], dtype=np.uint8),
                task_rules[source_task_id],
            )
            counterfactual[task_id] = {
                "test": [
                    {
                        "input": query["input"],
                        "output": output.tolist(),
                    }
                ]
            }
            source_tasks[task_id] = source_task_id
    return counterfactual, source_tasks


def _counterfactual_rule_transfer_summary(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    puzzles: dict[str, Any],
    submissions: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    correct_name = "m0_carrier_c0_only_i8"
    swapped_name = "m0_carrier_c0_shuffled_i8"
    repaired_name = "m0_carrier_energy_recovery_s020_i8"
    required = (correct_name, swapped_name, repaired_name)
    if not all(name in submissions for name in required):
        return None
    counterfactual, source_tasks = _code_roll_counterfactual_puzzles(
        puzzles,
        manifest["task_rules"],
        batch_size=args.eval_batch_size,
    )
    discriminative = [
        task_id
        for task_id in puzzles
        if not np.array_equal(
            np.asarray(puzzles[task_id]["test"][0]["output"]),
            np.asarray(counterfactual[task_id]["test"][0]["output"]),
        )
    ]
    cohorts: dict[str, list[str]] = {
        "all": list(puzzles),
        **{
            cohort: [
                task_id
                for task_id in puzzles
                if _cohort(task_id) == cohort
            ]
            for cohort in ("id", "ood_pair", "ood_triple")
        },
        "discriminative_all": discriminative,
        **{
            f"discriminative_{cohort}": [
                task_id
                for task_id in discriminative
                if _cohort(task_id) == cohort
            ]
            for cohort in ("id", "ood_pair", "ood_triple")
        },
    }
    task_rows = {
        name: _task_prediction_diagnostics(
            submissions[name],
            counterfactual,
        )
        for name in required
    }
    evaluations = {
        name: {
            "counterfactual_exact_accuracy": float(
                np.mean(
                    list(
                        _task_exact_scores(
                            submissions[name], counterfactual
                        ).values()
                    )
                )
            ),
            "counterfactual_prediction_diagnostics": (
                _prediction_diagnostics(
                    submissions[name],
                    counterfactual,
                )
            ),
        }
        for name in required
    }
    comparisons: dict[str, Any] = {}
    for pair_index, (candidate, control) in enumerate(
        (
            (swapped_name, correct_name),
            (swapped_name, repaired_name),
        )
    ):
        comparison: dict[str, Any] = {}
        for metric_index, metric_name in enumerate(
            ("target_cell_accuracy", "foreground_color_accuracy")
        ):
            candidate_metric = {
                task_id: values[metric_name]
                for task_id, values in task_rows[candidate].items()
            }
            control_metric = {
                task_id: values[metric_name]
                for task_id, values in task_rows[control].items()
            }
            comparison[metric_name] = {
                cohort: _paired_bootstrap(
                    candidate_metric,
                    control_metric,
                    task_ids,
                    samples=args.bootstrap_samples,
                    seed=(
                        args.seed
                        + 9_000_019
                        + 100_003 * pair_index
                        + 10_007 * metric_index
                        + 1_009 * cohort_index
                    ),
                )
                for cohort_index, (cohort, task_ids) in enumerate(
                    cohorts.items()
                )
            }
        comparisons[f"{candidate}_minus_{control}"] = comparison

    transfer = comparisons[
        f"{swapped_name}_minus_{correct_name}"
    ]
    reversal = comparisons[
        f"{swapped_name}_minus_{repaired_name}"
    ]

    def _passes(comparison: dict[str, Any]) -> bool:
        return all(
            comparison[metric_name][f"discriminative_{cohort}"]["delta"]
            >= minimum
            and comparison[metric_name][f"discriminative_{cohort}"][
                "probability_delta_gt_zero"
            ]
            >= 0.95
            for cohort in ("ood_pair", "ood_triple")
            for metric_name, minimum in (
                ("target_cell_accuracy", 0.05),
                ("foreground_color_accuracy", 0.10),
            )
        )

    return {
        "intervention": (
            "codes rolled by one within each sequential evaluation batch; "
            "targets apply the source-code task rule to the receiving query"
        ),
        "batch_size": args.eval_batch_size,
        "roll_shift": 1,
        "task_count": len(puzzles),
        "discriminative_task_count": len(discriminative),
        "discriminative_by_cohort": {
            cohort: len(cohorts[f"discriminative_{cohort}"])
            for cohort in ("id", "ood_pair", "ood_triple")
        },
        "source_task_preview": dict(list(source_tasks.items())[:3]),
        "evaluations": evaluations,
        "paired_continuous_comparisons": comparisons,
        "gates": {
            "swapped_code_transfers_source_rule": _passes(transfer),
            "grounded_repair_reverses_source_rule_transfer": _passes(
                reversal
            ),
        },
    }


def _paired_bootstrap(
    candidate: dict[str, float],
    control: dict[str, float],
    task_ids: Sequence[str],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    ordered = list(task_ids)
    if not ordered:
        raise ValueError("paired bootstrap received no tasks")
    if any(task_id not in candidate or task_id not in control for task_id in ordered):
        raise ValueError("paired bootstrap task sets do not align")
    deltas = np.asarray(
        [candidate[task_id] - control[task_id] for task_id in ordered],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(samples, dtype=np.float64)
    chunk = 1_000
    for start in range(0, samples, chunk):
        stop = min(start + chunk, samples)
        indices = rng.integers(
            0,
            len(deltas),
            size=(stop - start, len(deltas)),
        )
        bootstrap_means[start:stop] = deltas[indices].mean(axis=1)
    return {
        "tasks": len(ordered),
        "candidate_accuracy": float(
            np.mean([candidate[task_id] for task_id in ordered])
        ),
        "control_accuracy": float(
            np.mean([control[task_id] for task_id in ordered])
        ),
        "delta": float(deltas.mean()),
        "wins": int((deltas > 0).sum()),
        "ties": int((deltas == 0).sum()),
        "losses": int((deltas < 0).sum()),
        "bootstrap_samples": samples,
        "probability_delta_gt_zero": float((bootstrap_means > 0).mean()),
        "bootstrap_95_interval": [
            float(np.quantile(bootstrap_means, 0.025)),
            float(np.quantile(bootstrap_means, 0.975)),
        ],
    }


def _training_row(
    args: argparse.Namespace,
    arm: Arm,
    checkpoint: Path,
) -> dict[str, Any]:
    report = _load_json(args.adapt_root / arm.name / "finetune_report.json")
    timing = report["timing_window"]
    row = {
        "checkpoint": str(checkpoint.resolve()),
        "joint_steps": args.steps,
        "joint_seconds": report["runtime_seconds"][
            "training_loop_including_interval_saves"
        ],
        "measured_steps_per_second": timing["steps_per_second"],
        "cuda_step_median_ms": timing.get("cuda_step_median_ms"),
        "cuda_step_p90_ms": timing.get("cuda_step_p90_ms"),
        "peak_allocated_gib": report["memory"].get(
            "cuda_peak_allocated_gib"
        ),
        "trainable_parameters": report["adaptation"][
            "trainable_parameter_count"
        ],
        "last_train_metrics": report["adaptation"].get(
            "last_train_metrics", {}
        ),
    }
    warmup_report = (
        args.adapt_root / "_memory_warmup" / arm.name / "finetune_report.json"
    )
    if warmup_report.is_file():
        warmup = _load_json(warmup_report)
        row["memory_warmup"] = {
            "steps": args.memory_warmup_steps,
            "seconds": warmup["runtime_seconds"][
                "training_loop_including_interval_saves"
            ],
            "trainable_parameters": warmup["adaptation"][
                "trainable_parameter_count"
            ],
            "parameter_filters": warmup["adaptation"].get(
                "trainable_parameter_substrings"
            ),
        }
    else:
        row["memory_warmup"] = None
    return row


def _evaluation_row(
    args: argparse.Namespace,
    spec: Evaluation,
    scores: dict[str, float],
) -> dict[str, Any]:
    directory = args.result_root / spec.name / f"step_{args.steps}"
    report = _load_json(directory / "metrics.json")
    submission = _load_json(
        directory / "evaluators" / "ARC" / "submission.json"
    )
    puzzles = _load_json(args.eval_data / "test_puzzles.json")
    metrics = report["metrics"]
    exact_by_cohort = {
        cohort: float(
            np.mean(
                [
                    score
                    for task_id, score in scores.items()
                    if _cohort(task_id) == cohort
                ]
            )
        )
        for cohort in ("id", "ood_pair", "ood_triple")
    }
    return {
        "description": spec.description,
        "exact_accuracy": float(np.mean(list(scores.values()))),
        "exact_by_cohort": exact_by_cohort,
        "cell_accuracy": float(metrics["all"]["accuracy"]),
        "lm_loss": float(metrics["all"]["lm_loss"]),
        "mechanism_metrics": {
            name: float(value)
            for name, value in metrics["all"].items()
            if name.startswith("refinement_memory_")
        },
        "prediction_diagnostics": _prediction_diagnostics(
            submission,
            puzzles,
        ),
        "evaluation_seconds": report["benchmark"]["evaluation_seconds"],
        "peak_allocated_gib": report["benchmark"].get(
            "cuda_peak_allocated_gib"
        ),
        "metrics_path": str((directory / "metrics.json").resolve()),
        "submission_path": str(
            (
                directory
                / "evaluators"
                / "ARC"
                / "submission.json"
            ).resolve()
        ),
    }


def _build_summary(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    source_info: dict[str, Any],
    selected_arms: Sequence[Arm],
    evaluation_specs: Sequence[Evaluation],
    checkpoints: dict[str, Path],
) -> dict[str, Any]:
    puzzles = _load_json(args.eval_data / "test_puzzles.json")
    task_scores: dict[str, dict[str, float]] = {}
    task_prediction_scores: dict[
        str,
        dict[str, dict[str, float]],
    ] = {}
    submissions: dict[str, dict[str, Any]] = {}
    evaluations: dict[str, Any] = {}
    for spec in evaluation_specs:
        directory = args.result_root / spec.name / f"step_{args.steps}"
        submission_path = (
            directory / "evaluators" / "ARC" / "submission.json"
        )
        if not submission_path.is_file():
            continue
        submission = _load_json(submission_path)
        submissions[spec.name] = submission
        scores = _task_exact_scores(submission, puzzles)
        task_scores[spec.name] = scores
        task_prediction_scores[spec.name] = _task_prediction_diagnostics(
            submission,
            puzzles,
        )
        evaluations[spec.name] = _evaluation_row(args, spec, scores)

    comparisons: dict[str, Any] = {}
    continuous_comparisons: dict[str, Any] = {}
    pairs = (
        ("m1", "m0"),
        ("m1", "b0"),
        ("m1", "b1"),
        ("m0", "b0"),
        ("m1", "m1_freeze_updates"),
        ("m1", "m1_c0_only"),
        ("m1", "m1_code_shuffle"),
        ("m1_c0_only", "m1_c0_shuffled"),
        ("m1_carrier", "m0_carrier"),
        ("m1_carrier", "b0"),
        ("m0_carrier", "b0"),
        ("m0_carrier", "m0_carrier_c0_only"),
        ("m0_carrier", "m0_carrier_code_shuffle"),
        ("m0_carrier_c0_only", "m0_carrier_c0_shuffled"),
        ("m0_carrier_energy_refine", "m0_carrier_c0_only"),
        ("m0_carrier_energy_recovery", "m0_carrier_c0_shuffled"),
        ("m0_carrier_c0_only", "m0_carrier_energy_recovery"),
        (
            "m0_carrier_energy_recovery_s010",
            "m0_carrier_c0_shuffled",
        ),
        (
            "m0_carrier_energy_recovery_s020",
            "m0_carrier_c0_shuffled",
        ),
        (
            "m0_carrier_energy_recovery_s040",
            "m0_carrier_c0_shuffled",
        ),
        (
            "m0_carrier_c0_only",
            "m0_carrier_energy_recovery_s010",
        ),
        (
            "m0_carrier_c0_only",
            "m0_carrier_energy_recovery_s020",
        ),
        (
            "m0_carrier_c0_only",
            "m0_carrier_energy_recovery_s040",
        ),
        (
            "m0_carrier_energy_recovery_s020_i8",
            "m0_carrier_c0_shuffled_i8",
        ),
        (
            "m0_carrier_c0_only_i8",
            "m0_carrier_energy_recovery_s020_i8",
        ),
        (
            "m0_carrier_energy_one_to_full_i8",
            "m0_carrier_c0_one_support_i8",
        ),
        (
            "m0_carrier_c0_only_i8",
            "m0_carrier_energy_one_to_full_i8",
        ),
        (
            "m0_carrier_c0_only_i8",
            "m0_carrier_c0_one_support_i8",
        ),
        ("m1_carrier", "m1_carrier_freeze_updates"),
        ("m1_carrier", "m1_carrier_c0_only"),
        ("m1_carrier", "m1_carrier_code_shuffle"),
        ("m1_carrier_c0_only", "m1_carrier_c0_shuffled"),
        (
            "m1_carrier_shuffled_recovery",
            "m1_carrier_c0_shuffled",
        ),
        ("m2_grounded", "m0_carrier"),
        ("m2_grounded", "m1_carrier"),
        ("m2_grounded", "b0"),
        ("m2_grounded", "m2_grounded_freeze_updates"),
        ("m2_grounded", "m2_grounded_c0_only"),
        ("m2_grounded", "m2_grounded_code_shuffle"),
        ("m2_grounded_c0_only", "m2_grounded_c0_shuffled"),
        (
            "m2_grounded_shuffled_recovery",
            "m2_grounded_c0_shuffled",
        ),
        (
            "m2_grounded_c0_only",
            "m2_grounded_shuffled_recovery",
        ),
    )
    for comparison_index, (candidate, control) in enumerate(pairs):
        if candidate not in task_scores or control not in task_scores:
            continue
        comparison: dict[str, Any] = {}
        cohorts = {
            "all": list(puzzles),
            **{
                cohort: [
                    task_id
                    for task_id in puzzles
                    if _cohort(task_id) == cohort
                ]
                for cohort in ("id", "ood_pair", "ood_triple")
            },
        }
        for cohort_index, (cohort, task_ids) in enumerate(cohorts.items()):
            comparison[cohort] = _paired_bootstrap(
                task_scores[candidate],
                task_scores[control],
                task_ids,
                samples=args.bootstrap_samples,
                seed=(
                    args.seed
                    + 100_003 * comparison_index
                    + 1_009 * cohort_index
                ),
            )
        comparisons[f"{candidate}_minus_{control}"] = comparison
        continuous_comparison: dict[str, Any] = {}
        for metric_index, metric_name in enumerate(
            ("target_cell_accuracy", "foreground_color_accuracy")
        ):
            candidate_metric = {
                task_id: values[metric_name]
                for task_id, values in task_prediction_scores[candidate].items()
            }
            control_metric = {
                task_id: values[metric_name]
                for task_id, values in task_prediction_scores[control].items()
            }
            continuous_comparison[metric_name] = {
                cohort: _paired_bootstrap(
                    candidate_metric,
                    control_metric,
                    task_ids,
                    samples=args.bootstrap_samples,
                    seed=(
                        args.seed
                        + 1_000_003
                        + 100_003 * comparison_index
                        + 10_007 * metric_index
                        + 1_009 * cohort_index
                    ),
                )
                for cohort_index, (cohort, task_ids) in enumerate(
                    cohorts.items()
                )
            }
        continuous_comparisons[
            f"{candidate}_minus_{control}"
        ] = continuous_comparison

    counterfactual_rule_transfer = _counterfactual_rule_transfer_summary(
        args,
        manifest,
        puzzles,
        submissions,
    )

    promotion = {
        "m1_minus_m0_ood_pair_at_least_0.02": None,
        "m1_minus_m0_ood_triple_at_least_0.02": None,
        "m1_minus_m0_p_delta_gt_zero_at_least_0.95": None,
        "m1_beats_b1_ood_composition": None,
        "m1_c0_only_retains_80_percent_of_gain_over_b0": None,
    }
    m1_m0 = comparisons.get("m1_minus_m0")
    if m1_m0 is not None:
        promotion["m1_minus_m0_ood_pair_at_least_0.02"] = (
            m1_m0["ood_pair"]["delta"] >= 0.02
        )
        promotion["m1_minus_m0_ood_triple_at_least_0.02"] = (
            m1_m0["ood_triple"]["delta"] >= 0.02
        )
        promotion["m1_minus_m0_p_delta_gt_zero_at_least_0.95"] = (
            m1_m0["all"]["probability_delta_gt_zero"] >= 0.95
        )
    m1_b1 = comparisons.get("m1_minus_b1")
    if m1_b1 is not None:
        promotion["m1_beats_b1_ood_composition"] = (
            np.mean(
                [
                    m1_b1["ood_pair"]["delta"],
                    m1_b1["ood_triple"]["delta"],
                ]
            )
            > 0
        )
    if all(name in evaluations for name in ("m1", "m1_c0_only", "b0")):
        m1_ood = np.mean(
            [
                evaluations["m1"]["exact_by_cohort"]["ood_pair"],
                evaluations["m1"]["exact_by_cohort"]["ood_triple"],
            ]
        )
        c0_ood = np.mean(
            [
                evaluations["m1_c0_only"]["exact_by_cohort"]["ood_pair"],
                evaluations["m1_c0_only"]["exact_by_cohort"]["ood_triple"],
            ]
        )
        b0_ood = np.mean(
            [
                evaluations["b0"]["exact_by_cohort"]["ood_pair"],
                evaluations["b0"]["exact_by_cohort"]["ood_triple"],
            ]
        )
        full_gain = m1_ood - b0_ood
        retained = (
            (c0_ood - b0_ood) / full_gain
            if full_gain > 0
            else None
        )
        promotion["m1_c0_only_gain_retention_ratio"] = retained
        promotion[
            "m1_c0_only_retains_80_percent_of_gain_over_b0"
        ] = retained is not None and retained >= 0.8

    carrier_gates: dict[str, Any] = {
        "m0_c0_only_retains_80_percent_of_foreground_gain_over_b0": None,
        "m0_c0_beats_shuffled_c0_on_ood_foreground": None,
        "m0_c0_vs_shuffled_min_ood_probability_at_least_0.95": None,
        "c0_only_retains_80_percent_of_foreground_gain_over_b0": None,
        "full_beats_frozen_by_0.01_foreground_on_both_ood_cohorts": None,
        "full_vs_frozen_min_ood_probability_at_least_0.95": None,
        "c0_beats_shuffled_c0_on_ood_foreground": None,
        "c0_vs_shuffled_min_ood_probability_at_least_0.95": None,
        "full_exact_accuracy_is_nonzero": None,
        "m2_support_energy_decreases": None,
        "m2_full_beats_frozen_by_0.01_foreground_on_both_ood_cohorts": None,
        "m2_full_vs_frozen_min_ood_probability_at_least_0.95": None,
        "m2_shuffled_recovery_beats_frozen_by_0.01_on_both_ood_cohorts": None,
        "m2_shuffled_recovery_min_ood_probability_at_least_0.95": None,
        "m2_shuffled_recovery_retains_80_percent_of_correct_c0": None,
        "carrier_energy_recovery_beats_frozen_by_0.01_on_both_ood_cohorts": None,
        "carrier_energy_recovery_min_ood_probability_at_least_0.95": None,
        "carrier_energy_recovery_retains_80_percent_of_correct_c0": None,
        "carrier_energy_i8_recovery_beats_frozen_by_0.01_on_both_ood_cohorts": None,
        "carrier_energy_i8_recovery_min_ood_probability_at_least_0.95": None,
        "carrier_energy_i8_recovery_retains_80_percent_of_correct_c0": None,
        "one_support_c0_is_degraded_on_both_ood_cohorts": None,
        "carrier_energy_one_to_full_i8_beats_one_support_by_0.01_on_both_ood_cohorts": None,
        "carrier_energy_one_to_full_i8_min_ood_probability_at_least_0.95": None,
        "carrier_energy_one_to_full_i8_retains_80_percent_of_full_c0": None,
    }

    def _ood_metric(evaluation_name: str, metric_name: str) -> float:
        by_cohort = evaluations[evaluation_name][
            "prediction_diagnostics"
        ]["by_cohort"]
        return float(
            np.mean(
                [
                    by_cohort["ood_pair"][metric_name],
                    by_cohort["ood_triple"][metric_name],
                ]
            )
        )

    carrier_names = (
        "m1_carrier",
        "m1_carrier_c0_only",
        "m1_carrier_c0_shuffled",
        "b0",
    )
    if all(name in evaluations for name in carrier_names):
        full_fg = _ood_metric(
            "m1_carrier",
            "foreground_color_accuracy",
        )
        c0_fg = _ood_metric(
            "m1_carrier_c0_only",
            "foreground_color_accuracy",
        )
        b0_fg = _ood_metric("b0", "foreground_color_accuracy")
        full_gain = full_fg - b0_fg
        retention = (
            (c0_fg - b0_fg) / full_gain
            if full_gain > 0
            else None
        )
        carrier_gates["c0_foreground_gain_retention_ratio"] = retention
        carrier_gates[
            "c0_only_retains_80_percent_of_foreground_gain_over_b0"
        ] = retention is not None and retention >= 0.8
        carrier_gates["c0_minus_shuffled_c0_ood_foreground"] = (
            c0_fg
            - _ood_metric(
                "m1_carrier_c0_shuffled",
                "foreground_color_accuracy",
            )
        )
        carrier_gates["c0_beats_shuffled_c0_on_ood_foreground"] = (
            carrier_gates["c0_minus_shuffled_c0_ood_foreground"] > 0
        )

    static_carrier_names = (
        "m0_carrier",
        "m0_carrier_c0_only",
        "m0_carrier_c0_shuffled",
        "b0",
    )
    if all(name in evaluations for name in static_carrier_names):
        m0_full_fg = _ood_metric(
            "m0_carrier",
            "foreground_color_accuracy",
        )
        m0_c0_fg = _ood_metric(
            "m0_carrier_c0_only",
            "foreground_color_accuracy",
        )
        b0_fg = _ood_metric("b0", "foreground_color_accuracy")
        m0_full_gain = m0_full_fg - b0_fg
        m0_retention = (
            (m0_c0_fg - b0_fg) / m0_full_gain
            if m0_full_gain > 0
            else None
        )
        carrier_gates["m0_c0_foreground_gain_retention_ratio"] = (
            m0_retention
        )
        carrier_gates[
            "m0_c0_only_retains_80_percent_of_foreground_gain_over_b0"
        ] = m0_retention is not None and m0_retention >= 0.8
        carrier_gates["m0_c0_minus_shuffled_c0_ood_foreground"] = (
            m0_c0_fg
            - _ood_metric(
                "m0_carrier_c0_shuffled",
                "foreground_color_accuracy",
            )
        )
        carrier_gates[
            "m0_c0_beats_shuffled_c0_on_ood_foreground"
        ] = (
            carrier_gates[
                "m0_c0_minus_shuffled_c0_ood_foreground"
            ]
            > 0
        )

    full_frozen = continuous_comparisons.get(
        "m1_carrier_minus_m1_carrier_freeze_updates",
        {},
    ).get("foreground_color_accuracy")
    if full_frozen is not None:
        ood_rows = [full_frozen["ood_pair"], full_frozen["ood_triple"]]
        carrier_gates["full_vs_frozen_min_ood_foreground_delta"] = min(
            row["delta"] for row in ood_rows
        )
        carrier_gates[
            "full_beats_frozen_by_0.01_foreground_on_both_ood_cohorts"
        ] = all(row["delta"] >= 0.01 for row in ood_rows)
        carrier_gates["full_vs_frozen_min_ood_probability"] = min(
            row["probability_delta_gt_zero"] for row in ood_rows
        )
        carrier_gates[
            "full_vs_frozen_min_ood_probability_at_least_0.95"
        ] = all(
            row["probability_delta_gt_zero"] >= 0.95
            for row in ood_rows
        )

    m2_full_frozen = continuous_comparisons.get(
        "m2_grounded_minus_m2_grounded_freeze_updates",
        {},
    ).get("foreground_color_accuracy")
    if m2_full_frozen is not None:
        ood_rows = [
            m2_full_frozen["ood_pair"],
            m2_full_frozen["ood_triple"],
        ]
        carrier_gates["m2_full_vs_frozen_min_ood_foreground_delta"] = min(
            row["delta"] for row in ood_rows
        )
        carrier_gates[
            "m2_full_beats_frozen_by_0.01_foreground_on_both_ood_cohorts"
        ] = all(row["delta"] >= 0.01 for row in ood_rows)
        carrier_gates["m2_full_vs_frozen_min_ood_probability"] = min(
            row["probability_delta_gt_zero"] for row in ood_rows
        )
        carrier_gates[
            "m2_full_vs_frozen_min_ood_probability_at_least_0.95"
        ] = all(
            row["probability_delta_gt_zero"] >= 0.95
            for row in ood_rows
        )
    m2_recovery = continuous_comparisons.get(
        "m2_grounded_shuffled_recovery_minus_m2_grounded_c0_shuffled",
        {},
    ).get("foreground_color_accuracy")
    if m2_recovery is not None:
        ood_rows = [m2_recovery["ood_pair"], m2_recovery["ood_triple"]]
        carrier_gates["m2_shuffled_recovery_min_ood_foreground_delta"] = min(
            row["delta"] for row in ood_rows
        )
        carrier_gates[
            "m2_shuffled_recovery_beats_frozen_by_0.01_on_both_ood_cohorts"
        ] = all(row["delta"] >= 0.01 for row in ood_rows)
        carrier_gates["m2_shuffled_recovery_min_ood_probability"] = min(
            row["probability_delta_gt_zero"] for row in ood_rows
        )
        carrier_gates[
            "m2_shuffled_recovery_min_ood_probability_at_least_0.95"
        ] = all(
            row["probability_delta_gt_zero"] >= 0.95
            for row in ood_rows
        )
    if all(
        name in evaluations
        for name in (
            "m2_grounded_c0_only",
            "m2_grounded_c0_shuffled",
            "m2_grounded_shuffled_recovery",
        )
    ):
        correct = _ood_metric(
            "m2_grounded_c0_only",
            "foreground_color_accuracy",
        )
        corrupted = _ood_metric(
            "m2_grounded_c0_shuffled",
            "foreground_color_accuracy",
        )
        recovered = _ood_metric(
            "m2_grounded_shuffled_recovery",
            "foreground_color_accuracy",
        )
        available_recovery = correct - corrupted
        recovery_ratio = (
            (recovered - corrupted) / available_recovery
            if available_recovery > 0
            else None
        )
        carrier_gates["m2_shuffled_recovery_ratio"] = recovery_ratio
        carrier_gates[
            "m2_shuffled_recovery_retains_80_percent_of_correct_c0"
        ] = recovery_ratio is not None and recovery_ratio >= 0.8
    if "m2_grounded" in evaluations:
        mechanism = evaluations["m2_grounded"].get(
            "mechanism_metrics",
            {},
        )
        energy_improvement = mechanism.get(
            "refinement_memory_grounded_support_improvement"
        )
        accepted_fraction = mechanism.get(
            "refinement_memory_grounded_accepted_fraction"
        )
        carrier_gates["m2_support_energy_improvement"] = energy_improvement
        carrier_gates["m2_grounded_accepted_fraction"] = accepted_fraction
        carrier_gates["m2_support_energy_decreases"] = bool(
            energy_improvement is not None
            and energy_improvement > 0
            and accepted_fraction is not None
            and accepted_fraction > 0
        )

    c0_shuffle = continuous_comparisons.get(
        "m1_carrier_c0_only_minus_m1_carrier_c0_shuffled",
        {},
    ).get("foreground_color_accuracy")
    if c0_shuffle is not None:
        ood_rows = [c0_shuffle["ood_pair"], c0_shuffle["ood_triple"]]
        carrier_gates["c0_vs_shuffled_min_ood_probability"] = min(
            row["probability_delta_gt_zero"] for row in ood_rows
        )
        carrier_gates[
            "c0_vs_shuffled_min_ood_probability_at_least_0.95"
        ] = all(
            row["probability_delta_gt_zero"] >= 0.95
            for row in ood_rows
        )
    m0_c0_shuffle = continuous_comparisons.get(
        "m0_carrier_c0_only_minus_m0_carrier_c0_shuffled",
        {},
    ).get("foreground_color_accuracy")
    if m0_c0_shuffle is not None:
        ood_rows = [
            m0_c0_shuffle["ood_pair"],
            m0_c0_shuffle["ood_triple"],
        ]
        carrier_gates["m0_c0_vs_shuffled_min_ood_probability"] = min(
            row["probability_delta_gt_zero"] for row in ood_rows
        )
        carrier_gates[
            "m0_c0_vs_shuffled_min_ood_probability_at_least_0.95"
        ] = all(
            row["probability_delta_gt_zero"] >= 0.95
            for row in ood_rows
        )
    carrier_energy_recovery = continuous_comparisons.get(
        "m0_carrier_energy_recovery_minus_m0_carrier_c0_shuffled",
        {},
    ).get("foreground_color_accuracy")
    if carrier_energy_recovery is not None:
        ood_rows = [
            carrier_energy_recovery["ood_pair"],
            carrier_energy_recovery["ood_triple"],
        ]
        carrier_gates[
            "carrier_energy_recovery_min_ood_foreground_delta"
        ] = min(row["delta"] for row in ood_rows)
        carrier_gates[
            "carrier_energy_recovery_beats_frozen_by_0.01_on_both_ood_cohorts"
        ] = all(row["delta"] >= 0.01 for row in ood_rows)
        carrier_gates["carrier_energy_recovery_min_ood_probability"] = min(
            row["probability_delta_gt_zero"] for row in ood_rows
        )
        carrier_gates[
            "carrier_energy_recovery_min_ood_probability_at_least_0.95"
        ] = all(
            row["probability_delta_gt_zero"] >= 0.95
            for row in ood_rows
        )
    if all(
        name in evaluations
        for name in (
            "m0_carrier_c0_only",
            "m0_carrier_c0_shuffled",
            "m0_carrier_energy_recovery",
        )
    ):
        correct = _ood_metric(
            "m0_carrier_c0_only",
            "foreground_color_accuracy",
        )
        corrupted = _ood_metric(
            "m0_carrier_c0_shuffled",
            "foreground_color_accuracy",
        )
        recovered = _ood_metric(
            "m0_carrier_energy_recovery",
            "foreground_color_accuracy",
        )
        available_recovery = correct - corrupted
        recovery_ratio = (
            (recovered - corrupted) / available_recovery
            if available_recovery > 0
            else None
        )
        carrier_gates["carrier_energy_recovery_ratio"] = recovery_ratio
        carrier_gates[
            "carrier_energy_recovery_retains_80_percent_of_correct_c0"
        ] = recovery_ratio is not None and recovery_ratio >= 0.8
    carrier_energy_i8 = continuous_comparisons.get(
        "m0_carrier_energy_recovery_s020_i8_minus_m0_carrier_c0_shuffled_i8",
        {},
    ).get("foreground_color_accuracy")
    if carrier_energy_i8 is not None:
        ood_rows = [
            carrier_energy_i8["ood_pair"],
            carrier_energy_i8["ood_triple"],
        ]
        carrier_gates[
            "carrier_energy_i8_recovery_min_ood_foreground_delta"
        ] = min(row["delta"] for row in ood_rows)
        carrier_gates[
            "carrier_energy_i8_recovery_beats_frozen_by_0.01_on_both_ood_cohorts"
        ] = all(row["delta"] >= 0.01 for row in ood_rows)
        carrier_gates[
            "carrier_energy_i8_recovery_min_ood_probability"
        ] = min(row["probability_delta_gt_zero"] for row in ood_rows)
        carrier_gates[
            "carrier_energy_i8_recovery_min_ood_probability_at_least_0.95"
        ] = all(
            row["probability_delta_gt_zero"] >= 0.95
            for row in ood_rows
        )
    if all(
        name in evaluations
        for name in (
            "m0_carrier_c0_only_i8",
            "m0_carrier_c0_shuffled_i8",
            "m0_carrier_energy_recovery_s020_i8",
        )
    ):
        correct = _ood_metric(
            "m0_carrier_c0_only_i8",
            "foreground_color_accuracy",
        )
        corrupted = _ood_metric(
            "m0_carrier_c0_shuffled_i8",
            "foreground_color_accuracy",
        )
        recovered = _ood_metric(
            "m0_carrier_energy_recovery_s020_i8",
            "foreground_color_accuracy",
        )
        available_recovery = correct - corrupted
        recovery_ratio = (
            (recovered - corrupted) / available_recovery
            if available_recovery > 0
            else None
        )
        carrier_gates["carrier_energy_i8_recovery_ratio"] = recovery_ratio
        carrier_gates[
            "carrier_energy_i8_recovery_retains_80_percent_of_correct_c0"
        ] = recovery_ratio is not None and recovery_ratio >= 0.8
    one_to_full = continuous_comparisons.get(
        "m0_carrier_energy_one_to_full_i8_minus_m0_carrier_c0_one_support_i8",
        {},
    ).get("foreground_color_accuracy")
    full_minus_one = continuous_comparisons.get(
        "m0_carrier_c0_only_i8_minus_m0_carrier_c0_one_support_i8",
        {},
    ).get("foreground_color_accuracy")
    if one_to_full is not None:
        ood_rows = [one_to_full["ood_pair"], one_to_full["ood_triple"]]
        carrier_gates[
            "carrier_energy_one_to_full_i8_min_ood_foreground_delta"
        ] = min(row["delta"] for row in ood_rows)
        carrier_gates[
            "carrier_energy_one_to_full_i8_beats_one_support_by_0.01_on_both_ood_cohorts"
        ] = all(row["delta"] >= 0.01 for row in ood_rows)
        carrier_gates[
            "carrier_energy_one_to_full_i8_min_ood_probability"
        ] = min(row["probability_delta_gt_zero"] for row in ood_rows)
        carrier_gates[
            "carrier_energy_one_to_full_i8_min_ood_probability_at_least_0.95"
        ] = all(
            row["probability_delta_gt_zero"] >= 0.95
            for row in ood_rows
        )
    if full_minus_one is not None:
        ood_rows = [
            full_minus_one["ood_pair"],
            full_minus_one["ood_triple"],
        ]
        carrier_gates["one_support_c0_min_ood_degradation"] = min(
            row["delta"] for row in ood_rows
        )
        carrier_gates["one_support_c0_is_degraded_on_both_ood_cohorts"] = all(
            row["delta"] > 0 for row in ood_rows
        )
    if all(
        name in evaluations
        for name in (
            "m0_carrier_c0_only_i8",
            "m0_carrier_c0_one_support_i8",
            "m0_carrier_energy_one_to_full_i8",
        )
    ):
        correct = _ood_metric(
            "m0_carrier_c0_only_i8",
            "foreground_color_accuracy",
        )
        limited = _ood_metric(
            "m0_carrier_c0_one_support_i8",
            "foreground_color_accuracy",
        )
        recovered = _ood_metric(
            "m0_carrier_energy_one_to_full_i8",
            "foreground_color_accuracy",
        )
        available_completion = correct - limited
        completion_ratio = (
            (recovered - limited) / available_completion
            if available_completion > 0
            else None
        )
        carrier_gates[
            "carrier_energy_one_to_full_i8_completion_ratio"
        ] = completion_ratio
        carrier_gates[
            "carrier_energy_one_to_full_i8_retains_80_percent_of_full_c0"
        ] = completion_ratio is not None and completion_ratio >= 0.8
    if "m1_carrier" in evaluations:
        carrier_gates["full_exact_accuracy_is_nonzero"] = (
            evaluations["m1_carrier"]["exact_accuracy"] > 0
        )
    required_carrier_gates = (
        "c0_only_retains_80_percent_of_foreground_gain_over_b0",
        "full_beats_frozen_by_0.01_foreground_on_both_ood_cohorts",
        "full_vs_frozen_min_ood_probability_at_least_0.95",
        "c0_beats_shuffled_c0_on_ood_foreground",
        "c0_vs_shuffled_min_ood_probability_at_least_0.95",
        "full_exact_accuracy_is_nonzero",
    )
    carrier_gates["all_required_gates_pass"] = all(
        carrier_gates[name] is True for name in required_carrier_gates
    )
    carrier_gates["carrier_ready_for_grounded_updater"] = all(
        carrier_gates[name] is True
        for name in (
            "m0_c0_only_retains_80_percent_of_foreground_gain_over_b0",
            "m0_c0_beats_shuffled_c0_on_ood_foreground",
            "m0_c0_vs_shuffled_min_ood_probability_at_least_0.95",
        )
    )
    carrier_gates["learned_m1_updater_ready_to_scale"] = all(
        carrier_gates[name] is True
        for name in (
            "full_beats_frozen_by_0.01_foreground_on_both_ood_cohorts",
            "full_vs_frozen_min_ood_probability_at_least_0.95",
        )
    )
    carrier_gates["grounded_m2_updater_ready_to_scale"] = all(
        carrier_gates[name] is True
        for name in (
            "m2_support_energy_decreases",
            "m2_full_beats_frozen_by_0.01_foreground_on_both_ood_cohorts",
            "m2_full_vs_frozen_min_ood_probability_at_least_0.95",
        )
    )
    carrier_gates["grounded_m2_demonstrates_memory_repair"] = all(
        carrier_gates[name] is True
        for name in (
            "m2_support_energy_decreases",
            "m2_shuffled_recovery_beats_frozen_by_0.01_on_both_ood_cohorts",
            "m2_shuffled_recovery_min_ood_probability_at_least_0.95",
            "m2_shuffled_recovery_retains_80_percent_of_correct_c0",
        )
    )
    carrier_gates["carrier_energy_demonstrates_memory_repair"] = all(
        carrier_gates[name] is True
        for name in (
            "carrier_energy_recovery_beats_frozen_by_0.01_on_both_ood_cohorts",
            "carrier_energy_recovery_min_ood_probability_at_least_0.95",
            "carrier_energy_recovery_retains_80_percent_of_correct_c0",
        )
    )
    carrier_gates["carrier_energy_i8_demonstrates_memory_repair"] = all(
        carrier_gates[name] is True
        for name in (
            "carrier_energy_i8_recovery_beats_frozen_by_0.01_on_both_ood_cohorts",
            "carrier_energy_i8_recovery_min_ood_probability_at_least_0.95",
            "carrier_energy_i8_recovery_retains_80_percent_of_correct_c0",
        )
    )
    carrier_gates[
        "carrier_energy_one_to_full_i8_demonstrates_memory_completion"
    ] = all(
        carrier_gates[name] is True
        for name in (
            "one_support_c0_is_degraded_on_both_ood_cohorts",
            "carrier_energy_one_to_full_i8_beats_one_support_by_0.01_on_both_ood_cohorts",
            "carrier_energy_one_to_full_i8_min_ood_probability_at_least_0.95",
            "carrier_energy_one_to_full_i8_retains_80_percent_of_full_c0",
        )
    )
    if counterfactual_rule_transfer is not None:
        transfer_gates = counterfactual_rule_transfer["gates"]
        transfer_gates["bidirectional_causal_rule_control"] = all(
            (
                transfer_gates["swapped_code_transfers_source_rule"],
                transfer_gates[
                    "grounded_repair_reverses_source_rule_transfer"
                ],
                carrier_gates[
                    "carrier_energy_i8_demonstrates_memory_repair"
                ],
            )
        )

    return {
        "format_version": FORMAT_VERSION,
        "experiment": (
            "rma_drm_carrier_forcing_screen"
            if args.screen == "carrier"
            else "rma_drm_compositional_memory_screen"
        ),
        "scope": "bounded local single-seed screen; not promotion-scale evidence",
        "source": source_info,
        "dataset": {
            "root": str(args.data_root.resolve()),
            "seed": manifest["seed"],
            "episode_counts": manifest["episode_counts"],
            "train_pair_rule_count": len(manifest["train_pair_rules"]),
            "heldout_pair_rule_count": len(manifest["heldout_pair_rules"]),
            "triple_rule_count": manifest["triple_rule_count"],
            "foreground_fraction": manifest["foreground_fraction"],
            "palette_size": manifest["palette_size"],
        },
        "fixed": {
            "screen": args.screen,
            "seed": args.seed,
            "joint_steps": args.steps,
            "memory_warmup_steps": args.memory_warmup_steps,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "eval_inference_steps": args.eval_inference_steps,
            "ema_rate": args.ema_rate,
            "warmup_ema_rate": args.warmup_ema_rate,
            "bootstrap_samples": args.bootstrap_samples,
            "b1_note": (
                "C5 deliberately over-controls compute; compare measured CUDA "
                "step times as well as quality"
            ),
        },
        "arms": {
            arm.name: {
                "arch": arm.arch,
                "description": arm.description,
                **_training_row(args, arm, checkpoints[arm.name]),
            }
            for arm in selected_arms
            if arm.name in checkpoints
        },
        "evaluations": evaluations,
        "paired_comparisons": comparisons,
        "paired_continuous_comparisons": continuous_comparisons,
        "counterfactual_rule_transfer": counterfactual_rule_transfer,
        "promotion_gates": promotion,
        "carrier_gates": carrier_gates,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.adapt_root is None:
        suffix = "carrier_seed42" if args.screen == "carrier" else "pilot_seed42"
        args.adapt_root = (
            ROOT / "checkpoints" / f"rma_composition_binary_{suffix}"
        )
    if args.result_root is None:
        suffix = "carrier_seed42" if args.screen == "carrier" else "pilot_seed42"
        args.result_root = (
            ROOT / "results" / f"rma_composition_binary_{suffix}"
        )
    args.data_root = args.data_root.resolve()
    args.source_checkpoint = args.source_checkpoint.resolve()
    args.adapt_root = args.adapt_root.resolve()
    args.result_root = args.result_root.resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("the RMA composition screen requires a CUDA GPU")
    default_names = (
        CARRIER_ARM_NAMES
        if args.screen == "carrier"
        else BASELINE_ARM_NAMES
    )
    selected_names = args.only or list(default_names)
    selected_arms = [ARMS[name] for name in selected_names]
    if not selected_arms:
        raise ValueError("no experiment arms selected")

    manifest = _prepare_data(args)
    source_info = _validate_source_checkpoint(args.source_checkpoint)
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
    for arm in selected_arms:
        try:
            checkpoints[arm.name] = _train_arm(args, arm, env)
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            failures[f"train:{arm.name}"] = f"{type(exc).__name__}: {exc}"
            print(
                f"[rma-screen] FAILED train arm={arm.name}: "
                f"{failures[f'train:{arm.name}']}",
                flush=True,
            )

    specs = _evaluation_specs(
        [arm for arm in selected_arms if arm.name in checkpoints],
        skip_ablations=args.skip_ablations,
    )
    if not args.skip_eval:
        for spec in specs:
            try:
                _evaluate(
                    args,
                    spec,
                    checkpoints[spec.source_arm],
                    env,
                )
            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.CalledProcessError,
            ) as exc:
                failures[f"eval:{spec.name}"] = (
                    f"{type(exc).__name__}: {exc}"
                )
                print(
                    f"[rma-screen] FAILED eval={spec.name}: "
                    f"{failures[f'eval:{spec.name}']}",
                    flush=True,
                )

    summary: dict[str, Any]
    try:
        summary = _build_summary(
            args,
            manifest,
            source_info,
            selected_arms,
            specs if not args.skip_eval else (),
            checkpoints,
        )
    except (OSError, ValueError, KeyError) as exc:
        failures["summary"] = f"{type(exc).__name__}: {exc}"
        summary = {
            "format_version": FORMAT_VERSION,
            "experiment": (
                "rma_drm_carrier_forcing_screen"
                if args.screen == "carrier"
                else "rma_drm_compositional_memory_screen"
            ),
            "source": source_info,
            "dataset": manifest.get("episode_counts"),
        }
    summary["failures"] = failures
    summary_path = args.result_root / "summary.json"
    _write_json(summary_path, summary)
    print(f"[rma-screen] summary={summary_path}", flush=True)
    print(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
            default=_json_default,
        ),
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
