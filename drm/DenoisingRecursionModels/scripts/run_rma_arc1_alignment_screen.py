#!/usr/bin/env python3
"""Run the bounded ARC-1 correct-code versus wrong-code alignment gate.

Both arms start from the same validated M0 checkpoint and replay every noisy
query stream with a code compiled from another task.  The compute control gives
that matched replay zero margin weight; the aligned arm applies the bounded
hinge.  Only refinement-memory parameters and the final support projection are
trainable.  Evaluation uses the task-interleaved shortest-20 ARC-1 set and
strict c0-only correct, shuffled, no-read, and constant-code interventions.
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

import torch


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
ARCH = "drm_support_w256_c4_rma_static_carrier_alignment"
PROTOCOL_OVERRIDES = ("arch.num_heads=8",)
FORMAT_VERSION = 1

sys.path.insert(0, str(ROOT))

from scripts.run_rma_arc1_short_screen import (  # noqa: E402
    Evaluation,
    _candidate_set_comparison,
    _evaluate,
    _evaluation_row,
    _load_json,
    _paired_exact_comparison,
    _positive_int,
    _rate,
    _validate_data,
    _write_json,
)
from scripts.run_rma_composition_screen import (  # noqa: E402
    _run_logged,
    _validate_source_checkpoint,
)


@dataclass(frozen=True)
class AlignmentArm:
    name: str
    margin_weight: float
    description: str


ARMS = {
    "compute_control": AlignmentArm(
        "compute_control",
        0.0,
        "duplicated wrong-code stream with zero margin gradient",
    ),
    "aligned": AlignmentArm(
        "aligned",
        1.0,
        "correct-versus-wrong c0 query-loss margin",
    ),
}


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
        default=ROOT / "data" / "arc1_smallest20_aug32_interleaved",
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
        "--adapt-root",
        type=Path,
        default=ROOT / "checkpoints" / "rma_arc1_alignment_seed42",
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=ROOT / "results" / "rma_arc1_alignment_seed42",
    )
    parser.add_argument(
        "--config-name",
        default="cfg_rma_arc1_short_screen",
    )
    parser.add_argument("--steps", type=_positive_int, default=400)
    parser.add_argument("--adapt-epochs", type=_positive_int, default=10_000)
    parser.add_argument("--batch-size", type=_positive_int, default=16)
    parser.add_argument("--eval-batch-size", type=_positive_int, default=64)
    parser.add_argument("--log-every", type=_positive_int, default=25)
    parser.add_argument("--ema-rate", type=_rate, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=4_242)
    parser.add_argument(
        "--bootstrap-samples",
        type=_positive_int,
        default=20_000,
    )
    parser.add_argument(
        "--only",
        action="append",
        choices=tuple(ARMS),
        default=[],
        help="Run only one arm; repeat to select multiple arms.",
    )
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args(argv)


def _validate_memory_checkpoint(path: Path) -> dict[str, Any]:
    info = _validate_source_checkpoint(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["model_state_dict"]
    memory_keys = [
        key for key in state if "refinement_memory_atoms" in str(key)
    ]
    if not memory_keys:
        raise ValueError("alignment source checkpoint has no memory atoms")
    info["refinement_memory_tensors"] = len(memory_keys)
    return info


def _training_complete(
    output_dir: Path,
    *,
    steps: int,
    margin_weight: float,
) -> bool:
    checkpoint = output_dir / f"step_{steps}"
    report_path = output_dir / "finetune_report.json"
    if not checkpoint.is_file() or not report_path.is_file():
        return False
    report = _load_json(report_path)
    adaptation = report.get("adaptation", {})
    arch = adaptation.get("config", {}).get("arch", {})
    return bool(
        int(adaptation.get("optimizer_steps", -1)) == steps
        and int(arch.get("num_heads", -1)) == 8
        and arch.get(
            "refinement_memory_alignment_duplicate_wrong_stream"
        )
        is True
        and float(arch.get("refinement_memory_alignment_weight", -1.0))
        == margin_weight
        and float(arch.get("refinement_memory_support_prefix_dropout", -1.0))
        == 1.0
    )


def _train_arm(
    args: argparse.Namespace,
    arm: AlignmentArm,
    env: dict[str, str],
) -> Path:
    output_dir = args.adapt_root / arm.name
    checkpoint = output_dir / f"step_{args.steps}"
    if _training_complete(
        output_dir,
        steps=args.steps,
        margin_weight=arm.margin_weight,
    ):
        print(
            f"[rma-align] reuse training arm={arm.name} checkpoint={checkpoint}",
            flush=True,
        )
        return checkpoint
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"partial alignment stage exists; inspect or resume it: {output_dir}"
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
        str(args.source_checkpoint),
        "--data-path",
        str(args.train_data),
        "--output-dir",
        str(output_dir),
        "--adapt-epochs",
        str(args.adapt_epochs),
        "--max-steps",
        str(args.steps),
        "--log-every",
        str(args.log_every),
        "--checkpoint-every",
        str(args.steps + 1),
        "--ema-rate",
        str(args.ema_rate),
        "--timing-warmup-steps",
        str(min(5, args.steps - 1)),
        "--record-step-timings",
        "--trainable-parameter-substring",
        "refinement_memory_atoms",
        "--trainable-parameter-substring",
        "support_encoder.project.2",
        f"arch={ARCH}",
        *PROTOCOL_OVERRIDES,
        f"arch.refinement_memory_alignment_weight={arm.margin_weight}",
        f"global_batch_size={args.batch_size}",
        f"seed={args.seed}",
    ]
    print(
        f"[rma-align] train arm={arm.name} steps={args.steps} "
        f"margin_weight={arm.margin_weight}",
        flush=True,
    )
    _run_logged(
        command,
        log_path=args.result_root / arm.name / "train.log",
        env=env,
    )
    if not _training_complete(
        output_dir,
        steps=args.steps,
        margin_weight=arm.margin_weight,
    ):
        raise RuntimeError(f"training did not produce {checkpoint}")
    return checkpoint


def _evaluation_specs(
    args: argparse.Namespace,
    arms: Sequence[AlignmentArm],
    checkpoints: dict[str, Path],
) -> list[Evaluation]:
    specs: list[Evaluation] = []
    for arm in arms:
        base = PROTOCOL_OVERRIDES + (
            f"arch.refinement_memory_alignment_weight={arm.margin_weight}",
            "arch.refinement_memory_freeze_updates_at_eval=true",
            "arch.refinement_memory_suppress_support_prefix=true",
        )
        controls = (
            (
                "correct",
                (),
                "strict c0-only execution with the correct task code",
            ),
            (
                "shuffled",
                ("arch.refinement_memory_shuffle_code_at_eval=true",),
                "strict c0-only execution with a cross-task code",
            ),
            (
                "no_read",
                ("arch.refinement_memory_disable_read_at_eval=true",),
                "strict c0-only execution with atom reads disabled",
            ),
            (
                "constant",
                ("arch.refinement_memory_constant_code_at_eval=true",),
                "live atom path addressed by constant all-zero logits",
            ),
        )
        for suffix, overrides, description in controls:
            specs.append(
                Evaluation(
                    f"{arm.name}_{suffix}",
                    arm.name,
                    ARCH,
                    checkpoints[arm.name],
                    args.steps,
                    base + overrides,
                    description,
                )
            )
    return specs


def _training_row(
    args: argparse.Namespace,
    arm: AlignmentArm,
) -> dict[str, Any]:
    report = _load_json(args.adapt_root / arm.name / "finetune_report.json")
    adaptation = report["adaptation"]
    timing = report["timing_window"]
    last_metrics = adaptation.get("last_train_metrics", {})
    return {
        "description": arm.description,
        "margin_weight": arm.margin_weight,
        "optimizer_steps": args.steps,
        "checkpoint": str(
            (args.adapt_root / arm.name / f"step_{args.steps}").resolve()
        ),
        "trainable_parameters": adaptation["trainable_parameter_count"],
        "training_seconds": report["runtime_seconds"][
            "training_loop_including_interval_saves"
        ],
        "cuda_step_median_ms": timing.get("cuda_step_median_ms"),
        "cuda_step_p90_ms": timing.get("cuda_step_p90_ms"),
        "peak_allocated_gib": report["memory"].get(
            "cuda_peak_allocated_gib"
        ),
        "last_alignment_metrics": {
            name: value
            for name, value in last_metrics.items()
            if "refinement_memory_alignment_" in name
        },
        "last_train_metrics": last_metrics,
    }


def _diagnostics_path(
    args: argparse.Namespace,
    spec: Evaluation,
) -> Path:
    return (
        args.result_root
        / spec.name
        / f"step_{spec.step}"
        / "evaluators"
        / "ARC"
        / "candidate_diagnostics.json"
    )


def _build_summary(
    args: argparse.Namespace,
    source_info: dict[str, Any],
    train_info: dict[str, Any],
    eval_info: dict[str, Any],
    arms: Sequence[AlignmentArm],
    specs: Sequence[Evaluation],
) -> dict[str, Any]:
    evaluations = {spec.name: _evaluation_row(args, spec) for spec in specs}
    spec_by_name = {spec.name: spec for spec in specs}
    exact_pairs: list[tuple[str, str]] = []
    candidate_pairs: list[tuple[str, str]] = []
    for arm in arms:
        correct = f"{arm.name}_correct"
        for suffix in ("shuffled", "no_read", "constant"):
            pair = (correct, f"{arm.name}_{suffix}")
            exact_pairs.append(pair)
            candidate_pairs.append(pair)
    if {arm.name for arm in arms} == set(ARMS):
        exact_pairs.append(("aligned_correct", "compute_control_correct"))

    exact_comparisons = {
        f"{candidate}_minus_{control}": _paired_exact_comparison(
            evaluations[candidate],
            evaluations[control],
            samples=args.bootstrap_samples,
            seed=args.seed + 100_003 * pair_index,
        )
        for pair_index, (candidate, control) in enumerate(exact_pairs)
    }
    candidate_set_comparisons = {
        f"{candidate}_minus_{control}": _candidate_set_comparison(
            _load_json(_diagnostics_path(args, spec_by_name[candidate])),
            _load_json(_diagnostics_path(args, spec_by_name[control])),
        )
        for candidate, control in candidate_pairs
    }

    gates: dict[str, Any] = {}
    if "aligned_correct" in evaluations:
        correct = evaluations["aligned_correct"]
        shuffled = evaluations["aligned_shuffled"]
        exact = exact_comparisons[
            "aligned_correct_minus_aligned_shuffled"
        ]
        gates = {
            "aligned_eval_correct_loss_below_shuffled": (
                correct["lm_loss"] < shuffled["lm_loss"]
            ),
            "aligned_correct_pass32_above_shuffled": (
                correct["pass_at"]["32"] > shuffled["pass_at"]["32"]
            ),
            "aligned_adds_exact_without_losing": bool(
                exact["pass@32"]["delta"] > 0
                and exact["pass@32_unique_candidate"]
                and not exact["pass@32_unique_control"]
            ),
        }
        gates["promote_to_transfer_screen"] = all(gates.values())

    manifest_path = args.eval_data / "interleave_manifest.json"
    interleave_manifest = (
        _load_json(manifest_path) if manifest_path.is_file() else None
    )
    return {
        "format_version": FORMAT_VERSION,
        "experiment": "rma_arc1_task_code_alignment_screen",
        "protocol": {
            "source": source_info,
            "train": train_info,
            "evaluation": eval_info,
            "interleave_manifest": interleave_manifest,
            "architecture": ARCH,
            "optimizer_steps": args.steps,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "seed": args.seed,
            "eval_seed": args.eval_seed,
            "alignment_margin": 0.05,
            "bootstrap_samples": args.bootstrap_samples,
        },
        "training": {
            arm.name: _training_row(args, arm) for arm in arms
        },
        "evaluations": evaluations,
        "paired_exact_comparisons": exact_comparisons,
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
        raise RuntimeError("the ARC-1 alignment screen requires a CUDA GPU")
    source_info = _validate_memory_checkpoint(args.source_checkpoint)
    train_info = _validate_data(args.train_data, expected_examples=100)
    eval_info = _validate_data(args.eval_data, expected_examples=660)
    manifest_path = args.eval_data / "interleave_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = _load_json(manifest_path)
    if manifest.get("cross_task_batch_roll_verified") is not True:
        raise ValueError("evaluation dataset did not verify cross-task roll")

    selected_names = args.only or list(ARMS)
    selected_arms = [ARMS[name] for name in selected_names]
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
    failures: dict[str, str] = {}
    checkpoints: dict[str, Path] = {}
    for arm in selected_arms:
        try:
            checkpoints[arm.name] = _train_arm(args, arm, env)
        except (
            OSError,
            RuntimeError,
            ValueError,
            subprocess.CalledProcessError,
        ) as exc:
            failures[f"train:{arm.name}"] = f"{type(exc).__name__}: {exc}"
            print(
                f"[rma-align] FAILED train arm={arm.name}: {exc}",
                flush=True,
            )

    trained_arms = [
        arm for arm in selected_arms if arm.name in checkpoints
    ]
    specs = _evaluation_specs(args, trained_arms, checkpoints)
    if not args.skip_eval:
        for spec in specs:
            try:
                _evaluate(args, spec, env)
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
                    f"[rma-align] FAILED eval={spec.name}: {exc}",
                    flush=True,
                )

    if args.skip_eval:
        summary = {
            "format_version": FORMAT_VERSION,
            "experiment": "rma_arc1_task_code_alignment_screen",
            "protocol": {
                "source": source_info,
                "train": train_info,
                "evaluation": eval_info,
            },
            "training": {
                arm.name: _training_row(args, arm) for arm in trained_arms
            },
            "gates": {},
        }
    else:
        try:
            summary = _build_summary(
                args,
                source_info,
                train_info,
                eval_info,
                trained_arms,
                specs,
            )
        except (OSError, ValueError, KeyError) as exc:
            failures["summary"] = f"{type(exc).__name__}: {exc}"
            summary = {
                "format_version": FORMAT_VERSION,
                "experiment": "rma_arc1_task_code_alignment_screen",
                "protocol": {
                    "source": source_info,
                    "train": train_info,
                    "evaluation": eval_info,
                },
            }
    summary["failures"] = failures
    summary_path = args.result_root / "summary.json"
    _write_json(summary_path, summary)
    print(f"[rma-align] summary={summary_path}", flush=True)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
