#!/usr/bin/env python3
"""Run the preregistered deterministic-compiler localized terminal transfer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.support_role_terminal_prior import SupportRoleTerminalPrior


MODEL_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DATA = MODEL_ROOT / "data" / "deterministic_compiler_train28_aug4"
VALIDATION_DATA = MODEL_ROOT / "data" / "deterministic_compiler_validation16_aug4"
SOURCE = (
    MODEL_ROOT
    / "results"
    / "active_token_router_local_20260809_v2"
    / "pilot"
    / "seed42"
    / "active_token"
    / "step_250"
)
SYNTHETIC_ROOT = MODEL_ROOT / "results" / "factorized_typed_workspace_20260810_v1"
BINDER_ROOT = MODEL_ROOT / "results" / "support_role_binder_20260810_v1"
TRAINING_SEEDS = {52: 10152, 53: 10153, 54: 10154}
ARMS = {
    "dense": "dense",
    "position_scrambled": "position_scrambled",
    "support_scrambled": "support_scrambled",
    "candidate": "compiled",
}
CONTROLS = ("zero", "dense", "position_scrambled", "support_scrambled")


def _path_override(path: Path) -> str:
    return path.resolve().as_posix()


def _run(command: list[str]) -> None:
    print("[compiler-terminal] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=MODEL_ROOT, check=True)


def _train(seed: int, arm: str, mask_mode: str, output_root: Path, steps: int) -> Path:
    train_root = output_root / f"seed{seed}" / f"train_{arm}"
    checkpoint = train_root / f"step_{steps}"
    if checkpoint.is_file():
        print(f"[compiler-terminal] reuse {arm} seed {seed}: {checkpoint}", flush=True)
        return checkpoint
    _run(
        [
            sys.executable,
            "finetune_checkpoint.py",
            "--checkpoint",
            str(SOURCE),
            "--output-dir",
            str(train_root),
            "--data-path",
            str(TRAIN_DATA),
            "--config-name",
            "cfg_local_arc1_compiler_terminal_eval",
            "--max-steps",
            str(steps),
            "--ema-rate",
            "0.90",
            "--checkpoint-every",
            str(steps),
            "--recovery-keep",
            "1",
            "--trainable-parameter-substring",
            "support_role_terminal_gain",
            "--wandb-mode",
            "disabled",
            "arch.support_role_terminal_synthetic_checkpoint="
            + _path_override(SYNTHETIC_ROOT / f"seed{seed}" / "workspace.pt"),
            "arch.support_role_terminal_binder_checkpoint="
            + _path_override(BINDER_ROOT / f"seed{seed}" / "binder.pt"),
            f"arch.support_role_terminal_mask_mode={mask_mode}",
            f"seed={TRAINING_SEEDS[seed]}",
            f"run_name=compiler_terminal_{arm}_seed{seed}",
        ]
    )
    if not checkpoint.is_file():
        raise RuntimeError(f"terminal training did not create {checkpoint}")
    return checkpoint


def _evaluate(
    *,
    checkpoint: Path,
    output_dir: Path,
    step: int,
    seed: int | None,
    mask_mode: str | None = None,
    force_zero: bool = False,
) -> Path:
    metrics_path = output_dir / f"step_{step}" / "metrics.json"
    if metrics_path.is_file():
        print(f"[compiler-terminal] reuse evaluation: {metrics_path}", flush=True)
        return metrics_path
    config_name = (
        "cfg_local_arc1_compiler_terminal_halt_eval"
        if seed is None
        else "cfg_local_arc1_compiler_terminal_eval"
    )
    command = [
        sys.executable,
        "evaluate_checkpoint.py",
        "--config-name",
        config_name,
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(output_dir),
        "--split",
        "test",
        "--step",
        str(step),
        f"data_paths=['{_path_override(VALIDATION_DATA)}']",
        f"data_paths_test=['{_path_override(VALIDATION_DATA)}']",
        "global_batch_size=8",
        "eval_seed=10242",
        "eval_save_outputs=[per_example_lm_loss,per_example_cell_accuracy,puzzle_identifiers,preds,labels,inputs]",
    ]
    if seed is not None:
        if mask_mode is None:
            raise ValueError("a nonzero terminal evaluation requires mask_mode")
        command.extend(
            (
                "arch.support_role_terminal_synthetic_checkpoint="
                + _path_override(SYNTHETIC_ROOT / f"seed{seed}" / "workspace.pt"),
                "arch.support_role_terminal_binder_checkpoint="
                + _path_override(BINDER_ROOT / f"seed{seed}" / "binder.pt"),
                f"arch.support_role_terminal_mask_mode={mask_mode}",
                "arch.support_role_terminal_force_zero=" + str(force_zero).lower(),
            )
        )
    _run(command)
    return metrics_path


def _read_metrics(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))["metrics"]["all"]


def _predictions(eval_root: Path, step: int) -> dict[str, torch.Tensor]:
    path = eval_root / f"step_{step}" / "predictions" / "all_preds.pt"
    return torch.load(path, map_location="cpu", weights_only=False)


def _audit(seed: int, arm: str, mask_mode: str, checkpoint: Path, train_root: Path) -> dict[str, Any]:
    source_payload = torch.load(SOURCE, map_location="cpu", weights_only=False)
    candidate_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source_state = source_payload["model_state_dict"]
    candidate_state = candidate_payload["model_state_dict"]
    marker = "model.core.support_role_terminal_prior."
    changed_base = [
        name
        for name, tensor in source_state.items()
        if name not in candidate_state or not torch.equal(tensor, candidate_state[name])
    ]
    unexpected_base = [
        name
        for name in candidate_state
        if not name.startswith(marker) and name not in source_state
    ]
    prior = SupportRoleTerminalPrior(
        hidden_size=256,
        vocab_size=13,
        mask_token_id=12,
        synthetic_checkpoint=SYNTHETIC_ROOT / f"seed{seed}" / "workspace.pt",
        binder_checkpoint=BINDER_ROOT / f"seed{seed}" / "binder.pt",
        mask_mode=mask_mode,
    )
    expected_prior = prior.state_dict()
    gain_name = marker + "support_role_terminal_gain"
    changed_frozen_prior = []
    for name, tensor in expected_prior.items():
        full_name = marker + name
        if full_name == gain_name:
            continue
        if full_name not in candidate_state or not torch.equal(tensor, candidate_state[full_name]):
            changed_frozen_prior.append(full_name)
    report = json.loads((train_root / "finetune_report.json").read_text(encoding="utf-8"))
    trainable_names = report["adaptation"]["trainable_parameter_names"]
    raw_gain = float(candidate_state[gain_name])
    effective_gain = float(4 * torch.tanh(candidate_state[gain_name]))
    exact = (
        not changed_base
        and not unexpected_base
        and not changed_frozen_prior
        and trainable_names == [gain_name]
    )
    return {
        "arm": arm,
        "mask_mode": mask_mode,
        "exact": exact,
        "changed_base_tensors": changed_base,
        "unexpected_base_tensors": unexpected_base,
        "changed_frozen_prior_tensors": changed_frozen_prior,
        "trainable_parameter_names": trainable_names,
        "raw_gain": raw_gain,
        "effective_gain": effective_gain,
    }


def _exact_alignment(
    source_predictions: dict[str, torch.Tensor],
    arm_predictions: dict[str, dict[str, torch.Tensor]],
) -> dict[str, Any]:
    keys = ("puzzle_identifiers", "inputs", "labels")
    key_alignment = {
        arm: all(
            key in payload
            and key in source_predictions
            and torch.equal(payload[key], source_predictions[key])
            for key in keys
        )
        for arm, payload in arm_predictions.items()
    }
    zero = arm_predictions["zero"]
    zero_source_fields = {
        key: (
            key in zero
            and key in source_predictions
            and torch.equal(zero[key], source_predictions[key])
        )
        for key in ("puzzle_identifiers", "inputs", "labels", "preds", "per_example_lm_loss", "per_example_cell_accuracy")
    }
    identifiers = source_predictions["puzzle_identifiers"].to(torch.long)
    valid_ids = identifiers[identifiers != 0]
    identifier_names = json.loads(
        (VALIDATION_DATA / "identifiers.json").read_text(encoding="utf-8")
    )
    canonical_tasks = {
        identifier_names[index].split("|||", 1)[0].split("::", 1)[-1]
        for index in valid_ids.tolist()
    }
    cohort_manifest = json.loads(
        (VALIDATION_DATA / "easy_suite_manifest.json").read_text(encoding="utf-8")
    )
    canonical_families = {
        cohort_manifest["task_families"][task_id] for task_id in canonical_tasks
    }
    return {
        "arm_input_key_alignment": key_alignment,
        "zero_source_fields": zero_source_fields,
        "zero_source_bit_exact": all(zero_source_fields.values()),
        "nonpadding_examples": int((identifiers != 0).sum()),
        "unique_augmented_identifiers": int(valid_ids.unique().numel()),
        "canonical_validation_tasks": sorted(canonical_tasks),
        "canonical_validation_task_count": len(canonical_tasks),
        "canonical_validation_families": sorted(canonical_families),
        "canonical_validation_family_count": len(canonical_families),
    }


def _gate(
    metrics: dict[str, dict[str, Any]],
    audits: dict[str, dict[str, Any]],
    alignment: dict[str, Any],
) -> dict[str, Any]:
    candidate = metrics["candidate"]
    comparisons: dict[str, bool] = {}
    for control in CONTROLS:
        comparisons[f"lm_vs_{control}"] = candidate["lm_loss"] <= metrics[control]["lm_loss"]
        comparisons[f"cell_vs_{control}"] = candidate["accuracy"] >= metrics[control]["accuracy"]
    candidate_gain = abs(audits["candidate"]["effective_gain"])
    conditions = {
        **comparisons,
        "candidate_gain_nonzero_bounded": 1e-4 < candidate_gain <= 4.0,
        "candidate_prior_nonzero": candidate.get("support_role_terminal_prior_rms", 0.0) > 1e-8,
        "candidate_mask_localized": (
            candidate.get("support_role_terminal_mask_density", 0.0) > 0
            and candidate.get("support_role_terminal_mask_density", 1.0)
            < metrics["dense"].get("support_role_terminal_mask_density", 0.0)
        ),
        "position_scramble_nonzero": (
            metrics["position_scrambled"].get("support_role_terminal_prior_rms", 0.0) > 1e-8
            and metrics["position_scrambled"].get("support_role_terminal_mask_density", 0.0) > 0
        ),
        "support_scramble_nonzero": (
            metrics["support_scrambled"].get("support_role_terminal_prior_rms", 0.0) > 1e-8
            and metrics["support_scrambled"].get("support_role_terminal_mask_density", 0.0) > 0
        ),
        "zero_source_lm_equivalence": abs(metrics["zero"]["lm_loss"] - metrics["source"]["lm_loss"]) <= 1e-5,
        "zero_source_cell_equivalence": abs(metrics["zero"]["accuracy"] - metrics["source"]["accuracy"]) <= 1e-5,
        "zero_source_bit_exact": alignment["zero_source_bit_exact"],
        "all_arm_keys_equal": all(alignment["arm_input_key_alignment"].values()),
        "validation_tasks_present": alignment["canonical_validation_task_count"] == 16,
        "validation_families_present": alignment["canonical_validation_family_count"] == 3,
        "all_freeze_audits": all(audit["exact"] for audit in audits.values()),
    }
    return {"conditions": conditions, "passed": all(conditions.values())}


def _summarize(output_root: Path, checkpoints: dict[int, dict[str, Path]], steps: int) -> dict[str, Any]:
    source_metrics = _read_metrics(output_root / "all_halt_source" / "step_250" / "metrics.json")
    source_predictions = _predictions(output_root / "all_halt_source", 250)
    reports = []
    for seed in TRAINING_SEEDS:
        seed_root = output_root / f"seed{seed}"
        arm_metrics = {
            arm: _read_metrics(seed_root / f"eval_{arm}" / f"step_{steps}" / "metrics.json")
            for arm in ARMS
        }
        arm_metrics["zero"] = _read_metrics(seed_root / "eval_zero" / f"step_{steps}" / "metrics.json")
        arm_metrics["source"] = source_metrics
        arm_predictions = {
            arm: _predictions(seed_root / f"eval_{arm}", steps) for arm in ARMS
        }
        arm_predictions["zero"] = _predictions(seed_root / "eval_zero", steps)
        audits = {
            arm: _audit(
                seed,
                arm,
                mask_mode,
                checkpoints[seed][arm],
                seed_root / f"train_{arm}",
            )
            for arm, mask_mode in ARMS.items()
        }
        alignment = _exact_alignment(source_predictions, arm_predictions)
        report = {
            "seed": seed,
            "metrics": arm_metrics,
            "deltas_candidate_minus_control": {
                control: {
                    "lm_loss": arm_metrics["candidate"]["lm_loss"] - arm_metrics[control]["lm_loss"],
                    "cell_accuracy": arm_metrics["candidate"]["accuracy"] - arm_metrics[control]["accuracy"],
                    "exact_accuracy": arm_metrics["candidate"].get("exact_accuracy", 0.0) - arm_metrics[control].get("exact_accuracy", 0.0),
                }
                for control in CONTROLS
            },
            "freeze_audits": audits,
            "alignment_audit": alignment,
        }
        report["gate"] = _gate(arm_metrics, audits, alignment)
        reports.append(report)
    passing = sum(report["gate"]["passed"] for report in reports)
    summary = {
        "format_version": 1,
        "reports": reports,
        "program_gate": {
            "required_passing_seeds": 2,
            "passing_seeds": passing,
            "passed": passing >= 2,
            "decision": (
                "eligible for a separately authorized causal-action registration"
                if passing >= 2
                else "stop before causal action testing, reinforcement learning, or retuning"
            ),
        },
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Deterministic-compiler localized terminal transfer",
        "",
        "| Seed | Arm | LM loss | Cell acc. | Exact acc. | Gain | Prior RMS | Mask density | Audit |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for report in reports:
        for arm in ("zero", "dense", "position_scrambled", "support_scrambled", "candidate"):
            metrics = report["metrics"][arm]
            audit = report["freeze_audits"].get(arm)
            lines.append(
                f"| {report['seed']} | {arm} | {metrics['lm_loss']:.6f} | "
                f"{metrics['accuracy']:.6f} | {metrics.get('exact_accuracy', 0.0):.6f} | "
                f"{0.0 if audit is None else audit['effective_gain']:.6f} | "
                f"{metrics.get('support_role_terminal_prior_rms', 0.0):.6f} | "
                f"{metrics.get('support_role_terminal_mask_density', 0.0):.6f} | "
                f"{'n/a' if audit is None else ('pass' if audit['exact'] else 'FAIL')} |"
            )
        lines.append(
            f"| {report['seed']} | **seed gate** |  |  |  |  |  |  | "
            f"**{'PASS' if report['gate']['passed'] else 'FAIL'}** |"
        )
    lines.extend(("", f"Decision: **{summary['program_gate']['decision']}** ({passing}/3 passing seeds).", ""))
    (output_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print((output_root / "summary.md").read_text(encoding="utf-8"))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized:
        raise SystemExit("compiler terminal transfer execution requires --authorized")
    if args.smoke:
        if not 1 <= args.steps <= 5:
            raise SystemExit("smoke steps must be in [1, 5]")
        seeds = (52,)
    else:
        if args.steps != 100:
            raise SystemExit("full run requires exactly 100 steps")
        seeds = tuple(TRAINING_SEEDS)
    output_root = args.output_root.resolve()
    prepare = [
        sys.executable,
        "scripts/prepare_deterministic_compiler_terminal_transfer.py",
        "--output-root",
        str(output_root),
        "--steps",
        str(args.steps),
        "--authorized",
    ]
    if args.smoke:
        prepare.append("--smoke")
    _run(prepare)
    checkpoints = {
        seed: {
            arm: _train(seed, arm, mode, output_root, args.steps)
            for arm, mode in ARMS.items()
        }
        for seed in seeds
    }
    _evaluate(
        checkpoint=SOURCE,
        output_dir=output_root / "all_halt_source",
        step=250,
        seed=None,
    )
    for seed in seeds:
        for arm, mask_mode in ARMS.items():
            _evaluate(
                checkpoint=checkpoints[seed][arm],
                output_dir=output_root / f"seed{seed}" / f"eval_{arm}",
                step=args.steps,
                seed=seed,
                mask_mode=mask_mode,
            )
        _evaluate(
            checkpoint=checkpoints[seed]["candidate"],
            output_dir=output_root / f"seed{seed}" / "eval_zero",
            step=args.steps,
            seed=seed,
            mask_mode="compiled",
            force_zero=True,
        )
    if not args.smoke:
        _summarize(output_root, checkpoints, args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
