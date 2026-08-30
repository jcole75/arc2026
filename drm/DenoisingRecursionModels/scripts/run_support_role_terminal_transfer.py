#!/usr/bin/env python3
"""Run and summarize the registered support-grounded terminal transfer."""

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
TRAIN_DATA = MODEL_ROOT / "data" / "support_role_family_train69_aug4"
VALIDATION_DATA = MODEL_ROOT / "data" / "support_role_family_validation37_aug4"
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
TRAINING_SEEDS = {52: 8152, 53: 8153, 54: 8154}


def _path_override(path: Path) -> str:
    return path.resolve().as_posix()


def _run(command: list[str]) -> None:
    print("[terminal] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=MODEL_ROOT, check=True)


def _train(seed: int, output_root: Path) -> Path:
    seed_root = output_root / f"seed{seed}"
    checkpoint = seed_root / "step_100"
    if checkpoint.is_file():
        print(f"[terminal] reuse trained seed {seed}: {checkpoint}", flush=True)
        return checkpoint
    _run(
        [
            sys.executable,
            "finetune_checkpoint.py",
            "--checkpoint",
            str(SOURCE),
            "--output-dir",
            str(seed_root),
            "--data-path",
            str(TRAIN_DATA),
            "--config-name",
            "cfg_local_arc1_support_role_terminal_eval",
            "--max-steps",
            "100",
            "--ema-rate",
            "0.90",
            "--checkpoint-every",
            "100",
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
            f"seed={TRAINING_SEEDS[seed]}",
            f"run_name=support_role_terminal_seed{seed}",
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
    config_name: str,
    seed: int | None,
    force_zero: bool = False,
) -> Path:
    metrics_path = output_dir / f"step_{step}" / "metrics.json"
    if metrics_path.is_file():
        print(f"[terminal] reuse evaluation: {metrics_path}", flush=True)
        return metrics_path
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
        "eval_seed=8242",
        "eval_save_outputs=[per_example_lm_loss,per_example_cell_accuracy,puzzle_identifiers]",
    ]
    if seed is not None:
        command.extend(
            (
                "arch.support_role_terminal_synthetic_checkpoint="
                + _path_override(SYNTHETIC_ROOT / f"seed{seed}" / "workspace.pt"),
                "arch.support_role_terminal_binder_checkpoint="
                + _path_override(BINDER_ROOT / f"seed{seed}" / "binder.pt"),
                "arch.support_role_terminal_force_zero="
                + str(force_zero).lower(),
            )
        )
    _run(command)
    return metrics_path


def _read_metrics(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))["metrics"]["all"]


def _audit(seed: int, checkpoint: Path, seed_root: Path) -> dict[str, Any]:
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
    )
    expected_prior = prior.state_dict()
    gain_name = marker + "support_role_terminal_gain"
    changed_frozen_prior = []
    for name, tensor in expected_prior.items():
        full_name = marker + name
        if full_name == gain_name:
            continue
        if full_name not in candidate_state or not torch.equal(
            tensor, candidate_state[full_name]
        ):
            changed_frozen_prior.append(full_name)
    report = json.loads((seed_root / "finetune_report.json").read_text(encoding="utf-8"))
    trainable_names = report["adaptation"]["trainable_parameter_names"]
    gain = float(candidate_state[gain_name])
    effective_gain = float(4 * torch.tanh(candidate_state[gain_name]))
    exact = (
        not changed_base
        and not unexpected_base
        and not changed_frozen_prior
        and trainable_names == [gain_name]
    )
    return {
        "exact": exact,
        "changed_base_tensors": changed_base,
        "unexpected_base_tensors": unexpected_base,
        "changed_frozen_prior_tensors": changed_frozen_prior,
        "trainable_parameter_names": trainable_names,
        "raw_gain": gain,
        "effective_gain": effective_gain,
    }


def _gate(
    candidate: dict[str, Any],
    zero: dict[str, Any],
    source: dict[str, Any],
    audit: dict[str, Any],
) -> dict[str, Any]:
    effective_gain = abs(audit["effective_gain"])
    conditions = {
        "lm_vs_zero": candidate["lm_loss"] <= zero["lm_loss"],
        "cell_vs_zero": candidate["accuracy"] >= zero["accuracy"],
        "lm_vs_source": candidate["lm_loss"] <= source["lm_loss"],
        "cell_vs_source": candidate["accuracy"] >= source["accuracy"],
        "gain_nonzero_bounded": 1e-4 < effective_gain <= 4.0,
        "prior_nonzero": candidate.get("support_role_terminal_prior_rms", 0.0)
        > 1e-8,
        "zero_source_lm_equivalence": abs(zero["lm_loss"] - source["lm_loss"])
        <= 1e-5,
        "zero_source_cell_equivalence": abs(zero["accuracy"] - source["accuracy"])
        <= 1e-5,
        "frozen_tensor_audit": audit["exact"],
    }
    return {"conditions": conditions, "passed": all(conditions.values())}


def _summarize(output_root: Path, checkpoints: dict[int, Path]) -> dict[str, Any]:
    source_metrics = _read_metrics(
        output_root / "all_halt_source" / "step_250" / "metrics.json"
    )
    reports = []
    for seed, checkpoint in checkpoints.items():
        seed_root = output_root / f"seed{seed}"
        candidate = _read_metrics(
            seed_root / "candidate" / "step_100" / "metrics.json"
        )
        zero = _read_metrics(
            seed_root / "zero_binder" / "step_100" / "metrics.json"
        )
        audit = _audit(seed, checkpoint, seed_root)
        report = {
            "seed": seed,
            "candidate": candidate,
            "zero_binder": zero,
            "all_halt_source": source_metrics,
            "deltas": {
                "lm_vs_zero": candidate["lm_loss"] - zero["lm_loss"],
                "cell_vs_zero": candidate["accuracy"] - zero["accuracy"],
                "lm_vs_source": candidate["lm_loss"] - source_metrics["lm_loss"],
                "cell_vs_source": candidate["accuracy"] - source_metrics["accuracy"],
            },
            "freeze_audit": audit,
        }
        report["gate"] = _gate(candidate, zero, source_metrics, audit)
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
                "terminal role binding replicated; eligible for a new downstream registration"
                if passing >= 2
                else "stop before reinforcement learning or retuning"
            ),
        },
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Support-grounded terminal transfer",
        "",
        "| Seed | Candidate LM | Zero LM | LM delta | Candidate cell | Zero cell | Cell delta | Gain | Prior RMS | Audit | Gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for report in reports:
        candidate = report["candidate"]
        zero = report["zero_binder"]
        lines.append(
            f"| {report['seed']} | {candidate['lm_loss']:.6f} | "
            f"{zero['lm_loss']:.6f} | {report['deltas']['lm_vs_zero']:+.6f} | "
            f"{candidate['accuracy']:.6f} | {zero['accuracy']:.6f} | "
            f"{report['deltas']['cell_vs_zero']:+.6f} | "
            f"{report['freeze_audit']['effective_gain']:.6f} | "
            f"{candidate.get('support_role_terminal_prior_rms', 0.0):.6f} | "
            f"{'pass' if report['freeze_audit']['exact'] else 'fail'} | "
            f"{'PASS' if report['gate']['passed'] else 'fail'} |"
        )
    lines.extend(
        (
            "",
            f"Decision: **{summary['program_gate']['decision']}** "
            f"({passing}/2 passing seeds).",
            "",
        )
    )
    (output_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print((output_root / "summary.md").read_text(encoding="utf-8"))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized:
        raise SystemExit("terminal transfer execution requires --authorized")
    output_root = args.output_root.resolve()
    _run(
        [
            sys.executable,
            "scripts/prepare_support_role_terminal_transfer.py",
            "--output-root",
            str(output_root),
            "--authorized",
        ]
    )
    checkpoints = {seed: _train(seed, output_root) for seed in (52, 53, 54)}
    _evaluate(
        checkpoint=SOURCE,
        output_dir=output_root / "all_halt_source",
        step=250,
        config_name="cfg_local_arc1_support_role_halt_eval",
        seed=None,
    )
    for seed, checkpoint in checkpoints.items():
        _evaluate(
            checkpoint=checkpoint,
            output_dir=output_root / f"seed{seed}" / "candidate",
            step=100,
            config_name="cfg_local_arc1_support_role_terminal_eval",
            seed=seed,
        )
        _evaluate(
            checkpoint=checkpoint,
            output_dir=output_root / f"seed{seed}" / "zero_binder",
            step=100,
            config_name="cfg_local_arc1_support_role_terminal_eval",
            seed=seed,
            force_zero=True,
        )
    _summarize(output_root, checkpoints)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
