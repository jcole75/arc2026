#!/usr/bin/env python3
"""Run the held-out ARC-1 anti-collapse memory-router gate.

The query-solution-blind shortest-20 tasks are split 12/8 by SHA-256 within
rule classes.  Both arms train only the support encoder's final projection and
the compact code initializer on the 12 meta-train tasks.  They compute the same
two-view memory-code objective; the compute control gives it zero weight and
the router arm applies VICReg plus sparse entropy and dense load balancing.
Atom values, carrier decoders, updater, and read gate remain bit-frozen.

Evaluation is exclusively on the eight excluded ARC-1 tasks under strict c0
correct, shuffled, no-read, and constant-code conditions.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence

import torch


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
ARCH = "drm_support_w256_c4_rma_static_carrier_router"
CONFIG_NAME = "cfg_rma_arc1_router_screen"
PROTOCOL_OVERRIDES = ("arch.num_heads=8",)
FORMAT_VERSION = 1
TRAINABLE_SUBSTRINGS = (
    "refinement_memory_atoms.code_initializer",
    "support_encoder.project.2",
)
ATOM_VALUE_SUBSTRINGS = (
    "refinement_memory_atoms.atom_down",
    "refinement_memory_atoms.atom_up",
)

sys.path.insert(0, str(ROOT))

from scripts.build_arc1_router_split import build_router_split  # noqa: E402
from scripts.run_rma_arc1_alignment_screen import (  # noqa: E402
    _validate_memory_checkpoint,
)
from scripts.run_rma_arc1_short_screen import (  # noqa: E402
    Evaluation,
    _candidate_set_comparison,
    _evaluate,
    _evaluation_row,
    _load_json,
    _paired_exact_comparison,
    _positive_int,
    _rate,
    _write_json,
)
from scripts.run_rma_composition_screen import _run_logged  # noqa: E402


@dataclass(frozen=True)
class RouterArm:
    name: str
    auxiliary_weight: float
    carrier_aux_weight: float
    auxiliary_loss: str
    temperature: float
    invariance_weight: float
    variance_weight: float
    covariance_weight: float
    entropy_weight: float
    load_balance_weight: float
    full_code_whitening_weight: float
    full_code_covariance_weight: float
    description: str
    full_code_spectral_weight: float = 0.0
    full_code_spectral_unique_tasks: bool = False
    full_router_spectral_weight: float = 0.0
    train_atom_values: bool = False
    train_atom_up_only: bool = False
    alignment_weight: float = 0.0
    alignment_duplicate_wrong_stream: bool = False
    full_code_spectral_prototype_bank: bool = False
    full_code_spectral_prototype_decay: float = 0.9
    gradient_agreement: bool = False
    bloop_rho: float = 0.0


ARMS = {
    "compute_control": RouterArm(
        "compute_control",
        0.0,
        0.05,
        "vicreg",
        0.1,
        1.0,
        1.0,
        0.01,
        0.5,
        0.1,
        0.0,
        0.01,
        "two-view memory-code computation with zero auxiliary gradient",
    ),
    "regularized_router": RouterArm(
        "regularized_router",
        0.02,
        0.05,
        "vicreg",
        0.1,
        1.0,
        1.0,
        0.01,
        0.5,
        0.1,
        0.0,
        0.01,
        "VICReg memory code with sparse entropy and dense load balancing",
    ),
    "carrier_anchored_router": RouterArm(
        "carrier_anchored_router",
        0.02,
        0.2,
        "vicreg",
        0.1,
        1.0,
        1.0,
        0.01,
        0.5,
        0.1,
        0.0,
        0.01,
        "regularized router with a 4x carrier-reconstruction anchor",
    ),
    "carrier_vicreg_only": RouterArm(
        "carrier_vicreg_only",
        0.02,
        0.2,
        "vicreg",
        0.1,
        1.0,
        1.0,
        0.01,
        0.0,
        0.0,
        0.0,
        0.01,
        "carrier-anchored VICReg without entropy or load balancing",
    ),
    "carrier_balance_only": RouterArm(
        "carrier_balance_only",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.5,
        0.1,
        0.0,
        0.01,
        "carrier-anchored entropy and load balancing without VICReg",
    ),
    "carrier_infonce_only": RouterArm(
        "carrier_infonce_only",
        0.005,
        0.2,
        "infonce",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "carrier-anchored supervised contrastive task-code separation",
    ),
    "carrier_full_code_control": RouterArm(
        "carrier_full_code_control",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "matched deterministic full-code computation with zero rank gradient",
    ),
    "carrier_full_code_whitening": RouterArm(
        "carrier_full_code_whitening",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.01,
        "carrier-anchored deterministic full-support code whitening",
    ),
    "carrier_full_code_decorrelation": RouterArm(
        "carrier_full_code_decorrelation",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.1,
        "carrier-anchored full-code whitening with 10x decorrelation",
    ),
    "carrier_full_code_spectral": RouterArm(
        "carrier_full_code_spectral",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "carrier-anchored direct centered effective-rank objective",
        1.0,
    ),
    "carrier_full_code_task_spectral": RouterArm(
        "carrier_full_code_task_spectral",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "carrier-anchored effective rank over unique task-mean codes",
        1.0,
        True,
    ),
    "carrier_full_code_task_spectral_gradient_audit": RouterArm(
        "carrier_full_code_task_spectral_gradient_audit",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "measurement-only primary versus spectral-auxiliary gradient audit",
        1.0,
        True,
        gradient_agreement=True,
    ),
    "carrier_full_code_task_spectral_bloop_audit": RouterArm(
        "carrier_full_code_task_spectral_bloop_audit",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "50-step Bloop projection audit with rho 0.01",
        1.0,
        True,
        gradient_agreement=True,
        bloop_rho=0.01,
    ),
    "carrier_full_code_task_spectral_bank": RouterArm(
        "carrier_full_code_task_spectral_bank",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "unique-task effective rank against an EMA task-prototype bank",
        1.0,
        True,
        full_code_spectral_prototype_bank=True,
    ),
    "carrier_full_code_base_task_spectral_bank": RouterArm(
        "carrier_full_code_base_task_spectral_bank",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "effective rank against an EMA bank keyed by base ARC task",
        1.0,
        True,
        full_code_spectral_prototype_bank=True,
    ),
    "carrier_full_code_task_spectral_2p5": RouterArm(
        "carrier_full_code_task_spectral_2p5",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "carrier-anchored unique-task effective rank at 2.5x strength",
        2.5,
        True,
    ),
    "carrier_full_code_task_spectral_0p5": RouterArm(
        "carrier_full_code_task_spectral_0p5",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "carrier-anchored unique-task effective rank at 0.5x strength",
        0.5,
        True,
    ),
    "carrier_full_router_task_spectral": RouterArm(
        "carrier_full_router_task_spectral",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "carrier-anchored effective rank over unique task routing distributions",
        0.0,
        True,
        1.0,
    ),
    "carrier_task_spectral_value_adapt": RouterArm(
        "carrier_task_spectral_value_adapt",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "unique-task code rank with atom values selectively adapted",
        1.0,
        True,
        0.0,
        True,
    ),
    "carrier_task_spectral_atom_up_adapt": RouterArm(
        "carrier_task_spectral_atom_up_adapt",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "unique-task code rank with only the atom output projection adapted",
        1.0,
        True,
        0.0,
        False,
        True,
    ),
    "carrier_task_spectral_alignment": RouterArm(
        "carrier_task_spectral_alignment",
        0.02,
        0.2,
        "vicreg",
        0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.01,
        "unique-task code rank plus correct-versus-wrong query alignment",
        1.0,
        True,
        0.0,
        False,
        False,
        1.0,
        True,
    ),
}


def _trainable_substrings(arm: RouterArm) -> tuple[str, ...]:
    if arm.train_atom_values:
        atom_substrings = ATOM_VALUE_SUBSTRINGS
    elif arm.train_atom_up_only:
        atom_substrings = ("refinement_memory_atoms.atom_up",)
    else:
        atom_substrings = ()
    return TRAINABLE_SUBSTRINGS + atom_substrings


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-source",
        type=Path,
        default=ROOT / "data" / "arc1_smallest20_aug4",
    )
    parser.add_argument(
        "--eval-source",
        type=Path,
        default=ROOT / "data" / "arc1_smallest20_aug32_interleaved",
    )
    parser.add_argument(
        "--train-data",
        type=Path,
        default=ROOT / "data" / "arc1_router_train12_aug4",
    )
    parser.add_argument(
        "--eval-data",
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
        "--adapt-root",
        type=Path,
        default=ROOT / "checkpoints" / "rma_arc1_router_seed42",
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=ROOT / "results" / "rma_arc1_router_seed42",
    )
    parser.add_argument("--config-name", default=CONFIG_NAME)
    parser.add_argument("--steps", type=_positive_int, default=400)
    parser.add_argument("--adapt-epochs", type=_positive_int, default=10_000)
    parser.add_argument("--batch-size", type=_positive_int, default=16)
    parser.add_argument("--eval-batch-size", type=_positive_int, default=64)
    parser.add_argument("--log-every", type=_positive_int, default=25)
    parser.add_argument("--ema-rate", type=_rate, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=4_242)
    parser.add_argument("--hash-salt", default="")
    parser.add_argument("--holdout-fraction", type=_rate, default=0.4)
    parser.add_argument("--bootstrap-samples", type=_positive_int, default=20_000)
    parser.add_argument(
        "--only",
        action="append",
        choices=tuple(ARMS),
        default=[],
    )
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-source-eval", action="store_true")
    return parser.parse_args(argv)


def _validate_subset(
    path: Path,
    *,
    expected_tasks: int,
    expected_puzzles: int,
) -> dict[str, Any]:
    required = (
        path / "train" / "dataset.json",
        path / "test" / "dataset.json",
        path / "test_puzzles.json",
        path / "router_split_manifest.json",
    )
    for item in required:
        if not item.is_file():
            raise FileNotFoundError(item)
    metadata = _load_json(path / "test" / "dataset.json")
    puzzles = _load_json(path / "test_puzzles.json")
    if len(puzzles) != expected_tasks:
        raise ValueError(
            f"{path} has {len(puzzles)} tasks; expected {expected_tasks}"
        )
    if int(metadata["total_puzzles"]) != expected_puzzles:
        raise ValueError(
            f"{path} has {metadata['total_puzzles']} test puzzles; "
            f"expected {expected_puzzles}"
        )
    return {
        "path": str(path.resolve()),
        "tasks": len(puzzles),
        "test_puzzles": int(metadata["total_puzzles"]),
        "support_counts": {
            task_id.split("::", 1)[-1]: len(puzzle["train"])
            for task_id, puzzle in puzzles.items()
        },
    }


def _training_complete(
    output_dir: Path,
    *,
    steps: int,
    auxiliary_weight: float,
    carrier_aux_weight: float,
    auxiliary_loss: str,
    temperature: float,
    invariance_weight: float,
    variance_weight: float,
    covariance_weight: float,
    entropy_weight: float,
    load_balance_weight: float,
    full_code_whitening_weight: float,
    full_code_covariance_weight: float,
    full_code_spectral_weight: float,
    full_code_spectral_unique_tasks: bool,
    full_router_spectral_weight: float,
    alignment_weight: float,
    alignment_duplicate_wrong_stream: bool,
    full_code_spectral_prototype_bank: bool,
    full_code_spectral_prototype_decay: float,
) -> bool:
    checkpoint = output_dir / f"step_{steps}"
    report_path = output_dir / "finetune_report.json"
    if not checkpoint.is_file() or not report_path.is_file():
        return False
    report = _load_json(report_path)
    adaptation = report.get("adaptation", {})
    config = adaptation.get("config", {})
    arch = config.get("arch", {})
    return bool(
        int(adaptation.get("optimizer_steps", -1)) == steps
        and int(arch.get("num_heads", -1)) == 8
        and float(arch.get("refinement_memory_support_prefix_dropout", -1))
        == 1.0
        and config.get("support_aux_loss") == auxiliary_loss
        and float(config.get("support_aux_temperature", -1)) == temperature
        and config.get("support_aux_representation")
        == "refinement_memory_code"
        and float(config.get("support_aux_weight", -1)) == auxiliary_weight
        and float(arch.get("refinement_memory_carrier_aux_weight", -1))
        == carrier_aux_weight
        and float(config.get("support_aux_invariance_weight", -1))
        == invariance_weight
        and float(config.get("support_aux_variance_weight", -1))
        == variance_weight
        and float(config.get("support_aux_covariance_weight", -1))
        == covariance_weight
        and float(config.get("support_aux_router_entropy_weight", -1))
        == entropy_weight
        and float(config.get("support_aux_router_load_balance_weight", -1))
        == load_balance_weight
        and float(config.get("support_aux_full_code_whitening_weight", -1))
        == full_code_whitening_weight
        and float(config.get("support_aux_full_code_covariance_weight", -1))
        == full_code_covariance_weight
        and float(config.get("support_aux_full_code_spectral_weight", -1))
        == full_code_spectral_weight
        and bool(config.get("support_aux_full_code_spectral_unique_tasks", False))
        == full_code_spectral_unique_tasks
        and float(config.get("support_aux_full_router_spectral_weight", -1))
        == full_router_spectral_weight
        and float(arch.get("refinement_memory_alignment_weight", -1))
        == alignment_weight
        and bool(
            arch.get("refinement_memory_alignment_duplicate_wrong_stream", False)
        )
        == alignment_duplicate_wrong_stream
        and bool(
            config.get(
                "support_aux_full_code_spectral_prototype_bank", False
            )
        )
        == full_code_spectral_prototype_bank
        and float(
            config.get(
                "support_aux_full_code_spectral_prototype_decay", -1
            )
        )
        == full_code_spectral_prototype_decay
    )


def _train_arm(
    args: argparse.Namespace,
    arm: RouterArm,
    env: dict[str, str],
) -> Path:
    output_dir = args.adapt_root / arm.name
    checkpoint = output_dir / f"step_{args.steps}"
    if _training_complete(
        output_dir,
        steps=args.steps,
        auxiliary_weight=arm.auxiliary_weight,
        carrier_aux_weight=arm.carrier_aux_weight,
        auxiliary_loss=arm.auxiliary_loss,
        temperature=arm.temperature,
        invariance_weight=arm.invariance_weight,
        variance_weight=arm.variance_weight,
        covariance_weight=arm.covariance_weight,
        entropy_weight=arm.entropy_weight,
        load_balance_weight=arm.load_balance_weight,
        full_code_whitening_weight=arm.full_code_whitening_weight,
        full_code_covariance_weight=arm.full_code_covariance_weight,
        full_code_spectral_weight=arm.full_code_spectral_weight,
        full_code_spectral_unique_tasks=arm.full_code_spectral_unique_tasks,
        full_router_spectral_weight=arm.full_router_spectral_weight,
        alignment_weight=arm.alignment_weight,
        alignment_duplicate_wrong_stream=arm.alignment_duplicate_wrong_stream,
        full_code_spectral_prototype_bank=(
            arm.full_code_spectral_prototype_bank
        ),
        full_code_spectral_prototype_decay=(
            arm.full_code_spectral_prototype_decay
        ),
    ):
        print(f"[rma-router] reuse training arm={arm.name}", flush=True)
        return checkpoint
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"partial router stage exists; inspect or resume it: {output_dir}"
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
    ]
    for substring in _trainable_substrings(arm):
        command.extend(("--trainable-parameter-substring", substring))
    command.extend(
        (
            f"arch={ARCH}",
            *PROTOCOL_OVERRIDES,
            f"support_aux_weight={arm.auxiliary_weight}",
            f"support_aux_loss={arm.auxiliary_loss}",
            f"support_aux_temperature={arm.temperature}",
            f"support_aux_invariance_weight={arm.invariance_weight}",
            f"support_aux_variance_weight={arm.variance_weight}",
            f"support_aux_covariance_weight={arm.covariance_weight}",
            f"support_aux_router_entropy_weight={arm.entropy_weight}",
            (
                "support_aux_router_load_balance_weight="
                f"{arm.load_balance_weight}"
            ),
            (
                "support_aux_full_code_whitening_weight="
                f"{arm.full_code_whitening_weight}"
            ),
            (
                "support_aux_full_code_covariance_weight="
                f"{arm.full_code_covariance_weight}"
            ),
            (
                "support_aux_full_code_spectral_weight="
                f"{arm.full_code_spectral_weight}"
            ),
            (
                "support_aux_full_code_spectral_unique_tasks="
                f"{str(arm.full_code_spectral_unique_tasks).lower()}"
            ),
            (
                "support_aux_full_code_spectral_prototype_bank="
                f"{str(arm.full_code_spectral_prototype_bank).lower()}"
            ),
            (
                "support_aux_full_code_spectral_prototype_decay="
                f"{arm.full_code_spectral_prototype_decay}"
            ),
            (
                "support_aux_gradient_agreement="
                f"{str(arm.gradient_agreement).lower()}"
            ),
            f"support_aux_bloop_rho={arm.bloop_rho}",
            (
                "support_aux_full_router_spectral_weight="
                f"{arm.full_router_spectral_weight}"
            ),
            (
                "arch.refinement_memory_carrier_aux_weight="
                f"{arm.carrier_aux_weight}"
            ),
            (
                "arch.refinement_memory_alignment_weight="
                f"{arm.alignment_weight}"
            ),
            (
                "arch.refinement_memory_alignment_duplicate_wrong_stream="
                f"{str(arm.alignment_duplicate_wrong_stream).lower()}"
            ),
            f"global_batch_size={args.batch_size}",
            f"seed={args.seed}",
        )
    )
    print(
        f"[rma-router] train arm={arm.name} steps={args.steps} "
        f"auxiliary_weight={arm.auxiliary_weight}",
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
        auxiliary_weight=arm.auxiliary_weight,
        carrier_aux_weight=arm.carrier_aux_weight,
        auxiliary_loss=arm.auxiliary_loss,
        temperature=arm.temperature,
        invariance_weight=arm.invariance_weight,
        variance_weight=arm.variance_weight,
        covariance_weight=arm.covariance_weight,
        entropy_weight=arm.entropy_weight,
        load_balance_weight=arm.load_balance_weight,
        full_code_whitening_weight=arm.full_code_whitening_weight,
        full_code_covariance_weight=arm.full_code_covariance_weight,
        full_code_spectral_weight=arm.full_code_spectral_weight,
        full_code_spectral_unique_tasks=arm.full_code_spectral_unique_tasks,
        full_router_spectral_weight=arm.full_router_spectral_weight,
        alignment_weight=arm.alignment_weight,
        alignment_duplicate_wrong_stream=arm.alignment_duplicate_wrong_stream,
        full_code_spectral_prototype_bank=(
            arm.full_code_spectral_prototype_bank
        ),
        full_code_spectral_prototype_decay=(
            arm.full_code_spectral_prototype_decay
        ),
    ):
        raise RuntimeError(f"training did not produce {checkpoint}")
    return checkpoint


def _frozen_state_audit(
    source: Path,
    candidate: Path,
    allowed_substrings: Sequence[str] = TRAINABLE_SUBSTRINGS,
) -> dict[str, Any]:
    source_state = torch.load(
        source, map_location="cpu", weights_only=False
    )["model_state_dict"]
    candidate_state = torch.load(
        candidate, map_location="cpu", weights_only=False
    )["model_state_dict"]
    if source_state.keys() != candidate_state.keys():
        raise ValueError("router checkpoint changed the model state schema")
    changed: list[str] = []
    forbidden: list[str] = []
    for name, source_value in source_state.items():
        if torch.equal(source_value, candidate_state[name]):
            continue
        changed.append(str(name))
        if not any(substring in str(name) for substring in allowed_substrings):
            forbidden.append(str(name))
    if forbidden:
        raise ValueError(
            "frozen router checkpoint tensors changed: " + ", ".join(forbidden[:8])
        )
    return {
        "changed_tensors": changed,
        "changed_tensor_count": len(changed),
        "frozen_tensors_bit_equal": True,
        "allowed_substrings": list(allowed_substrings),
    }


def _evaluation_specs(
    args: argparse.Namespace,
    arms: Sequence[RouterArm],
    checkpoints: dict[str, Path],
) -> list[Evaluation]:
    branches: list[tuple[str, Path, int, str]] = []
    if not args.skip_source_eval:
        branches.append(
            ("source", args.source_checkpoint, 800, "unadapted M0 source")
        )
    branches.extend(
        (
            arm.name,
            checkpoints[arm.name],
            args.steps,
            arm.description,
        )
        for arm in arms
    )
    controls = (
        ("correct", (), "correct support-compiled c0"),
        (
            "shuffled",
            ("arch.refinement_memory_shuffle_code_at_eval=true",),
            "cross-task shuffled c0",
        ),
        (
            "no_read",
            ("arch.refinement_memory_disable_read_at_eval=true",),
            "atom read disabled",
        ),
        (
            "constant",
            ("arch.refinement_memory_constant_code_at_eval=true",),
            "constant all-zero code logits",
        ),
    )
    specs: list[Evaluation] = []
    for branch, checkpoint, step, branch_description in branches:
        base = PROTOCOL_OVERRIDES + (
            "arch.refinement_memory_freeze_updates_at_eval=true",
            "arch.refinement_memory_suppress_support_prefix=true",
        )
        for suffix, overrides, description in controls:
            specs.append(
                Evaluation(
                    f"{branch}_{suffix}",
                    branch,
                    ARCH,
                    checkpoint,
                    step,
                    base + overrides,
                    f"{branch_description}; strict c0 {description}",
                )
            )
    return specs


def _training_row(
    args: argparse.Namespace,
    arm: RouterArm,
    audit: dict[str, Any],
) -> dict[str, Any]:
    report = _load_json(args.adapt_root / arm.name / "finetune_report.json")
    adaptation = report["adaptation"]
    timing = report["timing_window"]
    last_metrics = adaptation.get("last_train_metrics", {})
    return {
        "description": arm.description,
        "support_aux_weight": arm.auxiliary_weight,
        "carrier_aux_weight": arm.carrier_aux_weight,
        "support_aux_loss": arm.auxiliary_loss,
        "support_aux_temperature": arm.temperature,
        "objective_weights": {
            "invariance": arm.invariance_weight,
            "variance": arm.variance_weight,
            "covariance": arm.covariance_weight,
            "entropy": arm.entropy_weight,
            "load_balance": arm.load_balance_weight,
            "full_code_whitening": arm.full_code_whitening_weight,
            "full_code_spectral": arm.full_code_spectral_weight,
            "full_code_spectral_unique_tasks": (
                arm.full_code_spectral_unique_tasks
            ),
            "full_router_spectral": arm.full_router_spectral_weight,
            "full_code_covariance": arm.full_code_covariance_weight,
            "alignment": arm.alignment_weight,
            "alignment_duplicate_wrong_stream": (
                arm.alignment_duplicate_wrong_stream
            ),
            "full_code_spectral_prototype_bank": (
                arm.full_code_spectral_prototype_bank
            ),
            "full_code_spectral_prototype_decay": (
                arm.full_code_spectral_prototype_decay
            ),
        },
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
        "peak_allocated_gib": report["memory"].get("cuda_peak_allocated_gib"),
        "last_support_aux_metrics": {
            name: value
            for name, value in last_metrics.items()
            if "support_aux_" in name
        },
        "last_memory_metrics": {
            name: value
            for name, value in last_metrics.items()
            if "refinement_memory_" in name
        },
        "frozen_state_audit": audit,
        "train_atom_values": arm.train_atom_values,
        "train_atom_up_only": arm.train_atom_up_only,
    }


def _diagnostics_path(args: argparse.Namespace, spec: Evaluation) -> Path:
    return (
        args.result_root
        / spec.name
        / f"step_{spec.step}"
        / "evaluators"
        / "ARC"
        / "candidate_diagnostics.json"
    )


def _run_geometry(
    args: argparse.Namespace,
    checkpoints: dict[str, Path],
    env: dict[str, str],
) -> dict[str, Any]:
    output = args.result_root / "code_geometry.json"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "analyze_rma_arc1_code_geometry.py"),
        "--data",
        str(args.eval_data),
        "--output",
        str(output),
        "--checkpoint",
        "source",
        str(args.source_checkpoint),
    ]
    for name, checkpoint in checkpoints.items():
        command.extend(("--checkpoint", name, str(checkpoint)))
    _run_logged(
        command,
        log_path=args.result_root / "code_geometry.log",
        env=env,
    )
    return _load_json(output)


def _build_summary(
    args: argparse.Namespace,
    *,
    source_info: dict[str, Any],
    train_info: dict[str, Any],
    eval_info: dict[str, Any],
    split_manifest: dict[str, Any],
    arms: Sequence[RouterArm],
    specs: Sequence[Evaluation],
    audits: dict[str, dict[str, Any]],
    geometry: dict[str, Any],
    runtime_seconds: float,
) -> dict[str, Any]:
    evaluations = {spec.name: _evaluation_row(args, spec) for spec in specs}
    spec_by_name = {spec.name: spec for spec in specs}
    branches = sorted({spec.source_arm for spec in specs})
    exact_pairs: list[tuple[str, str]] = []
    candidate_pairs: list[tuple[str, str]] = []
    for branch in branches:
        correct = f"{branch}_correct"
        for suffix in ("shuffled", "no_read", "constant"):
            pair = (correct, f"{branch}_{suffix}")
            exact_pairs.append(pair)
            candidate_pairs.append(pair)
    if {"compute_control", "regularized_router"}.issubset(
        {arm.name for arm in arms}
    ):
        exact_pairs.append(
            ("regularized_router_correct", "compute_control_correct")
        )

    exact_comparisons = {
        f"{candidate}_minus_{control}": _paired_exact_comparison(
            evaluations[candidate],
            evaluations[control],
            samples=args.bootstrap_samples,
            seed=args.seed + 100_003 * pair_index,
        )
        for pair_index, (candidate, control) in enumerate(exact_pairs)
    }
    candidate_comparisons = {
        f"{candidate}_minus_{control}": _candidate_set_comparison(
            _load_json(_diagnostics_path(args, spec_by_name[candidate])),
            _load_json(_diagnostics_path(args, spec_by_name[control])),
        )
        for candidate, control in candidate_pairs
    }

    gates: dict[str, Any] = {}
    if {"compute_control", "regularized_router"}.issubset(
        {arm.name for arm in arms}
    ):
        control_correct = evaluations["compute_control_correct"]
        control_shuffled = evaluations["compute_control_shuffled"]
        router_correct = evaluations["regularized_router_correct"]
        router_shuffled = evaluations["regularized_router_shuffled"]
        control_gap = control_shuffled["lm_loss"] - control_correct["lm_loss"]
        router_gap = router_shuffled["lm_loss"] - router_correct["lm_loss"]
        exact_comparison = exact_comparisons[
            "regularized_router_correct_minus_compute_control_correct"
        ]
        exact = exact_comparison["pass@32"]
        control_geometry = geometry["checkpoints"]["compute_control"]["geometry"]
        router_geometry = geometry["checkpoints"]["regularized_router"]["geometry"]
        gates = {
            "heldout_correct_loss_below_shuffled": router_gap > 0,
            "heldout_loss_gap_above_compute_control": router_gap > control_gap,
            "heldout_correct_pass32_above_shuffled": (
                router_correct["pass_at"]["32"]
                > router_shuffled["pass_at"]["32"]
            ),
            "adds_exact_without_losing_control_exact": bool(
                exact["delta"] > 0
                and exact_comparison["pass@32_unique_candidate"]
                and not exact_comparison["pass@32_unique_control"]
            ),
            "heldout_code_rank_improves_25_percent": (
                router_geometry["centered_effective_rank"]
                >= 1.25 * control_geometry["centered_effective_rank"]
            ),
            "heldout_route_effective_atoms_not_lower": (
                router_geometry["selection_effective_atoms"]
                >= control_geometry["selection_effective_atoms"]
            ),
            "heldout_unique_top1_atoms_increases": (
                router_geometry["unique_top1_atoms"]
                > control_geometry["unique_top1_atoms"]
            ),
        }
        gates["promote_to_value_unfreeze"] = all(gates.values())

    return {
        "format_version": FORMAT_VERSION,
        "experiment": "rma_arc1_heldout_router_screen",
        "protocol": {
            "source": source_info,
            "train": train_info,
            "evaluation": eval_info,
            "split": split_manifest,
            "architecture": ARCH,
            "optimizer_steps": args.steps,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "seed": args.seed,
            "eval_seed": args.eval_seed,
            "bootstrap_samples": args.bootstrap_samples,
            "trainable_substrings": {
                arm.name: list(_trainable_substrings(arm)) for arm in arms
            },
        },
        "runtime_seconds": runtime_seconds,
        "training": {
            arm.name: _training_row(args, arm, audits[arm.name])
            for arm in arms
        },
        "evaluations": evaluations,
        "paired_exact_comparisons": exact_comparisons,
        "candidate_set_comparisons": candidate_comparisons,
        "code_geometry": geometry,
        "gates": gates,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    started = time.perf_counter()
    for name in (
        "train_source",
        "eval_source",
        "train_data",
        "eval_data",
        "source_checkpoint",
        "adapt_root",
        "result_root",
    ):
        setattr(args, name, getattr(args, name).resolve())
    if not torch.cuda.is_available():
        raise RuntimeError("the ARC-1 router screen requires a CUDA GPU")
    split_manifest = build_router_split(
        args.train_source,
        args.eval_source,
        args.train_data,
        args.eval_data,
        holdout_fraction=args.holdout_fraction,
        hash_salt=args.hash_salt,
        eval_batch_size=args.eval_batch_size,
    )
    if split_manifest.get("heldout_cross_task_batch_roll_verified") is not True:
        raise ValueError("held-out evaluation did not verify cross-task code roll")
    source_info = _validate_memory_checkpoint(args.source_checkpoint)
    train_info = _validate_subset(
        args.train_data,
        expected_tasks=len(split_manifest["train_tasks"]),
        expected_puzzles=int(split_manifest["train"]["splits"]["test"]["puzzles"]),
    )
    # The training source has five query views per task.  AIRV32 contributes
    # 33 held-out candidates per task.
    eval_info = _validate_subset(
        args.eval_data,
        expected_tasks=len(split_manifest["heldout_tasks"]),
        expected_puzzles=int(
            split_manifest["heldout"]["splits"]["test"]["puzzles"]
        ),
    )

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
    audits: dict[str, dict[str, Any]] = {}
    for arm in selected_arms:
        try:
            checkpoint = _train_arm(args, arm, env)
            checkpoints[arm.name] = checkpoint
            audits[arm.name] = _frozen_state_audit(
                args.source_checkpoint,
                checkpoint,
                _trainable_substrings(arm),
            )
        except (
            OSError,
            RuntimeError,
            ValueError,
            subprocess.CalledProcessError,
        ) as exc:
            failures[f"train:{arm.name}"] = f"{type(exc).__name__}: {exc}"
            print(f"[rma-router] FAILED train arm={arm.name}: {exc}", flush=True)

    trained_arms = [arm for arm in selected_arms if arm.name in checkpoints]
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
                failures[f"eval:{spec.name}"] = f"{type(exc).__name__}: {exc}"
                print(f"[rma-router] FAILED eval={spec.name}: {exc}", flush=True)

    geometry: dict[str, Any] = {}
    if checkpoints:
        try:
            geometry = _run_geometry(args, checkpoints, env)
        except (
            OSError,
            RuntimeError,
            ValueError,
            subprocess.CalledProcessError,
        ) as exc:
            failures["geometry"] = f"{type(exc).__name__}: {exc}"

    runtime_seconds = time.perf_counter() - started
    if args.skip_eval:
        summary: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "experiment": "rma_arc1_heldout_router_screen",
            "protocol": {
                "source": source_info,
                "train": train_info,
                "evaluation": eval_info,
                "split": split_manifest,
            },
            "runtime_seconds": runtime_seconds,
            "training": {
                arm.name: _training_row(args, arm, audits[arm.name])
                for arm in trained_arms
            },
            "code_geometry": geometry,
            "gates": {},
        }
    else:
        try:
            summary = _build_summary(
                args,
                source_info=source_info,
                train_info=train_info,
                eval_info=eval_info,
                split_manifest=split_manifest,
                arms=trained_arms,
                specs=specs,
                audits=audits,
                geometry=geometry,
                runtime_seconds=runtime_seconds,
            )
        except (OSError, ValueError, KeyError) as exc:
            failures["summary"] = f"{type(exc).__name__}: {exc}"
            summary = {
                "format_version": FORMAT_VERSION,
                "experiment": "rma_arc1_heldout_router_screen",
                "protocol": {
                    "source": source_info,
                    "train": train_info,
                    "evaluation": eval_info,
                    "split": split_manifest,
                },
                "runtime_seconds": runtime_seconds,
            }
    summary["failures"] = failures
    summary_path = args.result_root / "summary.json"
    _write_json(summary_path, summary)
    print(f"[rma-router] summary={summary_path}", flush=True)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
