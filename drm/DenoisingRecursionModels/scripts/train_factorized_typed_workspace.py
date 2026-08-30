#!/usr/bin/env python3
"""Train and evaluate the preregistered factorized typed workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.factorized_typed_workspace import FactorizedTypedWorkspace


MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parents[1]
PROTOCOL_PATH = (
    REPO_ROOT / "drm" / "experiments_to_do" / "factorized_typed_workspace_program.md"
)
LOCKED_BASELINE = (
    MODEL_ROOT / "results" / "active_token_synthetic_20260810_v1" / "summary.json"
)

OP_READ = 0
OP_COMPARE = 1
OP_WRITE = 2
OP_HALT = 3
CORNER_POSITIONS = (0, 3, 12, 15)
HELDOUT_DISPLACEMENTS = ((1, 1), (2, 3), (3, 2))


@dataclass(frozen=True)
class FactorizedConfig:
    grid_side: int = 4
    num_values: int = 8
    control_size: int = 128
    position_size: int = 64
    value_size: int = 64
    num_tokens: int = 4
    rank: int = 32

    @property
    def grid_tokens(self) -> int:
        return self.grid_side * self.grid_side

    @property
    def hidden_size(self) -> int:
        return self.control_size + self.position_size + self.value_size


def _normalized_random(rows: int, columns: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(rows, columns, generator=generator), dim=-1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FactorizedCodec:
    """Fixed factorized latent code used to expose structural generalization."""

    def __init__(self, config: FactorizedConfig) -> None:
        self.config = config
        self.position = _normalized_random(
            config.grid_tokens, config.position_size, 211
        )
        self.value = _normalized_random(config.num_values, config.value_size, 223)
        self.operation = _normalized_random(4, config.control_size, 227)

    def to(self, device: torch.device) -> "FactorizedCodec":
        self.position = self.position.to(device)
        self.value = self.value.to(device)
        self.operation = self.operation.to(device)
        return self

    def cells(self, values: torch.Tensor) -> torch.Tensor:
        batch_size = values.shape[0]
        control = self.value.new_zeros(
            (batch_size, self.config.grid_tokens, self.config.control_size)
        )
        position = self.position.unsqueeze(0).expand(batch_size, -1, -1)
        return torch.cat((control, position, self.value[values]), dim=-1)

    def task(
        self, operation: torch.Tensor, source: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.operation[operation],
            self.position[source],
            self.position[target],
        )


def family_masks(
    config: FactorizedConfig,
    operation: torch.Tensor,
    source: torch.Tensor,
    target: torch.Tensor,
    source_value: torch.Tensor,
    target_value: torch.Tensor,
) -> dict[str, torch.Tensor]:
    source_row, source_col = source // config.grid_side, source % config.grid_side
    target_row, target_col = target // config.grid_side, target % config.grid_side
    delta_row = (target_row - source_row).remainder(config.grid_side)
    delta_col = (target_col - source_col).remainder(config.grid_side)
    read_corner = (operation == OP_READ) & torch.isin(
        source, source.new_tensor(CORNER_POSITIONS)
    )
    displacement = torch.zeros_like(operation, dtype=torch.bool)
    for row, column in HELDOUT_DISPLACEMENTS:
        displacement |= (delta_row == row) & (delta_col == column)
    compare_or_write = (operation == OP_COMPARE) | (operation == OP_WRITE)
    displacement &= compare_or_write
    same_parity_unequal = (
        compare_or_write
        & (source_value != target_value)
        & (source_value.remainder(2) == target_value.remainder(2))
    )
    halt_nuisance = (operation == OP_HALT) & (
        (source + target).remainder(config.grid_side) == 0
    )
    return {
        "read_corner": read_corner,
        "displacement": displacement,
        "same_parity_unequal": same_parity_unequal,
        "halt_nuisance": halt_nuisance,
    }


def generate_batch(
    config: FactorizedConfig,
    batch_size: int,
    *,
    split: str,
    generator: torch.Generator,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if split not in {"train", "heldout"}:
        raise ValueError("split must be train or heldout")
    keys = ("operation", "source", "target", "values", "equal")
    collected: dict[str, list[torch.Tensor]] = {key: [] for key in keys}
    count = 0
    while count < batch_size:
        proposal = max(3 * (batch_size - count), 128)
        operation = torch.randint(0, 4, (proposal,), generator=generator)
        source = torch.randint(
            0, config.grid_tokens, (proposal,), generator=generator
        )
        target = torch.randint(
            0, config.grid_tokens - 1, (proposal,), generator=generator
        )
        target = target + (target >= source).to(torch.long)
        values = torch.randint(
            0,
            config.num_values,
            (proposal, config.grid_tokens),
            generator=generator,
        )
        equal = torch.randint(0, 2, (proposal,), generator=generator).bool()
        rows = torch.arange(proposal)
        source_value = values[rows, source]
        different = torch.randint(
            1, config.num_values, (proposal,), generator=generator
        )
        compare_target = torch.where(
            equal, source_value, (source_value + different) % config.num_values
        )
        compare_rows = operation == OP_COMPARE
        values[compare_rows, target[compare_rows]] = compare_target[compare_rows]
        target_value = values[rows, target]
        masks = family_masks(
            config, operation, source, target, source_value, target_value
        )
        heldout = torch.stack(tuple(masks.values()), dim=0).any(dim=0)
        keep = heldout if split == "heldout" else ~heldout
        take = min(int(keep.sum()), batch_size - count)
        if take == 0:
            continue
        indices = keep.nonzero(as_tuple=False).squeeze(1)[:take]
        for key, value in (
            ("operation", operation),
            ("source", source),
            ("target", target),
            ("values", values),
            ("equal", equal),
        ):
            collected[key].append(value.index_select(0, indices))
        count += take
    return {
        key: torch.cat(parts, dim=0).to(device)
        for key, parts in collected.items()
    }


def teacher_program(
    operation: torch.Tensor, num_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    first = torch.full(
        (operation.shape[0], num_tokens),
        OP_HALT,
        device=operation.device,
        dtype=torch.long,
    )
    second = first.clone()
    first[operation != OP_HALT, 0] = OP_READ
    second[operation == OP_COMPARE, 0] = OP_COMPARE
    second[operation == OP_WRITE, 0] = OP_WRITE
    return first, second


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    selected = values[mask]
    return selected.mean() if selected.numel() else values.sum() * 0


def forward_program(
    workspace: FactorizedTypedWorkspace,
    codec: FactorizedCodec,
    batch: dict[str, torch.Tensor],
    *,
    teacher_force: bool,
) -> dict[str, Any]:
    operation = batch["operation"].long()
    source = batch["source"].long()
    target = batch["target"].long()
    values = batch["values"].long()
    task_control, source_position, target_position = codec.task(
        operation, source, target
    )
    cells0 = codec.cells(values)
    control0, value0 = workspace.initialize(cells0, task_control)
    first_targets, second_targets = teacher_program(
        operation, workspace.num_tokens
    )
    control1, value1, residual1, diagnostics1 = workspace.step(
        cells0,
        control0,
        value0,
        task_control,
        source_position,
        target_position,
        microstep=0,
        teacher_opcode_indices=first_targets if teacher_force else None,
    )
    cells1 = cells0 + residual1
    control2, value2, residual2, diagnostics2 = workspace.step(
        cells1,
        control1,
        value1,
        task_control,
        source_position,
        target_position,
        microstep=1,
        teacher_opcode_indices=second_targets if teacher_force else None,
    )
    cells2 = cells1 + residual2
    final_cell_value_logits = workspace.cell_value_classifier(
        cells2[..., workspace.value_slice]
    )
    rows = torch.arange(values.shape[0], device=values.device)
    source_values = values[rows, source]
    target_values = values[rows, target]
    desired_values = values.clone()
    write = operation == OP_WRITE
    desired_values[write, target[write]] = source_values[write]
    return {
        "cells0": cells0,
        "cells2": cells2,
        "desired_cells": codec.cells(desired_values),
        "control0": control0,
        "control1": control1,
        "control2": control2,
        "value0": value0,
        "value1": value1,
        "value2": value2,
        "residual1": residual1,
        "residual2": residual2,
        "diagnostics1": diagnostics1,
        "diagnostics2": diagnostics2,
        "final_cell_value_logits": final_cell_value_logits,
        "first_targets": first_targets,
        "second_targets": second_targets,
        "source_values": source_values,
        "target_values": target_values,
        "compare_equal": source_values == target_values,
    }


def curriculum_loss(
    output: dict[str, Any], batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, dict[str, float]]:
    operation = batch["operation"].long()
    source = batch["source"].long()
    target = batch["target"].long()
    values = batch["values"].long()
    rows = torch.arange(operation.shape[0], device=operation.device)
    first = output["diagnostics1"]
    second = output["diagnostics2"]
    opcode_loss = F.cross_entropy(
        first["opcode_logits"].reshape(-1, 4), output["first_targets"].reshape(-1)
    ) + F.cross_entropy(
        second["opcode_logits"].reshape(-1, 4), output["second_targets"].reshape(-1)
    )
    active_first = operation != OP_HALT
    active_second = (operation == OP_COMPARE) | (operation == OP_WRITE)
    pointer_first = -first["pointer_probabilities"][:, 0].clamp_min(1e-9).log()[
        rows, source
    ]
    pointer_second = -second["pointer_probabilities"][:, 0].clamp_min(1e-9).log()[
        rows, target
    ]
    pointer_loss = _masked_mean(pointer_first, active_first) + _masked_mean(
        pointer_second, active_second
    )
    bottleneck_loss = F.cross_entropy(
        first["cell_value_logits"].reshape(-1, first["cell_value_logits"].shape[-1]),
        values.reshape(-1),
    )
    read_loss = _masked_mean(
        F.cross_entropy(output["value1"][:, 0], output["source_values"], reduction="none"),
        active_first,
    )
    compare_loss = _masked_mean(
        F.cross_entropy(
            second["equality_logits"][:, 0],
            output["compare_equal"].long(),
            reduction="none",
        ),
        operation == OP_COMPARE,
    )
    grid_error = (output["cells2"] - output["desired_cells"]).square().mean((1, 2))
    write_loss = _masked_mean(grid_error, operation == OP_WRITE)
    final_target_logits = output["final_cell_value_logits"][rows, target]
    write_class_loss = _masked_mean(
        F.cross_entropy(
            final_target_logits, output["source_values"], reduction="none"
        ),
        operation == OP_WRITE,
    )
    nonwrite_error = (output["residual1"] + output["residual2"]).square().mean((1, 2))
    no_write_loss = _masked_mean(nonwrite_error, operation != OP_WRITE)
    loss = (
        opcode_loss
        + 0.5 * pointer_loss
        + 0.5 * bottleneck_loss
        + 0.5 * read_loss
        + 0.5 * compare_loss
        + 20.0 * write_loss
        + 0.5 * write_class_loss
        + 5.0 * no_write_loss
    )
    components = {
        "loss": loss,
        "opcode_loss": opcode_loss,
        "pointer_loss": pointer_loss,
        "bottleneck_loss": bottleneck_loss,
        "read_loss": read_loss,
        "compare_loss": compare_loss,
        "write_loss": write_loss,
        "write_class_loss": write_class_loss,
        "no_write_loss": no_write_loss,
    }
    return loss, {name: float(value.detach()) for name, value in components.items()}


def _confusion_update(
    matrix: torch.Tensor, truth: torch.Tensor, prediction: torch.Tensor
) -> None:
    if truth.numel() == 0:
        return
    classes = matrix.shape[0]
    counts = torch.bincount(
        (truth.to(torch.long) * classes + prediction.to(torch.long)).cpu(),
        minlength=classes * classes,
    ).reshape(classes, classes)
    matrix += counts


@torch.no_grad()
def evaluate_curriculum(
    workspace: FactorizedTypedWorkspace,
    codec: FactorizedCodec,
    config: FactorizedConfig,
    *,
    split: str,
    examples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    workspace.eval()
    generator = torch.Generator().manual_seed(seed)
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    confusion = {
        "cell": torch.zeros(config.num_values, config.num_values, dtype=torch.long),
        "read": torch.zeros(config.num_values, config.num_values, dtype=torch.long),
        "compare": torch.zeros(2, 2, dtype=torch.long),
        "write": torch.zeros(config.num_values, config.num_values, dtype=torch.long),
    }

    def add(name: str, hits: torch.Tensor) -> None:
        totals[name] = totals.get(name, 0.0) + float(hits.sum())
        counts[name] = counts.get(name, 0) + hits.numel()

    processed = 0
    while processed < examples:
        size = min(batch_size, examples - processed)
        batch = generate_batch(
            config, size, split=split, generator=generator, device=device
        )
        output = forward_program(workspace, codec, batch, teacher_force=False)
        operation = batch["operation"].long()
        source = batch["source"].long()
        target = batch["target"].long()
        values = batch["values"].long()
        rows = torch.arange(size, device=device)
        active_first = operation != OP_HALT
        active_second = (operation == OP_COMPARE) | (operation == OP_WRITE)
        first = output["diagnostics1"]
        second = output["diagnostics2"]
        program = (
            (first["opcode_indices"][:, 0] == output["first_targets"][:, 0])
            & (second["opcode_indices"][:, 0] == output["second_targets"][:, 0])
        )
        pointer_hits = torch.cat(
            (
                first["pointer_probabilities"][:, 0].argmax(-1)[active_first]
                == source[active_first],
                second["pointer_probabilities"][:, 0].argmax(-1)[active_second]
                == target[active_second],
            )
        )
        cell_prediction = first["cell_value_logits"].argmax(-1)
        read_prediction = output["value1"][:, 0].argmax(-1)
        compare_prediction = second["equality_logits"][:, 0].argmax(-1)
        final_value = output["cells2"][..., workspace.value_slice]
        write_prediction = (
            F.normalize(final_value[rows, target], dim=-1)
            @ F.normalize(codec.value, dim=-1).T
        ).argmax(-1)
        write = operation == OP_WRITE
        compare = operation == OP_COMPARE
        add("program_opcode_accuracy", program)
        add("pointer_accuracy", pointer_hits)
        add("cell_value_accuracy", cell_prediction == values)
        add(
            "read_value_accuracy",
            read_prediction[active_first] == output["source_values"][active_first],
        )
        add(
            "compare_accuracy",
            compare_prediction[compare] == output["compare_equal"][compare].long(),
        )
        add(
            "write_value_accuracy",
            write_prediction[write] == output["source_values"][write],
        )
        _confusion_update(confusion["cell"], values.reshape(-1), cell_prediction.reshape(-1))
        _confusion_update(
            confusion["read"],
            output["source_values"][active_first],
            read_prediction[active_first],
        )
        _confusion_update(
            confusion["compare"],
            output["compare_equal"][compare].long(),
            compare_prediction[compare],
        )
        _confusion_update(
            confusion["write"],
            output["source_values"][write],
            write_prediction[write],
        )
        masks = family_masks(
            config,
            operation,
            source,
            target,
            output["source_values"],
            output["target_values"],
        )
        add(
            "stratum_read_corner_read_accuracy",
            (read_prediction == output["source_values"])[masks["read_corner"]],
        )
        for family in ("displacement", "same_parity_unequal"):
            family_compare = masks[family] & compare
            family_write = masks[family] & write
            add(
                f"stratum_{family}_compare_accuracy",
                (compare_prediction == output["compare_equal"].long())[family_compare],
            )
            add(
                f"stratum_{family}_write_accuracy",
                (write_prediction == output["source_values"])[family_write],
            )
        add("stratum_halt_nuisance_program_accuracy", program[masks["halt_nuisance"]])
        non_target = torch.ones(
            (size, config.grid_tokens), dtype=torch.bool, device=device
        )
        non_target[rows, target] = False
        collateral = (output["cells2"] - output["cells0"])[non_target].float()
        totals["collateral_square_sum"] = totals.get("collateral_square_sum", 0.0) + float(
            collateral.square().sum()
        )
        counts["collateral_values"] = counts.get("collateral_values", 0) + collateral.numel()
        halt = operation == OP_HALT
        halt_residual = (output["residual1"] + output["residual2"])[halt].float()
        totals["halt_square_sum"] = totals.get("halt_square_sum", 0.0) + float(
            halt_residual.square().sum()
        )
        counts["halt_values"] = counts.get("halt_values", 0) + halt_residual.numel()
        write_residual = output["residual2"][write].float()
        totals["write_square_sum"] = totals.get("write_square_sum", 0.0) + float(
            write_residual.square().sum()
        )
        counts["write_values"] = counts.get("write_values", 0) + write_residual.numel()
        processed += size
    metrics = {
        name: totals[name] / counts[name]
        for name in totals
        if name not in {"collateral_square_sum", "halt_square_sum", "write_square_sum"}
        and counts.get(name, 0) > 0
    }
    metrics["collateral_rms"] = math.sqrt(
        totals["collateral_square_sum"] / max(counts["collateral_values"], 1)
    )
    metrics["halt_residual_rms"] = math.sqrt(
        totals["halt_square_sum"] / max(counts["halt_values"], 1)
    )
    metrics["write_residual_rms"] = math.sqrt(
        totals["write_square_sum"] / max(counts["write_values"], 1)
    )
    return {
        "split": split,
        "examples": examples,
        "metrics": metrics,
        "counts": counts,
        "confusion_matrices": {
            name: matrix.tolist() for name, matrix in confusion.items()
        },
    }


def seed_gate(metrics: dict[str, float]) -> dict[str, bool]:
    gate = {
        "program_opcode_accuracy_at_least_0_98": metrics["program_opcode_accuracy"] >= 0.98,
        "pointer_accuracy_at_least_0_95": metrics["pointer_accuracy"] >= 0.95,
        "cell_value_accuracy_at_least_0_98": metrics["cell_value_accuracy"] >= 0.98,
        "read_value_accuracy_at_least_0_98": metrics["read_value_accuracy"] >= 0.98,
        "compare_accuracy_at_least_0_98": metrics["compare_accuracy"] >= 0.98,
        "write_value_accuracy_at_least_0_95": metrics["write_value_accuracy"] >= 0.95,
        "collateral_rms_at_most_0_02": metrics["collateral_rms"] <= 0.02,
        "halt_residual_rms_at_most_0_0001": metrics["halt_residual_rms"] <= 0.0001,
        "write_residual_is_nonzero": metrics["write_residual_rms"] > 0,
    }
    for name, value in metrics.items():
        if name.startswith("stratum_") and name.endswith("_accuracy"):
            gate[f"{name}_at_least_0_90"] = value >= 0.90
    gate["passed"] = all(gate.values())
    return gate


def train_seed(
    *,
    seed: int,
    config: FactorizedConfig,
    steps: int,
    batch_size: int,
    train_eval_examples: int,
    eval_examples: int,
    learning_rate: float,
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    codec = FactorizedCodec(config).to(device)
    workspace = FactorizedTypedWorkspace(
        control_size=config.control_size,
        position_size=config.position_size,
        value_size=config.value_size,
        grid_tokens=config.grid_tokens,
        num_values=config.num_values,
        num_tokens=config.num_tokens,
        rank=config.rank,
    ).to(device)
    optimizer = torch.optim.AdamW(
        workspace.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    generator = torch.Generator().manual_seed(seed + 30_000)
    started = time.perf_counter()
    last_losses: dict[str, float] = {}
    workspace.train()
    for step in range(1, steps + 1):
        batch = generate_batch(
            config, batch_size, split="train", generator=generator, device=device
        )
        output = forward_program(workspace, codec, batch, teacher_force=True)
        loss, last_losses = curriculum_loss(output, batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(workspace.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(
                f"[factorized] seed={seed} step={step}/{steps} loss={last_losses['loss']:.6f}",
                flush=True,
            )
    in_family = evaluate_curriculum(
        workspace,
        codec,
        config,
        split="train",
        examples=train_eval_examples,
        batch_size=batch_size,
        seed=seed + 40_000,
        device=device,
    )
    heldout = evaluate_curriculum(
        workspace,
        codec,
        config,
        split="heldout",
        examples=eval_examples,
        batch_size=batch_size,
        seed=seed + 50_000,
        device=device,
    )
    gate = seed_gate(heldout["metrics"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "workspace.pt"
    torch.save(
        {
            "workspace": workspace.state_dict(),
            "config": asdict(config),
            "codec": {
                "position": codec.position.cpu(),
                "value": codec.value.cpu(),
                "operation": codec.operation.cpu(),
            },
            "seed": seed,
            "steps": steps,
        },
        checkpoint,
    )
    report = {
        "format_version": 1,
        "seed": seed,
        "config": asdict(config),
        "steps": steps,
        "batch_size": batch_size,
        "train_eval_examples": train_eval_examples,
        "eval_examples": eval_examples,
        "learning_rate": learning_rate,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "runtime_seconds": time.perf_counter() - started,
        "last_train_losses": last_losses,
        "in_family": in_family,
        "heldout": heldout,
        "gate": gate,
        "checkpoint": str(checkpoint.resolve()),
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"seed": seed, "heldout": heldout["metrics"], "gate": gate}, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--seeds", default="52,53,54")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-eval-examples", type=int, default=4096)
    parser.add_argument("--eval-examples", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized:
        raise SystemExit("factorized curriculum requires --authorized")
    if min(
        args.steps,
        args.batch_size,
        args.train_eval_examples,
        args.eval_examples,
    ) <= 0:
        raise SystemExit("step, batch, and evaluation counts must be positive")
    seeds = [int(value) for value in args.seeds.split(",")]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("seeds must be unique")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    config = FactorizedConfig()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source_paths = (
        Path(__file__).resolve(),
        MODEL_ROOT / "models" / "factorized_typed_workspace.py",
        PROTOCOL_PATH,
        LOCKED_BASELINE,
    )
    if not all(path.is_file() for path in source_paths):
        missing = [str(path) for path in source_paths if not path.is_file()]
        raise SystemExit(f"missing manifest input: {missing}")
    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "user replied Go to factorized typed-workspace goal",
        "seeds": seeds,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "train_eval_examples": args.train_eval_examples,
        "eval_examples": args.eval_examples,
        "learning_rate": args.learning_rate,
        "device": str(device),
        "config": asdict(config),
        "source_sha256": {
            str(path.relative_to(REPO_ROOT)): _sha256(path) for path in source_paths
        },
    }
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        old = {key: value for key, value in existing.items() if key != "created_at_utc"}
        new = {key: value for key, value in manifest.items() if key != "created_at_utc"}
        if old != new:
            raise SystemExit(f"manifest mismatch in existing output root: {manifest_path}")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    reports = []
    for seed in seeds:
        report_path = root / f"seed{seed}" / "report.json"
        if report_path.is_file():
            reports.append(json.loads(report_path.read_text(encoding="utf-8")))
        else:
            reports.append(
                train_seed(
                    seed=seed,
                    config=config,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    train_eval_examples=args.train_eval_examples,
                    eval_examples=args.eval_examples,
                    learning_rate=args.learning_rate,
                    device=device,
                    output_dir=root / f"seed{seed}",
                )
            )
    passing = sum(report["gate"]["passed"] for report in reports)
    summary = {
        "format_version": 1,
        "seeds": seeds,
        "reports": reports,
        "program_gate": {
            "required_passing_seeds": 2,
            "passing_seeds": passing,
            "passed": passing >= 2,
            "decision": (
                "eligible for preregistered disjoint ARC alignment"
                if passing >= 2
                else "stop before ARC alignment"
            ),
        },
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Factorized typed-workspace curriculum",
        "",
        "| Seed | Opcode | Pointer | Cell value | Read | Compare | Write | Collateral RMS | Gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for report in reports:
        metrics = report["heldout"]["metrics"]
        lines.append(
            f"| {report['seed']} | {metrics['program_opcode_accuracy']:.4f} | "
            f"{metrics['pointer_accuracy']:.4f} | {metrics['cell_value_accuracy']:.4f} | "
            f"{metrics['read_value_accuracy']:.4f} | {metrics['compare_accuracy']:.4f} | "
            f"{metrics['write_value_accuracy']:.4f} | {metrics['collateral_rms']:.6f} | "
            f"{'PASS' if report['gate']['passed'] else 'fail'} |"
        )
    lines.extend(
        (
            "",
            f"Decision: **{summary['program_gate']['decision']}** "
            f"({passing}/{summary['program_gate']['required_passing_seeds']} passing seeds).",
            "",
        )
    )
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary["program_gate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
