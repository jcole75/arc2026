#!/usr/bin/env python3
"""Train active tokens on typed, two-step synthetic grid programs."""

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

from models.active_token_workspace import ActiveTokenWorkspace


MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parents[1]
PROTOCOL_PATH = (
    REPO_ROOT
    / "drm"
    / "experiments_to_do"
    / "synthetic_typed_operation_curriculum.md"
)


OP_READ = 0
OP_COMPARE = 1
OP_WRITE = 2
OP_HALT = 3
OP_NAMES = ("read", "compare", "write", "halt")


@dataclass(frozen=True)
class CurriculumConfig:
    grid_side: int = 4
    num_values: int = 8
    hidden_size: int = 256
    num_tokens: int = 4
    rank: int = 32
    holdout_modulus: int = 5

    @property
    def grid_tokens(self) -> int:
        return self.grid_side * self.grid_side


def _normalized_random(rows: int, columns: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(rows, columns, generator=generator)
    return F.normalize(values, dim=-1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FixedSyntheticCodec:
    """A deterministic latent code; no trainable parameters hide failures."""

    def __init__(self, config: CurriculumConfig) -> None:
        self.config = config
        self.position = _normalized_random(
            config.grid_tokens, config.hidden_size, 101
        )
        self.value = _normalized_random(
            config.num_values, config.hidden_size, 103
        )
        self.operation = _normalized_random(4, config.hidden_size, 107)
        self.comparison = _normalized_random(2, config.hidden_size, 109)

    def to(self, device: torch.device) -> "FixedSyntheticCodec":
        self.position = self.position.to(device)
        self.value = self.value.to(device)
        self.operation = self.operation.to(device)
        self.comparison = self.comparison.to(device)
        return self

    def cells(self, values: torch.Tensor) -> torch.Tensor:
        positions = self.position.unsqueeze(0).expand(values.shape[0], -1, -1)
        return positions + self.value[values]

    def task(
        self,
        operation: torch.Tensor,
        source: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.operation[operation]
            + 0.75 * self.position[source]
            + 0.35 * self.position[target]
        )


def _holdout_signature(
    operation: torch.Tensor,
    source: torch.Tensor,
    target: torch.Tensor,
    source_value: torch.Tensor,
    target_value: torch.Tensor,
) -> torch.Tensor:
    return (
        11 * operation
        + 3 * source
        + 5 * target
        + 7 * source_value
        + 13 * target_value
    )


def generate_batch(
    config: CurriculumConfig,
    batch_size: int,
    *,
    split: str,
    generator: torch.Generator,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if split not in {"train", "heldout"}:
        raise ValueError("split must be train or heldout")
    collected: dict[str, list[torch.Tensor]] = {
        key: []
        for key in (
            "operation",
            "source",
            "target",
            "values",
            "equal",
        )
    }
    count = 0
    while count < batch_size:
        proposal = max(2 * (batch_size - count), 64)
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
        equal = torch.randint(0, 2, (proposal,), generator=generator).to(
            torch.bool
        )
        rows = torch.arange(proposal)
        source_value = values[rows, source]
        different = torch.randint(
            1, config.num_values, (proposal,), generator=generator
        )
        compare_target_value = torch.where(
            equal,
            source_value,
            (source_value + different) % config.num_values,
        )
        compare_rows = operation == OP_COMPARE
        values[compare_rows, target[compare_rows]] = compare_target_value[
            compare_rows
        ]
        target_value = values[rows, target]
        signature = _holdout_signature(
            operation, source, target, source_value, target_value
        )
        heldout = signature.remainder(config.holdout_modulus) == 0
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
    batch: dict[str, torch.Tensor], num_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = batch["operation"].shape[0]
    first = torch.full(
        (batch_size, num_tokens),
        OP_HALT,
        device=batch["operation"].device,
        dtype=torch.long,
    )
    second = first.clone()
    active = batch["operation"] != OP_HALT
    first[active, 0] = OP_READ
    second[batch["operation"] == OP_COMPARE, 0] = OP_COMPARE
    second[batch["operation"] == OP_WRITE, 0] = OP_WRITE
    return first, second


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    selected = values[mask]
    return selected.mean() if selected.numel() else values.sum() * 0


def forward_program(
    workspace: ActiveTokenWorkspace,
    codec: FixedSyntheticCodec,
    batch: dict[str, torch.Tensor],
    *,
    teacher_force: bool,
) -> dict[str, torch.Tensor]:
    values = batch["values"].to(torch.long)
    operation = batch["operation"].to(torch.long)
    source = batch["source"].to(torch.long)
    target = batch["target"].to(torch.long)
    cells0 = codec.cells(values)
    task = codec.task(operation, source, target)
    tokens0 = workspace.initialize(cells0, task)
    first_targets, second_targets = teacher_program(
        batch, workspace.num_tokens
    )
    tokens1, residual1, diagnostics1 = workspace.step(
        cells0,
        tokens0,
        task,
        microstep=0,
        teacher_opcode_indices=first_targets if teacher_force else None,
    )
    cells1 = cells0 + residual1
    tokens2, residual2, diagnostics2 = workspace.step(
        cells1,
        tokens1,
        task,
        microstep=1,
        teacher_opcode_indices=second_targets if teacher_force else None,
    )
    cells2 = cells1 + residual2
    rows = torch.arange(values.shape[0], device=values.device)
    source_values = values[rows, source]
    target_values = values[rows, target]
    compare_equal = source_values == target_values
    desired_values = values.clone()
    write_mask = operation == OP_WRITE
    desired_values[write_mask, target[write_mask]] = source_values[write_mask]
    desired_cells = codec.cells(desired_values)
    return {
        "cells0": cells0,
        "cells2": cells2,
        "desired_cells": desired_cells,
        "tokens0": tokens0,
        "tokens1": tokens1,
        "tokens2": tokens2,
        "residual1": residual1,
        "residual2": residual2,
        "diagnostics1": diagnostics1,
        "diagnostics2": diagnostics2,
        "first_targets": first_targets,
        "second_targets": second_targets,
        "source_values": source_values,
        "compare_equal": compare_equal,
    }


def curriculum_loss(
    output: dict[str, Any],
    codec: FixedSyntheticCodec,
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    operation = batch["operation"].to(torch.long)
    source = batch["source"].to(torch.long)
    target = batch["target"].to(torch.long)
    diagnostics1 = output["diagnostics1"]
    diagnostics2 = output["diagnostics2"]
    opcode_loss = F.cross_entropy(
        diagnostics1["opcode_logits"].reshape(-1, 4),
        output["first_targets"].reshape(-1),
    ) + F.cross_entropy(
        diagnostics2["opcode_logits"].reshape(-1, 4),
        output["second_targets"].reshape(-1),
    )
    first_active = operation != OP_HALT
    second_active = (operation == OP_COMPARE) | (operation == OP_WRITE)
    pointer_first = -diagnostics1["pointer_probabilities"][:, 0].clamp_min(
        1e-9
    ).log()[torch.arange(operation.shape[0], device=operation.device), source]
    pointer_second = -diagnostics2["pointer_probabilities"][:, 0].clamp_min(
        1e-9
    ).log()[torch.arange(operation.shape[0], device=operation.device), target]
    pointer_loss = _masked_mean(pointer_first, first_active) + _masked_mean(
        pointer_second, second_active
    )
    update1 = output["tokens1"][:, 0] - output["tokens0"][:, 0]
    read_target = codec.value[output["source_values"]]
    read_error = (update1 - read_target).square().mean(dim=-1)
    read_loss = _masked_mean(read_error, first_active)
    update2 = output["tokens2"][:, 0] - output["tokens1"][:, 0]
    compare_target = codec.comparison[
        output["compare_equal"].to(torch.long)
    ]
    compare_error = (update2 - compare_target).square().mean(dim=-1)
    compare_loss = _masked_mean(compare_error, operation == OP_COMPARE)
    grid_error = (
        output["cells2"] - output["desired_cells"]
    ).square().mean(dim=(1, 2))
    write_loss = _masked_mean(grid_error, operation == OP_WRITE)
    nonwrite_residual = (
        output["residual1"] + output["residual2"]
    ).square().mean(dim=(1, 2))
    no_write_loss = _masked_mean(nonwrite_residual, operation != OP_WRITE)
    loss = (
        opcode_loss
        + 0.5 * pointer_loss
        + 0.5 * read_loss
        + 0.5 * compare_loss
        + 20.0 * write_loss
        + 5.0 * no_write_loss
    )
    return loss, {
        "loss": float(loss.detach()),
        "opcode_loss": float(opcode_loss.detach()),
        "pointer_loss": float(pointer_loss.detach()),
        "read_loss": float(read_loss.detach()),
        "compare_loss": float(compare_loss.detach()),
        "write_loss": float(write_loss.detach()),
        "no_write_loss": float(no_write_loss.detach()),
    }


@torch.no_grad()
def evaluate_curriculum(
    workspace: ActiveTokenWorkspace,
    codec: FixedSyntheticCodec,
    config: CurriculumConfig,
    *,
    examples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    workspace.eval()
    generator = torch.Generator().manual_seed(seed)
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    processed = 0
    while processed < examples:
        size = min(batch_size, examples - processed)
        batch = generate_batch(
            config,
            size,
            split="heldout",
            generator=generator,
            device=device,
        )
        output = forward_program(
            workspace, codec, batch, teacher_force=False
        )
        operation = batch["operation"].to(torch.long)
        source = batch["source"].to(torch.long)
        target = batch["target"].to(torch.long)
        rows = torch.arange(size, device=device)
        predicted_first = output["diagnostics1"]["opcode_indices"][:, 0]
        predicted_second = output["diagnostics2"]["opcode_indices"][:, 0]
        program_correct = (
            (predicted_first == output["first_targets"][:, 0])
            & (predicted_second == output["second_targets"][:, 0])
        )
        active_first = operation != OP_HALT
        active_second = (operation == OP_COMPARE) | (operation == OP_WRITE)
        pointer_first = output["diagnostics1"]["pointer_probabilities"][:, 0].argmax(-1)
        pointer_second = output["diagnostics2"]["pointer_probabilities"][:, 0].argmax(-1)
        pointer_hits = torch.cat(
            (
                (pointer_first[active_first] == source[active_first]),
                (pointer_second[active_second] == target[active_second]),
            )
        )
        update1 = output["tokens1"][:, 0] - output["tokens0"][:, 0]
        read_scores = F.normalize(update1, dim=-1) @ F.normalize(
            codec.value, dim=-1
        ).T
        read_predictions = read_scores.argmax(dim=-1)
        update2 = output["tokens2"][:, 0] - output["tokens1"][:, 0]
        compare_scores = F.normalize(update2, dim=-1) @ F.normalize(
            codec.comparison, dim=-1
        ).T
        compare_predictions = compare_scores.argmax(dim=-1)
        write = operation == OP_WRITE
        target_latent = output["cells2"][rows, target] - codec.position[target]
        write_scores = F.normalize(target_latent, dim=-1) @ F.normalize(
            codec.value, dim=-1
        ).T
        write_predictions = write_scores.argmax(dim=-1)
        halt = operation == OP_HALT
        non_target = torch.ones(
            (size, config.grid_tokens), device=device, dtype=torch.bool
        )
        non_target[rows, target] = False
        collateral = (
            output["cells2"] - output["cells0"]
        )[non_target].to(torch.float32)
        metrics: dict[str, tuple[float, int]] = {
            "program_opcode_accuracy": (
                float(program_correct.sum()), size
            ),
            "pointer_accuracy": (
                float(pointer_hits.sum()), int(pointer_hits.numel())
            ),
            "read_value_accuracy": (
                float(
                    (
                        read_predictions[active_first]
                        == output["source_values"][active_first]
                    ).sum()
                ),
                int(active_first.sum()),
            ),
            "compare_accuracy": (
                float(
                    (
                        compare_predictions[operation == OP_COMPARE]
                        == output["compare_equal"][operation == OP_COMPARE]
                        .to(torch.long)
                    ).sum()
                ),
                int((operation == OP_COMPARE).sum()),
            ),
            "write_value_accuracy": (
                float(
                    (
                        write_predictions[write]
                        == output["source_values"][write]
                    ).sum()
                ),
                int(write.sum()),
            ),
        }
        for name, (value, count) in metrics.items():
            totals[name] = totals.get(name, 0.0) + value
            counts[name] = counts.get(name, 0) + count
        totals["collateral_square_sum"] = totals.get(
            "collateral_square_sum", 0.0
        ) + float(collateral.square().sum())
        counts["collateral_values"] = counts.get(
            "collateral_values", 0
        ) + collateral.numel()
        halt_residual = (
            output["residual1"] + output["residual2"]
        )[halt].to(torch.float32)
        totals["halt_square_sum"] = totals.get("halt_square_sum", 0.0) + float(
            halt_residual.square().sum()
        )
        counts["halt_values"] = counts.get("halt_values", 0) + halt_residual.numel()
        write_residual = output["residual2"][write].to(torch.float32)
        totals["write_square_sum"] = totals.get("write_square_sum", 0.0) + float(
            write_residual.square().sum()
        )
        counts["write_values"] = counts.get("write_values", 0) + write_residual.numel()
        processed += size
    result = {
        name: totals[name] / max(counts[name], 1)
        for name in (
            "program_opcode_accuracy",
            "pointer_accuracy",
            "read_value_accuracy",
            "compare_accuracy",
            "write_value_accuracy",
        )
    }
    result["collateral_rms"] = math.sqrt(
        totals["collateral_square_sum"] / max(counts["collateral_values"], 1)
    )
    result["halt_residual_rms"] = math.sqrt(
        totals["halt_square_sum"] / max(counts["halt_values"], 1)
    )
    result["write_residual_rms"] = math.sqrt(
        totals["write_square_sum"] / max(counts["write_values"], 1)
    )
    return result


def _seed_gate(metrics: dict[str, float]) -> dict[str, bool]:
    gate = {
        "program_opcode_accuracy_at_least_0_95": metrics[
            "program_opcode_accuracy"
        ]
        >= 0.95,
        "pointer_accuracy_at_least_0_90": metrics["pointer_accuracy"] >= 0.90,
        "read_value_accuracy_at_least_0_90": metrics[
            "read_value_accuracy"
        ]
        >= 0.90,
        "compare_accuracy_at_least_0_90": metrics["compare_accuracy"] >= 0.90,
        "write_value_accuracy_at_least_0_85": metrics[
            "write_value_accuracy"
        ]
        >= 0.85,
        "collateral_rms_at_most_0_05": metrics["collateral_rms"] <= 0.05,
        "halt_residual_rms_at_most_0_01": metrics["halt_residual_rms"] <= 0.01,
        "write_residual_is_nonzero": metrics["write_residual_rms"] > 0,
    }
    gate["passed"] = all(gate.values())
    return gate


def train_seed(
    *,
    seed: int,
    config: CurriculumConfig,
    steps: int,
    batch_size: int,
    eval_examples: int,
    learning_rate: float,
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    codec = FixedSyntheticCodec(config).to(device)
    workspace = ActiveTokenWorkspace(
        hidden_size=config.hidden_size,
        grid_tokens=config.grid_tokens,
        num_tokens=config.num_tokens,
        rank=config.rank,
    ).to(device)
    optimizer = torch.optim.AdamW(
        workspace.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    generator = torch.Generator().manual_seed(seed + 10_000)
    started = time.perf_counter()
    last_losses: dict[str, float] = {}
    workspace.train()
    for step in range(1, steps + 1):
        batch = generate_batch(
            config,
            batch_size,
            split="train",
            generator=generator,
            device=device,
        )
        output = forward_program(
            workspace, codec, batch, teacher_force=True
        )
        loss, last_losses = curriculum_loss(output, codec, batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(workspace.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(
                f"[synthetic] seed={seed} step={step}/{steps} "
                f"loss={last_losses['loss']:.6f}",
                flush=True,
            )
    metrics = evaluate_curriculum(
        workspace,
        codec,
        config,
        examples=eval_examples,
        batch_size=batch_size,
        seed=seed + 20_000,
        device=device,
    )
    gate = _seed_gate(metrics)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "workspace.pt"
    torch.save(
        {
            "workspace": workspace.state_dict(),
            "config": asdict(config),
            "codec": {
                "position": codec.position.cpu(),
                "value": codec.value.cpu(),
                "operation": codec.operation.cpu(),
                "comparison": codec.comparison.cpu(),
            },
            "seed": seed,
            "steps": steps,
        },
        checkpoint_path,
    )
    report = {
        "format_version": 1,
        "seed": seed,
        "config": asdict(config),
        "steps": steps,
        "batch_size": batch_size,
        "eval_examples": eval_examples,
        "learning_rate": learning_rate,
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else "CPU"
        ),
        "runtime_seconds": time.perf_counter() - started,
        "last_train_losses": last_losses,
        "heldout_metrics": metrics,
        "gate": gate,
        "checkpoint": str(checkpoint_path.resolve()),
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"seed": seed, "metrics": metrics, "gate": gate}, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-examples", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized:
        raise SystemExit("synthetic curriculum requires --authorized")
    if min(args.steps, args.batch_size, args.eval_examples) <= 0:
        raise SystemExit("steps, batch size, and eval examples must be positive")
    seeds = [int(value) for value in args.seeds.split(",")]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("seeds must be unique")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    config = CurriculumConfig()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "conversation-level synthetic curriculum continuation",
        "seeds": seeds,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "eval_examples": args.eval_examples,
        "learning_rate": args.learning_rate,
        "device": str(device),
        "config": asdict(config),
        "source_sha256": {
            str(path.relative_to(REPO_ROOT)): _sha256(path)
            for path in (
                Path(__file__).resolve(),
                MODEL_ROOT / "models" / "active_token_workspace.py",
                PROTOCOL_PATH,
            )
        },
    }
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        old = {key: value for key, value in existing.items() if key != "created_at_utc"}
        new = {key: value for key, value in manifest.items() if key != "created_at_utc"}
        if old != new:
            raise SystemExit(
                f"synthetic manifest mismatch in existing output root: {manifest_path}"
            )
    else:
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    reports = []
    for seed in seeds:
        report_path = root / f"seed{seed}" / "report.json"
        if report_path.is_file():
            reports.append(json.loads(report_path.read_text(encoding="utf-8")))
            continue
        reports.append(
            train_seed(
                seed=seed,
                config=config,
                steps=args.steps,
                batch_size=args.batch_size,
                eval_examples=args.eval_examples,
                learning_rate=args.learning_rate,
                device=device,
                output_dir=root / f"seed{seed}",
            )
        )
    passed = sum(report["gate"]["passed"] for report in reports)
    summary = {
        "format_version": 1,
        "seeds": seeds,
        "reports": reports,
        "program_gate": {
            "required_passing_seeds": 2,
            "passing_seeds": passed,
            "passed": passed >= 2,
            "decision": (
                "eligible for DRM representation-transfer experiment"
                if passed >= 2
                else "stop before DRM transfer"
            ),
        },
    }
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Active-token synthetic curriculum",
        "",
        "| Seed | Opcode program | Pointer | Read | Compare | Write | Collateral RMS | Halt RMS | Gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for report in reports:
        metrics = report["heldout_metrics"]
        lines.append(
            f"| {report['seed']} | {metrics['program_opcode_accuracy']:.4f} | "
            f"{metrics['pointer_accuracy']:.4f} | {metrics['read_value_accuracy']:.4f} | "
            f"{metrics['compare_accuracy']:.4f} | {metrics['write_value_accuracy']:.4f} | "
            f"{metrics['collateral_rms']:.6f} | {metrics['halt_residual_rms']:.6f} | "
            f"{'PASS' if report['gate']['passed'] else 'fail'} |"
        )
    lines.extend(
        [
            "",
            f"Decision: **{summary['program_gate']['decision']}** "
            f"({passed}/{summary['program_gate']['required_passing_seeds']} passing seeds).",
            "",
        ]
    )
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary["program_gate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
