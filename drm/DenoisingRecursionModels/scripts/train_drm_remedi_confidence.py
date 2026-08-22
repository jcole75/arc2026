#!/usr/bin/env python3
"""Train a RemeDi-style dense confidence head on frozen DRM support states."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F
import wandb

from models.drm_rl import (
    PrismQualityHead,
    inject_backplay_arc_artifacts,
    policy_log_probs,
    remedi_confidence_bce_loss,
    remedi_confidence_targets,
    sample_backplay_arc_states,
    sample_remedi_arc_corruption,
)
from models.losses import IGNORE_LABEL_ID
from pretrain import _get_base_model, create_dataloader, init_train_state
from scripts.train_drm_path_critic_calibration import (
    _filter_rows,
    _task_identifiers,
    deterministic_task_split,
)
from scripts.train_drm_prism_quality import (
    _load_config,
    _sha256,
    quality_calibration_metrics,
)
from train_drm_rl import _batch_stream


QUALITY_TARGET = (
    "RemeDi UPS: 1 for clean visible, 0 for incorrect visible, and "
    "stopgrad P_DRM(gold|state) for MASK cells"
)
BACKPLAY_QUALITY_TARGET = (
    "BackPlay look-back correction: exact visible-cell correctness after "
    "frozen-model artifact transplantation; MASK cells excluded"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--load-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--prompt-batch-size", type=int, default=2)
    parser.add_argument("--replacement-scale", type=float, default=0.1)
    parser.add_argument(
        "--artifact-source",
        choices=("uniform_remedi", "lookback"),
        default="uniform_remedi",
    )
    parser.add_argument("--lookback-step-size", type=float, default=1 / 32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--calibration-prompts", type=int, default=32)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=826101)
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--wandb-project", default="ARC-2026-DRM-RL")
    parser.add_argument("--run-name", default="drm_remedi_confidence_head")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    return parser.parse_args()


@torch.no_grad()
def collect_remedi_sft_examples(
    base_model,
    batch: dict[str, torch.Tensor],
    *,
    replacement_scale: float,
    generator: torch.Generator,
    timestep: float | None = None,
    artifact_source: str = "uniform_remedi",
    lookback_step_size: float = 1 / 32,
) -> dict[str, torch.Tensor]:
    """Build one dense correctness-head state from support labels only."""

    labels = batch["labels"]
    valid = labels.ne(IGNORE_LABEL_ID)
    if not bool(valid.any(dim=1).all()):
        raise ValueError("RemeDi support rows must each contain output cells")
    clean = torch.where(valid, labels, torch.zeros_like(labels))
    mask_token_id = int(base_model.config.mask_token_id)
    train_timesteps = int(base_model.core.masking_scheduler.num_train_timesteps)
    if artifact_source == "uniform_remedi":
        if timestep is None:
            timestep = float(
                torch.rand(
                    (),
                    device=labels.device,
                    generator=generator,
                    dtype=torch.float32,
                )
            )
        if not math.isfinite(timestep) or not 0 <= timestep <= 1:
            raise ValueError("RemeDi batch timestep must lie in [0,1]")
        times = torch.full(
            (labels.shape[0],),
            timestep,
            device=labels.device,
            dtype=torch.float32,
        )
        corruption = sample_remedi_arc_corruption(
            clean,
            valid,
            mask_token_id=mask_token_id,
            timesteps=times,
            replacement_scale=replacement_scale,
            generator=generator,
        )
        training_tokens = corruption.noisy_tokens
        artifact_cells = corruption.incorrect_cells
        loss_cells = valid
    elif artifact_source == "lookback":
        if not math.isfinite(lookback_step_size) or not 0 < lookback_step_size <= 1:
            raise ValueError("BackPlay look-back step size must lie in (0,1]")
        if timestep is None:
            timestep = float(
                torch.rand(
                    (),
                    device=labels.device,
                    generator=generator,
                    dtype=torch.float32,
                )
                * (1.0 - lookback_step_size)
            )
        if (
            not math.isfinite(timestep)
            or not 0 <= timestep <= 1.0 - lookback_step_size
        ):
            raise ValueError("BackPlay later timestep exceeds its valid interval")
        interval = lookback_step_size + float(
            torch.rand(
                (),
                device=labels.device,
                generator=generator,
                dtype=torch.float32,
            )
        ) * (1.0 - timestep - lookback_step_size)
        later_times = torch.full(
            (labels.shape[0],), timestep, device=labels.device
        )
        intervals = torch.full(
            (labels.shape[0],), interval, device=labels.device
        )
        states = sample_backplay_arc_states(
            clean,
            valid,
            mask_token_id=mask_token_id,
            step_size=lookback_step_size,
            later_timesteps=later_times,
            forward_intervals=intervals,
            generator=generator,
        )
        artifact_carry = base_model.initialize_drm_refinement_carry(
            base_model.initial_carry(batch),
            states.more_corrupted_tokens,
            initial_timestep=max(
                1,
                round(
                    float(states.more_corrupted_timesteps[0])
                    * train_timesteps
                ),
            ),
            mask_token_id=mask_token_id,
        )
        _artifact_final, artifact_outputs = base_model(
            carry=artifact_carry, batch=batch
        )
        artifacts = inject_backplay_arc_artifacts(
            states,
            artifact_outputs["logits"].to(torch.float32),
            valid,
            mask_token_id=mask_token_id,
            step_size=lookback_step_size,
            generator=generator,
        )
        training_tokens = artifacts.training_tokens
        artifact_cells = artifacts.selected_cells
        loss_cells = valid & training_tokens.ne(mask_token_id)
    else:
        raise ValueError(f"unknown correction artifact source: {artifact_source}")

    noisy_carry = base_model.initialize_drm_refinement_carry(
        base_model.initial_carry(batch),
        training_tokens,
        initial_timestep=max(1, round(timestep * train_timesteps)),
        mask_token_id=mask_token_id,
    )
    final_carry, outputs = base_model(carry=noisy_carry, batch=batch)
    hidden = final_carry.recurrent_state.decode_latent[
        :, base_model.core.puzzle_emb_len :
    ].to(torch.float32)
    logits = outputs["logits"].to(torch.float32)
    target_bundle = remedi_confidence_targets(
        logits,
        training_tokens,
        clean,
        valid,
        mask_token_id=mask_token_id,
    )

    probabilities = policy_log_probs(
        logits,
        mask_token_id=mask_token_id,
        temperature=1.0,
    ).exp()
    safe_noisy = training_tokens.clamp(
        min=0, max=probabilities.shape[-1] - 1
    )
    current_probability = probabilities.gather(
        -1, safe_noisy.unsqueeze(-1)
    ).squeeze(-1)
    top2 = probabilities.topk(k=2, dim=-1).values
    margin = top2[..., 0] - top2[..., 1]
    log_probabilities = probabilities.clamp_min(1e-12).log()
    negative_entropy = (probabilities * log_probabilities).sum(dim=-1)
    row_groups = torch.arange(
        labels.shape[0], device=labels.device, dtype=torch.long
    ).unsqueeze(1).expand_as(labels)
    task_ids = batch["puzzle_identifiers"].reshape(-1, 1).expand_as(labels)
    visible = target_bundle.clean_cells | target_bundle.incorrect_cells
    return {
        "hidden": hidden[valid],
        "target": target_bundle.targets[valid],
        "loss_mask": loss_cells[valid],
        "visible": visible[valid],
        "artifact": artifact_cells[valid],
        "correct": target_bundle.clean_cells[valid],
        "masked": target_bundle.mask_cells[valid],
        "current_probability": current_probability[valid],
        "top_token_confidence": probabilities.amax(dim=-1)[valid],
        "margin": margin[valid],
        "negative_entropy": negative_entropy[valid],
        "group_ids": row_groups[valid],
        "puzzle_identifiers": task_ids[valid],
        "timestep": torch.tensor(timestep, device=labels.device),
        "clean_count": target_bundle.clean_cells.sum(),
        "incorrect_count": target_bundle.incorrect_cells.sum(),
        "mask_count": target_bundle.mask_cells.sum(),
        "artifact_count": artifact_cells.sum(),
    }


def _merge_examples(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = {
        "hidden",
        "target",
        "loss_mask",
        "visible",
        "artifact",
        "correct",
        "masked",
        "current_probability",
        "top_token_confidence",
        "margin",
        "negative_entropy",
        "group_ids",
        "puzzle_identifiers",
    }
    merged = {key: torch.cat([row[key].cpu() for row in rows]) for key in keys}
    offset = 0
    groups = []
    for row in rows:
        local = row["group_ids"].cpu()
        _unique, inverse = local.unique(sorted=True, return_inverse=True)
        groups.append(inverse + offset)
        offset += int(_unique.numel())
    merged["group_ids"] = torch.cat(groups)
    count = int(merged["target"].numel())
    if any(int(value.shape[0]) != count for value in merged.values()):
        raise RuntimeError("RemeDi calibration fields lost cell alignment")
    return merged


@torch.no_grad()
def remedi_calibration_report(
    head: PrismQualityHead,
    buffer: dict[str, torch.Tensor],
) -> dict[str, object]:
    device = next(head.parameters()).device
    head.eval()
    scores = []
    for start in range(0, int(buffer["hidden"].shape[0]), 8192):
        hidden = buffer["hidden"][start : start + 8192].to(device)
        scores.append(torch.sigmoid(head(hidden.unsqueeze(1)).squeeze(1)).cpu())
    confidence = torch.cat(scores)
    visible = buffer["visible"].bool()
    if not bool(visible.any()):
        raise RuntimeError("RemeDi calibration contains no visible cells")
    scorers = {
        "remedi": confidence,
        "current_probability": buffer["current_probability"],
        "top_token_confidence": buffer["top_token_confidence"],
        "margin": buffer["margin"],
        "negative_entropy": torch.sigmoid(buffer["negative_entropy"]),
    }
    visible_report = {
        name: quality_calibration_metrics(
            score[visible],
            buffer["correct"][visible],
            buffer["group_ids"][visible],
        )
        for name, score in scorers.items()
    }
    artifact = buffer["artifact"].bool() & visible
    ordinary = visible & ~artifact
    artifact_report = {
        cohort: {
            name: quality_calibration_metrics(
                score[cells],
                buffer["correct"][cells],
                buffer["group_ids"][cells],
            )
            for name, score in scorers.items()
        }
        for cohort, cells in (
            ("transplanted_artifacts", artifact),
            ("ordinary_visible", ordinary),
        )
        if bool(cells.any())
    }
    masked = buffer["masked"].bool()
    target = buffer["target"].to(torch.float64)
    soft_report = {
        "all_cell_brier": float((confidence.to(torch.float64) - target).square().mean()),
        "masked_cells": int(masked.sum()),
        "masked_target_mean": (
            float(target[masked].mean()) if bool(masked.any()) else None
        ),
        "masked_brier": (
            float((confidence[masked].to(torch.float64) - target[masked]).square().mean())
            if bool(masked.any())
            else None
        ),
    }
    return {
        "visible_correctness": visible_report,
        "artifact_cohorts": artifact_report,
        "soft_targets": soft_report,
    }


def remedi_confidence_gate(report: dict[str, object]) -> dict[str, object]:
    visible = report["visible_correctness"]
    treatment = visible["remedi"]
    controls = [row for name, row in visible.items() if name != "remedi"]
    control_aucs = [float(row["auc"]) for row in controls if row["auc"] is not None]
    control_recalls = [
        float(row["error_recall_at_one"])
        for row in controls
        if row["error_recall_at_one"] is not None
    ]
    enough = (
        int(treatment["positive_cells"]) >= 20
        and int(treatment["negative_cells"]) >= 20
    )
    passed = bool(
        enough
        and treatment["auc"] is not None
        and treatment["error_recall_at_one"] is not None
        and control_aucs
        and control_recalls
        and float(treatment["auc"]) >= max(control_aucs) + 0.02
        and float(treatment["error_recall_at_one"])
        >= max(control_recalls) + 0.05
        and float(treatment["brier"])
        < min(float(row["brier"]) for row in controls)
    )
    return {
        "passed": passed,
        "enough_clean_and_incorrect_visible_cells": enough,
        "criterion": (
            "at least 20 clean and incorrect held-out visible cells; RemeDi "
            "AUC >= best label-free baseline + 0.02; one-cell error recall >= "
            "best baseline + 0.05; visible-cell Brier < every baseline"
        ),
    }


def _collect_holdout_buffer(
    base_model,
    loader,
    held_out_ids: set[int],
    *,
    args: argparse.Namespace,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    stream = _batch_stream(loader)
    rows = []
    prompts = 0
    attempts = 0
    while prompts < args.calibration_prompts:
        attempts += 1
        if attempts > 10_000:
            raise RuntimeError("could not collect enough held-out RemeDi prompts")
        _set_name, batch, _effective = next(stream)
        batch = _filter_rows(batch, held_out_ids)
        if batch is None:
            continue
        batch = {key: value.cuda() for key, value in batch.items()}
        rows.append(
            collect_remedi_sft_examples(
                base_model,
                batch,
                replacement_scale=args.replacement_scale,
                generator=generator,
                artifact_source=args.artifact_source,
                lookback_step_size=args.lookback_step_size,
            )
        )
        prompts += int(batch["labels"].shape[0])
    return _merge_examples(rows)


def main() -> None:
    args = _parse_args()
    if args.steps <= 0 or args.prompt_batch_size <= 0:
        raise ValueError("RemeDi steps and batch size must be positive")
    if args.checkpoint_interval <= 0 or args.calibration_prompts <= 0:
        raise ValueError("RemeDi checkpoint interval and calibration size must be positive")
    if not math.isfinite(args.replacement_scale) or not 0 <= args.replacement_scale <= 1:
        raise ValueError("RemeDi replacement scale must lie in [0,1]")
    if not math.isfinite(args.lookback_step_size) or not 0 < args.lookback_step_size <= 1:
        raise ValueError("BackPlay look-back step size must lie in (0,1]")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("RemeDi learning rate must be finite and positive")
    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_sha256 = _sha256(args.load_checkpoint)
    if args.expected_checkpoint_sha256 and source_sha256 != args.expected_checkpoint_sha256:
        raise ValueError("RemeDi source checkpoint SHA-256 mismatch")

    training_ids, held_out_ids = deterministic_task_split(
        _task_identifiers(args.data_path),
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
    )
    task_split = {
        "training_task_identifiers": training_ids,
        "held_out_task_identifiers": held_out_ids,
        "holdout_unit": "whole puzzle identifier/task",
        "query_labels_loaded": False,
    }
    (args.output_dir / "confidence_task_split.json").write_text(
        json.dumps(task_split, indent=2, sort_keys=True) + "\n"
    )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    config = _load_config(args)
    augmentation_contract = {
        key: bool(getattr(config, key))
        for key in (
            "augment_train",
            "augment_dihedral",
            "augment_color",
            "augment_translate",
        )
    }
    if not all(augmentation_contract.values()):
        raise ValueError(
            "RemeDi confidence training requires complete dynamic online "
            "dihedral, color, and translation augmentations"
        )
    loader, metadata = create_dataloader(
        config,
        "train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=args.prompt_batch_size,
    )
    holdout_config = config.model_copy(deep=True)
    holdout_config.seed = args.seed + 10_000_003
    holdout_loader, _ = create_dataloader(
        holdout_config,
        "train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=args.prompt_batch_size,
    )
    train_state = init_train_state(config, metadata, rank=0, world_size=1)
    train_state.model.requires_grad_(False)
    train_state.model.eval()
    base_model = _get_base_model(train_state.model)
    head = PrismQualityHead(int(config.arch.hidden_size)).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate)
    quality_target = (
        BACKPLAY_QUALITY_TARGET
        if args.artifact_source == "lookback"
        else QUALITY_TARGET
    )

    holdout_generator = torch.Generator(device="cuda")
    holdout_generator.manual_seed(args.seed + 20_000_003)
    holdout_buffer = _collect_holdout_buffer(
        base_model,
        holdout_loader,
        set(held_out_ids),
        args=args,
        generator=holdout_generator,
    )
    torch.save(holdout_buffer, args.output_dir / "held_out_support_buffer.pt")

    protocol = {
        "algorithm": (
            "BackPlay look-back correctness SFT; frozen DRM head-only adaptation"
            if args.artifact_source == "lookback"
            else "RemeDi dense UPS SFT; frozen DRM head-only adaptation"
        ),
        "paper": (
            "https://arxiv.org/abs/2601.06428"
            if args.artifact_source == "lookback"
            else "https://arxiv.org/abs/2509.23653"
        ),
        "official_code_commit": (
            None
            if args.artifact_source == "lookback"
            else "2e1b19d34db09e345898f6c5b6ed60418659821a"
        ),
        "source_audit": (
            "BackPlay arXiv:2601.06428v3 source, Algorithm 1"
            if args.artifact_source == "lookback"
            else "RemeDi official implementation and paper"
        ),
        "source_checkpoint": str(args.load_checkpoint.resolve()),
        "source_checkpoint_sha256": source_sha256,
        "source_config": str(args.source_config.resolve()),
        "data_path": str(args.data_path.resolve()),
        "data_split": "train/support only",
        "task_split": task_split,
        "dynamic_online_augmentation": augmentation_contract,
        "steps": args.steps,
        "prompt_batch_size": args.prompt_batch_size,
        "mask_ratio": "rho_mask=t, one uniform t per dynamic batch",
        "incorrect_visible_ratio": (
            None
            if args.artifact_source == "lookback"
            else "rho_incorrect=4*r*t*(1-t)"
        ),
        "replacement_scale_r": (
            None if args.artifact_source == "lookback" else args.replacement_scale
        ),
        "artifact_source": args.artifact_source,
        "lookback_step_size": args.lookback_step_size,
        "lookback_timestep_semantics": (
            "one shared t and t-prime per dynamic ARC batch; nested absorbing masks"
            if args.artifact_source == "lookback"
            else None
        ),
        "learning_rate": args.learning_rate,
        "drm_parameter_updates": 0,
        "head_parameters": sum(parameter.numel() for parameter in head.parameters()),
        "quality_target": quality_target,
        "promotion_use": (
            "initialize a confidence/remasking policy before any trajectory RL"
        ),
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n"
    )
    run = wandb.init(
        project=args.wandb_project,
        name=args.run_name,
        config=protocol,
        settings=wandb.Settings(_disable_stats=True),
    )
    stream = _batch_stream(loader)
    generator = torch.Generator(device="cuda")
    generator.manual_seed(args.seed + 30_000_003)
    training_id_set = set(training_ids)
    milestones = []
    started = time.monotonic()

    for step in range(1, args.steps + 1):
        while True:
            _set_name, batch, _effective = next(stream)
            batch = _filter_rows(batch, training_id_set)
            if batch is not None:
                break
        batch = {key: value.cuda() for key, value in batch.items()}
        examples = collect_remedi_sft_examples(
            base_model,
            batch,
            replacement_scale=args.replacement_scale,
            generator=generator,
            artifact_source=args.artifact_source,
            lookback_step_size=args.lookback_step_size,
        )
        if not set(int(value) for value in examples["puzzle_identifiers"].tolist()) <= training_id_set:
            raise RuntimeError("RemeDi update contains a held-out task")
        head.train()
        optimizer.zero_grad(set_to_none=True)
        confidence_logits = head(examples["hidden"].detach().unsqueeze(1)).squeeze(1)
        loss = remedi_confidence_bce_loss(
            confidence_logits,
            examples["target"],
            examples["loss_mask"],
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        probabilities = torch.sigmoid(confidence_logits.detach())
        visible = examples["visible"]
        metrics = {
            "train/loss": float(loss.detach()),
            "train/timestep": float(examples["timestep"]),
            "train/target_mean": float(examples["target"].mean()),
            "train/clean_cells": int(examples["clean_count"]),
            "train/incorrect_cells": int(examples["incorrect_count"]),
            "train/mask_cells": int(examples["mask_count"]),
            "train/artifact_cells": int(examples["artifact_count"]),
            "train/visible_accuracy": (
                float(
                    ((probabilities[visible] >= 0.5) == examples["correct"][visible])
                    .to(torch.float32)
                    .mean()
                )
                if bool(visible.any())
                else 0.0
            ),
            "train/steps_per_second": step / max(time.monotonic() - started, 1e-9),
        }
        if step % args.checkpoint_interval == 0 or step == args.steps:
            report = remedi_calibration_report(head, holdout_buffer)
            gate = remedi_confidence_gate(report)
            checkpoint = args.output_dir / f"confidence_step_{step}.pt"
            payload = {
                "step": step,
                "quality_head_state_dict": head.state_dict(),
                "quality_head_config": {"hidden_size": int(config.arch.hidden_size)},
                "source_checkpoint": str(args.load_checkpoint.resolve()),
                "source_checkpoint_sha256": source_sha256,
                "quality_target": quality_target,
                "task_split": task_split,
                "training_config": protocol,
                "calibration_report": report,
                "quality_gate": gate,
            }
            torch.save(payload, checkpoint)
            milestones.append(
                {
                    "step": step,
                    "checkpoint": str(checkpoint),
                    "report": report,
                    "quality_gate": gate,
                }
            )
            for scorer, values in report["visible_correctness"].items():
                for name, value in values.items():
                    if value is not None:
                        metrics[f"calibration/{scorer}/{name}"] = float(value)
            for name, value in report["soft_targets"].items():
                if value is not None:
                    metrics[f"calibration/soft/{name}"] = float(value)
            for cohort, cohort_report in report["artifact_cohorts"].items():
                for scorer, values in cohort_report.items():
                    for name, value in values.items():
                        if value is not None:
                            metrics[
                                f"calibration/{cohort}/{scorer}/{name}"
                            ] = float(value)
        run.log(metrics, step=step)
        if step == 1 or step % 10 == 0:
            print(
                f"[remedi-confidence] step={step}/{args.steps} "
                f"loss={metrics['train/loss']:.5f} "
                f"t={metrics['train/timestep']:.3f} "
                f"wrong={metrics['train/incorrect_cells']}",
                flush=True,
            )

    def rank(row: dict[str, object]) -> tuple[float, ...]:
        metrics = row["report"]["visible_correctness"]["remedi"]
        return (
            float(bool(row["quality_gate"]["passed"])),
            float(metrics["auc"] if metrics["auc"] is not None else -1),
            float(
                metrics["error_recall_at_one"]
                if metrics["error_recall_at_one"] is not None
                else -1
            ),
            -float(metrics["brier"]),
        )

    winner = max(milestones, key=rank)
    summary = {
        "protocol": protocol,
        "milestones": milestones,
        "winner": winner,
        "quality_gate": winner["quality_gate"],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    marker = (
        "REMEDI_CONFIDENCE_GATE_PASSED"
        if winner["quality_gate"]["passed"]
        else "REMEDI_CONFIDENCE_GATE_REJECTED"
    )
    (args.output_dir / marker).touch()
    (args.output_dir / "REMEDI_CONFIDENCE_TRAINING_COMPLETE").touch()
    run.finish()


if __name__ == "__main__":
    main()
