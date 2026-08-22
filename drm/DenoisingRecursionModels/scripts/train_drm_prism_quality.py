#!/usr/bin/env python3
"""Train and calibrate a support-only PRISM scalar cell-quality head."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F
import wandb
import yaml

from models.drm_rl import PrismQualityHead, repeat_batch
from models.losses import IGNORE_LABEL_ID
from pretrain import (
    PretrainConfig,
    _get_base_model,
    create_dataloader,
    init_train_state,
)
from scripts.train_drm_path_critic_calibration import (
    _filter_rows,
    _task_identifiers,
    binary_auc,
    deterministic_task_split,
)
from train_drm_rl import _batch_stream


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--load-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--prompt-batch-size", type=int, default=2)
    parser.add_argument("--unmasked-tokens", type=int, default=4)
    parser.add_argument("--target-variants", type=int, default=8)
    parser.add_argument(
        "--state-distribution",
        choices=("completed_draft", "paper_masked"),
        default="completed_draft",
        help=(
            "completed_draft masks exactly k cells and fills all of them before "
            "quality scoring, matching the explicit NAVIRA score pass; "
            "paper_masked retains the other masked cells from Algorithm 1"
        ),
    )
    parser.add_argument("--minimum-mask-ratio", type=float, default=0.15)
    parser.add_argument("--maximum-mask-ratio", type=float, default=0.85)
    parser.add_argument("--nucleus-probability", type=float, default=0.9)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--calibration-prompts", type=int, default=32)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--seed", type=int, default=826091)
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--wandb-project", default="ARC-2026-DRM-RL")
    parser.add_argument("--run-name", default="drm_prism_quality_head")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_config(args: argparse.Namespace) -> PretrainConfig:
    raw = yaml.safe_load(args.source_config.read_text(encoding="utf-8"))
    raw.update(
        {
            "global_batch_size": args.prompt_batch_size,
            "epochs": max(int(raw.get("epochs", 1)), args.steps + 1),
            "max_steps": args.steps,
            "load_checkpoint": str(args.load_checkpoint),
            "resume_checkpoint_state": False,
            "checkpoint_path": str(args.output_dir / "unused_drm_checkpoints"),
            "save_optimizer_state": False,
            "run_name": args.run_name,
            "project_name": args.wandb_project,
            "seed": args.seed,
            "support_aux_loss": "none",
            "support_aux_weight": 0.0,
            "support_aux_views": False,
            "eval_interval": None,
            "evaluators": [],
            "data_paths": [str(args.data_path.resolve())],
            "data_paths_test": [str(args.data_path.resolve())],
            "data_sampling_weights": None,
            # One fresh complete ARC transformation per loaded support example.
            "augment_train": True,
        }
    )
    return PretrainConfig(**raw)


def _nucleus_sample(
    logits: torch.Tensor,
    *,
    probability: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sample one token per row from an exact top-p truncated distribution."""

    if logits.ndim != 2:
        raise ValueError("nucleus logits must have shape [rows,vocabulary]")
    if not math.isfinite(probability) or not 0 < probability <= 1:
        raise ValueError("nucleus probability must be in (0, 1]")
    sorted_logits, sorted_indices = logits.to(torch.float32).sort(
        dim=-1, descending=True
    )
    sorted_probabilities = torch.softmax(sorted_logits, dim=-1)
    cumulative = sorted_probabilities.cumsum(dim=-1)
    remove = cumulative - sorted_probabilities >= probability
    truncated = sorted_probabilities.masked_fill(remove, 0)
    truncated = truncated / truncated.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    sampled_sorted = torch.multinomial(
        truncated,
        num_samples=1,
        replacement=True,
        generator=generator,
    )
    return sorted_indices.gather(-1, sampled_sorted).squeeze(-1)


def _ensure_mask_capacity(
    mask: torch.Tensor,
    valid: torch.Tensor,
    *,
    minimum: int,
    generator: torch.Generator,
) -> torch.Tensor:
    mask = mask.clone()
    for row in range(mask.shape[0]):
        valid_positions = torch.where(valid[row])[0]
        if valid_positions.numel() < minimum:
            raise ValueError(
                "PRISM support target has fewer valid cells than unmasked-tokens"
            )
        missing = minimum - int(mask[row].sum())
        if missing <= 0:
            continue
        available = valid_positions[~mask[row, valid_positions]]
        order = torch.randperm(
            available.numel(), device=available.device, generator=generator
        )
        mask[row, available[order[:missing]]] = True
    return mask


@torch.no_grad()
def collect_prism_examples(
    base_model,
    batch: dict[str, torch.Tensor],
    *,
    unmasked_tokens: int,
    target_variants: int,
    minimum_mask_ratio: float,
    maximum_mask_ratio: float,
    nucleus_probability: float,
    state_distribution: str,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Construct PRISM (x,z,y,S) examples from frozen DRM support outputs."""

    if unmasked_tokens <= 0 or target_variants <= 0:
        raise ValueError("PRISM k and target-variant counts must be positive")
    if not 0 < minimum_mask_ratio <= maximum_mask_ratio < 1:
        raise ValueError("PRISM mask-ratio range must lie inside (0, 1)")
    labels = batch["labels"]
    valid = labels != IGNORE_LABEL_ID
    safe_labels = torch.where(valid, labels, torch.zeros_like(labels))
    if state_distribution not in {"completed_draft", "paper_masked"}:
        raise ValueError("unknown PRISM state distribution")
    if state_distribution == "completed_draft":
        corruption = torch.zeros_like(valid)
        for row in range(valid.shape[0]):
            valid_positions = torch.where(valid[row])[0]
            if valid_positions.numel() < unmasked_tokens:
                raise ValueError(
                    "PRISM support target has fewer valid cells than unmasked-tokens"
                )
            order = torch.randperm(
                valid_positions.numel(),
                device=valid_positions.device,
                generator=generator,
            )
            corruption[row, valid_positions[order[:unmasked_tokens]]] = True
        mask_ratio = float(corruption.sum() / valid.sum().clamp_min(1))
    else:
        mask_ratio = float(
            torch.empty((), device=labels.device).uniform_(
                minimum_mask_ratio,
                maximum_mask_ratio,
                generator=generator,
            )
        )
        corruption = (
            torch.rand(
                labels.shape,
                device=labels.device,
                generator=generator,
            )
            < mask_ratio
        ) & valid
        corruption = _ensure_mask_capacity(
            corruption,
            valid,
            minimum=unmasked_tokens,
            generator=generator,
        )
    mask_token_id = int(base_model.config.mask_token_id)
    z_tokens = torch.where(
        corruption,
        torch.full_like(safe_labels, mask_token_id),
        safe_labels,
    )
    initial = base_model.initial_carry(batch)
    train_timesteps = int(base_model.core.masking_scheduler.num_train_timesteps)
    z_carry = base_model.initialize_drm_refinement_carry(
        initial,
        z_tokens,
        initial_timestep=max(1, round(mask_ratio * train_timesteps)),
        mask_token_id=mask_token_id,
    )
    _z_carry, z_outputs = base_model(carry=z_carry, batch=batch)
    clean_z_logits = z_outputs["logits"].to(torch.float32).clone()
    clean_z_logits[..., mask_token_id] = -torch.inf

    repeated_batch = repeat_batch(batch, target_variants)
    repeated_labels = repeated_batch["labels"]
    repeated_valid = repeated_labels != IGNORE_LABEL_ID
    y_tokens = repeat_batch({"tokens": z_tokens}, target_variants)["tokens"]
    selected = torch.zeros_like(y_tokens, dtype=torch.bool)
    generation_probability = torch.zeros_like(y_tokens, dtype=torch.float32)
    source_rows = torch.arange(labels.shape[0], device=labels.device).repeat_interleave(
        target_variants
    )
    for output_row, source_row in enumerate(source_rows.tolist()):
        positions = torch.where(corruption[source_row])[0]
        order = torch.randperm(
            positions.numel(), device=positions.device, generator=generator
        )
        chosen = positions[order[:unmasked_tokens]]
        chosen_logits = clean_z_logits[source_row, chosen]
        sampled = _nucleus_sample(
            chosen_logits,
            probability=nucleus_probability,
            generator=generator,
        )
        y_tokens[output_row, chosen] = sampled
        selected[output_row, chosen] = True
        generation_probability[output_row, chosen] = torch.softmax(
            chosen_logits,
            dim=-1,
        ).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

    y_initial = base_model.initial_carry(repeated_batch)
    y_carry = base_model.initialize_drm_refinement_carry(
        y_initial,
        y_tokens,
        # The deployable hybrid scores a completed draft at t=1 before NAVIRA
        # remasking.  Preserve Algorithm-1's partial-state timestep only for
        # the explicitly requested paper_masked diagnostic.
        initial_timestep=(
            1
            if state_distribution == "completed_draft"
            else max(1, round(mask_ratio * train_timesteps))
        ),
        mask_token_id=mask_token_id,
    )
    final_carry, y_outputs = base_model(carry=y_carry, batch=repeated_batch)
    hidden = final_carry.recurrent_state.decode_latent[
        :, base_model.core.puzzle_emb_len :
    ].to(torch.float32)
    clean_y_logits = y_outputs["logits"].to(torch.float32).clone()
    clean_y_logits[..., mask_token_id] = -torch.inf
    probabilities = torch.softmax(clean_y_logits, dim=-1)
    safe_y = y_tokens.clamp(min=0, max=probabilities.shape[-1] - 1)
    current_probability = probabilities.gather(
        -1, safe_y.unsqueeze(-1)
    ).squeeze(-1)
    top2 = probabilities.topk(k=2, dim=-1).values
    margin = top2[..., 0] - top2[..., 1]
    entropy = -(
        probabilities * probabilities.clamp_min(1e-12).log()
    ).sum(dim=-1)
    correctness = y_tokens.eq(torch.where(repeated_valid, repeated_labels, y_tokens))
    group_ids = torch.arange(
        y_tokens.shape[0], device=y_tokens.device, dtype=torch.long
    ).unsqueeze(1).expand_as(y_tokens)
    task_ids = repeated_batch["puzzle_identifiers"].reshape(-1, 1).expand_as(y_tokens)
    return {
        "hidden": hidden[selected],
        "correct": correctness[selected],
        "generation_probability": generation_probability[selected],
        "current_probability": current_probability[selected],
        "margin": margin[selected],
        "negative_entropy": -entropy[selected],
        "group_ids": group_ids[selected],
        "puzzle_identifiers": task_ids[selected],
        "mask_ratio": torch.tensor(mask_ratio, device=labels.device),
        "selected_cells": selected.sum(),
    }


def quality_calibration_metrics(
    scores: torch.Tensor,
    correct: torch.Tensor,
    group_ids: torch.Tensor,
) -> dict[str, float | int | None]:
    """Calibration plus one-cell low-quality error-retrieval metrics."""

    scores = scores.detach().to(torch.float64).reshape(-1)
    correct = correct.detach().to(torch.bool).reshape(-1)
    group_ids = group_ids.detach().to(torch.long).reshape(-1)
    if not (scores.shape == correct.shape == group_ids.shape):
        raise ValueError("PRISM calibration vectors must align")
    if not torch.isfinite(scores).all():
        raise ValueError("PRISM calibration scores must be finite")
    selected = torch.zeros_like(correct)
    for group_id in group_ids.unique(sorted=True):
        positions = torch.where(group_ids == group_id)[0]
        selected[positions[scores[positions].argmin()]] = True
    errors = ~correct
    error_count = int(errors.sum())
    caught = int((selected & errors).sum())
    selected_count = int(selected.sum())
    probabilities = scores.clamp(0, 1)
    return {
        "auc": binary_auc(scores, correct),
        "brier": float(
            (probabilities - correct.to(torch.float64)).square().mean()
        ),
        "positive_cells": int(correct.sum()),
        "negative_cells": error_count,
        "error_recall_at_one": caught / error_count if error_count else None,
        "error_precision_at_one": caught / selected_count if selected_count else None,
        "groups": int(group_ids.unique().numel()),
    }


def quality_calibration_report(
    head_probabilities: torch.Tensor,
    buffer: dict[str, torch.Tensor],
) -> dict[str, dict[str, float | int | None]]:
    scorers = {
        "prism": head_probabilities,
        "generation_probability": buffer["generation_probability"],
        "current_probability": buffer["current_probability"],
        "margin": buffer["margin"],
        # Map the unbounded negative-entropy baseline into [0,1] for Brier;
        # ordering, and therefore AUC/recall, is unchanged.
        "negative_entropy": torch.sigmoid(buffer["negative_entropy"]),
    }
    return {
        name: quality_calibration_metrics(
            score,
            buffer["correct"],
            buffer["group_ids"],
        )
        for name, score in scorers.items()
    }


def prism_quality_gate(
    report: dict[str, dict[str, float | int | None]],
) -> dict[str, object]:
    treatment = report["prism"]
    controls = [value for key, value in report.items() if key != "prism"]
    auc = treatment["auc"]
    recall = treatment["error_recall_at_one"]
    enough = (
        int(treatment["positive_cells"]) >= 20
        and int(treatment["negative_cells"]) >= 20
    )
    control_aucs = [float(row["auc"]) for row in controls if row["auc"] is not None]
    control_recalls = [
        float(row["error_recall_at_one"])
        for row in controls
        if row["error_recall_at_one"] is not None
    ]
    best_brier = min(float(row["brier"]) for row in controls)
    passed = bool(
        enough
        and auc is not None
        and recall is not None
        and control_aucs
        and control_recalls
        and float(auc) >= max(control_aucs) + 0.02
        and float(recall) >= max(control_recalls) + 0.05
        and float(treatment["brier"]) < best_brier
    )
    return {
        "passed": passed,
        "enough_positive_and_negative_cells": enough,
        "criterion": (
            "at least 20 correct and incorrect held-out sampled cells; PRISM "
            "AUC >= best label-free baseline + 0.02; one-cell error recall >= "
            "best baseline + 0.05; PRISM Brier < best baseline"
        ),
    }


def _merge_examples(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = {
        "hidden",
        "correct",
        "generation_probability",
        "current_probability",
        "margin",
        "negative_entropy",
        "group_ids",
        "puzzle_identifiers",
    }
    merged = {key: torch.cat([row[key].cpu() for row in rows]) for key in keys}
    # Group ids are local to each collected batch. Reindex contiguous blocks so
    # remask-recall metrics never merge unrelated y variants.
    offset = 0
    parts = []
    for row in rows:
        group = row["group_ids"].cpu()
        unique, inverse = group.unique(sorted=True, return_inverse=True)
        parts.append(inverse + offset)
        offset += int(unique.numel())
    merged["group_ids"] = torch.cat(parts)
    count = int(merged["correct"].numel())
    if any(int(value.shape[0]) != count for value in merged.values()):
        raise RuntimeError("PRISM buffer fields lost cell alignment")
    return merged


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
            raise RuntimeError("could not collect enough held-out PRISM prompts")
        _set_name, batch, _effective = next(stream)
        selected = _filter_rows(
            batch,
            held_out_ids,
            args.calibration_prompts - prompts,
        )
        if selected is None:
            continue
        prompts += int(selected["inputs"].shape[0])
        selected = {key: value.cuda() for key, value in selected.items()}
        rows.append(
            collect_prism_examples(
                base_model,
                selected,
                unmasked_tokens=args.unmasked_tokens,
                target_variants=args.target_variants,
                minimum_mask_ratio=args.minimum_mask_ratio,
                maximum_mask_ratio=args.maximum_mask_ratio,
                nucleus_probability=args.nucleus_probability,
                state_distribution=args.state_distribution,
                generator=generator,
            )
        )
    buffer = _merge_examples(rows)
    if not set(int(value) for value in buffer["puzzle_identifiers"].tolist()) <= held_out_ids:
        raise RuntimeError("PRISM held-out buffer contains a training task")
    return buffer


def _evaluate_head(
    head: PrismQualityHead,
    buffer: dict[str, torch.Tensor],
) -> dict[str, dict[str, float | int | None]]:
    head.eval()
    device = next(head.parameters()).device
    with torch.no_grad():
        probabilities = torch.sigmoid(
            head(buffer["hidden"].to(device, dtype=torch.float32).unsqueeze(1))
        ).squeeze(1).cpu()
    return quality_calibration_report(probabilities, buffer)


def main() -> None:
    args = _parse_args()
    counts = (
        args.steps,
        args.prompt_batch_size,
        args.unmasked_tokens,
        args.target_variants,
        args.calibration_prompts,
        args.checkpoint_interval,
    )
    if min(counts) <= 0:
        raise ValueError("PRISM training counts must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("PRISM learning rate must be finite and positive")
    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_sha256 = _sha256(args.load_checkpoint)
    if args.expected_checkpoint_sha256 and source_sha256 != args.expected_checkpoint_sha256:
        raise ValueError("PRISM source checkpoint SHA-256 mismatch")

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
    (args.output_dir / "quality_task_split.json").write_text(
        json.dumps(task_split, indent=2, sort_keys=True) + "\n"
    )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    config = _load_config(args)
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
    hidden_size = int(config.arch.hidden_size)
    head = PrismQualityHead(hidden_size).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate)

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
        "algorithm": "PRISM scalar per-cell quality; frozen DRM head-only adaptation",
        "paper": "https://arxiv.org/abs/2510.01384",
        "source_checkpoint": str(args.load_checkpoint.resolve()),
        "source_checkpoint_sha256": source_sha256,
        "source_config": str(args.source_config.resolve()),
        "data_path": str(args.data_path.resolve()),
        "data_split": "train/support only",
        "task_split": task_split,
        "dynamic_online_augmentation": True,
        "steps": args.steps,
        "prompt_batch_size": args.prompt_batch_size,
        "unmasked_tokens_k": args.unmasked_tokens,
        "target_variants_n_y": args.target_variants,
        "quality_state_distribution": args.state_distribution,
        "nucleus_probability": args.nucleus_probability,
        "mask_ratio_range": [args.minimum_mask_ratio, args.maximum_mask_ratio],
        "learning_rate": args.learning_rate,
        "drm_parameter_updates": 0,
        "head_parameters": sum(parameter.numel() for parameter in head.parameters()),
        "quality_target": "indicator[x_i == y_i] for model-sampled y_i",
        "promotion_use": "inference-only completed-draft scoring after held-out gate",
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
        examples = collect_prism_examples(
            base_model,
            batch,
            unmasked_tokens=args.unmasked_tokens,
            target_variants=args.target_variants,
            minimum_mask_ratio=args.minimum_mask_ratio,
            maximum_mask_ratio=args.maximum_mask_ratio,
            nucleus_probability=args.nucleus_probability,
            state_distribution=args.state_distribution,
            generator=generator,
        )
        if not set(int(value) for value in examples["puzzle_identifiers"].tolist()) <= training_id_set:
            raise RuntimeError("PRISM update contains a held-out task")
        head.train()
        optimizer.zero_grad(set_to_none=True)
        quality_logits = head(examples["hidden"].detach().unsqueeze(1)).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(
            quality_logits,
            examples["correct"].to(torch.float32),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        probabilities = torch.sigmoid(quality_logits.detach())
        metrics = {
            "train/loss": float(loss.detach()),
            "train/accuracy": float(
                ((probabilities >= 0.5) == examples["correct"]).float().mean()
            ),
            "train/correct_fraction": float(examples["correct"].float().mean()),
            "train/mask_ratio": float(examples["mask_ratio"]),
            "train/steps_per_second": step / max(time.monotonic() - started, 1e-9),
        }
        if step % args.checkpoint_interval == 0 or step == args.steps:
            report = _evaluate_head(head, holdout_buffer)
            checkpoint = args.output_dir / f"quality_step_{step}.pt"
            payload = {
                "step": step,
                "quality_head_state_dict": head.state_dict(),
                "quality_head_config": {"hidden_size": hidden_size},
                "source_checkpoint": str(args.load_checkpoint.resolve()),
                "source_checkpoint_sha256": source_sha256,
                "quality_target": protocol["quality_target"],
                "task_split": task_split,
                "training_config": protocol,
                "calibration_report": report,
            }
            torch.save(payload, checkpoint)
            row = {
                "step": step,
                "checkpoint": str(checkpoint),
                "report": report,
                "quality_gate": prism_quality_gate(report),
            }
            milestones.append(row)
            for scorer, values in report.items():
                for name, value in values.items():
                    if value is not None:
                        metrics[f"calibration/{scorer}/{name}"] = float(value)
        run.log(metrics, step=step)
        if step == 1 or step % 10 == 0:
            print(
                f"[prism-quality] step={step}/{args.steps} "
                f"loss={metrics['train/loss']:.5f} "
                f"correct={metrics['train/correct_fraction']:.3f}",
                flush=True,
            )

    def rank(row: dict[str, object]) -> tuple[float, ...]:
        metrics = row["report"]["prism"]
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
    gate = winner["quality_gate"]
    summary = {
        "protocol": protocol,
        "milestones": milestones,
        "winner": winner,
        "quality_gate": gate,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    (args.output_dir / ("PRISM_QUALITY_GATE_PASSED" if gate["passed"] else "PRISM_QUALITY_GATE_REJECTED")).touch()
    (args.output_dir / "PRISM_QUALITY_TRAINING_COMPLETE").touch()
    run.finish()
    print(json.dumps({"winner": winner, "quality_gate": gate}, indent=2))


if __name__ == "__main__":
    main()
