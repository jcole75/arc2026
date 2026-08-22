#!/usr/bin/env python3
"""Train a support-only GRPO step-size head for frozen DRM x-flow decoding."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import wandb
import yaml

from models.drm_rl import (
    XFlowStepPolicy,
    arc_verifier_reward,
    repeat_batch,
    xflow_clipped_policy_loss,
    xflow_logscale_step_fraction,
    xflow_policy_features,
    xflow_token_group_advantages,
)
from models.losses import IGNORE_LABEL_ID
from pretrain import (
    PretrainConfig,
    _get_base_model,
    create_dataloader,
    init_train_state,
)
from train_drm_rl import _batch_stream


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--load-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--prompt-batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--inference-steps", type=int, default=8)
    parser.add_argument("--policy-hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--policy-epochs", type=int, default=4)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--completion-weight", type=float, default=0.1)
    parser.add_argument("--minimum-concentration", type=float, default=2.0)
    parser.add_argument("--maximum-concentration", type=float, default=20.0)
    parser.add_argument("--minimum-step-fraction", type=float, default=1 / 256)
    parser.add_argument("--reedit-margin", type=float, default=0.1)
    parser.add_argument(
        "--interpolation",
        choices=("linear", "spherical"),
        default="linear",
    )
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--seed", type=int, default=826081)
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--wandb-project", default="ARC-2026-DRM-RL")
    parser.add_argument("--run-name", default="drm_xflow_step_policy")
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
    raw["arch"]["diffusion_num_inference_steps"] = args.inference_steps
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
            "augment_train": True,
        }
    )
    return PretrainConfig(**raw)


def _checkpoint_payload(
    policy: XFlowStepPolicy,
    *,
    step: int,
    args: argparse.Namespace,
    source_sha256: str,
) -> dict[str, object]:
    return {
        "step": step,
        "policy_state_dict": policy.state_dict(),
        "source_checkpoint": str(args.load_checkpoint.resolve()),
        "source_checkpoint_sha256": source_sha256,
        "feature_schema": [
            "top1_probability",
            "top2_probability",
            "top3_probability",
            "top4_probability",
            "normalized_top4_entropy",
            "top1_top2_margin",
            "token_progress",
            "global_progress",
        ],
        "policy_semantics": (
            "per-cell Beta latent action mapped to [1/256,1] on log2 scale; "
            "frozen DRM; support-only token-trajectory clipped GRPO"
        ),
        "policy_config": {
            "input_dim": 8,
            "hidden_dim": args.policy_hidden_size,
            "minimum_concentration": args.minimum_concentration,
            "maximum_concentration": args.maximum_concentration,
            "minimum_step_fraction": args.minimum_step_fraction,
            "reedit_margin": args.reedit_margin,
            "interpolation": args.interpolation,
            "inference_steps": args.inference_steps,
        },
    }


def main() -> None:
    args = _parse_args()
    counts = (
        args.steps,
        args.prompt_batch_size,
        args.group_size,
        args.inference_steps,
        args.policy_hidden_size,
        args.policy_epochs,
        args.checkpoint_interval,
    )
    if min(counts) <= 0 or args.group_size <= 1 or args.inference_steps < 2:
        raise ValueError("x-flow training counts must be positive with group>1 and NFE>1")
    for name, value in (
        ("learning rate", args.learning_rate),
        ("clip epsilon", args.clip_epsilon),
        ("completion weight", args.completion_weight),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"x-flow {name} must be finite and positive")
    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode

    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_sha256 = _sha256(args.load_checkpoint)
    if (
        args.expected_checkpoint_sha256
        and source_sha256 != args.expected_checkpoint_sha256
    ):
        raise ValueError("x-flow source checkpoint SHA-256 mismatch")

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
    train_state = init_train_state(config, metadata, rank=0, world_size=1)
    train_state.model.requires_grad_(False)
    train_state.model.eval()
    base_model = _get_base_model(train_state.model)
    if not base_model.uses_drm_inference():
        raise ValueError("x-flow policy training requires DRM inference")
    timesteps = base_model.get_drm_inference_timesteps()
    if len(timesteps) != args.inference_steps:
        raise ValueError("configured x-flow NFE did not reach the scheduler")
    mask_token_id = int(base_model.config.mask_token_id)

    policy = XFlowStepPolicy(
        hidden_dim=args.policy_hidden_size,
        minimum_concentration=args.minimum_concentration,
        maximum_concentration=args.maximum_concentration,
    ).cuda()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate)
    protocol = {
        "algorithm": "frozen-DRM x-prediction-flow token-wise clipped GRPO",
        "source_checkpoint": str(args.load_checkpoint.resolve()),
        "source_checkpoint_sha256": source_sha256,
        "source_config": str(args.source_config.resolve()),
        "data_path": str(args.data_path.resolve()),
        "data_split": "train/support only",
        "test_set_mode": False,
        "query_labels_loaded": False,
        "dynamic_online_augmentation": True,
        "steps": args.steps,
        "prompt_batch_size": args.prompt_batch_size,
        "group_size": args.group_size,
        "inference_steps": args.inference_steps,
        "interpolation": args.interpolation,
        "policy_epochs": args.policy_epochs,
        "learning_rate": args.learning_rate,
        "clip_epsilon": args.clip_epsilon,
        "completion_weight": args.completion_weight,
        "task_reward": "ARC exact+shape+target-region-cell-invalid composite",
        "full_drm_parameter_updates": 0,
        "under_specified_paper_choices": {
            "minimum_concentration": args.minimum_concentration,
            "maximum_concentration": args.maximum_concentration,
            "completion_weight": args.completion_weight,
        },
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
    started = time.monotonic()
    skipped_updates = 0

    for step in range(1, args.steps + 1):
        _set_name, prompt_batch, _effective = next(stream)
        prompt_batch = {key: value.cuda() for key, value in prompt_batch.items()}
        rollout_batch = repeat_batch(prompt_batch, args.group_size)
        with torch.device("cuda"):
            carry = train_state.model.initial_carry(rollout_batch)
        puzzle_prefix = base_model.get_drm_eval_puzzle_prefix(carry)
        current_grid = torch.full_like(
            rollout_batch["inputs"],
            mask_token_id,
        )
        decoder_state: dict[str, torch.Tensor] = {}
        feature_steps: list[torch.Tensor] = []
        action_steps: list[torch.Tensor] = []
        old_log_prob_steps: list[torch.Tensor] = []
        outputs = None

        for boundary_index, timestep in enumerate(timesteps):
            with torch.no_grad():
                carry, _loss, _metrics, outputs, _done = train_state.model(
                    carry=carry,
                    batch=rollout_batch,
                    return_keys=["logits", "preds"],
                )
            if boundary_index == len(timesteps) - 1:
                break
            progress = decoder_state.get(
                "xflow_progress",
                torch.zeros_like(outputs["preds"], dtype=torch.float32),
            )
            features = xflow_policy_features(
                outputs["logits"],
                progress,
                boundary_index / max(len(timesteps) - 1, 1),
                mask_token_id=mask_token_id,
            )
            with torch.no_grad():
                alpha, beta, _mean, _concentration = policy(features)
                distribution = torch.distributions.Beta(alpha, beta)
                action = distribution.sample().clamp(1e-6, 1 - 1e-6)
                old_log_prob = distribution.log_prob(action)
                step_fraction = xflow_logscale_step_fraction(
                    action,
                    minimum_step_fraction=args.minimum_step_fraction,
                )
                carry, current_grid = base_model.update_drm_eval_carry(
                    carry=carry,
                    preds=outputs,
                    timestep=timestep,
                    mask_token_id=mask_token_id,
                    puzzle_prefix=puzzle_prefix,
                    xflow_enabled=True,
                    xflow_minimum_step_fraction=args.minimum_step_fraction,
                    xflow_reedit_margin=args.reedit_margin,
                    xflow_interpolation=args.interpolation,
                    xflow_step_fraction_override=step_fraction,
                    current_grid_tokens=current_grid,
                    decoder_state=decoder_state,
                    return_grid_tokens=True,
                )
            feature_steps.append(features.detach())
            action_steps.append(action.detach())
            old_log_prob_steps.append(old_log_prob.detach())

        if outputs is None:
            raise RuntimeError("x-flow rollout produced no DRM outputs")
        task_rewards, reward_metrics = arc_verifier_reward(
            outputs["preds"],
            rollout_batch["labels"],
        )
        final_progress = decoder_state["xflow_progress"].detach()
        valid_cells = rollout_batch["labels"] != IGNORE_LABEL_ID
        advantages, active = xflow_token_group_advantages(
            task_rewards.detach(),
            final_progress,
            valid_cells,
            group_size=args.group_size,
            completion_weight=args.completion_weight,
        )
        features = torch.stack(feature_steps)
        actions = torch.stack(action_steps)
        old_log_probs = torch.stack(old_log_prob_steps)
        update_metrics: dict[str, torch.Tensor] = {}
        if bool(active.any()):
            for _epoch in range(args.policy_epochs):
                optimizer.zero_grad(set_to_none=True)
                flat_features = features.reshape(
                    -1,
                    features.shape[-2],
                    features.shape[-1],
                )
                alpha, beta, _mean, _concentration = policy(flat_features)
                distribution = torch.distributions.Beta(alpha, beta)
                current_log_probs = distribution.log_prob(
                    actions.reshape_as(alpha)
                ).reshape_as(old_log_probs)
                policy_loss, update_metrics = xflow_clipped_policy_loss(
                    current_log_probs,
                    old_log_probs,
                    advantages,
                    valid_cells,
                    clip_epsilon=args.clip_epsilon,
                )
                policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
        else:
            skipped_updates += 1
            policy_loss = torch.zeros((), device="cuda")

        metrics = {
            "train/policy_loss": float(policy_loss.detach()),
            "train/task_reward": float(task_rewards.mean()),
            "train/exact": float(reward_metrics["exact"].mean()),
            "train/cell_accuracy": float(reward_metrics["cell_accuracy"].mean()),
            "train/final_progress": float(final_progress[valid_cells].mean()),
            "train/active_token_fraction": float(active.float().mean()),
            "train/skipped_updates": skipped_updates,
            "train/steps_per_second": step / max(time.monotonic() - started, 1e-9),
        }
        metrics.update({key: float(value) for key, value in update_metrics.items()})
        run.log(metrics, step=step)
        if step == 1 or step % 10 == 0:
            print(
                f"[xflow-policy] step={step}/{args.steps} "
                f"reward={metrics['train/task_reward']:.4f} "
                f"exact={metrics['train/exact']:.4f} "
                f"active={metrics['train/active_token_fraction']:.4f}",
                flush=True,
            )
        if step % args.checkpoint_interval == 0 or step == args.steps:
            torch.save(
                _checkpoint_payload(
                    policy,
                    step=step,
                    args=args,
                    source_sha256=source_sha256,
                ),
                args.output_dir / f"policy_step_{step}.pt",
            )

    summary = {
        "protocol": protocol,
        "completed_steps": args.steps,
        "skipped_updates": skipped_updates,
        "checkpoints": [
            str(path)
            for path in sorted(args.output_dir.glob("policy_step_*.pt"))
        ],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    (args.output_dir / "XFLOW_POLICY_TRAINING_COMPLETE").touch()
    run.finish()
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
