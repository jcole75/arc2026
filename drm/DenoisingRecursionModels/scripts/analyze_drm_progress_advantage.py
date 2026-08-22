#!/usr/bin/env python3
"""Test RL/reference log-ratio progress scores on held-out ARC support paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import yaml

from models.drm_rl import (
    apply_position_action,
    arc_verifier_reward,
    core_logits,
    latent_action_log_probs,
    repeat_batch,
)
from models.recursive_reasoning.rm import ACTLoopState, RecurrentState
from pretrain import PretrainConfig, create_dataloader, init_train_state
from scripts.analyze_drm_three_path_uncertainty import (
    task_cluster_bootstrap_interval,
)
from scripts.train_drm_path_critic_calibration import (
    _filter_rows,
    _task_identifiers,
    binary_auc,
    deterministic_task_split,
)
from train_drm_rl import (
    BoundaryRecord,
    _base_model,
    _batch_stream,
    _drm_rollout_clocks,
    generate_rollouts,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--behavior-config", type=Path, required=True)
    parser.add_argument("--behavior-checkpoint", type=Path, required=True)
    parser.add_argument("--reference-config", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-batch-size", type=int, default=4)
    parser.add_argument("--prompts", type=int, default=96)
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--token-temperature", type=float, default=0.05)
    parser.add_argument("--position-temperature", type=float, default=1.0)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--minimum-exact-auc", type=float, default=0.55)
    parser.add_argument("--minimum-exact-gain", type=float, default=0.02)
    parser.add_argument("--minimum-mixed-groups", type=int, default=10)
    parser.add_argument("--minimum-held-out-tasks", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-confidence", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=826104)
    parser.add_argument("--expected-behavior-sha256")
    parser.add_argument("--expected-reference-sha256")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_config(
    path: Path,
    checkpoint: Path,
    args: argparse.Namespace,
    *,
    run_name: str,
) -> PretrainConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw.update(
        {
            "global_batch_size": args.prompt_batch_size,
            "epochs": max(int(raw.get("epochs", 1)), args.prompts + 1),
            "max_steps": 1,
            "load_checkpoint": str(checkpoint),
            "resume_checkpoint_state": False,
            "checkpoint_path": str(args.output_dir / "unused_checkpoints"),
            "save_optimizer_state": False,
            "run_name": run_name,
            "project_name": "ARC-2026-DRM-RL",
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


@torch.no_grad()
def replay_action_log_probabilities(
    wrapped_model,
    rollout_batch: dict[str, torch.Tensor],
    records: list[BoundaryRecord],
    *,
    token_temperature: float,
    position_temperature: float,
) -> torch.Tensor:
    """Replay one visible action history through a policy's own hidden state."""

    base = _base_model(wrapped_model)
    base.eval()
    timesteps = base.get_drm_inference_timesteps()
    if [record.step_index for record in records] != list(range(len(timesteps))):
        raise ValueError("progress advantage requires every trajectory boundary")
    if any(record.state_tokens is None for record in records):
        raise ValueError("progress advantage requires visible boundary grids")
    mask_token_id = int(base.config.mask_token_id)
    num_positions = int(base.config.seq_len)
    train_timesteps = int(base.core.masking_scheduler.num_train_timesteps)
    carry = base.initial_carry(rollout_batch)
    puzzle_prefix = base.get_drm_eval_puzzle_prefix(carry)
    current_grid = torch.full(
        (rollout_batch["inputs"].shape[0], num_positions),
        mask_token_id,
        device=rollout_batch["inputs"].device,
        dtype=rollout_batch["inputs"].dtype,
    )
    scores = []
    for record, timestep in zip(records, timesteps, strict=True):
        recorded_grid = record.state_tokens.to(current_grid.device)
        if not torch.equal(current_grid, recorded_grid):
            raise RuntimeError("progress replay action history changed")
        new_carry, outputs = base(carry=carry, batch=rollout_batch)
        joint, _token, _position = latent_action_log_probs(
            outputs["logits"],
            tokens=record.tokens.to(current_grid.device),
            position_order=record.position_order.to(current_grid.device),
            keep_count=record.keep_count,
            mask_token_id=mask_token_id,
            token_temperature=token_temperature,
            position_temperature=position_temperature,
        )
        scores.append(joint)
        current_grid = apply_position_action(
            record.tokens.to(current_grid.device),
            record.position_order.to(current_grid.device),
            keep_count=record.keep_count,
            mask_token_id=mask_token_id,
        )
        outer_timestep, mask_fraction = _drm_rollout_clocks(
            current_grid,
            timestep=int(timestep),
            num_train_timesteps=train_timesteps,
            mask_token_id=mask_token_id,
        )
        embedding = base.core._embed_labels(current_grid, carry.task_prefix)
        decode_latent = torch.cat(
            [puzzle_prefix, embedding[:, base.core.puzzle_emb_len :]], dim=1
        )
        carry = ACTLoopState(
            recurrent_state=RecurrentState(
                decode_latent=decode_latent,
                scratchpad_latent=new_carry.recurrent_state.scratchpad_latent,
                outer_timestep=outer_timestep,
                mask_fraction=mask_fraction,
            ),
            step_count=new_carry.step_count,
            is_halted=new_carry.is_halted,
            active_batch=rollout_batch,
            task_prefix=carry.task_prefix,
        )
    return torch.stack(scores)


def summarize_progress_advantage(  # noqa: PLR0913
    exact: torch.Tensor,
    cell_accuracy: torch.Tensor,
    progress: torch.Tensor,
    behavior_log_probability: torch.Tensor,
    entropy: torch.Tensor,
    task_ids: torch.Tensor,
    *,
    minimum_exact_auc: float,
    minimum_exact_gain: float,
    minimum_mixed_groups: int,
    minimum_held_out_tasks: int,
    bootstrap_samples: int,
    bootstrap_confidence: float,
    bootstrap_seed: int,
) -> dict[str, object]:
    """Compare label-free trajectory selectors on fixed groups of rollouts."""

    if exact.ndim != 2 or exact.shape[1] < 2:
        raise ValueError("progress selection needs grouped rollout outcomes")
    if cell_accuracy.shape != exact.shape or task_ids.shape != exact.shape[:1]:
        raise ValueError("progress outcome tensors do not align")
    if progress.ndim != 3 or progress.shape[1:] != exact.shape:
        raise ValueError("progress scores must be [boundaries,prompts,group]")
    if behavior_log_probability.shape != progress.shape or entropy.shape != progress.shape:
        raise ValueError("progress baselines must align with every boundary")
    if any(
        not bool(torch.isfinite(value).all())
        for value in (exact, cell_accuracy, progress, behavior_log_probability, entropy)
    ):
        raise ValueError("progress diagnostic tensors must be finite")

    exact = exact.to(torch.float64)
    cell_accuracy = cell_accuracy.to(torch.float64)
    scores = {
        "progress_mean": progress.to(torch.float64).mean(dim=0),
        "progress_last": progress.to(torch.float64)[-1],
        "progress_min": progress.to(torch.float64).amin(dim=0),
        "progress_max": progress.to(torch.float64).amax(dim=0),
        "behavior_likelihood": behavior_log_probability.to(torch.float64).sum(dim=0),
        "negative_entropy": -entropy.to(torch.float64).sum(dim=0),
    }
    random_exact = float(exact.mean())
    mixed = (exact.sum(dim=1) > 0) & (exact.sum(dim=1) < exact.shape[1])
    rows = {}
    for name, score in scores.items():
        choice = score.argmax(dim=1)
        selected_exact_by_prompt = exact.gather(1, choice[:, None]).squeeze(1)
        selected_cell = cell_accuracy.gather(1, choice[:, None]).squeeze(1)
        auc = binary_auc(score.reshape(-1), exact.bool().reshape(-1))
        gain_by_prompt = selected_exact_by_prompt - exact.mean(dim=1)
        rows[name] = {
            "selected_exact": float(selected_exact_by_prompt.mean()),
            "selected_minus_random_exact": float(gain_by_prompt.mean()),
            "selected_cell_accuracy": float(selected_cell.mean()),
            "exact_auc": auc,
            "mixed_selected_exact": (
                float(selected_exact_by_prompt[mixed].mean())
                if bool(mixed.any())
                else None
            ),
            "task_cluster_bootstrap_exact_gain": task_cluster_bootstrap_interval(
                gain_by_prompt,
                task_ids,
                samples=bootstrap_samples,
                confidence=bootstrap_confidence,
                seed=bootstrap_seed,
            ),
        }
    primary = rows["progress_mean"]
    controls = [rows["behavior_likelihood"], rows["negative_entropy"]]
    interval = primary["task_cluster_bootstrap_exact_gain"]
    checks = {
        "exact_auc": primary["exact_auc"] is not None
        and float(primary["exact_auc"]) >= minimum_exact_auc,
        "exact_gain": float(primary["selected_minus_random_exact"])
        >= minimum_exact_gain,
        "mixed_groups": int(mixed.sum()) >= minimum_mixed_groups,
        "held_out_tasks": int(torch.unique(task_ids).numel())
        >= minimum_held_out_tasks,
        "bootstrap_lower_positive": interval is not None
        and float(interval["lower"]) > 0,
        "beats_behavior_likelihood": float(primary["selected_exact"])
        > float(controls[0]["selected_exact"]),
        "beats_negative_entropy": float(primary["selected_exact"])
        > float(controls[1]["selected_exact"]),
    }
    return {
        "groups": int(exact.shape[0]),
        "paths_per_group": int(exact.shape[1]),
        "boundaries": int(progress.shape[0]),
        "mixed_groups": int(mixed.sum()),
        "random_path_expected_exact": random_exact,
        "oracle_group_exact": float(exact.amax(dim=1).mean()),
        "selectors": rows,
        "gate_checks": checks,
        "gate_passed": all(checks.values()),
    }


def main() -> None:
    args = _parse_args()
    if args.prompt_batch_size <= 0 or args.prompts <= 0 or args.group_size <= 1:
        raise ValueError("progress diagnostic batch, prompts, and group are invalid")
    for value in (args.token_temperature, args.position_temperature):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("progress diagnostic temperatures must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    behavior_sha = _sha256(args.behavior_checkpoint)
    reference_sha = _sha256(args.reference_checkpoint)
    if behavior_sha == reference_sha:
        raise ValueError("progress behavior and reference checkpoints are identical")
    if args.expected_behavior_sha256 and behavior_sha != args.expected_behavior_sha256:
        raise ValueError("progress behavior checkpoint SHA-256 mismatch")
    if args.expected_reference_sha256 and reference_sha != args.expected_reference_sha256:
        raise ValueError("progress reference checkpoint SHA-256 mismatch")

    training_ids, held_out_ids = deterministic_task_split(
        _task_identifiers(args.data_path),
        holdout_fraction=args.holdout_fraction,
        seed=args.seed,
    )
    behavior_config = _load_config(
        args.behavior_config,
        args.behavior_checkpoint,
        args,
        run_name="drm_progress_advantage_behavior",
    )
    reference_config = _load_config(
        args.reference_config,
        args.reference_checkpoint,
        args,
        run_name="drm_progress_advantage_reference",
    )
    loader, metadata = create_dataloader(
        behavior_config,
        "train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=args.prompt_batch_size,
    )
    behavior_state = init_train_state(behavior_config, metadata, rank=0, world_size=1)
    reference_state = init_train_state(reference_config, metadata, rank=0, world_size=1)
    behavior_state.model.requires_grad_(False).eval()
    reference_state.model.requires_grad_(False).eval()
    behavior_steps = _base_model(behavior_state.model).get_drm_inference_timesteps()
    reference_steps = _base_model(reference_state.model).get_drm_inference_timesteps()
    if behavior_steps != reference_steps:
        raise ValueError("progress behavior/reference denoising schedules differ")

    stream = _batch_stream(loader)
    rollout_generator = torch.Generator(device="cuda").manual_seed(args.seed + 10_000_019)
    boundary_generator = torch.Generator(device="cpu").manual_seed(args.seed + 10_000_021)
    exact_rows = []
    cell_rows = []
    progress_rows = []
    behavior_rows = []
    entropy_rows = []
    task_rows = []
    prompts = 0
    attempts = 0
    while prompts < args.prompts:
        attempts += 1
        if attempts > 10_000:
            raise RuntimeError("could not collect held-out progress prompts")
        _set_name, batch, _effective = next(stream)
        batch = _filter_rows(batch, set(held_out_ids), args.prompts - prompts)
        if batch is None:
            continue
        batch = {key: value.cuda() for key, value in batch.items()}
        rollout = generate_rollouts(
            behavior_state.model,
            batch,
            group_size=args.group_size,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            gradient_boundaries=len(behavior_steps),
            gradient_boundary_selection="random_uniform_all",
            boundary_generator=boundary_generator,
            generator=rollout_generator,
            record_progress_logits=True,
        )
        rollout_batch, records, predictions = rollout[0], rollout[1], rollout[2]
        behavior_scores = replay_action_log_probabilities(
            behavior_state.model,
            rollout_batch,
            records,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
        )
        reference_scores = replay_action_log_probabilities(
            reference_state.model,
            rollout_batch,
            records,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
        )
        recorded_behavior = torch.stack(
            [record.behavior_latent_action_log_prob for record in records]
        ).to(behavior_scores.device)
        if not torch.allclose(behavior_scores, recorded_behavior, rtol=2e-3, atol=2e-3):
            raise RuntimeError("progress behavior replay does not match rollout likelihood")
        _reward, components = arc_verifier_reward(
            predictions, rollout_batch["labels"]
        )
        count = int(batch["inputs"].shape[0])
        shape = (count, args.group_size)
        exact_rows.append(components["exact"].reshape(shape).cpu())
        cell_rows.append(components["cell_accuracy"].reshape(shape).cpu())
        progress_rows.append((behavior_scores - reference_scores).reshape(len(records), *shape).cpu())
        behavior_rows.append(behavior_scores.reshape(len(records), *shape).cpu())
        entropy_rows.append(rollout[5].transpose(0, 1).reshape(len(records), *shape).cpu())
        task_rows.append(batch["puzzle_identifiers"].reshape(-1).cpu())
        prompts += count
        print(f"collected {prompts}/{args.prompts} held-out progress prompts", flush=True)

    metrics = summarize_progress_advantage(
        torch.cat(exact_rows),
        torch.cat(cell_rows),
        torch.cat(progress_rows, dim=1),
        torch.cat(behavior_rows, dim=1),
        torch.cat(entropy_rows, dim=1),
        torch.cat(task_rows),
        minimum_exact_auc=args.minimum_exact_auc,
        minimum_exact_gain=args.minimum_exact_gain,
        minimum_mixed_groups=args.minimum_mixed_groups,
        minimum_held_out_tasks=args.minimum_held_out_tasks,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_confidence=args.bootstrap_confidence,
        bootstrap_seed=args.seed + 20_000_033,
    )
    summary = {
        "status": "complete",
        "method": "progress_advantage_rl_reference_action_log_ratio",
        "model_updates": 0,
        "query_labels_loaded": False,
        "selection_uses_labels": False,
        "scoring_uses_held_out_support_labels": True,
        "behavior_checkpoint": str(args.behavior_checkpoint.resolve()),
        "behavior_checkpoint_sha256": behavior_sha,
        "reference_checkpoint": str(args.reference_checkpoint.resolve()),
        "reference_checkpoint_sha256": reference_sha,
        "data_path": str(args.data_path.resolve()),
        "training_task_count": len(training_ids),
        "held_out_task_count": len(held_out_ids),
        "rollout": {
            "paths_per_prompt": args.group_size,
            "token_temperature": args.token_temperature,
            "position_temperature": args.position_temperature,
            "boundaries": len(behavior_steps),
            "action_score": "joint latent token-proposal plus position-prefix log probability",
            "primary_aggregation": "mean over all denoising boundaries",
            "seed": args.seed,
        },
        "metrics": metrics,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    marker = (
        "PROGRESS_ADVANTAGE_GATE_PASSED"
        if metrics["gate_passed"]
        else "PROGRESS_ADVANTAGE_GATE_REJECTED"
    )
    (args.output_dir / marker).touch()
    (args.output_dir / "PROGRESS_ADVANTAGE_COMPLETE").touch()
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
