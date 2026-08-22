#!/usr/bin/env python3
"""Support-only, equal-call Self-Rewarding SMC gate for DRM inference."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dataset.common import PuzzleDatasetMetadata
from models.drm_rl import (
    arc_verifier_reward,
    repeat_batch,
    sample_raster_actions,
    self_rewarding_smc_final_particle,
    self_rewarding_smc_resample_step,
    tau_budget_commit_mask,
)
from models.recursive_reasoning.rm import ACTLoopState, RecurrentState
from pretrain import (
    _attach_elastic_recurrence_controls,
    init_train_state,
)
from train_drm_rl import (
    _base_model,
    _drm_rollout_clocks,
    _load_config,
    _sampled_token_confidences,
    _to_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--load-checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-prompts", type=int, default=94)
    parser.add_argument("--prompt-batch-size", type=int, default=2)
    parser.add_argument("--particles", type=int, default=4)
    parser.add_argument("--token-temperature", type=float, default=1.0)
    parser.add_argument("--tau-threshold", type=float, default=0.9)
    parser.add_argument("--ess-threshold-fraction", type=float, default=0.5)
    parser.add_argument(
        "--resample-boundaries",
        default="4,8,12",
        help="One-based completed denoising actions after which SMC may resample.",
    )
    parser.add_argument("--rollout-inference-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=820110)
    parser.add_argument("--disable-compile", action="store_true")
    return parser.parse_args()


def _diagnostic_config(args: argparse.Namespace):
    shim = SimpleNamespace(
        source_config=args.source_config,
        run_name="drm_self_rewarding_smc_diagnostic",
        prompt_batch_size=args.prompt_batch_size,
        steps=1,
        learning_rate=1e-6,
        load_checkpoint=args.load_checkpoint,
        output_dir=args.output_dir,
        checkpoint_interval=1,
        checkpoint_keep=1,
        wandb_project="ARC-2026-DRM-RL-Diagnostics",
        seed=args.seed,
        optimizer=None,
        augmentation_views=1,
        data_path=args.data_path,
        rollout_inference_steps=args.rollout_inference_steps,
    )
    config = _load_config(shim)
    config.augment_train = False
    config.augment_dihedral = False
    config.augment_color = False
    config.augment_translate = False
    return config


def _parse_boundaries(raw: str, *, inference_steps: int) -> tuple[int, ...]:
    try:
        values = tuple(int(value.strip()) for value in raw.split(",") if value.strip())
    except ValueError as exc:
        raise ValueError("SMC resample boundaries must be comma-separated integers") from exc
    if not values or tuple(sorted(set(values))) != values:
        raise ValueError("SMC resample boundaries must be nonempty, unique, and increasing")
    if values[0] <= 0 or values[-1] >= inference_steps:
        raise ValueError("SMC resample boundaries must lie strictly inside the trajectory")
    return values


def _canonical_support_batches(
    data_path: Path,
    *,
    batch_size: int,
    max_prompts: int,
    support_max_examples: int,
) -> list[dict[str, torch.Tensor]]:
    """Enumerate canonical train-support pairs with leave-one-out context.

    The stochastic training loader samples one puzzle from each task-family
    and may truncate examples when packing a batch. That behavior is correct
    for TTT/RL but cannot prove exhaustive support coverage. This reader uses
    only the serialized ``train`` split and visits each stored support pair
    once, in canonical order; no test/query arrays are opened.
    """

    if batch_size <= 0 or max_prompts <= 0 or support_max_examples <= 0:
        raise ValueError("canonical support loader parameters must be positive")
    split = data_path / "train"
    metadata = json.loads((split / "dataset.json").read_text(encoding="utf-8"))
    if metadata.get("ignore_label_id") is None:
        raise ValueError("canonical support labels require an ignore-label id")
    inputs = np.load(split / "all__inputs.npy", mmap_mode="r")
    labels = np.load(split / "all__labels.npy", mmap_mode="r")
    puzzle_identifiers = np.load(split / "all__puzzle_identifiers.npy")
    puzzle_indices = np.load(split / "all__puzzle_indices.npy")
    if inputs.shape != labels.shape or inputs.ndim != 2:
        raise ValueError("canonical support input/label arrays do not align")
    if puzzle_indices.ndim != 1 or puzzle_indices[0] != 0:
        raise ValueError("canonical support puzzle offsets are malformed")
    if int(puzzle_indices[-1]) != inputs.shape[0]:
        raise ValueError("canonical support offsets do not cover every pair")
    if puzzle_identifiers.shape != (puzzle_indices.size - 1,):
        raise ValueError("canonical support identifiers do not match tasks")
    if max_prompts > inputs.shape[0]:
        raise ValueError(
            f"requested {max_prompts} support pairs but only {inputs.shape[0]} exist"
        )

    sequence_length = inputs.shape[1]
    row_puzzles = np.searchsorted(
        puzzle_indices[1:], np.arange(inputs.shape[0]), side="right"
    )
    batches: list[dict[str, torch.Tensor]] = []
    ignore_label_id = int(metadata["ignore_label_id"])
    for start in range(0, max_prompts, batch_size):
        end = min(max_prompts, start + batch_size)
        rows = np.arange(start, end)
        batch_inputs = np.asarray(inputs[rows], dtype=np.int32).copy()
        raw_labels = np.asarray(labels[rows], dtype=np.int32).copy()
        label_padding_mask = raw_labels == ignore_label_id
        batch_labels = raw_labels.copy()
        batch_labels[label_padding_mask] = -100
        support_inputs = np.zeros(
            (rows.size, support_max_examples, sequence_length), dtype=np.int32
        )
        support_labels = np.zeros_like(support_inputs)
        support_mask = np.zeros(
            (rows.size, support_max_examples), dtype=np.bool_
        )
        for local_row, global_row in enumerate(rows.tolist()):
            puzzle = int(row_puzzles[global_row])
            first = int(puzzle_indices[puzzle])
            last = int(puzzle_indices[puzzle + 1])
            peers = [row for row in range(first, last) if row != global_row]
            peers = peers[:support_max_examples]
            if peers:
                support_inputs[local_row, : len(peers)] = inputs[peers]
                support_labels[local_row, : len(peers)] = labels[peers]
                support_mask[local_row, : len(peers)] = True
        batches.append(
            {
                "inputs": torch.from_numpy(batch_inputs),
                "labels": torch.from_numpy(batch_labels),
                "label_padding_mask": torch.from_numpy(label_padding_mask.copy()),
                "puzzle_identifiers": torch.from_numpy(
                    np.asarray(
                        puzzle_identifiers[row_puzzles[rows]], dtype=np.int32
                    ).copy()
                ),
                "support_inputs": torch.from_numpy(support_inputs),
                "support_labels": torch.from_numpy(support_labels),
                "support_mask": torch.from_numpy(support_mask),
            }
        )
    return batches


def _gather_particles(
    value: torch.Tensor | None,
    ancestors: torch.Tensor,
) -> torch.Tensor | None:
    """Gather a flattened ``[prompt * particle, ...]`` tensor by ancestors."""

    if value is None:
        return None
    prompt_count, particle_count = ancestors.shape
    if value.shape[0] != prompt_count * particle_count:
        raise ValueError("SMC state tensor does not match the particle layout")
    shaped = value.reshape(prompt_count, particle_count, *value.shape[1:])
    index = ancestors.reshape(
        prompt_count,
        particle_count,
        *([1] * (value.ndim - 1)),
    ).expand_as(shaped)
    return shaped.gather(1, index).reshape_as(value)


def _rank_distinct(
    predictions: torch.Tensor,
    cumulative_scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank by confidence with distinct grids ahead of duplicate particles."""

    if predictions.ndim != 3 or cumulative_scores.shape != predictions.shape[:2]:
        raise ValueError("candidate predictions and confidence scores do not align")
    ranked_predictions = torch.empty_like(predictions)
    ranked_scores = torch.empty_like(cumulative_scores)
    for prompt in range(predictions.shape[0]):
        order = torch.argsort(
            cumulative_scores[prompt], descending=True, stable=True
        ).tolist()
        unique: list[int] = []
        duplicates: list[int] = []
        for candidate in order:
            if any(
                torch.equal(predictions[prompt, candidate], predictions[prompt, kept])
                for kept in unique
            ):
                duplicates.append(candidate)
            else:
                unique.append(candidate)
        final_order = torch.tensor(
            unique + duplicates,
            dtype=torch.long,
            device=predictions.device,
        )
        ranked_predictions[prompt] = predictions[prompt].index_select(0, final_order)
        ranked_scores[prompt] = cumulative_scores[prompt].index_select(0, final_order)
    return ranked_predictions, ranked_scores


@torch.no_grad()
def generate_particle_rollouts(
    wrapped_model: torch.nn.Module,
    prompt_batch: dict[str, torch.Tensor],
    *,
    particles: int,
    token_temperature: float,
    tau_threshold: float,
    ess_threshold_fraction: float,
    resample_boundaries: tuple[int, ...],
    enable_resampling: bool,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Generate equal-call monotone particles, optionally with adaptive SMC."""

    if particles <= 1:
        raise ValueError("the SMC diagnostic requires at least two particles")
    base = _base_model(wrapped_model)
    base.eval()
    timesteps = base.get_drm_inference_timesteps()
    if resample_boundaries and resample_boundaries[-1] >= len(timesteps):
        raise ValueError("SMC boundary lies outside the model trajectory")
    prompt_count = int(prompt_batch["inputs"].shape[0])
    particle_batch = repeat_batch(prompt_batch, particles)
    carry = base.initial_carry(particle_batch)
    puzzle_prefix = base.get_drm_eval_puzzle_prefix(carry)
    mask_token_id = int(base.config.mask_token_id)
    position_count = int(base.config.seq_len)
    train_timesteps = int(base.core.masking_scheduler.num_train_timesteps)
    current_grid = torch.full(
        (prompt_count * particles, position_count),
        mask_token_id,
        dtype=particle_batch["inputs"].dtype,
        device=particle_batch["inputs"].device,
    )
    trajectory_scores = torch.zeros(
        prompt_count,
        particles,
        position_count,
        dtype=torch.float32,
        device=current_grid.device,
    )
    committed_history = torch.zeros_like(trajectory_scores, dtype=torch.bool)
    log_weights = torch.zeros(
        prompt_count, particles, dtype=torch.float32, device=current_grid.device
    )
    lineage = torch.arange(
        particles, dtype=torch.long, device=current_grid.device
    ).expand(prompt_count, -1).clone()
    ess_history: list[torch.Tensor] = []
    resampled_history: list[torch.Tensor] = []
    lineage_history: list[torch.Tensor] = []
    newly_committed_history: list[torch.Tensor] = []

    for step_index, timestep in enumerate(timesteps):
        input_carry = carry
        new_carry, outputs = base(carry=carry, batch=particle_batch)
        actions = sample_raster_actions(
            outputs["logits"],
            keep_count=position_count,
            mask_token_id=mask_token_id,
            token_temperature=token_temperature,
            generator=generator,
        )
        sampled_confidences = _sampled_token_confidences(actions)
        still_masked = current_grid == mask_token_id
        if step_index == len(timesteps) - 1:
            commit_mask = still_masked
        else:
            commit_mask = tau_budget_commit_mask(
                sampled_confidences,
                still_masked,
                threshold=tau_threshold,
            )
        next_grid = current_grid.clone()
        next_grid[commit_mask] = actions.tokens[commit_mask]
        sampled_log_confidences = actions.token_log_probs_by_value.gather(
            -1, actions.tokens.unsqueeze(-1)
        ).squeeze(-1)
        grouped_commit = commit_mask.reshape(
            prompt_count, particles, position_count
        )
        grouped_log_confidence = sampled_log_confidences.reshape(
            prompt_count, particles, position_count
        )
        trajectory_scores = torch.where(
            grouped_commit,
            grouped_log_confidence,
            trajectory_scores,
        )
        committed_history |= grouped_commit

        outer_timestep, mask_fraction = _drm_rollout_clocks(
            next_grid,
            timestep=int(timestep),
            num_train_timesteps=train_timesteps,
            mask_token_id=mask_token_id,
        )
        full_embedding = base.core._embed_labels(next_grid, input_carry.task_prefix)
        decode_latent = torch.cat(
            [puzzle_prefix, full_embedding[:, int(base.core.puzzle_emb_len) :, :]],
            dim=1,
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
            active_batch=particle_batch,
            task_prefix=input_carry.task_prefix,
        )
        completed_action = step_index + 1
        smc_step = self_rewarding_smc_resample_step(
            log_weights,
            grouped_log_confidence,
            grouped_commit,
            ess_threshold_fraction=ess_threshold_fraction,
            resampling_enabled=(
                enable_resampling and completed_action in resample_boundaries
            ),
            generator=generator,
        )
        ancestors = smc_step.ancestor_indices
        next_grid = _gather_particles(next_grid, ancestors)
        assert next_grid is not None
        trajectory_scores = _gather_particles(
            trajectory_scores.reshape(prompt_count * particles, position_count),
            ancestors,
        ).reshape(prompt_count, particles, position_count)
        committed_history = _gather_particles(
            committed_history.reshape(prompt_count * particles, position_count),
            ancestors,
        ).reshape(prompt_count, particles, position_count)
        lineage = lineage.gather(1, ancestors)
        puzzle_prefix = _gather_particles(puzzle_prefix, ancestors)
        carry = ACTLoopState(
            recurrent_state=RecurrentState(
                decode_latent=_gather_particles(
                    carry.recurrent_state.decode_latent, ancestors
                ),
                scratchpad_latent=_gather_particles(
                    carry.recurrent_state.scratchpad_latent, ancestors
                ),
                outer_timestep=_gather_particles(
                    carry.recurrent_state.outer_timestep, ancestors
                ),
                mask_fraction=_gather_particles(
                    carry.recurrent_state.mask_fraction, ancestors
                ),
            ),
            step_count=_gather_particles(carry.step_count, ancestors),
            is_halted=_gather_particles(carry.is_halted, ancestors),
            active_batch={
                key: _gather_particles(value, ancestors)
                for key, value in particle_batch.items()
            },
            task_prefix=_gather_particles(carry.task_prefix, ancestors),
        )
        particle_batch = carry.active_batch
        current_grid = next_grid
        log_weights = smc_step.next_log_weight
        ess_history.append(smc_step.effective_sample_size)
        resampled_history.append(smc_step.resampled)
        lineage_history.append(lineage.clone())
        newly_committed_history.append(grouped_commit.sum(dim=-1))

    selected, cumulative_scores = self_rewarding_smc_final_particle(
        trajectory_scores,
        committed_history,
    )
    predictions = current_grid.reshape(prompt_count, particles, position_count)
    predictions, cumulative_scores = _rank_distinct(
        predictions, cumulative_scores
    )
    return {
        "predictions": predictions,
        "cumulative_scores": cumulative_scores,
        "paper_selected_particle": selected,
        "ess": torch.stack(ess_history, dim=1),
        "resampled": torch.stack(resampled_history, dim=1),
        "lineage": torch.stack(lineage_history, dim=1),
        "newly_committed": torch.stack(newly_committed_history, dim=1),
        "model_row_forward_calls": torch.tensor(
            prompt_count * particles * len(timesteps), dtype=torch.long
        ),
    }


def _arm_summary(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    *,
    row_forward_calls: int,
) -> dict[str, float | int]:
    prompt_count, candidate_count, cells = predictions.shape
    flat_predictions = predictions.reshape(prompt_count * candidate_count, cells)
    flat_labels = labels.unsqueeze(1).expand_as(predictions).reshape_as(flat_predictions)
    rewards, metrics = arc_verifier_reward(flat_predictions, flat_labels)
    exact = metrics["exact"].reshape(prompt_count, candidate_count).bool()
    cell_accuracy = metrics["cell_accuracy"].reshape(prompt_count, candidate_count)
    dimensions = metrics["dimensions"].reshape(prompt_count, candidate_count)
    unique_counts = torch.tensor(
        [torch.unique(predictions[row], dim=0).shape[0] for row in range(prompt_count)],
        dtype=torch.float32,
    )
    return {
        "prompts": prompt_count,
        "candidates_per_prompt": candidate_count,
        "exact_count_at_1": int(exact[:, :1].any(dim=1).sum()),
        "exact_count_at_2": int(exact[:, : min(2, candidate_count)].any(dim=1).sum()),
        "exact_count_at_max": int(exact.any(dim=1).sum()),
        "pass_at_1_support": float(exact[:, :1].any(dim=1).float().mean()),
        "pass_at_2_support": float(exact[:, : min(2, candidate_count)].any(dim=1).float().mean()),
        "pass_at_max_support": float(exact.any(dim=1).float().mean()),
        "mean_candidate_reward": float(rewards.mean()),
        "mean_max_reward": float(rewards.reshape(prompt_count, candidate_count).amax(dim=1).mean()),
        "mean_candidate_cell_accuracy": float(cell_accuracy.mean()),
        "mean_max_cell_accuracy": float(cell_accuracy.amax(dim=1).mean()),
        "mean_candidate_shape_accuracy": float(dimensions.mean()),
        "mean_unique_candidates": float(unique_counts.mean()),
        "model_row_forward_calls": row_forward_calls,
    }


def _atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if args.disable_compile:
        os.environ["DISABLE_COMPILE"] = "1"
    if args.max_prompts <= 0 or args.prompt_batch_size <= 0 or args.particles <= 1:
        raise ValueError("SMC prompt, batch, and particle counts are invalid")
    if not math.isfinite(args.token_temperature) or args.token_temperature <= 0:
        raise ValueError("SMC token temperature must be finite and positive")
    if not 0 < args.tau_threshold < 1:
        raise ValueError("SMC tau threshold must lie strictly between zero and one")
    if not torch.cuda.is_available():
        raise RuntimeError("the width-2048 SMC diagnostic requires CUDA")
    boundaries = _parse_boundaries(
        args.resample_boundaries,
        inference_steps=args.rollout_inference_steps,
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = _diagnostic_config(args)
    metadata = PuzzleDatasetMetadata(
        **json.loads(
            (Path(args.data_path) / "train" / "dataset.json").read_text(
                encoding="utf-8"
            )
        )
    )
    train_state = init_train_state(config, metadata, rank=0, world_size=1)
    train_state.total_steps = 1
    support_batches = _canonical_support_batches(
        Path(args.data_path),
        batch_size=args.prompt_batch_size,
        max_prompts=args.max_prompts,
        support_max_examples=int(config.support_max_examples),
    )

    arm_predictions: dict[str, list[torch.Tensor]] = {
        "independent_monotone": [],
        "self_rewarding_smc": [],
    }
    arm_aux: dict[str, list[dict[str, torch.Tensor]]] = {
        "independent_monotone": [],
        "self_rewarding_smc": [],
    }
    labels_all: list[torch.Tensor] = []
    puzzle_ids: list[torch.Tensor] = []
    seen = 0
    for batch_index, cpu_batch in enumerate(support_batches):
        if seen >= args.max_prompts:
            break
        remaining = args.max_prompts - seen
        if cpu_batch["inputs"].shape[0] > remaining:
            cpu_batch = {key: value[:remaining] for key, value in cpu_batch.items()}
        prompt_batch = _to_device(cpu_batch)
        train_state.step = batch_index + 1
        _attach_elastic_recurrence_controls(config, train_state, prompt_batch)
        batch_seed = args.seed + 1000 * batch_index
        for arm_index, (arm, enabled) in enumerate(
            (("independent_monotone", False), ("self_rewarding_smc", True))
        ):
            torch.manual_seed(batch_seed)
            torch.cuda.manual_seed_all(batch_seed)
            generator = torch.Generator(device="cuda").manual_seed(batch_seed)
            result = generate_particle_rollouts(
                train_state.model,
                prompt_batch,
                particles=args.particles,
                token_temperature=args.token_temperature,
                tau_threshold=args.tau_threshold,
                ess_threshold_fraction=args.ess_threshold_fraction,
                resample_boundaries=boundaries,
                enable_resampling=enabled,
                generator=generator,
            )
            arm_predictions[arm].append(result.pop("predictions").cpu())
            arm_aux[arm].append({key: value.cpu() for key, value in result.items()})
        labels_all.append(prompt_batch["labels"].cpu())
        if "puzzle_identifiers" in prompt_batch:
            puzzle_ids.append(prompt_batch["puzzle_identifiers"].cpu())
        seen += int(prompt_batch["inputs"].shape[0])
        print(f"[sr-smc] support prompts={seen}/{args.max_prompts}", flush=True)

    if seen == 0:
        raise RuntimeError("support dataloader yielded no SMC prompts")
    if seen != args.max_prompts:
        raise RuntimeError(
            "support dataloader coverage is incomplete: "
            f"expected {args.max_prompts}, observed {seen}; choose a batch size "
            "that preserves the complete support set"
        )
    labels = torch.cat(labels_all)
    predictions = {arm: torch.cat(parts) for arm, parts in arm_predictions.items()}
    auxiliary = {
        arm: {
            key: torch.cat([part[key] for part in parts], dim=0)
            if parts[0][key].ndim > 0
            else torch.stack([part[key] for part in parts]).sum()
            for key in parts[0]
        }
        for arm, parts in arm_aux.items()
    }
    summaries = {
        arm: _arm_summary(
            candidates,
            labels,
            row_forward_calls=int(auxiliary[arm]["model_row_forward_calls"]),
        )
        for arm, candidates in predictions.items()
    }
    control = summaries["independent_monotone"]
    treatment = summaries["self_rewarding_smc"]
    equal_calls = (
        control["model_row_forward_calls"] == treatment["model_row_forward_calls"]
    )
    promote = (
        equal_calls
        and treatment["exact_count_at_2"] > control["exact_count_at_2"]
        and treatment["exact_count_at_max"] >= control["exact_count_at_max"]
        and treatment["mean_unique_candidates"] >= 0.75 * control["mean_unique_candidates"]
    )
    resampled = auxiliary["self_rewarding_smc"]["resampled"]
    ess = auxiliary["self_rewarding_smc"]["ess"]
    lineage = auxiliary["self_rewarding_smc"]["lineage"]
    boundary_indices = torch.tensor(
        [boundary - 1 for boundary in boundaries],
        dtype=torch.long,
    )
    boundary_resampled = resampled.index_select(1, boundary_indices)
    boundary_ess = ess.index_select(1, boundary_indices)
    payload = {
        "schema_version": 1,
        "status": "complete",
        "protocol": "support-only zero-update equal-call Self-Rewarding SMC gate",
        "source_config": str(Path(args.source_config).resolve()),
        "source_checkpoint": str(Path(args.load_checkpoint).resolve()),
        "data_path": str(Path(args.data_path).resolve()),
        "data_split": "train support only",
        "query_labels_loaded": False,
        "optimizer_updates": 0,
        "prompt_count": seen,
        "particles": args.particles,
        "inference_steps": args.rollout_inference_steps,
        "token_temperature": args.token_temperature,
        "tau_threshold": args.tau_threshold,
        "ess_threshold_fraction": args.ess_threshold_fraction,
        "resample_boundaries_one_based": list(boundaries),
        "arms": summaries,
        "equal_model_row_forward_calls": equal_calls,
        "smc_diagnostics": {
            "resampled_prompt_boundary_fraction": float(
                boundary_resampled.float().mean()
            ),
            "resampled_prompt_fraction_by_boundary": (
                boundary_resampled.float().mean(dim=0).tolist()
            ),
            "mean_ess_by_boundary": boundary_ess.mean(dim=0).tolist(),
            "mean_ess_by_action": ess.mean(dim=0).tolist(),
            "mean_distinct_initial_ancestors_final": float(
                torch.tensor(
                    [torch.unique(row).numel() for row in lineage[:, -1]],
                    dtype=torch.float32,
                ).mean()
            ),
        },
        "promotion_gate": {
            "promote_full_query_evaluation": promote,
            "criterion": (
                "equal calls; strictly higher support exact count at top two; "
                "noninferior pass@max; at least 75% of control candidate diversity"
            ),
        },
    }
    tensor_path = output / "candidate_tensors.pt"
    temporary = tensor_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "predictions": predictions,
            "labels": labels,
            "puzzle_identifiers": torch.cat(puzzle_ids) if puzzle_ids else None,
            "auxiliary": auxiliary,
        },
        temporary,
    )
    os.replace(temporary, tensor_path)
    _atomic_json(output / "summary.json", payload)
    (output / "SELF_REWARDING_SMC_DIAGNOSTIC_COMPLETE").touch()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
