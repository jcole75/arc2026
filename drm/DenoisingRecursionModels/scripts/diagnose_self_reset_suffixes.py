#!/usr/bin/env python3
"""Support-only, zero-update SRPO-style DRM suffix diagnostic."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from models.drm_rl import arc_verifier_reward
from models.losses import IGNORE_LABEL_ID
from pretrain import (
    _attach_elastic_recurrence_controls,
    create_dataloader,
    init_train_state,
)
from train_drm_rl import (
    _base_model,
    _load_config,
    _to_device,
    generate_rollouts,
    generate_suffix_rollouts_from_records,
    select_self_reset_suffix_sources,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--load-checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-prompts", type=int, default=64)
    parser.add_argument("--prompt-batch-size", type=int, default=2)
    parser.add_argument("--base-rollouts", type=int, default=8)
    parser.add_argument("--retained-base-rollouts", type=int, default=4)
    parser.add_argument("--suffix-branches", type=int, default=4)
    parser.add_argument("--token-temperature", type=float, default=0.9)
    parser.add_argument("--position-temperature", type=float, default=0.5)
    parser.add_argument("--rollout-inference-steps", type=int)
    parser.add_argument("--seed", type=int, default=820102)
    parser.add_argument("--disable-compile", action="store_true")
    return parser.parse_args()


def _diagnostic_config(args: argparse.Namespace):
    shim = SimpleNamespace(
        source_config=args.source_config,
        run_name="drm_self_reset_suffix_diagnostic",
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
    # This is a frozen support-set diagnostic. Dynamic augmentation belongs to
    # subsequent training, not to the measurement of the source checkpoint.
    config.augment_train = False
    config.augment_dihedral = False
    config.augment_color = False
    config.augment_translate = False
    return config


def _arm_summary(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    *,
    action_steps: torch.Tensor,
    suffix_start: int | None,
) -> dict[str, float | int]:
    if predictions.ndim != 3 or labels.ndim != 2:
        raise ValueError("diagnostic predictions must be [prompt,candidate,cell]")
    prompts, candidates, cells = predictions.shape
    if labels.shape != (prompts, cells) or action_steps.shape != (prompts,):
        raise ValueError("diagnostic labels or action counts do not align")
    flat_predictions = predictions.reshape(prompts * candidates, cells)
    flat_labels = labels.unsqueeze(1).expand_as(predictions).reshape_as(
        flat_predictions
    )
    rewards, reward_metrics = arc_verifier_reward(flat_predictions, flat_labels)
    rewards = rewards.reshape(prompts, candidates)
    exact = reward_metrics["exact"].reshape(prompts, candidates).bool()
    cell_accuracy = reward_metrics["cell_accuracy"].reshape(prompts, candidates)
    dimensions = reward_metrics["dimensions"].reshape(prompts, candidates)
    any_exact = exact.any(dim=1)
    all_exact = exact.all(dim=1)
    unique_counts = torch.tensor(
        [
            int(torch.unique(predictions[row], dim=0).shape[0])
            for row in range(prompts)
        ],
        dtype=torch.float32,
    )
    summary: dict[str, float | int] = {
        "prompts": prompts,
        "candidates_per_prompt": candidates,
        "candidate_exact_fraction": float(exact.to(torch.float32).mean()),
        "pass_at_1_support": float(exact[:, :1].any(dim=1).to(torch.float32).mean()),
        "pass_at_2_support": float(exact[:, : min(2, candidates)].any(dim=1).to(torch.float32).mean()),
        "pass_at_4_support": float(exact[:, : min(4, candidates)].any(dim=1).to(torch.float32).mean()),
        "pass_at_max_support": float(any_exact.to(torch.float32).mean()),
        "mixed_outcome_fraction": float((any_exact & ~all_exact).to(torch.float32).mean()),
        "all_wrong_fraction": float((~any_exact).to(torch.float32).mean()),
        "all_correct_fraction": float(all_exact.to(torch.float32).mean()),
        "mean_candidate_reward": float(rewards.mean()),
        "mean_max_reward": float(rewards.amax(dim=1).mean()),
        "mean_candidate_cell_accuracy": float(cell_accuracy.mean()),
        "mean_max_cell_accuracy": float(cell_accuracy.amax(dim=1).mean()),
        "mean_candidate_shape_accuracy": float(dimensions.mean()),
        "mean_unique_candidates": float(unique_counts.mean()),
        "mean_candidate_action_steps_per_prompt": float(
            action_steps.to(torch.float32).mean()
        ),
        "total_candidate_action_steps": int(action_steps.sum()),
    }
    if suffix_start is not None:
        if not 0 < suffix_start < candidates:
            raise ValueError("suffix start must split the candidate group")
        summary["suffix_exact_fraction"] = float(
            exact[:, suffix_start:].to(torch.float32).mean()
        )
        summary["suffix_any_exact_fraction"] = float(
            exact[:, suffix_start:].any(dim=1).to(torch.float32).mean()
        )
    return summary


def _atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if args.disable_compile:
        os.environ["DISABLE_COMPILE"] = "1"
    if args.max_prompts <= 0 or args.prompt_batch_size <= 0:
        raise ValueError("diagnostic prompt counts must be positive")
    if args.base_rollouts != 8:
        raise ValueError("the preregistered SRPO diagnostic requires eight base rollouts")
    if args.retained_base_rollouts != 4 or args.suffix_branches != 4:
        raise ValueError("the preregistered suffix arms require four base plus four suffixes")
    if not math.isfinite(args.token_temperature) or args.token_temperature <= 0:
        raise ValueError("token temperature must be finite and positive")
    if not math.isfinite(args.position_temperature) or args.position_temperature <= 0:
        raise ValueError("position temperature must be finite and positive")
    if not torch.cuda.is_available():
        raise RuntimeError("the width-2048 suffix diagnostic requires CUDA")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = _diagnostic_config(args)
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
    train_state.total_steps = 1
    base = _base_model(train_state.model)
    timesteps = base.get_drm_inference_timesteps()
    if len(timesteps) < 5:
        raise ValueError("self-reset suffix localization requires at least five actions")

    base_generator = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    self_generator = torch.Generator(device="cuda").manual_seed(args.seed + 2)
    random_generator = torch.Generator(device="cuda").manual_seed(args.seed + 3)
    reset_generator = torch.Generator(device="cpu").manual_seed(args.seed + 4)

    arm_predictions: dict[str, list[torch.Tensor]] = {
        "eight_full_rollouts": [],
        "four_base_four_random_suffix": [],
        "four_base_four_self_reset_suffix": [],
    }
    labels_all: list[torch.Tensor] = []
    puzzle_ids: list[torch.Tensor] = []
    source_offsets: list[torch.Tensor] = []
    source_failed: list[torch.Tensor] = []
    self_steps: list[torch.Tensor] = []
    random_steps: list[torch.Tensor] = []
    self_scores: list[torch.Tensor] = []
    self_action_steps: list[torch.Tensor] = []
    random_action_steps: list[torch.Tensor] = []
    seen = 0
    for batch_index, (_set_name, cpu_batch, _effective_batch) in enumerate(loader):
        if seen >= args.max_prompts:
            break
        remaining = args.max_prompts - seen
        if cpu_batch["inputs"].shape[0] > remaining:
            cpu_batch = {key: value[:remaining] for key, value in cpu_batch.items()}
        prompt_batch = _to_device(cpu_batch)
        prompt_count = int(prompt_batch["inputs"].shape[0])
        train_state.step = batch_index + 1
        _attach_elastic_recurrence_controls(
            config, train_state, prompt_batch
        )
        (
            rollout_batch,
            records,
            base_predictions,
            _token_log_probs,
            _position_log_probs,
            _entropies,
            _fixed_state,
            _potentials,
            _dopsd,
        ) = generate_rollouts(
            train_state.model,
            prompt_batch,
            group_size=args.base_rollouts,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            gradient_boundaries=len(timesteps) - 1,
            gradient_boundary_selection="uniform",
            generator=base_generator,
            record_stepwise_context=True,
        )
        selected = select_self_reset_suffix_sources(
            records,
            base_predictions,
            rollout_batch["labels"],
            prompt_count=prompt_count,
            group_size=args.base_rollouts,
            retained_base_rollouts=args.retained_base_rollouts,
            random_reset_generator=reset_generator,
        )
        self_suffix, self_lengths = generate_suffix_rollouts_from_records(
            train_state.model,
            rollout_batch,
            records,
            source_rows=selected["source_rows"],
            record_indices=selected["self_record_indices"],
            branches=args.suffix_branches,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            generator=self_generator,
        )
        random_suffix, random_lengths = generate_suffix_rollouts_from_records(
            train_state.model,
            rollout_batch,
            records,
            source_rows=selected["source_rows"],
            record_indices=selected["random_record_indices"],
            branches=args.suffix_branches,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            generator=random_generator,
        )
        shaped_base = base_predictions.reshape(
            prompt_count, args.base_rollouts, -1
        )
        retained = shaped_base[:, : args.retained_base_rollouts]
        arm_predictions["eight_full_rollouts"].append(shaped_base.cpu())
        arm_predictions["four_base_four_random_suffix"].append(
            torch.cat([retained, random_suffix], dim=1).cpu()
        )
        arm_predictions["four_base_four_self_reset_suffix"].append(
            torch.cat([retained, self_suffix], dim=1).cpu()
        )
        labels_all.append(prompt_batch["labels"].cpu())
        if "puzzle_identifiers" in prompt_batch:
            puzzle_ids.append(prompt_batch["puzzle_identifiers"].cpu())
        source_offsets.append(selected["source_offsets"])
        source_failed.append(selected["source_failed"])
        self_steps.append(selected["self_step_indices"])
        random_steps.append(selected["random_step_indices"])
        self_scores.append(selected["self_boundary_scores"])
        self_action_steps.append(self_lengths)
        random_action_steps.append(random_lengths)
        seen += prompt_count
        print(
            f"[self-reset] prompts={seen}/{args.max_prompts} "
            f"failed_sources={int(torch.cat(source_failed).sum())}"
        )

    if seen == 0:
        raise RuntimeError("support dataloader yielded no diagnostic prompts")
    arms = {name: torch.cat(parts) for name, parts in arm_predictions.items()}
    labels = torch.cat(labels_all)
    self_lengths = torch.cat(self_action_steps)
    random_lengths = torch.cat(random_action_steps)
    full_action_count = torch.full(
        (seen,), args.base_rollouts * len(timesteps), dtype=torch.long
    )
    self_action_count = (
        args.retained_base_rollouts * len(timesteps)
        + args.suffix_branches * self_lengths
    )
    random_action_count = (
        args.retained_base_rollouts * len(timesteps)
        + args.suffix_branches * random_lengths
    )
    summaries = {
        "eight_full_rollouts": _arm_summary(
            arms["eight_full_rollouts"],
            labels,
            action_steps=full_action_count,
            suffix_start=None,
        ),
        "four_base_four_random_suffix": _arm_summary(
            arms["four_base_four_random_suffix"],
            labels,
            action_steps=random_action_count,
            suffix_start=args.retained_base_rollouts,
        ),
        "four_base_four_self_reset_suffix": _arm_summary(
            arms["four_base_four_self_reset_suffix"],
            labels,
            action_steps=self_action_count,
            suffix_start=args.retained_base_rollouts,
        ),
    }
    self_summary = summaries["four_base_four_self_reset_suffix"]
    controls = [
        summaries["eight_full_rollouts"],
        summaries["four_base_four_random_suffix"],
    ]
    promote = (
        float(self_summary["mixed_outcome_fraction"])
        > max(float(row["mixed_outcome_fraction"]) for row in controls)
        and float(self_summary["mean_max_reward"])
        >= max(float(row["mean_max_reward"]) for row in controls)
    )
    payload = {
        "schema_version": 1,
        "status": "complete",
        "protocol": "support-only zero-update SRPO-style self-reset suffix diagnostic",
        "source_config": str(Path(args.source_config).resolve()),
        "source_checkpoint": str(Path(args.load_checkpoint).resolve()),
        "data_path": str(Path(args.data_path).resolve()),
        "data_split": "train support only",
        "query_labels_loaded": False,
        "optimizer_updates": 0,
        "seed": args.seed,
        "prompt_count": seen,
        "inference_steps": len(timesteps),
        "base_rollouts": args.base_rollouts,
        "retained_base_rollouts": args.retained_base_rollouts,
        "suffix_branches": args.suffix_branches,
        "token_temperature": args.token_temperature,
        "position_temperature": args.position_temperature,
        "source_failed_fraction": float(
            torch.cat(source_failed).to(torch.float32).mean()
        ),
        "self_reset_step_histogram": {
            str(int(step)): int(count)
            for step, count in zip(
                *torch.unique(torch.cat(self_steps), return_counts=True)
            )
        },
        "random_reset_step_histogram": {
            str(int(step)): int(count)
            for step, count in zip(
                *torch.unique(torch.cat(random_steps), return_counts=True)
            )
        },
        "mean_self_reset_score": float(torch.cat(self_scores).mean()),
        "arms": summaries,
        "promotion_gate": {
            "promote_training_arm": promote,
            "criterion": (
                "self-reset strictly exceeds both eight-full and random-reset "
                "mixed-outcome fractions and does not reduce mean max support reward"
            ),
        },
    }
    candidate_path = output / "candidate_tensors.pt"
    candidate_tmp = candidate_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "arms": arms,
            "labels": labels,
            "puzzle_identifiers": (
                torch.cat(puzzle_ids) if puzzle_ids else None
            ),
            "source_offsets": torch.cat(source_offsets),
            "source_failed": torch.cat(source_failed),
            "self_reset_steps": torch.cat(self_steps),
            "random_reset_steps": torch.cat(random_steps),
            "self_action_steps": self_lengths,
            "random_action_steps": random_lengths,
        },
        candidate_tmp,
    )
    os.replace(candidate_tmp, candidate_path)
    _atomic_json(output / "summary.json", payload)
    (output / "SELF_RESET_SUFFIX_DIAGNOSTIC_COMPLETE").touch()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
