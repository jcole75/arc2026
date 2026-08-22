#!/usr/bin/env python3
"""Support-only successful-peer scratchpad credit diagnostic.

This is a zero-update adaptation of path-conditioned hindsight self-
distillation.  For a failed rollout in a mixed verifier group, the frozen
source model sees the failed rollout's exact visible boundary state while its
scratchpad is replaced by a successful sibling's scratchpad from the same
boundary.  Target labels select/score support rollouts only; they are never
inserted into the peer-scratchpad teacher state.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from models.drm_rl import arc_verifier_reward, core_logits
from models.losses import IGNORE_LABEL_ID
from models.recursive_reasoning.rm import RecurrentState
from pretrain import _attach_elastic_recurrence_controls, init_train_state
from scripts.diagnose_self_rewarding_smc import (
    _canonical_support_batches,
    _diagnostic_config,
)
from train_drm_rl import (
    _augment_prompt_views,
    _base_model,
    _to_device,
    generate_rollouts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--load-checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-prompts", type=int, default=94)
    parser.add_argument("--prompt-batch-size", type=int, default=8)
    parser.add_argument("--augmentation-views", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--token-temperature", type=float, default=1.0)
    parser.add_argument("--position-temperature", type=float, default=1.0)
    parser.add_argument("--rollout-inference-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=820123)
    parser.add_argument("--disable-compile", action="store_true")
    return parser.parse_args()


def select_peer_rows(
    exact: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Select failed rows, one successful peer, and a failed-peer control.

    ``exact`` is ``[prompt view, rollout]``.  Every failed sibling in a mixed
    group is retained. With a generator, each failed rollout independently
    draws a successful peer uniformly, matching HSD, and draws its failed-peer
    control uniformly from the other failures. Without a generator, selection
    is deterministic for small equation-level tests.
    """

    if exact.ndim != 2 or exact.dtype != torch.bool:
        raise ValueError("peer selection requires a boolean [prompt, rollout] tensor")
    if exact.shape[1] <= 1:
        raise ValueError("peer selection requires rollout groups larger than one")
    failed_rows: list[int] = []
    successful_rows: list[int] = []
    random_failed_rows: list[int] = []
    prompt_rows: list[int] = []
    group_size = exact.shape[1]
    for prompt_index, group in enumerate(exact):
        successes = torch.nonzero(group, as_tuple=False).flatten().tolist()
        failures = torch.nonzero(~group, as_tuple=False).flatten().tolist()
        if not successes or not failures:
            continue
        for failure_offset, failure in enumerate(failures):
            failed_rows.append(prompt_index * group_size + int(failure))
            if generator is None:
                successful_offset = 0
            else:
                successful_offset = int(
                    torch.randint(len(successes), (1,), generator=generator).item()
                )
            successful_rows.append(
                prompt_index * group_size + int(successes[successful_offset])
            )
            prompt_rows.append(prompt_index)
            if len(failures) > 1:
                alternatives = [row for row in failures if row != failure]
                if generator is None:
                    peer = failures[(failure_offset + 1) % len(failures)]
                else:
                    peer = alternatives[
                        int(
                            torch.randint(
                                len(alternatives), (1,), generator=generator
                            ).item()
                        )
                    ]
                random_failed_rows.append(prompt_index * group_size + int(peer))
            else:
                random_failed_rows.append(-1)
    return {
        "failed_rows": torch.tensor(failed_rows, dtype=torch.long),
        "successful_rows": torch.tensor(successful_rows, dtype=torch.long),
        "random_failed_rows": torch.tensor(random_failed_rows, dtype=torch.long),
        "prompt_rows": torch.tensor(prompt_rows, dtype=torch.long),
    }


def _safe_forward_kl(
    teacher_logits: torch.Tensor,
    baseline_logits: torch.Tensor,
) -> torch.Tensor:
    teacher_log_probs = torch.log_softmax(teacher_logits.to(torch.float32), dim=-1)
    baseline_log_probs = torch.log_softmax(baseline_logits.to(torch.float32), dim=-1)
    finite = torch.isfinite(teacher_log_probs) & torch.isfinite(baseline_log_probs)
    probabilities = torch.where(finite, teacher_log_probs.exp(), torch.zeros_like(teacher_log_probs))
    delta = torch.where(finite, teacher_log_probs - baseline_log_probs, torch.zeros_like(teacher_log_probs))
    return (probabilities * delta).sum(dim=-1).clamp_min(0.0)


def _target_probability(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    safe_labels = labels.masked_fill(labels == IGNORE_LABEL_ID, 0)
    return torch.softmax(logits.to(torch.float32), dim=-1).gather(
        -1, safe_labels.unsqueeze(-1)
    ).squeeze(-1)


def _masked_row_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.shape != mask.shape or values.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError("masked row means require aligned [row, cell] tensors")
    numerator = torch.where(mask, values, torch.zeros_like(values)).sum(dim=1)
    denominator = mask.sum(dim=1)
    means = numerator / denominator.clamp_min(1).to(values.dtype)
    return torch.where(denominator > 0, means, torch.full_like(means, torch.nan))


def _teacher_logits(
    base: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    state: RecurrentState,
) -> torch.Tensor:
    task_prefix = base.core.encode_task(batch)
    return core_logits(
        base.core(
            state,
            batch,
            task_prefix=task_prefix,
            state_noise_scheduler=None,
        )
    )


@torch.no_grad()
def collect_peer_condition_metrics(
    wrapped_model: torch.nn.Module,
    rollout_batch: dict[str, torch.Tensor],
    record: object,
    predictions: torch.Tensor,
    exact: torch.Tensor,
    *,
    group_size: int,
    prompt_view_offset: int,
    peer_generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Compare own, failed-peer, successful-peer, and endpoint teachers."""

    base = _base_model(wrapped_model)
    base.eval()
    row_count = int(rollout_batch["inputs"].shape[0])
    if row_count % group_size:
        raise ValueError("rollout rows do not form complete peer groups")
    exact_groups = exact.to(torch.bool).reshape(-1, group_size).to("cpu")
    selection = select_peer_rows(exact_groups, generator=peer_generator)
    failed_cpu = selection["failed_rows"]
    if failed_cpu.numel() == 0:
        return {
            "prompt_view_index": torch.empty(0, dtype=torch.long),
            "own_target_probability": torch.empty(0),
            "successful_target_probability": torch.empty(0),
            "random_failed_target_probability": torch.empty(0),
            "endpoint_target_probability": torch.empty(0),
            "successful_kl": torch.empty(0),
            "successful_kl_disagreement": torch.empty(0),
            "successful_kl_agreement": torch.empty(0),
            "random_failed_kl": torch.empty(0),
            "endpoint_kl": torch.empty(0),
            "terminal_error_fraction": torch.empty(0),
        }
    device = rollout_batch["inputs"].device
    failed = failed_cpu.to(device)
    successful = selection["successful_rows"].to(device)
    random_failed_cpu = selection["random_failed_rows"]
    random_available_cpu = random_failed_cpu >= 0
    selected_batch = {
        key: value.index_select(0, failed)
        for key, value in rollout_batch.items()
    }
    labels = selected_batch["labels"]
    valid = labels != IGNORE_LABEL_ID

    def state_with_scratchpad(scratchpad_rows: torch.Tensor) -> RecurrentState:
        return RecurrentState(
            decode_latent=record.decode_latent.index_select(0, failed_cpu).to(device),
            scratchpad_latent=record.scratchpad_latent.index_select(0, scratchpad_rows).to(device),
            outer_timestep=record.outer_timestep.index_select(0, failed_cpu).to(device),
            mask_fraction=record.mask_fraction.index_select(0, failed_cpu).to(device),
        )

    own_logits = _teacher_logits(base, selected_batch, state_with_scratchpad(failed_cpu))
    successful_logits = _teacher_logits(
        base,
        selected_batch,
        state_with_scratchpad(selection["successful_rows"]),
    )

    random_logits = torch.full_like(own_logits, torch.nan)
    if bool(random_available_cpu.any()):
        available_cpu = torch.nonzero(random_available_cpu, as_tuple=False).flatten()
        available = available_cpu.to(device)
        random_batch = {
            key: value.index_select(0, available)
            for key, value in selected_batch.items()
        }
        random_state = RecurrentState(
            decode_latent=record.decode_latent.index_select(
                0, failed_cpu.index_select(0, available_cpu)
            ).to(device),
            scratchpad_latent=record.scratchpad_latent.index_select(
                0, random_failed_cpu.index_select(0, available_cpu)
            ).to(device),
            outer_timestep=record.outer_timestep.index_select(
                0, failed_cpu.index_select(0, available_cpu)
            ).to(device),
            mask_fraction=record.mask_fraction.index_select(
                0, failed_cpu.index_select(0, available_cpu)
            ).to(device),
        )
        random_logits.index_copy_(
            0, available, _teacher_logits(base, random_batch, random_state)
        )

    if record.state_tokens is None:
        raise RuntimeError("peer diagnostic requires visible boundary tokens")
    endpoint_tokens = predictions.index_select(0, successful).clone()
    failed_state_tokens = record.state_tokens.index_select(0, failed_cpu).to(device)
    endpoint_tokens.masked_fill_(
        failed_state_tokens == int(base.config.mask_token_id),
        int(base.config.mask_token_id),
    )
    endpoint_prefix = base.core.encode_task(selected_batch)
    endpoint_decode = base.core._embed_labels(endpoint_tokens, endpoint_prefix)
    endpoint_state = RecurrentState(
        decode_latent=endpoint_decode,
        scratchpad_latent=(
            base.core.scratchpad_init.to(device)
            .expand(endpoint_decode.shape[0], endpoint_decode.shape[1], -1)
            .clone()
        ),
        outer_timestep=record.outer_timestep.index_select(0, failed_cpu).to(device),
        mask_fraction=record.mask_fraction.index_select(0, failed_cpu).to(device),
    )
    endpoint_logits = core_logits(
        base.core(
            endpoint_state,
            selected_batch,
            task_prefix=endpoint_prefix,
            state_noise_scheduler=None,
        )
    )

    failed_predictions = predictions.index_select(0, failed)
    successful_predictions = predictions.index_select(0, successful)
    disagreement = valid & failed_predictions.ne(successful_predictions)
    agreement = valid & ~disagreement
    own_target = _target_probability(own_logits, labels)
    successful_target = _target_probability(successful_logits, labels)
    endpoint_target = _target_probability(endpoint_logits, labels)
    successful_kl = _safe_forward_kl(successful_logits, own_logits)
    endpoint_kl = _safe_forward_kl(endpoint_logits, own_logits)
    random_target = torch.full_like(own_target, torch.nan)
    random_kl = torch.full_like(successful_kl, torch.nan)
    if bool(random_available_cpu.any()):
        available = torch.nonzero(random_available_cpu, as_tuple=False).flatten().to(device)
        random_target.index_copy_(
            0,
            available,
            _target_probability(
                random_logits.index_select(0, available),
                labels.index_select(0, available),
            ),
        )
        random_kl.index_copy_(
            0,
            available,
            _safe_forward_kl(
                random_logits.index_select(0, available),
                own_logits.index_select(0, available),
            ),
        )

    prompt_view_index = selection["prompt_rows"] + prompt_view_offset
    return {
        "prompt_view_index": prompt_view_index,
        "own_target_probability": _masked_row_mean(own_target, valid).cpu(),
        "successful_target_probability": _masked_row_mean(successful_target, valid).cpu(),
        "random_failed_target_probability": _masked_row_mean(random_target, valid).cpu(),
        "endpoint_target_probability": _masked_row_mean(endpoint_target, valid).cpu(),
        "successful_kl": _masked_row_mean(successful_kl, valid).cpu(),
        "successful_kl_disagreement": _masked_row_mean(successful_kl, disagreement).cpu(),
        "successful_kl_agreement": _masked_row_mean(successful_kl, agreement).cpu(),
        "random_failed_kl": _masked_row_mean(random_kl, valid).cpu(),
        "endpoint_kl": _masked_row_mean(endpoint_kl, valid).cpu(),
        "terminal_error_fraction": _masked_row_mean(
            failed_predictions.ne(labels).to(torch.float32), valid
        ).cpu(),
    }


def _finite_mean(values: torch.Tensor) -> float | None:
    finite = torch.isfinite(values)
    return float(values[finite].mean()) if bool(finite.any()) else None


def summarize_peer_condition_metrics(
    tensors: dict[str, torch.Tensor],
    *,
    prompt_view_count: int,
    augmentation_views: int,
) -> dict[str, object]:
    if prompt_view_count <= 0 or augmentation_views <= 0 or prompt_view_count % augmentation_views:
        raise ValueError("peer summary prompt/view counts are invalid")
    required = {
        "prompt_view_index",
        "own_target_probability",
        "successful_target_probability",
        "random_failed_target_probability",
        "endpoint_target_probability",
        "successful_kl",
        "successful_kl_disagreement",
        "successful_kl_agreement",
        "random_failed_kl",
        "endpoint_kl",
        "terminal_error_fraction",
    }
    if set(tensors) != required:
        raise ValueError("peer summary tensor schema mismatch")
    row_count = tensors["prompt_view_index"].numel()
    if any(value.numel() != row_count for value in tensors.values()):
        raise ValueError("peer summary tensors do not align")
    prompt_indices = tensors["prompt_view_index"].to(torch.long)
    if row_count and (
        int(prompt_indices.min()) < 0 or int(prompt_indices.max()) >= prompt_view_count
    ):
        raise ValueError("peer summary prompt indices are out of range")

    own = tensors["own_target_probability"]
    successful_lift = tensors["successful_target_probability"] - own
    random_lift = tensors["random_failed_target_probability"] - own
    endpoint_lift = tensors["endpoint_target_probability"] - own
    mixed_views = torch.zeros(prompt_view_count, dtype=torch.bool)
    view_lift = torch.full((prompt_view_count,), torch.nan)
    for view_index in prompt_indices.unique().tolist():
        mask = prompt_indices == int(view_index)
        mixed_views[int(view_index)] = True
        view_lift[int(view_index)] = successful_lift[mask].mean()
    paired_lifts = view_lift.reshape(-1, augmentation_views)
    paired_valid = torch.isfinite(paired_lifts).all(dim=1)
    if bool(paired_valid.any()):
        paired = paired_lifts[paired_valid]
        sign_agreement = float(
            (torch.sign(paired) == torch.sign(paired[:, :1])).all(dim=1).float().mean()
        )
        positive_all = float((paired > 0).all(dim=1).float().mean())
        pair_abs_difference = float(
            (paired - paired.mean(dim=1, keepdim=True)).abs().mean()
        )
    else:
        sign_agreement = 0.0
        positive_all = 0.0
        pair_abs_difference = 0.0

    successful_lift_mean = _finite_mean(successful_lift)
    random_lift_mean = _finite_mean(random_lift)
    disagreement_kl = _finite_mean(tensors["successful_kl_disagreement"])
    agreement_kl = _finite_mean(tensors["successful_kl_agreement"])
    original_mixed = mixed_views.reshape(-1, augmentation_views).any(dim=1)
    summary: dict[str, object] = {
        "failed_trajectory_count": row_count,
        "prompt_view_count": prompt_view_count,
        "mixed_prompt_view_count": int(mixed_views.sum()),
        "mixed_prompt_view_fraction": float(mixed_views.float().mean()),
        "mixed_original_prompt_count": int(original_mixed.sum()),
        "mixed_original_prompt_fraction": float(original_mixed.float().mean()),
        "own_target_probability": _finite_mean(own),
        "successful_peer_target_probability": _finite_mean(
            tensors["successful_target_probability"]
        ),
        "random_failed_peer_target_probability": _finite_mean(
            tensors["random_failed_target_probability"]
        ),
        "endpoint_privileged_target_probability": _finite_mean(
            tensors["endpoint_target_probability"]
        ),
        "successful_peer_target_probability_lift": successful_lift_mean,
        "random_failed_peer_target_probability_lift": random_lift_mean,
        "endpoint_privileged_target_probability_lift": _finite_mean(endpoint_lift),
        "successful_peer_forward_kl": _finite_mean(tensors["successful_kl"]),
        "successful_peer_forward_kl_disagreement": disagreement_kl,
        "successful_peer_forward_kl_agreement": agreement_kl,
        "random_failed_peer_forward_kl": _finite_mean(tensors["random_failed_kl"]),
        "endpoint_privileged_forward_kl": _finite_mean(tensors["endpoint_kl"]),
        "failed_terminal_error_fraction": _finite_mean(
            tensors["terminal_error_fraction"]
        ),
        "paired_view_count": int(paired_valid.sum()),
        "paired_view_lift_sign_agreement": sign_agreement,
        "paired_view_positive_lift_fraction": positive_all,
        "paired_view_lift_abs_difference": pair_abs_difference,
    }
    summary["recommend_matched_training_arm"] = bool(
        summary["mixed_original_prompt_count"] >= 10
        and successful_lift_mean is not None
        and successful_lift_mean > 0
        and random_lift_mean is not None
        and successful_lift_mean > random_lift_mean
        and disagreement_kl is not None
        and agreement_kl is not None
        and disagreement_kl > agreement_kl
        and positive_all >= 0.5
    )
    summary["promotion_criterion"] = (
        "at least ten original prompts with a mixed verifier group; positive "
        "successful-peer target-probability lift exceeding the random-failed "
        "control; successful-peer KL larger on final-grid disagreement cells; "
        "both augmented views positive for at least half of paired mixed prompts"
    )
    return summary


def _atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if args.disable_compile:
        os.environ["DISABLE_COMPILE"] = "1"
    if (
        args.max_prompts <= 0
        or args.prompt_batch_size <= 0
        or args.augmentation_views <= 0
        or args.group_size <= 1
        or args.rollout_inference_steps <= 1
    ):
        raise ValueError("peer scratchpad diagnostic sizes are invalid")
    if not (
        math.isfinite(args.token_temperature)
        and args.token_temperature > 0
        and math.isfinite(args.position_temperature)
        and args.position_temperature > 0
    ):
        raise ValueError("peer scratchpad temperatures must be finite and positive")
    if not torch.cuda.is_available():
        raise RuntimeError("the width-2048 peer scratchpad diagnostic requires CUDA")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = _diagnostic_config(args)
    from dataset.common import PuzzleDatasetMetadata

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

    collected: dict[str, list[torch.Tensor]] = {
        key: []
        for key in (
            "prompt_view_index",
            "own_target_probability",
            "successful_target_probability",
            "random_failed_target_probability",
            "endpoint_target_probability",
            "successful_kl",
            "successful_kl_disagreement",
            "successful_kl_agreement",
            "random_failed_kl",
            "endpoint_kl",
            "terminal_error_fraction",
        )
    }
    augmentation_rng = np.random.default_rng(args.seed + 1_000_003)
    canonical_seen = 0
    prompt_view_seen = 0
    rollout_model_row_calls = 0
    teacher_model_row_calls = 0
    mixed_groups = 0
    for batch_index, cpu_batch in enumerate(support_batches):
        canonical_count = int(cpu_batch["inputs"].shape[0])
        augmented = _augment_prompt_views(
            cpu_batch,
            views=args.augmentation_views,
            rng=augmentation_rng,
            mode="full",
        )
        prompt_batch = _to_device(augmented)
        train_state.step = batch_index + 1
        _attach_elastic_recurrence_controls(config, train_state, prompt_batch)
        batch_seed = args.seed + 1000 * batch_index
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed_all(batch_seed)
        generator = torch.Generator(device="cuda").manual_seed(batch_seed)
        (
            rollout_batch,
            records,
            predictions,
            _token_log_probs,
            _position_log_probs,
            _entropies,
            _fixed_state,
            _potentials,
            _dopsd,
        ) = generate_rollouts(
            train_state.model,
            prompt_batch,
            group_size=args.group_size,
            token_temperature=args.token_temperature,
            position_temperature=args.position_temperature,
            gradient_boundaries=1,
            gradient_boundary_selection="uniform",
            generator=generator,
            record_progress_logits=True,
        )
        if len(records) != 1 or records[0].state_tokens is None:
            raise RuntimeError("peer diagnostic requires one visible-state boundary")
        _rewards, reward_metrics = arc_verifier_reward(
            predictions, rollout_batch["labels"]
        )
        exact = reward_metrics["exact"].to(torch.bool)
        batch_metrics = collect_peer_condition_metrics(
            train_state.model,
            rollout_batch,
            records[0],
            predictions,
            exact,
            group_size=args.group_size,
            prompt_view_offset=prompt_view_seen,
            peer_generator=torch.Generator(device="cpu").manual_seed(
                batch_seed + 7_919
            ),
        )
        for key, value in batch_metrics.items():
            collected[key].append(value)
        failed_count = int(batch_metrics["prompt_view_index"].numel())
        mixed_groups += int(batch_metrics["prompt_view_index"].unique().numel())
        random_count = int(
            torch.isfinite(batch_metrics["random_failed_target_probability"]).sum()
        )
        teacher_model_row_calls += failed_count * 3 + random_count
        augmented_count = int(prompt_batch["inputs"].shape[0])
        rollout_model_row_calls += (
            augmented_count
            * args.group_size
            * int(config.arch.diffusion_num_inference_steps)
        )
        canonical_seen += canonical_count
        prompt_view_seen += augmented_count
        del prompt_batch, rollout_batch, records, predictions, batch_metrics
        torch.cuda.empty_cache()
        print(
            f"[peer-hsd] canonical={canonical_seen}/{args.max_prompts} "
            f"mixed_views={mixed_groups}",
            flush=True,
        )

    if canonical_seen != args.max_prompts:
        raise RuntimeError(
            f"peer diagnostic support coverage mismatch: expected {args.max_prompts}, got {canonical_seen}"
        )
    tensors = {
        key: torch.cat(values) if values else torch.empty(0)
        for key, values in collected.items()
    }
    tensors["prompt_view_index"] = tensors["prompt_view_index"].to(torch.long)
    summary = summarize_peer_condition_metrics(
        tensors,
        prompt_view_count=prompt_view_seen,
        augmentation_views=args.augmentation_views,
    )
    summary.update(
        {
            "schema_version": 1,
            "status": "complete",
            "protocol": "support-only zero-update successful-peer scratchpad HSD gate",
            "paper": "https://arxiv.org/abs/2606.15576",
            "paper_faithful_training_objective": False,
            "scope": (
                "scratchpad-only carrier test; paper also conditions on the ground-truth answer"
            ),
            "source_config": str(Path(args.source_config).resolve()),
            "source_checkpoint": str(Path(args.load_checkpoint).resolve()),
            "data_path": str(Path(args.data_path).resolve()),
            "data_split": "train support pseudo-queries only",
            "query_labels_loaded": False,
            "optimizer_updates": 0,
            "canonical_support_prompt_count": canonical_seen,
            "augmentation_views": args.augmentation_views,
            "augmentation_mode": "dynamic online complete D4/color/translation",
            "group_size": args.group_size,
            "rollout_inference_steps": int(config.arch.diffusion_num_inference_steps),
            "gradient_boundaries": 1,
            "gradient_boundary_selection": "uniform noninitial boundary",
            "rollout_model_row_forward_calls": rollout_model_row_calls,
            "teacher_model_row_forward_calls": teacher_model_row_calls,
            "model_row_forward_calls": rollout_model_row_calls + teacher_model_row_calls,
            "peer_condition": (
                "failed visible grid/task/clock/mask with successful sibling same-boundary scratchpad"
            ),
            "peer_selection": "seeded uniform successful sibling per failed rollout",
            "random_control": (
                "failed visible grid/task/clock/mask with a different failed sibling same-boundary scratchpad"
            ),
            "endpoint_control": (
                "successful final grid forward-masked at the failed boundary with scratchpad reset"
            ),
            "teacher_parameters": "frozen source policy",
            "successful_peer_state_contains_target_grid": False,
            "support_labels_used_to_select_successful_peer": True,
            "support_labels_used_only_for_selection_and_posthoc_scoring": True,
            "token_temperature": args.token_temperature,
            "position_temperature": args.position_temperature,
        }
    )
    tensor_path = output / "diagnostic_tensors.pt"
    temporary = tensor_path.with_suffix(".pt.tmp")
    torch.save(tensors, temporary)
    os.replace(temporary, tensor_path)
    _atomic_json(output / "summary.json", summary)
    (output / "PEER_SCRATCHPAD_HSD_DIAGNOSTIC_COMPLETE").touch()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
