from typing import Any, Tuple, Dict, Sequence, Optional

import torch
import torch.nn.functional as F
from torch import nn
import math

from models.grid_features.basic_structure_auxiliary import basic_structure_loss
from models.grid_features.change_map_auxiliary import change_map_loss
from models.input_denoising_adapter import same_shape_negative_candidates

IGNORE_LABEL_ID = -100


def input_denoising_auxiliary(
    outputs: Dict[str, torch.Tensor],
    active_batch: Dict[str, torch.Tensor],
) -> tuple[torch.Tensor | int, Dict[str, torch.Tensor]]:
    """Return the already-weighted CJ-DRM-lite input reconstruction loss.

    The adapter reports a per-example term scaled by
    ``input_denoising_aux_weight`` and normalized over masked cells only.
    """

    per_example = outputs.get("input_denoising_auxiliary_loss_per_example")
    if per_example is None:
        return 0, {}
    labels = active_batch.get("labels")
    if labels is None:
        raise ValueError("input denoising auxiliary requires labels")
    batch_size = labels.shape[0]
    if per_example.shape != (batch_size,):
        raise ValueError(
            "input denoising auxiliary loss must have shape [batch]"
        )
    valid_examples = (labels != IGNORE_LABEL_ID).reshape(batch_size, -1).any(
        dim=-1
    )
    metric_count = valid_examples.sum().to(
        device=per_example.device,
        dtype=torch.float32,
    )
    auxiliary_loss = per_example.to(torch.float32)[valid_examples].sum()
    metric_names = (
        "masked_cell_fraction",
        "masked_cells_per_example",
        "valid_cell_fraction",
        "reconstruction_accuracy",
        "mean_timestep",
        "feedback_enabled",
        "reconstruction_weight",
        "anneal_scale",
        "effective_clean_probability",
        "feedback_rms",
        "candidate_conditioning_enabled",
        "input_reconstruction_loss",
        "output_reconstruction_loss",
        "candidate_negative_reconstruction_loss",
        "candidate_contrastive_loss",
        "candidate_contrastive_active_fraction",
    )
    metrics: Dict[str, torch.Tensor] = {}
    for name in metric_names:
        key = f"input_denoising_{name}"
        if key in outputs:
            metrics[key] = outputs[key].detach() * metric_count
    recon = outputs.get("input_denoising_reconstruction_loss_per_example")
    if recon is not None:
        metrics["input_denoising_reconstruction_loss"] = (
            recon.to(torch.float32)[valid_examples].sum().detach()
        )
    metrics["input_denoising_aux_loss"] = auxiliary_loss.detach()
    return auxiliary_loss, metrics


def support_context_consistency_auxiliary(
    outputs: Dict[str, torch.Tensor],
    active_batch: Dict[str, torch.Tensor],
) -> tuple[torch.Tensor | int, Dict[str, torch.Tensor]]:
    """Sum the already-weighted support context-consistency loss."""

    per_example = outputs.get(
        "support_context_consistency_loss_per_example"
    )
    if per_example is None:
        return 0, {}
    labels = active_batch.get("labels")
    if labels is None:
        raise ValueError("support context consistency requires labels")
    batch_size = labels.shape[0]
    if per_example.shape != (batch_size,):
        raise ValueError(
            "support context consistency loss must have shape [batch]"
        )
    valid_examples = (labels != IGNORE_LABEL_ID).reshape(batch_size, -1).any(
        dim=-1
    )
    metric_count = valid_examples.sum().to(
        device=per_example.device,
        dtype=torch.float32,
    )
    auxiliary_loss = per_example.to(torch.float32)[valid_examples].sum()
    metrics: Dict[str, torch.Tensor] = {
        "support_context_consistency_aux_loss": auxiliary_loss.detach(),
    }
    for name in (
        "support_context_consistency_loss",
        "support_context_consistency_cosine",
        "support_context_consistency_active_fraction",
        "support_context_consistency_weight",
    ):
        if name in outputs:
            metrics[name] = outputs[name].detach() * metric_count
    return auxiliary_loss, metrics


def s(x, epsilon=1e-30):
    return torch.where(
        x<0,
        1/(1-x+ epsilon),
        x + 1
    )


def log_stablemax(x, dim=-1):
    # Work directly in log space.  This is algebraically identical to
    # log(s(x) / sum(s(x))), but avoids materializing the probability tensor
    # and the associated loss of precision before taking the logarithm.
    # Keep both torch.where branches in-domain because compiled elementwise
    # kernels may evaluate both expressions before selecting the result.
    negative = x < 0
    negative_x = torch.where(negative, x, torch.zeros_like(x))
    nonnegative_x = torch.where(negative, torch.zeros_like(x), x)
    log_s_x = torch.where(
        negative,
        -torch.log1p(-negative_x),
        torch.log1p(nonnegative_x),
    )
    return log_s_x - torch.logsumexp(log_s_x, dim=dim, keepdim=True)


def stablemax_cross_entropy(logits, labels, ignore_index: int = -100, valid_mask=None):
    # StableMax does not require float64 when evaluated in log space.  FP64 is
    # particularly expensive on consumer Ampere GPUs, while float32 retains
    # ample range for the log1p/logsumexp formulation above.
    logprobs = log_stablemax(logits.to(torch.float32), dim=-1)

    if valid_mask is None:
        valid_mask = (labels != ignore_index)
    transformed_labels = torch.where(valid_mask, labels, 0)
    prediction_logprobs = torch.gather(logprobs, index=transformed_labels.to(torch.long).unsqueeze(-1), dim=-1).squeeze(-1)

    return -torch.where(valid_mask, prediction_logprobs, 0)


def softmax_cross_entropy(
    logits,
    labels,
    ignore_index: int = -100,
    valid_mask=None,
):
    # Cast logits to f32
    # Flatten logits
    if valid_mask is not None:
        labels = torch.where(valid_mask, labels, ignore_index)
    return F.cross_entropy(logits.to(torch.float32).view(-1, logits.shape[-1]), labels.to(torch.long).view(-1), ignore_index=ignore_index, reduction="none").view(labels.shape)


def learnability_informed_valid_mask(
    logits: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
    outer_timestep: torch.Tensor,
    random_scores: torch.Tensor,
    *,
    mode: str,
    vanilla_coefficient: float = 3.0,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Select a timestep-matched subset of supervised target cells.

    This is a deliberately named LIFT-inspired *approximation*.  Unlike the
    published two-pass LIFT objective, it does not first build a more heavily
    masked ``t + rho`` view and then reveal rejected targets.  Instead it
    keeps DRM's sampled state fixed and changes only which valid target cells
    contribute to the primary language-model loss.  ``random_matched`` is the
    indispensable equal-sparsity control; ``lift2`` chooses hard cells below
    t=0.5 and easy cells above it; ``lift3`` adds the paper's random middle
    regime with weights ``(3t(1-t), t, 1-t)``.

    Selection is stopped-gradient.  The number selected in every example is
    ``round(t * valid_cells)``, clamped to one for nonempty examples, matching
    the lower-noise target cardinality in LIFT while holding forward compute
    constant across treatment and control.
    """

    normalized_mode = str(mode).strip().lower()
    allowed = {"random_matched", "lift2", "lift3"}
    if normalized_mode not in allowed:
        raise ValueError(
            "learnability loss mode must be one of "
            f"{sorted(allowed)}, got {mode!r}"
        )
    if logits.shape[:-1] != labels.shape:
        raise ValueError("learnability logits and labels have incompatible shapes")
    if valid_mask.shape != labels.shape or random_scores.shape != labels.shape:
        raise ValueError(
            "learnability valid mask and random scores must match labels"
        )
    if outer_timestep.shape != (labels.shape[0],):
        raise ValueError("learnability outer timestep must have shape [batch]")
    if not math.isfinite(vanilla_coefficient) or vanilla_coefficient <= 0:
        raise ValueError("learnability vanilla coefficient must be positive")

    with torch.no_grad():
        valid_mask = valid_mask.to(torch.bool)
        valid_counts = valid_mask.sum(dim=-1)
        valid_examples = valid_counts > 0
        timestep = outer_timestep.detach().to(torch.float32).clamp(0.0, 1.0)
        selected_counts = torch.round(
            timestep * valid_counts.to(torch.float32)
        ).to(torch.long)
        selected_counts = torch.where(
            valid_examples,
            selected_counts.clamp_min(1),
            torch.zeros_like(selected_counts),
        )
        selected_counts = torch.minimum(selected_counts, valid_counts)

        safe_labels = torch.where(valid_mask, labels, 0).to(torch.long)
        gold_log_probability = F.log_softmax(
            logits.detach().to(torch.float32), dim=-1
        ).gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)

        # Policy ids: 0=random, 1=easy/high-confidence, 2=hard/low-confidence.
        if normalized_mode == "random_matched":
            policy = torch.zeros_like(valid_counts)
        elif normalized_mode == "lift2":
            policy = torch.where(
                timestep >= 0.5,
                torch.ones_like(valid_counts),
                torch.full_like(valid_counts, 2),
            )
        else:
            policy_weights = torch.stack(
                (
                    vanilla_coefficient * timestep * (1.0 - timestep),
                    timestep,
                    1.0 - timestep,
                ),
                dim=-1,
            )
            policy = policy_weights.argmax(dim=-1)

        ranking_scores = torch.where(
            policy.unsqueeze(-1) == 1,
            gold_log_probability,
            torch.where(
                policy.unsqueeze(-1) == 2,
                -gold_log_probability,
                random_scores.detach().to(torch.float32),
            ),
        ).masked_fill(~valid_mask, float("-inf"))

        # Full-length sorting avoids data-dependent top-k shapes and keeps the
        # optional objective friendly to torch.compile.
        order = ranking_scores.argsort(dim=-1, descending=True, stable=True)
        take_by_rank = (
            torch.arange(labels.shape[1], device=labels.device).unsqueeze(0)
            < selected_counts.unsqueeze(-1)
        )
        selected_mask = torch.zeros_like(valid_mask)
        selected_mask.scatter_(dim=-1, index=order, src=take_by_rank)
        selected_mask &= valid_mask

        divisor = valid_counts.clamp_min(1).to(torch.float32)
        selected_divisor = selected_counts.clamp_min(1).to(torch.float32)
        gold_probability = gold_log_probability.exp()
        per_example_selected_probability = (
            gold_probability * selected_mask.to(torch.float32)
        ).sum(dim=-1) / selected_divisor
        metric_dtype = torch.float32
        metrics = {
            "learnability_selected_fraction": (
                selected_counts.to(metric_dtype) / divisor
            )[valid_examples].sum(),
            "learnability_random_mode_fraction": (
                (policy == 0) & valid_examples
            ).to(metric_dtype).sum(),
            "learnability_easy_mode_fraction": (
                (policy == 1) & valid_examples
            ).to(metric_dtype).sum(),
            "learnability_hard_mode_fraction": (
                (policy == 2) & valid_examples
            ).to(metric_dtype).sum(),
            "learnability_selected_gold_probability": (
                per_example_selected_probability[valid_examples].sum()
            ),
        }
    return selected_mask, metrics


def weighted_token_loss(
    loss_fn,
    logits: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    eos_loss_weight: float,
    focal_gamma: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-example valid-token loss and its effective divisor."""
    if eos_loss_weight <= 0:
        raise ValueError("eos_loss_weight must be positive")
    token_weights = valid_mask.to(torch.float32)
    if eos_loss_weight != 1.0:
        token_weights = torch.where(
            labels == 1,
            token_weights * float(eos_loss_weight),
            token_weights,
        )
    divisor = token_weights.sum(dim=-1).clamp_min(1)
    token_loss = loss_fn(
        logits,
        labels,
        ignore_index=IGNORE_LABEL_ID,
        valid_mask=valid_mask,
    )
    if focal_gamma < 0 or not math.isfinite(focal_gamma):
        raise ValueError("focal_gamma must be finite and nonnegative")
    if focal_gamma > 0:
        # For both softmax CE and StableMax CE, exp(-CE) is the gold-class
        # probability under the corresponding normalization.  Keep this path
        # live so the gradient is the actual focal objective rather than only
        # a detached hard-example reweighting heuristic.
        gold_probability = torch.exp(-token_loss).clamp(0.0, 1.0)
        focal_weights = (
            (1.0 - gold_probability).pow(focal_gamma)
            * valid_mask.to(torch.float32)
        )
        # Preserve the ordinary objective's per-example loss scale.  Without
        # this normalization, focal loss silently acts like a much smaller LR
        # once most cells become easy, confounding the intended comparison.
        focal_mean = focal_weights.detach().sum(dim=-1) / valid_mask.sum(
            dim=-1
        ).clamp_min(1).to(torch.float32)
        focal_weights = focal_weights / focal_mean.clamp_min(1e-8).unsqueeze(-1)
        token_loss = token_loss * focal_weights
    return (
        (token_loss * token_weights / divisor.unsqueeze(-1)).sum(dim=-1),
        divisor,
    )


def focal_gamma_for_batch(
    config: Any,
    batch: Dict[str, torch.Tensor],
    *,
    training: bool,
) -> float:
    """Resolve an exact-resume focal schedule for the current optimizer step."""
    target = float(getattr(config, "focal_loss_gamma", 0.0))
    if not training or target == 0:
        return 0.0
    steps = batch.get("focal_loss_train_step")
    if steps is None:
        raise KeyError("scheduled focal loss requires focal_loss_train_step")
    if steps.ndim != 1 or steps.shape[0] == 0:
        raise ValueError("focal_loss_train_step must be a nonempty vector")
    step = int(steps[0].item())
    if bool((steps != step).any().item()):
        raise ValueError("focal_loss_train_step must be batch coherent")
    start = int(getattr(config, "focal_loss_start_step", 0))
    ramp = int(getattr(config, "focal_loss_ramp_steps", 0))
    if step < start:
        return 0.0
    if ramp <= 0:
        return target
    return target * min(1.0, max(0.0, (step - start) / ramp))


@torch.no_grad()
def focal_loss_diagnostics(
    loss_fn,
    logits: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    focal_gamma: float,
) -> Dict[str, torch.Tensor]:
    """Summarize focal concentration as per-example metric sums."""
    valid_mask = valid_mask.to(torch.bool)
    valid_counts = valid_mask.sum(dim=-1)
    valid_examples = valid_counts > 0
    divisor = valid_counts.clamp_min(1).to(torch.float32)
    token_loss = loss_fn(
        logits,
        labels,
        ignore_index=IGNORE_LABEL_ID,
        valid_mask=valid_mask,
    )
    probability = torch.exp(-token_loss).clamp(0.0, 1.0)
    raw_weights = (
        (1.0 - probability).pow(float(focal_gamma))
        if focal_gamma > 0
        else torch.ones_like(probability)
    ) * valid_mask.to(torch.float32)
    mean_weight = raw_weights.sum(dim=-1) / divisor
    normalized_weights = raw_weights / mean_weight.clamp_min(1e-8).unsqueeze(-1)
    masked_max = normalized_weights.masked_fill(~valid_mask, float("-inf")).max(
        dim=-1
    ).values
    masked_max = torch.where(valid_examples, masked_max, torch.zeros_like(masked_max))
    hard_fraction = (
        ((normalized_weights > 1.0) & valid_mask).sum(dim=-1).to(torch.float32)
        / divisor
    )
    mean_probability = (
        (probability * valid_mask.to(torch.float32)).sum(dim=-1) / divisor
    )
    return {
        "focal_target_probability": mean_probability[valid_examples].sum(),
        "focal_weight_max": masked_max[valid_examples].sum(),
        "focal_weight_above_one_fraction": hard_fraction[valid_examples].sum(),
    }


def padding_reconstruction_loss(
    loss_fn,
    logits: torch.Tensor,
    padding_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Return a per-example mean loss for reconstructing padding token zero."""
    if padding_mask is None:
        return logits.new_zeros(logits.shape[0], dtype=torch.float32)
    padding_mask = padding_mask.to(torch.bool)
    pad_targets = torch.zeros_like(padding_mask, dtype=torch.long)
    token_loss = loss_fn(
        logits,
        pad_targets,
        ignore_index=IGNORE_LABEL_ID,
        valid_mask=padding_mask,
    )
    divisor = padding_mask.sum(dim=-1).clamp_min(1)
    return (token_loss / divisor.unsqueeze(-1)).sum(dim=-1)


def refinement_memory_wrong_code_indices(
    puzzle_identifiers: torch.Tensor,
) -> torch.Tensor:
    """Assign every row a deterministic code from a different ARC task.

    Reuse is allowed when a minibatch is imbalanced; the causal requirement is
    that no row receives a code compiled from the same task.  This makes the
    alignment screen robust to repeated augmented views without relying on
    dataloader ordering or consuming RNG state.
    """

    if puzzle_identifiers.ndim != 1:
        raise ValueError("puzzle identifiers must have shape (batch_size,)")
    batch_size = int(puzzle_identifiers.shape[0])
    if batch_size < 2:
        raise ValueError("wrong-code alignment requires at least two examples")
    identifiers = puzzle_identifiers.to(torch.long)
    if torch.unique(identifiers).numel() < 2:
        raise ValueError(
            "wrong-code alignment requires at least two distinct tasks"
        )

    rows = torch.arange(batch_size, device=identifiers.device)
    wrong = torch.full_like(rows, -1)
    for offset in range(1, batch_size):
        candidates = (rows + offset) % batch_size
        usable = (wrong < 0) & (
            identifiers.index_select(0, candidates) != identifiers
        )
        wrong = torch.where(usable, candidates, wrong)
    if bool((wrong < 0).any().item()):
        raise RuntimeError("failed to construct a cross-task code assignment")
    return wrong


def refinement_memory_alignment_auxiliary(
    correct_loss: torch.Tensor,
    wrong_loss: torch.Tensor,
    valid_examples: torch.Tensor,
    *,
    weight: float,
    margin: float,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Bound correct-code query loss below a matched wrong-code replay."""

    if correct_loss.ndim != 1 or wrong_loss.shape != correct_loss.shape:
        raise ValueError("alignment losses must have matching batch vectors")
    if valid_examples.shape != correct_loss.shape:
        raise ValueError("alignment validity must match the loss vectors")
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("alignment weight must be finite and nonnegative")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("alignment margin must be finite and nonnegative")

    valid = valid_examples.to(torch.bool)
    correct = correct_loss.to(torch.float32)
    wrong = wrong_loss.to(torch.float32)
    hinge = F.relu(margin + correct - wrong)
    raw_loss = hinge[valid].sum()
    # At weight zero raw_loss still retains the wrong stream in the autograd
    # graph.  The compute control therefore executes the same backward graph
    # while applying no margin gradient.
    weighted_loss = raw_loss * weight
    valid_count = valid.sum().to(torch.float32)
    return weighted_loss, {
        "refinement_memory_alignment_loss": raw_loss.detach(),
        "refinement_memory_alignment_weighted_loss": weighted_loss.detach(),
        "refinement_memory_alignment_correct_lm_loss": (
            correct[valid].sum().detach()
        ),
        "refinement_memory_alignment_wrong_lm_loss": (
            wrong[valid].sum().detach()
        ),
        "refinement_memory_alignment_gap": (
            (wrong - correct)[valid].sum().detach()
        ),
        "refinement_memory_alignment_active_fraction": (
            (hinge[valid] > 0).to(torch.float32).sum().detach()
        ),
        "refinement_memory_alignment_weight": (
            correct.new_tensor(weight) * valid_count
        ),
        "refinement_memory_alignment_margin": (
            correct.new_tensor(margin) * valid_count
        ),
    }


def _rng_snapshot(*, include_cuda: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
    return (
        torch.random.get_rng_state().clone(),
        (
            [state.clone() for state in torch.cuda.get_rng_state_all()]
            if include_cuda
            else []
        ),
    )


def _restore_rng_snapshot(
    snapshot: tuple[torch.Tensor, list[torch.Tensor]],
) -> None:
    cpu_state, cuda_states = snapshot
    torch.random.set_rng_state(cpu_state)
    if cuda_states:
        torch.cuda.set_rng_state_all(cuda_states)


def elastic_ilsd_ramp_fraction(
    optimizer_step: int,
    ramp_steps: int,
) -> float:
    """Linear GT-to-teacher transition, keyed only by optimizer step."""
    if optimizer_step <= 0:
        raise ValueError("elastic ILSD optimizer step must be positive")
    if ramp_steps < 0:
        raise ValueError("elastic ILSD ramp steps must be nonnegative")
    if ramp_steps <= 1:
        return 1.0
    return min(1.0, max(0.0, (optimizer_step - 1) / (ramp_steps - 1)))


def elastic_intermediate_auxiliary(
    outputs: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
    loss_fn,
    config: Any,
) -> tuple[torch.Tensor | int, Dict[str, torch.Tensor]]:
    """One-student GT/ILSD objective with a stopped-gradient final teacher."""
    selected_depth = outputs.get("elastic_recurrence_depth")
    if selected_depth is None:
        return 0, {}

    valid_counts = valid_mask.sum(dim=-1)
    valid_examples = valid_counts > 0
    metric_count = valid_examples.sum().to(
        device=selected_depth.device,
        dtype=torch.float32,
    )
    metrics: Dict[str, torch.Tensor] = {
        "elastic_recurrence_depth": selected_depth.detach().to(torch.float32)
        * metric_count,
    }
    student_logits = outputs.get("elastic_intermediate_logits")
    gt_base_weight = float(config.elastic_intermediate_loss_weight)
    il_sd_base_weight = float(config.elastic_ilsd_weight)
    if student_logits is None:
        if gt_base_weight > 0 or il_sd_base_weight > 0:
            raise RuntimeError(
                "elastic intermediate objective is missing student logits"
            )
        return 0, metrics
    if student_logits.shape != outputs["logits"].shape:
        raise ValueError("elastic student and teacher logits must have equal shape")

    train_step_tensor = outputs.get("elastic_recurrence_train_step")
    student_cycle = outputs.get("elastic_intermediate_cycle")
    if train_step_tensor is None or student_cycle is None:
        raise RuntimeError("elastic intermediate objective is missing diagnostics")
    optimizer_step = int(train_step_tensor.item())
    ramp = elastic_ilsd_ramp_fraction(
        optimizer_step,
        int(config.elastic_ilsd_ramp_steps),
    )
    gt_weight = gt_base_weight * (1.0 - ramp)
    il_sd_weight = il_sd_base_weight * ramp

    per_example_gt, effective_divisor = weighted_token_loss(
        loss_fn,
        student_logits,
        labels,
        valid_mask,
        eos_loss_weight=float(config.eos_loss_weight),
    )
    gt_loss = per_example_gt[valid_examples].sum()

    temperature = float(config.elastic_ilsd_temperature)
    # The final output remains trainable through its ordinary supervised loss,
    # but it is a strict stop-gradient target on the distillation branch.
    teacher_scaled = outputs["logits"].detach().to(torch.float32) / temperature
    student_scaled = student_logits.to(torch.float32) / temperature
    teacher_log_prob = F.log_softmax(teacher_scaled, dim=-1)
    teacher_prob = teacher_log_prob.exp()
    student_log_prob = F.log_softmax(student_scaled, dim=-1)
    token_kl = (
        teacher_prob * (teacher_log_prob - student_log_prob)
    ).sum(dim=-1) * (temperature * temperature)
    token_weights = valid_mask.to(torch.float32)
    if float(config.eos_loss_weight) != 1.0:
        token_weights = torch.where(
            labels == 1,
            token_weights * float(config.eos_loss_weight),
            token_weights,
        )
    per_example_kl = (
        token_kl * token_weights / effective_divisor.unsqueeze(-1)
    ).sum(dim=-1)
    il_sd_loss = per_example_kl[valid_examples].sum()
    auxiliary_loss = gt_weight * gt_loss + il_sd_weight * il_sd_loss

    token_entropy = -(teacher_prob * teacher_log_prob).sum(dim=-1)
    per_example_entropy = (
        token_entropy * valid_mask.to(torch.float32)
        / valid_counts.clamp_min(1).unsqueeze(-1)
    ).sum(dim=-1)
    token_agreement = (
        student_logits.argmax(dim=-1) == outputs["logits"].argmax(dim=-1)
    ) & valid_mask
    per_example_agreement = (
        token_agreement.to(torch.float32).sum(dim=-1)
        / valid_counts.clamp_min(1)
    )
    metrics.update(
        {
            "elastic_intermediate_cycle": student_cycle.detach().to(torch.float32)
            * metric_count,
            "elastic_ilsd_ramp": torch.as_tensor(
                ramp,
                device=selected_depth.device,
                dtype=torch.float32,
            )
            * metric_count,
            "elastic_intermediate_gt_weight": torch.as_tensor(
                gt_weight,
                device=selected_depth.device,
                dtype=torch.float32,
            )
            * metric_count,
            "elastic_ilsd_weight": torch.as_tensor(
                il_sd_weight,
                device=selected_depth.device,
                dtype=torch.float32,
            )
            * metric_count,
            "elastic_intermediate_gt_loss": gt_loss.detach(),
            "elastic_ilsd_loss": il_sd_loss.detach(),
            "elastic_aux_loss": auxiliary_loss.detach(),
            "elastic_teacher_entropy": per_example_entropy[
                valid_examples
            ].sum().detach(),
            "elastic_student_teacher_agreement": per_example_agreement[
                valid_examples
            ].sum().detach(),
        }
    )
    return auxiliary_loss, metrics


def arc_grid_shape_match(
    predictions: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Return per-example output-shape correctness on a square ARC canvas.

    The bounding span of color tokens is translation invariant, so this metric
    remains meaningful for the randomly translated examples used in pretraining.
    """
    if predictions.shape != labels.shape or predictions.ndim != 2:
        raise ValueError("ARC shape metric expects matching [batch, sequence] tensors")
    sequence_length = predictions.shape[1]
    grid_side = math.isqrt(sequence_length)
    if grid_side * grid_side != sequence_length:
        raise ValueError("ARC shape metric requires a square token canvas")

    def spans(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        colors = ((tokens >= 2) & (tokens <= 11)).reshape(
            -1, grid_side, grid_side
        )
        occupied_rows = colors.any(dim=2)
        occupied_columns = colors.any(dim=1)
        positions = torch.arange(grid_side, device=tokens.device).unsqueeze(0)
        first_row = torch.where(
            occupied_rows, positions, grid_side
        ).min(dim=1).values
        last_row = torch.where(
            occupied_rows, positions, -1
        ).max(dim=1).values
        first_column = torch.where(
            occupied_columns, positions, grid_side
        ).min(dim=1).values
        last_column = torch.where(
            occupied_columns, positions, -1
        ).max(dim=1).values
        present = occupied_rows.any(dim=1) & occupied_columns.any(dim=1)
        height = (last_row - first_row + 1).clamp_min(0)
        width = (last_column - first_column + 1).clamp_min(0)
        return height, width, present

    predicted_height, predicted_width, prediction_present = spans(predictions)
    target_height, target_width, target_present = spans(labels)
    return (
        prediction_present
        & target_present
        & (predicted_height == target_height)
        & (predicted_width == target_width)
    )


def routed_layer_auxiliary(
    outputs: Dict[str, torch.Tensor],
    config: Any,
    batch_size: int,
) -> tuple[torch.Tensor | int, Dict[str, torch.Tensor]]:
    """Return router regularization and diagnostics for an R²LM forward."""
    if "router_logits" not in outputs:
        return 0, {}
    router_logits = outputs["router_logits"].to(torch.float32)
    route_indices = outputs["route_indices"].to(torch.long)
    route_probabilities = torch.softmax(router_logits, dim=-1)
    flat_probabilities = route_probabilities.reshape(
        -1, route_probabilities.shape[-1]
    )
    mean_probabilities = flat_probabilities.mean(dim=0)
    num_experts = route_probabilities.shape[-1]
    balance_loss = num_experts * torch.square(
        mean_probabilities - (1.0 / num_experts)
    ).sum()
    z_loss = torch.square(torch.logsumexp(router_logits, dim=-1)).mean()
    auxiliary_loss = batch_size * (
        config.routed_router_balance_weight * balance_loss
        + config.routed_router_z_weight * z_loss
    )
    entropy = -(
        route_probabilities * torch.log(route_probabilities.clamp_min(1e-9))
    ).sum(dim=-1)
    selected_probability = torch.gather(
        route_probabilities,
        dim=-1,
        index=route_indices.unsqueeze(-1),
    ).squeeze(-1)
    raw_route_indices = route_probabilities.argmax(dim=-1)
    recurrent_steps = route_indices.shape[1] if route_indices.ndim == 2 else 1
    metrics = {
        "router_aux_loss": auxiliary_loss.detach(),
        "router_balance_loss": balance_loss.detach() * batch_size,
        "router_z_loss": z_loss.detach() * batch_size,
        "router_entropy": entropy.detach().sum() / recurrent_steps,
        "router_selected_probability": (
            selected_probability.detach().sum() / recurrent_steps
        ),
    }
    for expert_index in range(num_experts):
        metrics[f"router_route_{expert_index}_count"] = (
            route_indices == expert_index
        ).sum() / recurrent_steps
        metrics[f"router_raw_route_{expert_index}_count"] = (
            raw_route_indices == expert_index
        ).sum() / recurrent_steps
    if route_indices.ndim == 2:
        for step_index in range(route_indices.shape[1]):
            for expert_index in range(num_experts):
                metrics[
                    f"router_step_{step_index}_route_{expert_index}_count"
                ] = (route_indices[:, step_index] == expert_index).sum()
                metrics[
                    f"router_raw_step_{step_index}_route_{expert_index}_count"
                ] = (raw_route_indices[:, step_index] == expert_index).sum()
    return auxiliary_loss, metrics


def route_loop_auxiliary(
    outputs: Dict[str, torch.Tensor],
) -> tuple[torch.Tensor | int, Dict[str, torch.Tensor]]:
    """Return MoLE token-router regularization and compact diagnostics."""
    auxiliary_loss = outputs.get("route_loop_aux_loss")
    if auxiliary_loss is None:
        return 0, {}
    metrics = {
        "route_loop_aux_loss": auxiliary_loss.detach(),
        "route_loop_balance_loss": outputs["route_loop_balance_loss"],
        "route_loop_z_loss": outputs["route_loop_z_loss"],
        "route_loop_entropy": outputs["route_loop_entropy"],
        "route_loop_calls": outputs["route_loop_calls"],
    }
    for expert_index, load in enumerate(outputs["route_loop_expert_load"]):
        metrics[f"route_loop_expert_{expert_index}_load"] = load
    return auxiliary_loss, metrics


def loop_residual_auxiliary(
    outputs: Dict[str, torch.Tensor],
    active_batch: Dict[str, torch.Tensor],
    config: Any,
) -> tuple[torch.Tensor | int, Dict[str, torch.Tensor]]:
    """Return predictive NLL plus loop-attention/prediction diagnostics."""

    has_attention = "loop_attention_calls" in outputs
    has_predictive = "predictive_coding_calls" in outputs
    if not has_attention and not has_predictive:
        return 0, {}

    labels = active_batch.get("labels")
    if labels is not None:
        batch_size = labels.shape[0]
        valid_examples = (labels != IGNORE_LABEL_ID).reshape(
            batch_size,
            -1,
        ).any(dim=-1)
    else:
        inputs = active_batch.get("inputs")
        if inputs is None:
            raise ValueError(
                "loop residual metrics require labels or inputs"
            )
        batch_size = inputs.shape[0]
        valid_examples = torch.ones(
            batch_size,
            device=inputs.device,
            dtype=torch.bool,
        )
    reference = (
        outputs["loop_attention_calls"]
        if has_attention
        else outputs["predictive_coding_calls"]
    )
    metric_count = valid_examples.sum().to(
        device=reference.device,
        dtype=torch.float32,
    )
    metrics: Dict[str, torch.Tensor] = {}

    if has_attention:
        attention_names = (
            "entropy",
            "effective_sources",
            "max_weight",
            "anchor_weight",
            "current_weight",
            "off_diagonal_weight",
            "effective_age",
            "gate",
            "gate_abs",
            "query_norm",
            "retrieval_rms_ratio",
            "correction_rms",
            "calls",
        )
        metrics.update(
            {
                f"loop_attention_{name}": outputs[
                    f"loop_attention_{name}"
                ].detach()
                * metric_count
                for name in attention_names
            }
        )

    total_loss: torch.Tensor | int = 0
    if has_predictive:
        predictive_names = (
            "nll",
            "error_rms",
            "precision_mean",
            "precision_std",
            "precision_min",
            "precision_max",
            "correction_rms",
            "error_context_rms",
            "calls",
        )
        metrics.update(
            {
                f"predictive_coding_{name}": outputs[
                    f"predictive_coding_{name}"
                ].detach()
                * metric_count
                for name in predictive_names
            }
        )
        nll_per_example = outputs.get(
            "predictive_coding_nll_per_example"
        )
        if nll_per_example is not None:
            if nll_per_example.shape != (batch_size,):
                raise ValueError(
                    "predictive coding NLL must have shape [batch]"
                )
            auxiliary_loss = (
                float(config.predictive_coding_aux_weight)
                * nll_per_example.to(torch.float32)[valid_examples]
                .sum()
            )
            total_loss = auxiliary_loss
            metrics[
                "predictive_coding_aux_loss"
            ] = auxiliary_loss.detach()
    return total_loss, metrics


def refinement_memory_diagnostics(
    outputs: Dict[str, torch.Tensor],
    active_batch: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Return batch-weighted RMA-DRM mechanism diagnostics."""

    reads = outputs.get("refinement_memory_reads")
    if reads is None:
        return {}
    labels = active_batch.get("labels")
    if labels is None:
        inputs = active_batch.get("inputs")
        if inputs is None:
            raise ValueError(
                "refinement memory metrics require labels or inputs"
            )
        valid_examples = torch.ones(
            inputs.shape[0],
            device=inputs.device,
            dtype=torch.bool,
        )
    else:
        valid_examples = (labels != IGNORE_LABEL_ID).reshape(
            labels.shape[0],
            -1,
        ).any(dim=-1)
    metric_count = valid_examples.sum().to(
        device=reads.device,
        dtype=torch.float32,
    )
    scalar_names = (
        "code_rms",
        "read_gate",
        "read_gate_abs",
        "residual_rms",
        "atom_entropy",
        "effective_atoms",
        "top_weight",
        "reads",
        "updates",
        "update_gate",
        "code_delta_rms",
        "candidate_delta_rms",
        "updated_code_rms",
        "support_prefix_keep_fraction",
        "support_prefix_drop_fraction",
        "support_prefix_dropout_probability",
        "grounded_support_loss_before",
        "grounded_support_loss_after",
        "grounded_support_improvement",
        "grounded_gradient_rms",
        "grounded_accepted_fraction",
    )
    metrics = {
        f"refinement_memory_{name}": outputs[
            f"refinement_memory_{name}"
        ].detach()
        * metric_count
        for name in scalar_names
    }
    for name in (
        "carrier_c0_loss",
        "carrier_c0_cosine",
        "carrier_c0_prediction_rms",
        "carrier_final_loss",
        "carrier_final_cosine",
        "carrier_final_prediction_rms",
        "support_probe_c0_loss",
        "support_probe_c0_accuracy",
        "support_probe_c0_valid_tokens",
        "support_probe_final_loss",
        "support_probe_final_accuracy",
        "support_probe_final_valid_tokens",
    ):
        value = outputs.get(f"refinement_memory_{name}")
        if value is not None:
            metrics[f"refinement_memory_{name}"] = (
                value.detach() * metric_count
            )
    for atom_index, load in enumerate(
        outputs["refinement_memory_atom_load"]
    ):
        metrics[f"refinement_memory_atom_{atom_index}_load"] = (
            load.detach() * metric_count
        )
    return metrics


def refinement_memory_carrier_auxiliary(
    outputs: Dict[str, torch.Tensor],
    active_batch: Dict[str, torch.Tensor],
    config: Any,
) -> tuple[torch.Tensor | int, Dict[str, torch.Tensor]]:
    """Apply the support-derived, code-only c0 carrier objective."""

    per_example = outputs.get(
        "refinement_memory_carrier_c0_loss_per_example"
    )
    weight = float(
        getattr(config, "refinement_memory_carrier_aux_weight", 0.0)
    )
    if per_example is None:
        if weight > 0:
            raise RuntimeError(
                "carrier auxiliary weight is active but the model emitted no "
                "carrier loss"
            )
        return 0, {}
    if weight <= 0:
        raise RuntimeError(
            "the model emitted a carrier loss with a nonpositive weight"
        )
    labels = active_batch.get("labels")
    if labels is None:
        raise ValueError("carrier auxiliary loss requires labels for validity")
    valid_examples = (labels != IGNORE_LABEL_ID).reshape(
        labels.shape[0],
        -1,
    ).any(dim=-1)
    if per_example.shape != (labels.shape[0],):
        raise ValueError(
            "carrier auxiliary loss must have shape (batch_size,)"
        )
    raw_loss = per_example.to(torch.float32)[valid_examples].sum()
    weighted_loss = weight * raw_loss
    valid_count = valid_examples.sum().to(torch.float32)
    return weighted_loss, {
        "refinement_memory_carrier_aux_loss": raw_loss.detach(),
        "refinement_memory_carrier_aux_loss_weighted": (
            weighted_loss.detach()
        ),
        "refinement_memory_carrier_aux_weight": (
            per_example.new_tensor(weight, dtype=torch.float32) * valid_count
        ),
    }


def refinement_memory_support_probe_auxiliary(
    outputs: Dict[str, torch.Tensor],
    active_batch: Dict[str, torch.Tensor],
    config: Any,
) -> tuple[torch.Tensor | int, Dict[str, torch.Tensor]]:
    """Train the support-only energy used by grounded code updates."""

    per_example = outputs.get(
        "refinement_memory_support_probe_c0_loss_per_example"
    )
    weight = float(
        getattr(config, "refinement_memory_support_probe_aux_weight", 0.0)
    )
    if per_example is None:
        if weight > 0:
            raise RuntimeError(
                "support-probe weight is active but no probe loss was emitted"
            )
        return 0, {}
    if weight <= 0:
        raise RuntimeError(
            "the model emitted a support-probe loss with nonpositive weight"
        )
    labels = active_batch.get("labels")
    if labels is None or per_example.shape != (labels.shape[0],):
        raise ValueError(
            "support-probe auxiliary loss must match the active batch"
        )
    valid_examples = active_batch["support_mask"].to(torch.bool).any(dim=1)
    raw_loss = per_example.to(torch.float32)[valid_examples].sum()
    weighted_loss = weight * raw_loss
    valid_count = valid_examples.sum().to(torch.float32)
    return weighted_loss, {
        "refinement_memory_support_probe_aux_loss": raw_loss.detach(),
        "refinement_memory_support_probe_aux_loss_weighted": (
            weighted_loss.detach()
        ),
        "refinement_memory_support_probe_aux_weight": (
            per_example.new_tensor(weight, dtype=torch.float32) * valid_count
        ),
    }


def observed_innovation_auxiliary(
    outputs: Dict[str, torch.Tensor],
    active_batch: Dict[str, torch.Tensor],
) -> tuple[torch.Tensor | int, Dict[str, torch.Tensor]]:
    """Return the already-weighted observed-innovation reconstruction loss.

    The recurrent core averages the per-example term over final-gradient
    THINK calls, so it is added exactly once here.  Reconstruction-only and
    feedback arms share this path; the feedback flag changes only the state
    correction, not the predictor objective.
    """

    per_example = outputs.get("observed_innovation_auxiliary_loss_per_example")
    if per_example is None:
        return 0, {}
    labels = active_batch.get("labels")
    if labels is None:
        raise ValueError("observed innovation auxiliary requires labels")
    batch_size = labels.shape[0]
    if per_example.shape != (batch_size,):
        raise ValueError(
            "observed innovation auxiliary loss must have shape [batch]"
        )
    valid_examples = (labels != IGNORE_LABEL_ID).reshape(batch_size, -1).any(
        dim=-1
    )
    metric_count = valid_examples.sum().to(
        device=per_example.device,
        dtype=torch.float32,
    )
    auxiliary_loss = per_example.to(torch.float32)[valid_examples].sum()
    metric_names = (
        "reconstruction_rms",
        "innovation_rms",
        "assistant_correction_rms",
        "observed_cell_fraction",
        "observed_cells_per_example",
        "feedback_enabled",
        "reconstruction_weight",
        "calls",
    )
    metrics = {
        f"observed_innovation_{name}": outputs[
            f"observed_innovation_{name}"
        ].detach()
        * metric_count
        for name in metric_names
    }
    metrics["observed_innovation_aux_loss"] = auxiliary_loss.detach()
    return auxiliary_loss, metrics


def dense_prior_diagnostics(
    outputs: dict[str, torch.Tensor],
    active_batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Return batch-weighted, detached diagnostics for dense-only priors."""

    diagnostic_names = (
        "dense_source_fusion_residual_rms",
        "dense_source_fusion_injection_rms_ratio",
        "dense_grid_rope_gate",
        "dense_grid_rope_gate_abs",
        "dense_edit_prior_gate_abs",
        "dense_edit_prior_prior_rms",
        "dense_edit_prior_seen_row_fraction",
        "dense_edit_prior_query_seen_transition_fraction",
        "dense_edit_prior_query_copy_fallback_fraction",
        "support_role_terminal_effective_gain",
        "support_role_terminal_prior_rms",
        "support_role_terminal_seen_transition_fraction",
        "support_role_terminal_change_probability",
        "support_role_terminal_mask_density",
        "support_role_terminal_selected_component_density",
        "dense_local_contrast_gate",
        "dense_local_contrast_gate_abs",
        "dense_local_contrast_contrast_rms",
        "dense_local_contrast_residual_rms",
        "dense_local_contrast_residual_rms_ratio",
        "dense_input_shape_prior_gate",
        "dense_input_shape_prior_gate_abs",
        "dense_input_shape_prior_prior_rms",
        "dense_input_shape_prior_input_eos_fraction",
        "dense_input_shape_prior_input_interior_fraction",
    )
    present_names = [
        name for name in diagnostic_names if name in outputs
    ]
    if not present_names:
        return {}

    labels = active_batch.get("labels")
    if labels is not None:
        batch_size = labels.shape[0]
        valid_examples = (labels != IGNORE_LABEL_ID).reshape(
            batch_size,
            -1,
        ).any(dim=-1)
    else:
        inputs = active_batch.get("inputs")
        if inputs is None:
            raise ValueError(
                "dense prior metrics require labels or inputs"
            )
        batch_size = inputs.shape[0]
        valid_examples = torch.ones(
            batch_size,
            device=inputs.device,
            dtype=torch.bool,
        )

    reference = outputs[present_names[0]]
    metric_count = valid_examples.sum().to(
        device=reference.device,
        dtype=torch.float32,
    )
    metrics: dict[str, torch.Tensor] = {}
    for name in present_names:
        value = outputs[name]
        if value.numel() != 1:
            raise ValueError(
                f"dense prior diagnostic {name} must be scalar"
            )
        metrics[name] = value.detach().to(torch.float32) * metric_count
    return metrics


def diffusion_corruption_diagnostics(
    active_batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Return batch sums for optional training-only diffusion corruptions."""
    metrics = {}
    for name in (
        "diffusion_training_timestep_fraction",
        "diffusion_training_mask_ratio",
        "diffusion_uniform_transition_fraction",
        "diffusion_uniform_transition_changed_fraction",
    ):
        value = active_batch.get(name)
        if value is not None:
            metrics[name] = value.detach().sum()
    return metrics


def _standardized_returns(values: torch.Tensor) -> torch.Tensor:
    centered = values - values.mean()
    scale = centered.square().mean().sqrt().clamp_min(1e-6)
    return centered / scale


def routed_loop_group_relative_returns(
    rewards: torch.Tensor,
    puzzle_identifiers: torch.Tensor | None,
) -> torch.Tensor:
    """Normalize detached controller rewards within repeated puzzle groups.

    A singleton cannot provide a counterfactual baseline, so it receives the
    batch-standardized return for critic calibration; the actor masks such
    examples later.  Batch standardization is also the complete fallback when
    candidate grouping metadata is absent or no puzzle repeats in the batch.
    """
    rewards = rewards.detach().to(torch.float32).reshape(-1)
    batch_returns = _standardized_returns(rewards)
    if puzzle_identifiers is None:
        return batch_returns
    identifiers = puzzle_identifiers.detach().to(rewards.device).reshape(-1)
    if identifiers.shape != rewards.shape:
        raise ValueError(
            "puzzle_identifiers must have one entry per controller reward"
        )

    _, inverse, counts = torch.unique(
        identifiers,
        return_inverse=True,
        return_counts=True,
    )
    group_sums = torch.zeros(
        counts.shape[0],
        device=rewards.device,
        dtype=rewards.dtype,
    )
    group_sums.index_add_(0, inverse, rewards)
    group_means = group_sums / counts.to(rewards.dtype)
    centered = rewards - group_means[inverse]
    group_square_sums = torch.zeros_like(group_sums)
    group_square_sums.index_add_(0, inverse, centered.square())
    group_scales = (
        group_square_sums / counts.to(rewards.dtype)
    ).sqrt().clamp_min(1e-6)
    group_returns = centered / group_scales[inverse]
    return torch.where(counts[inverse] > 1, group_returns, batch_returns)


def routed_loop_controller_auxiliary(
    outputs: Dict[str, torch.Tensor],
    active_batch: Dict[str, torch.Tensor],
    per_example_lm_loss: torch.Tensor,
    config: Any,
) -> tuple[torch.Tensor | int, Dict[str, torch.Tensor]]:
    """Return controller regularization, actor-critic losses, and diagnostics."""
    calls = outputs.get("routed_loop_controller_calls")
    if calls is None:
        return 0, {}

    batch_size = per_example_lm_loss.shape[0]
    labels = active_batch.get("labels")
    if labels is not None and labels.shape[:1] == (batch_size,):
        valid_examples = (labels != IGNORE_LABEL_ID).reshape(
            batch_size,
            -1,
        ).any(dim=-1)
    else:
        valid_examples = torch.ones(
            batch_size,
            device=per_example_lm_loss.device,
            dtype=torch.bool,
        )
    metric_count = valid_examples.sum().to(per_example_lm_loss.dtype)
    metric_names = (
        "balance_loss",
        "z_loss",
        "budget_loss",
        "entropy",
        "route_margin",
        "mean_depth",
        "continue_rate",
        "halt_rate",
        "reopen_rate",
        "depth_entropy",
        "option_termination_rate",
        "option_termination_entropy",
        "calls",
    )
    metrics = {
        f"routed_loop_controller_{name}": outputs[
            f"routed_loop_controller_{name}"
        ].detach()
        * metric_count
        for name in metric_names
    }
    for name in (
        "active_token_balance_loss",
        "active_token_opcode_entropy",
        "active_token_pointer_entropy",
        "active_token_write_rate",
        "active_token_halt_rate",
        "active_token_oracle_write_rate",
        "active_token_update_rms",
        "active_token_residual_rms",
    ):
        value = outputs.get(f"routed_loop_controller_{name}")
        if value is not None:
            metrics[f"routed_loop_controller_{name}"] = (
                value.detach() * metric_count
            )
    for option_index, load in enumerate(
        outputs["routed_loop_controller_option_load"]
    ):
        metrics[f"routed_loop_controller_option_{option_index}_load"] = (
            load.detach() * metric_count
        )
    for option_index, load in enumerate(
        outputs["routed_loop_controller_argmax_option_load"]
    ):
        metrics[
            f"routed_loop_controller_argmax_option_{option_index}_load"
        ] = load.detach() * metric_count
    active_token_load = outputs.get(
        "routed_loop_controller_active_token_opcode_load"
    )
    if active_token_load is not None:
        for opcode_index, load in enumerate(active_token_load):
            metrics[
                "routed_loop_controller_active_token_opcode_"
                f"{opcode_index}_load"
            ] = load.detach() * metric_count

    auxiliary_loss = outputs.get("routed_loop_controller_aux_loss")
    total_loss: torch.Tensor | int = 0
    if auxiliary_loss is not None:
        total_loss = auxiliary_loss
        metrics["routed_loop_controller_aux_loss"] = auxiliary_loss.detach()

    optimization_names = (
        "routed_loop_controller_policy_terms",
        "routed_loop_controller_value_terms",
        "routed_loop_controller_policy_entropy_terms",
    )
    present_optimization = [name in outputs for name in optimization_names]
    if any(present_optimization) and not all(present_optimization):
        raise ValueError(
            "routed loop controller optimization outputs must be complete"
        )
    if not all(present_optimization):
        return total_loss, metrics

    policy_weight = float(
        config.routed_loop_controller_policy_loss_weight
    )
    value_weight = float(
        config.routed_loop_controller_value_loss_weight
    )
    entropy_weight = float(
        config.routed_loop_controller_entropy_loss_weight
    )
    if policy_weight == value_weight == entropy_weight == 0:
        return total_loss, metrics

    reward = -per_example_lm_loss.detach()
    puzzle_identifiers = active_batch.get("puzzle_identifiers")
    returns = torch.zeros_like(reward, dtype=torch.float32)
    if valid_examples.any():
        valid_identifiers = (
            None
            if puzzle_identifiers is None
            else puzzle_identifiers[valid_examples]
        )
        returns[valid_examples] = routed_loop_group_relative_returns(
            reward[valid_examples],
            valid_identifiers,
        )
    policy_terms = outputs[
        "routed_loop_controller_policy_terms"
    ].to(torch.float32)
    value_terms = outputs[
        "routed_loop_controller_value_terms"
    ].to(torch.float32)
    policy_entropy_terms = outputs[
        "routed_loop_controller_policy_entropy_terms"
    ].to(torch.float32)
    expected_shape = (batch_size,)
    for name, tensor in (
        ("policy_terms", policy_terms),
        ("value_terms", value_terms),
        ("policy_entropy_terms", policy_entropy_terms),
    ):
        if tensor.ndim != 2 or tensor.shape[:1] != expected_shape:
            raise ValueError(
                f"routed loop controller {name} must have shape "
                "[batch, decisions]"
            )
    if not (
        policy_terms.shape
        == value_terms.shape
        == policy_entropy_terms.shape
    ):
        raise ValueError(
            "routed loop controller decision terms must have equal shapes"
        )

    advantage = returns.unsqueeze(1) - value_terms.detach()
    actor_mask = torch.zeros_like(returns)
    if puzzle_identifiers is not None:
        identifiers = puzzle_identifiers.detach().to(
            returns.device
        ).reshape(-1)
        valid_identifiers = identifiers[valid_examples]
        if valid_identifiers.numel() > 0:
            _, inverse, counts = torch.unique(
                valid_identifiers,
                return_inverse=True,
                return_counts=True,
            )
            actor_mask[valid_examples] = (
                counts[inverse] > 1
            ).to(returns.dtype)
    valid_weight = valid_examples.to(returns.dtype)
    policy_objective = -(
        advantage * policy_terms * actor_mask.unsqueeze(1)
    ).sum()
    value_objective = 0.5 * (
        value_terms - returns.unsqueeze(1)
    ).square().mean(dim=1).mul(valid_weight).sum()
    entropy_objective = -(
        policy_entropy_terms * valid_weight.unsqueeze(1)
    ).sum()
    policy_loss = policy_weight * policy_objective
    value_loss = value_weight * value_objective
    entropy_loss = entropy_weight * entropy_objective
    total_loss = total_loss + policy_loss + value_loss + entropy_loss
    metrics.update(
        {
            "routed_loop_controller_policy_loss": policy_loss.detach(),
            "routed_loop_controller_value_loss": value_loss.detach(),
            "routed_loop_controller_entropy_loss": entropy_loss.detach(),
            "routed_loop_controller_reward": (
                reward * valid_weight
            ).sum(),
            "routed_loop_controller_return": returns.sum(),
            "routed_loop_controller_advantage": (
                advantage.detach().mean(dim=1).mul(valid_weight).sum()
            ),
            "routed_loop_controller_actor_examples": actor_mask.sum(),
            "routed_loop_controller_policy_entropy": (
                policy_entropy_terms.detach()
                .mul(valid_weight.unsqueeze(1))
                .sum()
            ),
            "routed_loop_controller_value": (
                value_terms.detach().mean(dim=1).mul(valid_weight).sum()
            ),
        }
    )
    return total_loss, metrics


def routed_layer_supervision(
    outputs: Dict[str, torch.Tensor],
    active_batch: Dict[str, torch.Tensor],
    config: Any,
) -> tuple[torch.Tensor | int, Dict[str, torch.Tensor]]:
    """Cross-entropy against counterfactual expert-tournament targets."""
    router_targets = active_batch.get("routed_router_targets")
    if router_targets is None:
        return 0, {}
    if "router_logits" not in outputs:
        raise ValueError("router targets require routed layer logits")
    target_mask = active_batch.get(
        "routed_router_target_mask",
        torch.ones(
            router_targets.shape[0],
            device=router_targets.device,
            dtype=torch.bool,
        ),
    ).to(torch.bool)
    router_logits = outputs["router_logits"].to(torch.float32)
    router_targets = router_targets.to(torch.float32)
    if router_logits.ndim == 3 and router_targets.ndim == 2:
        router_targets = router_targets.unsqueeze(1).expand_as(router_logits)
    if router_targets.shape != router_logits.shape:
        raise ValueError(
            "router targets must match router logits or omit the recurrent-step axis"
        )
    router_cross_entropy = -(
        router_targets * torch.log_softmax(router_logits, dim=-1)
    ).sum(dim=-1)
    if router_cross_entropy.ndim == 2:
        target_mask = target_mask.unsqueeze(1).expand_as(router_cross_entropy)
        step_mask = active_batch.get("routed_router_step_target_mask")
        if step_mask is not None:
            step_mask = step_mask.to(
                device=target_mask.device,
                dtype=torch.bool,
            )
            if step_mask.shape != (router_cross_entropy.shape[1],):
                raise ValueError(
                    "routed_router_step_target_mask must have shape [steps]"
                )
            target_mask = target_mask & step_mask.unsqueeze(0)
    target_weights = active_batch.get("routed_router_target_weights")
    if target_weights is None:
        target_weights = torch.ones_like(router_cross_entropy)
    else:
        target_weights = target_weights.to(
            device=router_cross_entropy.device,
            dtype=router_cross_entropy.dtype,
        )
        if target_weights.shape != router_cross_entropy.shape:
            raise ValueError(
                "routed_router_target_weights must match router target decisions"
            )
    supervision_loss = (
        (
            router_cross_entropy[target_mask]
            * target_weights[target_mask]
        ).sum()
        * config.routed_router_supervision_weight
    )
    target_winners = router_targets.argmax(dim=-1)
    predicted_winners = router_logits.argmax(dim=-1)
    supervision_correct = (
        predicted_winners[target_mask] == target_winners[target_mask]
    ).sum()
    weighted_correct = (
        (predicted_winners == target_winners).to(target_weights.dtype)
        * target_weights
    )[target_mask].sum()
    return supervision_loss, {
        "router_supervision_loss": supervision_loss.detach(),
        "router_supervision_count": target_mask.sum(),
        "router_supervision_correct": supervision_correct,
        "router_supervision_weight_sum": target_weights[target_mask].sum(),
        "router_supervision_weighted_correct": weighted_correct,
    }


class ACTLossHead(nn.Module):
    def __init__(self, model: nn.Module, loss_type: str):
        super().__init__()
        self.model = model
        self.loss_fn = globals()[loss_type]

    def initial_carry(self, *args, **kwargs):
        return self.model.initial_carry(*args, **kwargs)  # type: ignore

    def forward(
        self,
        return_keys: Sequence[str],
        # Model args
        **model_kwargs,
    ) -> Tuple[Any, torch.Tensor, Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]], torch.Tensor]:
        # Model logits
        # B x SeqLen x D
        new_carry, outputs = self.model(**model_kwargs)
        labels = new_carry.current_data["labels"]

        with torch.no_grad():
            # Preds
            outputs["preds"] = torch.argmax(outputs["logits"], dim=-1)

            # Correctness
            mask = (labels != IGNORE_LABEL_ID)
            loss_counts = mask.sum(-1)
            loss_divisor = loss_counts.clamp_min(1).unsqueeze(-1)  # Avoid NaNs in division

            is_correct = mask & (outputs["preds"] == labels)
            seq_is_correct = is_correct.sum(-1) == loss_counts
            shape_is_correct = arc_grid_shape_match(outputs["preds"], labels)

            # Metrics (halted)
            valid_metrics = new_carry.halted & (loss_counts > 0)
            metrics = {
                "count": valid_metrics.sum(),

                "accuracy":       torch.where(valid_metrics, (is_correct.to(torch.float32) / loss_divisor).sum(-1), 0).sum(),
                "exact_accuracy": (valid_metrics & seq_is_correct).sum(),
                "shape_accuracy": (valid_metrics & shape_is_correct).sum(),

                "q_halt_accuracy": (valid_metrics & ((outputs["q_halt_logits"] >= 0) == seq_is_correct)).sum(),
                "steps":          torch.where(valid_metrics, new_carry.steps, 0).sum(),
            }

        # Losses

        lm_valid_mask = mask
        learnability_mode = str(
            getattr(self.model.config, "learnability_loss_mode", "none")
        ).strip().lower()
        if self.training and learnability_mode != "none":
            random_scores = new_carry.current_data.get(
                "learnability_random_scores"
            )
            if random_scores is None:
                raise KeyError(
                    "learnability loss requires learnability_random_scores"
                )
            outer_timestep = new_carry.recurrent_state.outer_timestep
            if outer_timestep is None:
                raise ValueError("learnability loss requires outer timestep")
            lm_valid_mask, learnability_metrics = (
                learnability_informed_valid_mask(
                    outputs["logits"],
                    labels,
                    mask,
                    outer_timestep,
                    random_scores,
                    mode=learnability_mode,
                    vanilla_coefficient=float(
                        getattr(
                            self.model.config,
                            "learnability_vanilla_coefficient",
                            3.0,
                        )
                    ),
                )
            )
            metrics.update(learnability_metrics)

        focal_gamma = focal_gamma_for_batch(
            self.model.config,
            new_carry.current_data,
            training=self.training,
        )
        per_example_lm_loss, _weighted_divisor = weighted_token_loss(
            self.loss_fn,
            outputs["logits"],
            labels,
            lm_valid_mask,
            eos_loss_weight=float(self.model.config.eos_loss_weight),  # type: ignore[attr-defined]
            focal_gamma=focal_gamma,
        )
        per_example_pad_loss = padding_reconstruction_loss(
            self.loss_fn,
            outputs["logits"],
            new_carry.current_data.get("label_padding_mask"),
        )
        pad_lm_loss = (
            per_example_pad_loss.sum()
            * float(self.model.config.pad_loss_weight)  # type: ignore[attr-defined]
        )
        lm_loss = per_example_lm_loss.sum()
        outputs["per_example_lm_loss"] = per_example_lm_loss
        q_halt_loss = F.binary_cross_entropy_with_logits(outputs["q_halt_logits"], seq_is_correct.to(outputs["q_halt_logits"].dtype), reduction="sum")
        metrics.update({
            "lm_loss": lm_loss.detach(),
            "pad_lm_loss": pad_lm_loss.detach(),
            "q_halt_loss": q_halt_loss.detach(),
            "focal_gamma": torch.as_tensor(
                focal_gamma,
                device=lm_loss.device,
                dtype=torch.float32,
            ) * valid_metrics.sum(),
        })
        metrics.update(
            focal_loss_diagnostics(
                self.loss_fn,
                outputs["logits"],
                labels,
                lm_valid_mask,
                focal_gamma=focal_gamma,
            )
        )

        intermediate_lm_loss_sum = 0
        if "intermediate_logits" in outputs:
            intermediate_logits = outputs["intermediate_logits"]
            intermediate_labels = labels.unsqueeze(1).expand(
                -1, intermediate_logits.shape[1], -1
            )
            intermediate_mask = mask.unsqueeze(1).expand_as(
                intermediate_labels
            )
            intermediate_per_example = (
                self.loss_fn(
                    intermediate_logits,
                    intermediate_labels,
                    ignore_index=IGNORE_LABEL_ID,
                    valid_mask=intermediate_mask,
                )
                / loss_divisor.unsqueeze(1)
            ).sum(dim=-1).mean(dim=1)
            intermediate_lm_loss = intermediate_per_example.sum()
            intermediate_lm_loss_sum = (
                intermediate_lm_loss
                * self.model.config.routed_intermediate_loss_weight  # type: ignore[attr-defined]
            )
            metrics["intermediate_lm_loss"] = intermediate_lm_loss.detach()
            metrics["intermediate_lm_loss_weighted"] = (
                intermediate_lm_loss_sum.detach()
            )
        elastic_aux_loss_sum, elastic_metrics = elastic_intermediate_auxiliary(
            outputs,
            labels,
            mask,
            self.loss_fn,
            self.model.config,  # type: ignore[attr-defined]
        )
        metrics.update(elastic_metrics)
        # Q continue (bootstrapping target loss); Alexia: This fits Q-learning, but seems totally unecessary
        q_continue_loss = 0
        if "target_q_continue" in outputs:
            q_continue_loss = F.binary_cross_entropy_with_logits(outputs["q_continue_logits"], outputs["target_q_continue"], reduction="sum")

            metrics["q_continue_loss"] = q_continue_loss.detach()

        router_aux_loss_sum, router_metrics = routed_layer_auxiliary(
            outputs,
            self.model.config,  # type: ignore[attr-defined]
            labels.shape[0],
        )
        metrics.update(router_metrics)
        route_loop_aux_loss_sum, route_loop_metrics = route_loop_auxiliary(
            outputs
        )
        metrics.update(route_loop_metrics)
        controller_loss_sum, controller_metrics = (
            routed_loop_controller_auxiliary(
                outputs,
                new_carry.current_data,
                per_example_lm_loss,
                self.model.config,  # type: ignore[attr-defined]
            )
        )
        metrics.update(controller_metrics)
        loop_residual_loss_sum, loop_residual_metrics = (
            loop_residual_auxiliary(
                outputs,
                new_carry.current_data,
                self.model.config,  # type: ignore[attr-defined]
            )
        )
        metrics.update(loop_residual_metrics)
        metrics.update(
            refinement_memory_diagnostics(
                outputs,
                new_carry.current_data,
            )
        )
        carrier_loss_sum, carrier_metrics = (
            refinement_memory_carrier_auxiliary(
                outputs,
                new_carry.current_data,
                self.model.config,  # type: ignore[attr-defined]
            )
        )
        metrics.update(carrier_metrics)
        support_probe_loss_sum, support_probe_metrics = (
            refinement_memory_support_probe_auxiliary(
                outputs,
                new_carry.current_data,
                self.model.config,  # type: ignore[attr-defined]
            )
        )
        metrics.update(support_probe_metrics)
        observed_innovation_loss_sum, observed_innovation_metrics = (
            observed_innovation_auxiliary(
                outputs,
                new_carry.current_data,
            )
        )
        metrics.update(observed_innovation_metrics)
        input_denoising_loss_sum, input_denoising_metrics = (
            input_denoising_auxiliary(
                outputs,
                new_carry.current_data,
            )
        )
        metrics.update(input_denoising_metrics)
        support_context_loss_sum, support_context_metrics = (
            support_context_consistency_auxiliary(
                outputs,
                new_carry.current_data,
            )
        )
        metrics.update(support_context_metrics)
        metrics.update(
            dense_prior_diagnostics(
                outputs,
                new_carry.current_data,
            )
        )
        metrics.update(
            diffusion_corruption_diagnostics(new_carry.current_data)
        )

        # Filter outputs for return
        detached_outputs = {
            k: outputs[k].detach()
            for k in return_keys
            if k in outputs
        }
        if "_training_logits" in return_keys:
            if not self.training:
                raise ValueError("_training_logits is an internal training-only output")
            detached_outputs["_training_logits"] = outputs["logits"]

        return (
            new_carry,
            lm_loss
            + pad_lm_loss
            + 0.5 * (q_halt_loss + q_continue_loss)
            + intermediate_lm_loss_sum
            + elastic_aux_loss_sum
            + router_aux_loss_sum
            + route_loop_aux_loss_sum
            + controller_loss_sum
            + loop_residual_loss_sum
            + carrier_loss_sum
            + support_probe_loss_sum
            + observed_innovation_loss_sum
            + input_denoising_loss_sum
            + support_context_loss_sum,
            metrics,
            detached_outputs,
            new_carry.halted.all(),
        )


class CandidateInputVerifierLossHead(nn.Module):
    """Train a conjoint input/output denoiser while bypassing output DRM."""

    def __init__(self, model: nn.Module, loss_type: str):
        super().__init__()
        self.model = model
        self.loss_fn = globals()[loss_type]

    @property
    def _base_model(self) -> nn.Module:
        return getattr(self.model, "_orig_mod", self.model)

    def initial_carry(self, *args, **kwargs):
        return self.model.initial_carry(*args, **kwargs)  # type: ignore

    def forward(
        self,
        return_keys: Sequence[str],
        *,
        carry: Any,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[Any, torch.Tensor, Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]], torch.Tensor]:
        del return_keys
        if not self.training:
            raise RuntimeError("CandidateInputVerifierLossHead is training-only")
        base_model = self._base_model
        core = getattr(base_model, "core", None)
        if core is None or not hasattr(core, "input_denoiser"):
            raise RuntimeError("candidate verifier head requires input_denoiser")
        config = core.config
        if not bool(config.input_denoising_candidate_conditioning):
            raise RuntimeError("candidate verifier head requires candidate conditioning")
        required = (
            "clean_inputs",
            "input_corruption_mask",
            "input_timesteps",
            "labels",
            "candidate_clean_outputs",
            "candidate_corrupted_outputs",
            "candidate_corruption_mask",
            "candidate_timesteps",
        )
        missing = [name for name in required if name not in batch]
        if missing:
            raise KeyError(
                "candidate verifier training requires: " + ", ".join(missing)
            )

        task_prefix = core.encode_task(batch)
        if task_prefix is None:
            task_vector = torch.zeros(
                batch["inputs"].shape[0],
                config.hidden_size,
                device=batch["inputs"].device,
                dtype=core.forward_dtype,
            )
        else:
            task_vector = task_prefix[:, 0]
        positive_input = core.input_denoiser(
            batch["inputs"],
            clean_targets=batch["clean_inputs"],
            corruption_mask=batch["input_corruption_mask"],
            task_vector=task_vector,
            timesteps=batch["input_timesteps"],
            candidate_outputs=batch["candidate_corrupted_outputs"],
        )
        positive_output = core.input_denoiser(
            batch["candidate_corrupted_outputs"],
            clean_targets=batch["candidate_clean_outputs"],
            corruption_mask=batch["candidate_corruption_mask"],
            task_vector=task_vector,
            timesteps=batch["candidate_timesteps"],
            candidate_outputs=batch["inputs"],
        )
        scale = batch.get("input_denoising_aux_scale")
        if scale is None:
            scale = torch.ones(
                batch["inputs"].shape[0],
                device=batch["inputs"].device,
                dtype=torch.float32,
            )
        if scale.shape != (batch["inputs"].shape[0],):
            raise ValueError("input_denoising_aux_scale must have shape [batch]")
        positive_joint_loss = 0.5 * (
            positive_input.reconstruction_loss_per_example
            + positive_output.reconstruction_loss_per_example
        )
        auxiliary_per_example = 0.5 * (
            positive_input.auxiliary_loss_per_example
            + positive_output.auxiliary_loss_per_example
        ) * scale.to(positive_joint_loss.dtype)
        outputs: Dict[str, torch.Tensor] = {
            "input_denoising_auxiliary_loss_per_example": auxiliary_per_example,
            "input_denoising_reconstruction_loss_per_example": positive_joint_loss,
            "input_denoising_input_reconstruction_loss": (
                positive_input.reconstruction_loss_per_example.mean()
            ),
            "input_denoising_output_reconstruction_loss": (
                positive_output.reconstruction_loss_per_example.mean()
            ),
            **{
                f"input_denoising_{name}": value
                for name, value in positive_input.diagnostics.items()
            },
            **{
                f"input_denoising_output_{name}": value
                for name, value in positive_output.diagnostics.items()
            },
        }

        contrastive_weight = float(
            config.input_denoising_candidate_contrastive_weight
        )
        if contrastive_weight > 0:
            negative_candidates = same_shape_negative_candidates(
                batch["candidate_clean_outputs"],
                mask_token_id=int(config.mask_token_id),
            )
            negative_corrupted = torch.where(
                batch["candidate_corruption_mask"],
                torch.full_like(negative_candidates, int(config.mask_token_id)),
                negative_candidates,
            )
            negative_input = core.input_denoiser(
                batch["inputs"],
                clean_targets=batch["clean_inputs"],
                corruption_mask=batch["input_corruption_mask"],
                task_vector=task_vector,
                timesteps=batch["input_timesteps"],
                candidate_outputs=negative_corrupted,
            )
            negative_output = core.input_denoiser(
                negative_corrupted,
                clean_targets=negative_candidates,
                corruption_mask=batch["candidate_corruption_mask"],
                task_vector=task_vector,
                timesteps=batch["candidate_timesteps"],
                candidate_outputs=batch["inputs"],
            )
            negative_joint_loss = 0.5 * (
                negative_input.reconstruction_loss_per_example
                + negative_output.reconstruction_loss_per_example
            )
            contrastive = F.relu(
                float(config.input_denoising_candidate_contrastive_margin)
                + positive_joint_loss
                - negative_joint_loss
            ) * scale.to(torch.float32)
            auxiliary_per_example = (
                auxiliary_per_example
                + contrastive_weight * contrastive
            )
            outputs.update(
                {
                    "input_denoising_auxiliary_loss_per_example": (
                        auxiliary_per_example
                    ),
                    "input_denoising_candidate_negative_reconstruction_loss": (
                        negative_joint_loss.mean()
                    ),
                    "input_denoising_candidate_contrastive_loss": (
                        contrastive.mean()
                    ),
                    "input_denoising_candidate_contrastive_active_fraction": (
                        (contrastive > 0).to(torch.float32).mean()
                    ),
                }
            )

        loss, denoising_metrics = input_denoising_auxiliary(outputs, batch)
        if not isinstance(loss, torch.Tensor):
            raise RuntimeError("candidate verifier produced no training loss")
        valid = (batch["labels"] != IGNORE_LABEL_ID).any(dim=1)
        count = valid.sum().to(torch.float32)
        zero = torch.zeros((), device=batch["inputs"].device, dtype=torch.float32)
        metrics: Dict[str, torch.Tensor] = {
            "count": count,
            "accuracy": zero,
            "exact_accuracy": zero,
            "shape_accuracy": zero,
            "q_halt_accuracy": zero,
            "steps": count,
            "lm_loss": zero,
            "pad_lm_loss": zero,
            "q_halt_loss": zero,
        }
        metrics.update(denoising_metrics)
        new_carry = type(carry)(
            recurrent_state=carry.recurrent_state,
            step_count=torch.ones_like(carry.step_count),
            is_halted=torch.ones_like(carry.is_halted),
            active_batch=batch,
            task_prefix=task_prefix,
        )
        return (
            new_carry,
            loss,
            metrics,
            {},
            torch.ones((), device=count.device, dtype=torch.bool),
        )


class ACTLossHeadV2(nn.Module):
    """Loss head for the refactored RecursiveReasoningModel state fields."""
    def __init__(self, model: nn.Module, loss_type: str):
        super().__init__()
        self.model = model
        self.loss_fn = globals()[loss_type]

    def initial_carry(self, *args, **kwargs):
        return self.model.initial_carry(*args, **kwargs)  # type: ignore

    def forward(
        self,
        return_keys: Sequence[str],
        # Model args
        **model_kwargs,
    ) -> Tuple[Any, torch.Tensor, Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]], torch.Tensor]:
        duplicate_wrong_stream = bool(
            self.training
            and getattr(
                self.model.config,  # type: ignore[attr-defined]
                "refinement_memory_alignment_duplicate_wrong_stream",
                False,
            )
        )
        wrong_outputs: Optional[Dict[str, torch.Tensor]] = None
        rng_before = None
        batch = model_kwargs.get("batch")
        if duplicate_wrong_stream:
            if not isinstance(batch, dict):
                raise TypeError(
                    "refinement-memory alignment requires a tensor batch"
                )
            if "refinement_memory_wrong_code_indices" in batch:
                raise ValueError(
                    "the correct alignment stream cannot already contain a "
                    "wrong-code assignment"
                )
            if "puzzle_identifiers" not in batch:
                raise KeyError(
                    "refinement-memory alignment requires puzzle identifiers"
                )
            rng_before = _rng_snapshot(
                include_cuda=bool(batch["inputs"].is_cuda)
            )
        new_carry, outputs = self.model(**model_kwargs)
        if duplicate_wrong_stream:
            if rng_before is None or not isinstance(batch, dict):
                raise AssertionError("alignment RNG state was not captured")
            rng_after = _rng_snapshot(
                include_cuda=bool(batch["inputs"].is_cuda)
            )
            wrong_batch = dict(batch)
            wrong_batch["refinement_memory_wrong_code_indices"] = (
                refinement_memory_wrong_code_indices(
                    batch["puzzle_identifiers"]
                )
            )
            wrong_kwargs = dict(model_kwargs)
            wrong_kwargs["batch"] = wrong_batch
            _restore_rng_snapshot(rng_before)
            try:
                _wrong_carry, wrong_outputs = self.model(**wrong_kwargs)
            finally:
                # Make stream duplication RNG-neutral even if a future
                # intervention changes random-number consumption.
                _restore_rng_snapshot(rng_after)
        labels = new_carry.active_batch["labels"]

        with torch.no_grad():
            outputs["preds"] = torch.argmax(outputs["logits"], dim=-1)

            mask = (labels != IGNORE_LABEL_ID)
            loss_counts = mask.sum(-1)
            loss_divisor = loss_counts.clamp_min(1).unsqueeze(-1)

            is_correct = mask & (outputs["preds"] == labels)
            seq_is_correct = is_correct.sum(-1) == loss_counts
            shape_is_correct = arc_grid_shape_match(outputs["preds"], labels)

            valid_metrics = new_carry.is_halted & (loss_counts > 0)
            metrics = {
                "count": valid_metrics.sum(),
                "accuracy":       torch.where(valid_metrics, (is_correct.to(torch.float32) / loss_divisor).sum(-1), 0).sum(),
                "exact_accuracy": (valid_metrics & seq_is_correct).sum(),
                "shape_accuracy": (valid_metrics & shape_is_correct).sum(),
                "q_halt_accuracy": (valid_metrics & ((outputs["q_halt_logits"] >= 0) == seq_is_correct)).sum(),
                "steps":          torch.where(valid_metrics, new_carry.step_count, 0).sum(),
            }
            per_example_cell_accuracy = torch.where(
                loss_counts > 0,
                (is_correct.to(torch.float32) / loss_divisor).sum(-1),
                0,
            )
            outputs["per_example_cell_accuracy"] = (
                per_example_cell_accuracy
            )

        lm_valid_mask = mask
        learnability_mode = str(
            getattr(self.model.config, "learnability_loss_mode", "none")
        ).strip().lower()
        if self.training and learnability_mode != "none":
            random_scores = new_carry.active_batch.get(
                "learnability_random_scores"
            )
            if random_scores is None:
                raise KeyError(
                    "learnability loss requires learnability_random_scores"
                )
            outer_timestep = new_carry.recurrent_state.outer_timestep
            if outer_timestep is None:
                raise ValueError("learnability loss requires outer timestep")
            lm_valid_mask, learnability_metrics = (
                learnability_informed_valid_mask(
                    outputs["logits"],
                    labels,
                    mask,
                    outer_timestep,
                    random_scores,
                    mode=learnability_mode,
                    vanilla_coefficient=float(
                        getattr(
                            self.model.config,
                            "learnability_vanilla_coefficient",
                            3.0,
                        )
                    ),
                )
            )
            metrics.update(learnability_metrics)

        focal_gamma = focal_gamma_for_batch(
            self.model.config,
            new_carry.active_batch,
            training=self.training,
        )
        per_example_lm_loss, _weighted_divisor = weighted_token_loss(
            self.loss_fn,
            outputs["logits"],
            labels,
            lm_valid_mask,
            eos_loss_weight=float(self.model.config.eos_loss_weight),  # type: ignore[attr-defined]
            focal_gamma=focal_gamma,
        )
        per_example_pad_loss = padding_reconstruction_loss(
            self.loss_fn,
            outputs["logits"],
            new_carry.active_batch.get("label_padding_mask"),
        )
        pad_lm_loss = (
            per_example_pad_loss.sum()
            * float(self.model.config.pad_loss_weight)  # type: ignore[attr-defined]
        )
        lm_loss = per_example_lm_loss.sum()
        outputs["per_example_lm_loss"] = per_example_lm_loss
        alignment_loss_sum = 0
        if wrong_outputs is not None:
            wrong_per_example_lm_loss, _wrong_divisor = weighted_token_loss(
                self.loss_fn,
                wrong_outputs["logits"],
                labels,
                mask,
                eos_loss_weight=float(
                    self.model.config.eos_loss_weight  # type: ignore[attr-defined]
                ),
            )
            alignment_loss_sum, alignment_metrics = (
                refinement_memory_alignment_auxiliary(
                    per_example_lm_loss,
                    wrong_per_example_lm_loss,
                    loss_counts > 0,
                    weight=float(
                        self.model.config.refinement_memory_alignment_weight  # type: ignore[attr-defined]
                    ),
                    margin=float(
                        self.model.config.refinement_memory_alignment_margin  # type: ignore[attr-defined]
                    ),
                )
            )
            metrics.update(alignment_metrics)
        q_halt_loss = F.binary_cross_entropy_with_logits(outputs["q_halt_logits"], seq_is_correct.to(outputs["q_halt_logits"].dtype), reduction="sum")
        metrics.update({
            "lm_loss": lm_loss.detach(),
            "pad_lm_loss": pad_lm_loss.detach(),
            "q_halt_loss": q_halt_loss.detach(),
            "focal_gamma": torch.as_tensor(
                focal_gamma,
                device=lm_loss.device,
                dtype=torch.float32,
            ) * valid_metrics.sum(),
        })
        metrics.update(
            focal_loss_diagnostics(
                self.loss_fn,
                outputs["logits"],
                labels,
                lm_valid_mask,
                focal_gamma=focal_gamma,
            )
        )

        intermediate_lm_loss_sum = 0
        if "intermediate_logits" in outputs:
            intermediate_logits = outputs["intermediate_logits"]
            intermediate_labels = labels.unsqueeze(1).expand(
                -1, intermediate_logits.shape[1], -1
            )
            intermediate_mask = mask.unsqueeze(1).expand_as(
                intermediate_labels
            )
            intermediate_per_example = (
                self.loss_fn(
                    intermediate_logits,
                    intermediate_labels,
                    ignore_index=IGNORE_LABEL_ID,
                    valid_mask=intermediate_mask,
                )
                / loss_divisor.unsqueeze(1)
            ).sum(dim=-1).mean(dim=1)
            intermediate_lm_loss = intermediate_per_example.sum()
            intermediate_lm_loss_sum = (
                intermediate_lm_loss
                * self.model.config.routed_intermediate_loss_weight  # type: ignore[attr-defined]
            )
            metrics["intermediate_lm_loss"] = intermediate_lm_loss.detach()
            metrics["intermediate_lm_loss_weighted"] = (
                intermediate_lm_loss_sum.detach()
            )

        elastic_aux_loss_sum, elastic_metrics = elastic_intermediate_auxiliary(
            outputs,
            labels,
            mask,
            self.loss_fn,
            self.model.config,  # type: ignore[attr-defined]
        )
        metrics.update(elastic_metrics)

        q_continue_loss = 0
        if "target_q_continue" in outputs:
            q_continue_loss = F.binary_cross_entropy_with_logits(outputs["q_continue_logits"], outputs["target_q_continue"], reduction="sum")
            metrics["q_continue_loss"] = q_continue_loss.detach()

        change_aux_loss_sum = 0
        if "change_map_logits" in outputs:
            if "change_map_aux_weight" not in new_carry.active_batch:
                raise KeyError(
                    "change_map_logits require a per-example change_map_aux_weight"
                )
            change_aux_loss, diagnostics = change_map_loss(
                outputs["change_map_logits"],
                new_carry.active_batch["inputs"],
                labels,
            )
            local_batch_size = labels.shape[0]
            aligned_count = (
                diagnostics["change_map_aligned_fraction"] * local_batch_size
            )
            change_aux_weight = new_carry.active_batch[
                "change_map_aux_weight"
            ].mean()
            change_aux_loss_sum = (
                change_aux_loss * aligned_count * change_aux_weight
            )
            metrics.update(
                {
                    "change_map_aux_loss": (
                        change_aux_loss.detach() * aligned_count
                    ),
                    "change_map_bce_loss": (
                        diagnostics["change_map_bce"] * aligned_count
                    ),
                    "change_map_dice_loss": (
                        diagnostics["change_map_dice"] * aligned_count
                    ),
                    "change_map_accuracy": (
                        diagnostics["change_map_accuracy"] * aligned_count
                    ),
                    "change_map_aligned_fraction": (
                        diagnostics["change_map_aligned_fraction"]
                        * local_batch_size
                    ),
                    "change_map_changed_fraction": (
                        diagnostics["change_map_changed_fraction"] * aligned_count
                    ),
                    "change_map_aux_weight": (
                        change_aux_weight.detach() * local_batch_size
                    ),
                }
            )

        basic_structure_aux_loss_sum = 0
        if "basic_structure_predictions" in outputs:
            if "basic_structure_aux_weight" not in new_carry.active_batch:
                raise KeyError(
                    "basic_structure_predictions require a per-example "
                    "basic_structure_aux_weight"
                )
            structure_loss, diagnostics = basic_structure_loss(
                outputs["basic_structure_predictions"],
                new_carry.active_batch["inputs"],
                labels,
            )
            local_batch_size = labels.shape[0]
            structure_weight = new_carry.active_batch[
                "basic_structure_aux_weight"
            ].mean()
            basic_structure_aux_loss_sum = (
                structure_loss * structure_weight * local_batch_size
            )
            metrics.update(
                {
                    name: value * local_batch_size
                    for name, value in diagnostics.items()
                }
            )
            metrics["basic_structure_aux_weight"] = (
                structure_weight.detach() * local_batch_size
            )

        router_aux_loss_sum, router_metrics = routed_layer_auxiliary(
            outputs,
            self.model.config,  # type: ignore[attr-defined]
            labels.shape[0],
        )
        metrics.update(router_metrics)
        router_supervision_loss_sum, router_supervision_metrics = (
            routed_layer_supervision(
                outputs,
                new_carry.active_batch,
                self.model.config,  # type: ignore[attr-defined]
            )
        )
        metrics.update(router_supervision_metrics)
        route_loop_aux_loss_sum, route_loop_metrics = route_loop_auxiliary(
            outputs
        )
        metrics.update(route_loop_metrics)
        controller_loss_sum, controller_metrics = (
            routed_loop_controller_auxiliary(
                outputs,
                new_carry.active_batch,
                per_example_lm_loss,
                self.model.config,  # type: ignore[attr-defined]
            )
        )
        metrics.update(controller_metrics)
        loop_residual_loss_sum, loop_residual_metrics = (
            loop_residual_auxiliary(
                outputs,
                new_carry.active_batch,
                self.model.config,  # type: ignore[attr-defined]
            )
        )
        metrics.update(loop_residual_metrics)
        metrics.update(
            refinement_memory_diagnostics(
                outputs,
                new_carry.active_batch,
            )
        )
        carrier_loss_sum, carrier_metrics = (
            refinement_memory_carrier_auxiliary(
                outputs,
                new_carry.active_batch,
                self.model.config,  # type: ignore[attr-defined]
            )
        )
        metrics.update(carrier_metrics)
        support_probe_loss_sum, support_probe_metrics = (
            refinement_memory_support_probe_auxiliary(
                outputs,
                new_carry.active_batch,
                self.model.config,  # type: ignore[attr-defined]
            )
        )
        metrics.update(support_probe_metrics)
        observed_innovation_loss_sum, observed_innovation_metrics = (
            observed_innovation_auxiliary(
                outputs,
                new_carry.active_batch,
            )
        )
        metrics.update(observed_innovation_metrics)
        input_denoising_loss_sum, input_denoising_metrics = (
            input_denoising_auxiliary(
                outputs,
                new_carry.active_batch,
            )
        )
        metrics.update(input_denoising_metrics)
        support_context_loss_sum, support_context_metrics = (
            support_context_consistency_auxiliary(
                outputs,
                new_carry.active_batch,
            )
        )
        metrics.update(support_context_metrics)
        metrics.update(
            dense_prior_diagnostics(
                outputs,
                new_carry.active_batch,
            )
        )
        metrics.update(
            diffusion_corruption_diagnostics(new_carry.active_batch)
        )

        detached_outputs = {
            k: outputs[k].detach()
            for k in return_keys
            if k in outputs
        }
        if "_training_logits" in return_keys:
            if not self.training:
                raise ValueError("_training_logits is an internal training-only output")
            detached_outputs["_training_logits"] = outputs["logits"]

        return (
            new_carry,
            lm_loss
            + pad_lm_loss
            + 0.5 * (q_halt_loss + q_continue_loss)
            + change_aux_loss_sum
            + basic_structure_aux_loss_sum
            + intermediate_lm_loss_sum
            + elastic_aux_loss_sum
            + router_aux_loss_sum
            + router_supervision_loss_sum
            + route_loop_aux_loss_sum
            + controller_loss_sum
            + loop_residual_loss_sum
            + carrier_loss_sum
            + support_probe_loss_sum
            + observed_innovation_loss_sum
            + input_denoising_loss_sum
            + support_context_loss_sum
            + alignment_loss_sum,
            metrics,
            detached_outputs,
            new_carry.is_halted.all(),
        )
