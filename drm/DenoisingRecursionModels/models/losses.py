from typing import Any, Tuple, Dict, Sequence, Optional

import torch
import torch.nn.functional as F
from torch import nn
import math

from models.grid_features.basic_structure_auxiliary import basic_structure_loss
from models.grid_features.change_map_auxiliary import change_map_loss

IGNORE_LABEL_ID = -100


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


def softmax_cross_entropy(logits, labels, ignore_index: int = -100):
    # Cast logits to f32
    # Flatten logits
    return F.cross_entropy(logits.to(torch.float32).view(-1, logits.shape[-1]), labels.to(torch.long).view(-1), ignore_index=ignore_index, reduction="none").view(labels.shape)


def weighted_token_loss(
    loss_fn,
    logits: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    eos_loss_weight: float,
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
    return (
        (token_loss * token_weights / divisor.unsqueeze(-1)).sum(dim=-1),
        divisor,
    )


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

        per_example_lm_loss, _weighted_divisor = weighted_token_loss(
            self.loss_fn,
            outputs["logits"],
            labels,
            mask,
            eos_loss_weight=float(self.model.config.eos_loss_weight),  # type: ignore[attr-defined]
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
        })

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

        # Filter outputs for return
        detached_outputs = {k: outputs[k].detach() for k in return_keys if k in outputs}

        return new_carry, lm_loss + pad_lm_loss + 0.5 * (q_halt_loss + q_continue_loss) + intermediate_lm_loss_sum + router_aux_loss_sum + route_loop_aux_loss_sum, metrics, detached_outputs, new_carry.halted.all()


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
        new_carry, outputs = self.model(**model_kwargs)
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

        per_example_lm_loss, _weighted_divisor = weighted_token_loss(
            self.loss_fn,
            outputs["logits"],
            labels,
            mask,
            eos_loss_weight=float(self.model.config.eos_loss_weight),  # type: ignore[attr-defined]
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
        q_halt_loss = F.binary_cross_entropy_with_logits(outputs["q_halt_logits"], seq_is_correct.to(outputs["q_halt_logits"].dtype), reduction="sum")
        metrics.update({
            "lm_loss": lm_loss.detach(),
            "pad_lm_loss": pad_lm_loss.detach(),
            "q_halt_loss": q_halt_loss.detach(),
        })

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

        detached_outputs = {k: outputs[k].detach() for k in return_keys if k in outputs}

        return (
            new_carry,
            lm_loss
            + pad_lm_loss
            + 0.5 * (q_halt_loss + q_continue_loss)
            + change_aux_loss_sum
            + basic_structure_aux_loss_sum
            + intermediate_lm_loss_sum
            + router_aux_loss_sum
            + router_supervision_loss_sum
            + route_loop_aux_loss_sum,
            metrics,
            detached_outputs,
            new_carry.is_halted.all(),
        )
