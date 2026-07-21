from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def _off_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    size = matrix.shape[0]
    if matrix.ndim != 2 or matrix.shape[1] != size:
        raise ValueError("covariance matrix must be square")
    if size <= 1:
        return matrix.new_empty(0)
    return matrix.flatten()[:-1].view(size - 1, size + 1)[:, 1:].flatten()


def _off_diagonal_covariance_square_sum(centered: torch.Tensor) -> torch.Tensor:
    """Return the squared off-diagonal covariance sum without always forming D x D.

    For an N x D centered representation X, ||X.T X||_F equals ||X X.T||_F.
    When N < D, computing the latter turns the expensive D x D covariance
    product into an N x N Gram product while producing the same scalar and
    gradients (up to floating-point roundoff).
    """
    if centered.ndim != 2 or centered.shape[0] <= 1:
        raise ValueError("centered representations must have shape [batch > 1, hidden]")

    batch_size, hidden_size = centered.shape
    divisor_squared = float((batch_size - 1) ** 2)
    if batch_size < hidden_size:
        gram = centered @ centered.T
        covariance_square_sum = gram.square().sum()
        covariance_diagonal_square_sum = centered.square().sum(dim=0).square().sum()
        return (covariance_square_sum - covariance_diagonal_square_sum).clamp_min(0) / divisor_squared

    covariance = centered.T @ centered / (batch_size - 1)
    return _off_diagonal(covariance).square().sum()


def vicreg_support_loss(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    variance_weight: float = 1.0,
    covariance_weight: float = 0.01,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """VICReg-style consistency for two support-derived task states."""
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("support representations must have matching [batch, hidden] shapes")
    if first.shape[0] == 0:
        zero = (first.sum() + second.sum()) * 0
        return zero, {
            "invariance_loss": zero.detach(),
            "variance_loss": zero.detach(),
            "covariance_loss": zero.detach(),
            "positive_cosine": zero.detach(),
        }

    first = F.layer_norm(first.float(), (first.shape[-1],))
    second = F.layer_norm(second.float(), (second.shape[-1],))
    invariance = F.mse_loss(first, second)

    if first.shape[0] > 1:
        first_std = torch.sqrt(first.var(dim=0, unbiased=True) + eps)
        second_std = torch.sqrt(second.var(dim=0, unbiased=True) + eps)
        variance = 0.5 * (
            F.relu(1.0 - first_std).mean() + F.relu(1.0 - second_std).mean()
        )

        first_centered = first - first.mean(dim=0)
        second_centered = second - second.mean(dim=0)
        hidden_size = first.shape[-1]
        covariance = (
            _off_diagonal_covariance_square_sum(first_centered)
            + _off_diagonal_covariance_square_sum(second_centered)
        ) / (2 * hidden_size)
    else:
        variance = first.new_zeros(())
        covariance = first.new_zeros(())

    loss = invariance + variance_weight * variance + covariance_weight * covariance
    positive_cosine = F.cosine_similarity(first, second, dim=-1).mean()
    return loss, {
        "invariance_loss": invariance.detach(),
        "variance_loss": variance.detach(),
        "covariance_loss": covariance.detach(),
        "positive_cosine": positive_cosine.detach(),
    }


def supervised_contrastive_support_loss(
    first: torch.Tensor,
    second: torch.Tensor,
    identifiers: torch.Tensor,
    *,
    temperature: float = 0.1,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """SupCon/InfoNCE loss with all rows from the same family as positives."""
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("support representations must have matching [batch, hidden] shapes")
    if identifiers.ndim != 1 or identifiers.shape[0] != first.shape[0]:
        raise ValueError("identifiers must have one entry per support representation")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if first.shape[0] == 0:
        zero = (first.sum() + second.sum()) * 0
        return zero, {
            "positive_cosine": zero.detach(),
            "negative_cosine": zero.detach(),
        }

    features = torch.cat(
        (F.normalize(first.float(), dim=-1), F.normalize(second.float(), dim=-1)),
        dim=0,
    )
    labels = torch.cat((identifiers, identifiers), dim=0)
    logits = features @ features.T / temperature
    self_mask = torch.eye(logits.shape[0], device=logits.device, dtype=torch.bool)
    denominator_logits = logits.masked_fill(self_mask, float("-inf"))
    log_probabilities = logits - torch.logsumexp(denominator_logits, dim=1, keepdim=True)

    positive_mask = labels[:, None].eq(labels[None, :]) & ~self_mask
    positive_counts = positive_mask.sum(dim=1)
    valid_anchors = positive_counts > 0
    if not valid_anchors.any():
        zero = features.sum() * 0
        return zero, {
            "positive_cosine": zero.detach(),
            "negative_cosine": zero.detach(),
        }
    positive_log_probability = (
        log_probabilities.masked_fill(~positive_mask, 0).sum(dim=1)
        / positive_counts.clamp_min(1)
    )
    loss = -positive_log_probability[valid_anchors].mean()

    similarities = features @ features.T
    negative_mask = labels[:, None].ne(labels[None, :])
    positive_cosine = similarities[positive_mask].mean()
    negative_cosine = (
        similarities[negative_mask].mean()
        if negative_mask.any()
        else similarities.new_zeros(())
    )
    return loss, {
        "positive_cosine": positive_cosine.detach(),
        "negative_cosine": negative_cosine.detach(),
    }
