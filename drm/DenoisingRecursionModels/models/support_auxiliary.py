from __future__ import annotations

from typing import Dict, Sequence

import math

import torch
import torch.nn.functional as F


def gradient_agreement_statistics(
    first: Sequence[torch.Tensor | None],
    second: Sequence[torch.Tensor | None],
) -> Dict[str, torch.Tensor]:
    """Measure two gradient streams without writing parameter ``.grad`` fields.

    Union cosine includes one-sided gradients in each stream's norm. Shared
    cosine uses only parameters reached by both objectives. Reporting both
    prevents disjoint computation graphs from masquerading as agreement.
    """
    if len(first) != len(second):
        raise ValueError("gradient streams must have the same parameter count")
    reference = next(
        (gradient for pair in zip(first, second) for gradient in pair if gradient is not None),
        None,
    )
    device = reference.device if reference is not None else torch.device("cpu")
    scalar = lambda value=0.0: torch.as_tensor(  # noqa: E731
        value, device=device, dtype=torch.float32
    )
    first_square = scalar()
    second_square = scalar()
    dot = scalar()
    shared_first_square = scalar()
    shared_second_square = scalar()
    shared_dot = scalar()
    shared_parameters = first_only_parameters = second_only_parameters = 0
    union_elements = shared_elements = 0

    for first_gradient, second_gradient in zip(first, second):
        for gradient in (first_gradient, second_gradient):
            if gradient is not None and gradient.device != device:
                raise ValueError("gradient streams must be on one device")
        if first_gradient is not None:
            first_float = first_gradient.detach().to(torch.float32)
            first_square = first_square + first_float.square().sum()
        if second_gradient is not None:
            second_float = second_gradient.detach().to(torch.float32)
            second_square = second_square + second_float.square().sum()
        if first_gradient is not None and second_gradient is not None:
            if first_gradient.shape != second_gradient.shape:
                raise ValueError("paired gradients must have matching shapes")
            current_dot = (first_float * second_float).sum()
            dot = dot + current_dot
            shared_dot = shared_dot + current_dot
            shared_first_square = shared_first_square + first_float.square().sum()
            shared_second_square = shared_second_square + second_float.square().sum()
            shared_parameters += 1
            shared_elements += first_gradient.numel()
            union_elements += first_gradient.numel()
        elif first_gradient is not None:
            first_only_parameters += 1
            union_elements += first_gradient.numel()
        elif second_gradient is not None:
            second_only_parameters += 1
            union_elements += second_gradient.numel()

    def cosine(numerator: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        denominator = torch.sqrt(left * right)
        return torch.where(denominator > 0, numerator / denominator, scalar())

    union_cosine = cosine(dot, first_square, second_square)
    shared_cosine = cosine(
        shared_dot, shared_first_square, shared_second_square
    )
    return {
        "dot": dot,
        "first_norm": first_square.sqrt(),
        "second_norm": second_square.sqrt(),
        "cosine": union_cosine,
        "negative_cosine": (union_cosine < 0).to(torch.float32),
        "shared_dot": shared_dot,
        "shared_first_norm": shared_first_square.sqrt(),
        "shared_second_norm": shared_second_square.sqrt(),
        "shared_cosine": shared_cosine,
        "shared_negative_cosine": (shared_cosine < 0).to(torch.float32),
        "shared_parameters": scalar(shared_parameters),
        "first_only_parameters": scalar(first_only_parameters),
        "second_only_parameters": scalar(second_only_parameters),
        "union_elements": scalar(union_elements),
        "shared_elements": scalar(shared_elements),
    }


def orthogonal_project_gradient(
    gradient: Sequence[torch.Tensor | None],
    direction: Sequence[torch.Tensor | None],
) -> tuple[torch.Tensor | None, ...]:
    """Project a gradient onto the orthogonal complement of one direction."""
    if len(gradient) != len(direction):
        raise ValueError("gradient and direction must have the same parameter count")
    dot = None
    direction_square = None
    for value, basis in zip(gradient, direction):
        if value is None or basis is None:
            continue
        if value.shape != basis.shape or value.device != basis.device:
            raise ValueError("shared gradient and direction tensors must match")
        current_dot = (value.to(torch.float32) * basis.to(torch.float32)).sum()
        current_square = basis.to(torch.float32).square().sum()
        dot = current_dot if dot is None else dot + current_dot
        direction_square = (
            current_square
            if direction_square is None
            else direction_square + current_square
        )
    if dot is None or direction_square is None or direction_square.item() == 0:
        return tuple(value.clone() if value is not None else None for value in gradient)
    coefficient = dot / direction_square
    return tuple(
        (
            value - coefficient.to(value.dtype) * basis
            if value is not None and basis is not None
            else value.clone() if value is not None else None
        )
        for value, basis in zip(gradient, direction)
    )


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
    invariance_weight: float = 1.0,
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

    loss = (
        invariance_weight * invariance
        + variance_weight * variance
        + covariance_weight * covariance
    )
    positive_cosine = F.cosine_similarity(first, second, dim=-1).mean()
    return loss, {
        "invariance_loss": invariance.detach(),
        "variance_loss": variance.detach(),
        "covariance_loss": covariance.detach(),
        "positive_cosine": positive_cosine.detach(),
    }


def spectral_effective_rank_loss(
    representations: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Minimize the reciprocal centered effective rank of a code batch.

    The reported geometry metric is ``(sum(s**2)**2) / sum(s**4)`` for
    centered singular values ``s``.  Its reciprocal can be computed from the
    sample Gram matrix without an SVD, is invariant to global code scale, and
    directly penalizes concentration of task-code energy in one direction.
    """
    if representations.ndim != 2:
        raise ValueError("representations must have shape [batch, hidden]")
    if representations.shape[0] <= 1:
        zero = representations.float().sum() * 0
        return zero, {
            "reciprocal_effective_rank": zero.detach(),
            "effective_rank": zero.detach(),
        }

    centered = representations.float() - representations.float().mean(
        dim=0, keepdim=True
    )
    gram = centered @ centered.T
    energy_sum = centered.square().sum()
    reciprocal_rank = gram.square().sum() / energy_sum.square().clamp_min(eps)
    effective_rank = reciprocal_rank.clamp_min(eps).reciprocal()
    return reciprocal_rank, {
        "reciprocal_effective_rank": reciprocal_rank.detach(),
        "effective_rank": effective_rank.detach(),
    }


def mean_representations_by_identifier(
    representations: torch.Tensor,
    identifiers: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one differentiable mean representation per unique identifier."""
    if representations.ndim != 2:
        raise ValueError("representations must have shape [batch, hidden]")
    if identifiers.ndim != 1 or identifiers.shape[0] != representations.shape[0]:
        raise ValueError("identifiers must have one entry per representation")
    unique_identifiers, inverse = torch.unique(
        identifiers, sorted=True, return_inverse=True
    )
    means = representations.new_zeros(
        (unique_identifiers.shape[0], representations.shape[1])
    )
    means.index_add_(0, inverse, representations)
    counts = torch.bincount(
        inverse, minlength=unique_identifiers.shape[0]
    ).to(device=representations.device, dtype=representations.dtype)
    means = means / counts[:, None].clamp_min(1)
    return means, unique_identifiers


def task_prototype_bank_representations(
    current_means: torch.Tensor,
    current_identifiers: torch.Tensor,
    bank: dict[int, torch.Tensor],
    *,
    decay: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Join differentiable task means with detached cross-batch prototypes."""

    if current_means.ndim != 2:
        raise ValueError("current_means must have shape [tasks, hidden]")
    if (
        current_identifiers.ndim != 1
        or current_identifiers.shape[0] != current_means.shape[0]
    ):
        raise ValueError("current_identifiers must identify every task mean")
    if not 0 <= decay < 1:
        raise ValueError("prototype decay must lie in [0, 1)")

    current_by_id = {
        int(identifier): representation
        for identifier, representation in zip(
            current_identifiers.tolist(), current_means, strict=True
        )
    }
    all_identifiers = sorted(set(bank) | set(current_by_id))
    joined = torch.stack(
        [
            (
                current_by_id[identifier]
                if identifier in current_by_id
                else bank[identifier]
            ).to(
                device=current_means.device,
                dtype=current_means.dtype,
            )
            for identifier in all_identifiers
        ],
        dim=0,
    )
    for identifier, representation in current_by_id.items():
        detached = representation.detach()
        previous = bank.get(identifier)
        if previous is None:
            bank[identifier] = detached.clone()
        else:
            bank[identifier] = (
                decay * previous.to(detached) + (1 - decay) * detached
            ).detach()
    return joined, current_identifiers.new_tensor(all_identifiers)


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


def sparse_memory_router_regularization(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    active_atoms: int,
    temperature: float = 1.0,
    entropy_floor: float = 0.0,
    entropy_weight: float = 0.0,
    load_balance_weight: float = 0.0,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Prevent a two-view memory router from collapsing onto a few atoms.

    Per-example entropy is measured on the actual sparse top-k read weights.
    Batch load balancing uses a dense softmax so currently unselected atoms
    still receive a gradient and can enter the top-k set.  The paired support
    representation loss supplies view consistency; this term only constrains
    the geometry of the resulting atom logits.
    """

    if first.shape != second.shape or first.ndim != 2:
        raise ValueError(
            "memory router codes must have matching [batch, atoms] shapes"
        )
    atom_count = first.shape[-1]
    if not 0 < active_atoms <= atom_count:
        raise ValueError("active_atoms must be in [1, atom_count]")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    maximum_entropy = math.log(active_atoms)
    if (
        not math.isfinite(entropy_floor)
        or entropy_floor < 0
        or entropy_floor > maximum_entropy + 1e-7
    ):
        raise ValueError(
            "entropy_floor must be between zero and log(active_atoms)"
        )
    for name, value in (
        ("entropy_weight", entropy_weight),
        ("load_balance_weight", load_balance_weight),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")

    codes = torch.cat((first, second), dim=0).to(torch.float32)
    if codes.shape[0] == 0:
        zero = (first.sum() + second.sum()) * 0
        return zero, {
            "entropy": zero.detach(),
            "effective_atoms": zero.detach(),
            "top_weight": zero.detach(),
            "entropy_penalty": zero.detach(),
            "load_balance_loss": zero.detach(),
            "load_effective_atoms": zero.detach(),
            "load_top_fraction": zero.detach(),
        }

    top_values = torch.topk(codes, k=active_atoms, dim=-1).values
    sparse_probabilities = torch.softmax(top_values / temperature, dim=-1)
    sparse_entropy = -(
        sparse_probabilities
        * sparse_probabilities.clamp_min(1e-9).log()
    ).sum(dim=-1)
    entropy_penalty = torch.relu(
        sparse_entropy.new_tensor(entropy_floor) - sparse_entropy
    ).square().mean()

    dense_probabilities = torch.softmax(codes / temperature, dim=-1)
    load = dense_probabilities.mean(dim=0)
    # This is zero for uniform load and atom_count - 1 for total collapse.
    load_balance = (
        atom_count * load.square().sum() - 1.0
    ).clamp_min(0.0)
    load_entropy = -(load * load.clamp_min(1e-9).log()).sum()
    loss = (
        entropy_weight * entropy_penalty
        + load_balance_weight * load_balance
    )
    return loss, {
        "entropy": sparse_entropy.detach().mean(),
        "effective_atoms": sparse_entropy.detach().exp().mean(),
        "top_weight": sparse_probabilities.detach().max(dim=-1).values.mean(),
        "entropy_penalty": entropy_penalty.detach(),
        "load_balance_loss": load_balance.detach(),
        "load_effective_atoms": load_entropy.detach().exp(),
        "load_top_fraction": load.detach().max(),
    }
