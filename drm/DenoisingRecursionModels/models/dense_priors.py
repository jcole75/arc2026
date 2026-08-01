"""Function-preserving priors for dense DRM blocks.

The modules in this file leave the dense path intact and add information that
the usual pre-block sum would otherwise discard:

``SupportEditLogitPrior``
    Converts aligned support input/output cells into a per-example color edit
    table and applies the selected table row as a gated vocabulary-logit prior.
``RoleSeparatedDenseFusion``
    Lets a low-rank residual see recurrent state, injected state, immutable
    input, task, and loop clock as distinct roles before they are summed.
``DenseLocalContrastResidual``
    Adds a zero-gated, translation-equivariant 2-D neighbor contrast after
    each unchanged dense recurrent block.
``DenseInputShapeLogitPrior``
    Preserves the immutable query canvas categories at the output logits
    without constraining the predicted colors inside the canvas.

Both residual paths are exactly zero at initialization, so they can be attached
to an existing checkpoint without changing its function.
"""

from __future__ import annotations

import math
from typing import Literal

from models.layers import CastedLinear, rms_norm
from models.loop_residual_memory import (
    LoopResidualContext,
    loop_clock,
)
import torch
from torch import nn
import torch.nn.functional as F


SupportEditMode = Literal[
    "support_with_copy_fallback",
    "observed_only_neutral",
    "identity_copy_only",
]

DenseLocalMode = Literal["grid", "permuted_grid", "flat_1d"]
DenseInputShapeMode = Literal["full", "eos_only", "interior_only"]


class DenseInputShapeLogitPrior(nn.Module):
    """Apply a zero-start output-canvas prior from the immutable query input.

    ARC's encoded canvas distinguishes color cells, EOS boundary cells, and
    PAD exterior cells.  The full mode favors the same *category* at each
    output position while leaving all ten colors equiprobable inside the
    canvas.  It therefore preserves shape information without copying the
    input's actual colors.  EOS-only and interior-only modes use the identical
    gate parameters and isolate boundary retention from generic color-canvas
    retention.
    """

    MODES = frozenset(("full", "eos_only", "interior_only"))

    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        mask_token_id: int,
        pad_token_id: int = 0,
        eos_token_id: int = 1,
        color_token_start: int = 2,
        num_colors: int = 10,
        mode: DenseInputShapeMode = "full",
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        color_token_end = color_token_start + num_colors
        if num_colors <= 0 or not (
            0 <= color_token_start < color_token_end <= vocab_size
        ):
            raise ValueError("color token range must fit inside vocabulary")
        special_ids = (pad_token_id, eos_token_id, mask_token_id)
        if any(not 0 <= token_id < vocab_size for token_id in special_ids):
            raise ValueError("PAD, EOS, and MASK ids must fit vocabulary")
        if len(set(special_ids)) != len(special_ids):
            raise ValueError("PAD, EOS, and MASK ids must be distinct")
        if any(
            color_token_start <= token_id < color_token_end
            for token_id in special_ids
        ):
            raise ValueError("special token ids must not overlap colors")
        if mode not in self.MODES:
            raise ValueError(
                "mode must be 'full', 'eos_only', or 'interior_only'"
            )

        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.mask_token_id = mask_token_id
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.color_token_start = color_token_start
        self.color_token_end = color_token_end
        self.mode: DenseInputShapeMode = mode

        self.gate_weight = nn.Parameter(torch.zeros(hidden_size))
        self.gate_bias = nn.Parameter(torch.zeros(()))

    def logit_delta(
        self,
        hidden_states: torch.Tensor,
        query_inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape [batch, tokens, hidden]"
            )
        batch_size, token_count, hidden_size = hidden_states.shape
        if hidden_size != self.hidden_size:
            raise ValueError("hidden_states has the wrong hidden size")
        if query_inputs.shape != (batch_size, token_count):
            raise ValueError("query_inputs must match hidden-state cells")

        is_pad = query_inputs == self.pad_token_id
        is_eos = query_inputs == self.eos_token_id
        is_color = (
            (query_inputs >= self.color_token_start)
            & (query_inputs < self.color_token_end)
        )
        active = {
            "full": is_pad | is_eos | is_color,
            "eos_only": is_eos,
            "interior_only": is_color,
        }[self.mode]

        category_scores = torch.zeros(
            batch_size,
            token_count,
            self.vocab_size,
            device=query_inputs.device,
            dtype=torch.float32,
        )
        if self.mode == "full":
            category_scores[..., self.pad_token_id] = is_pad
        if self.mode in {"full", "eos_only"}:
            category_scores[..., self.eos_token_id] = is_eos
        if self.mode in {"full", "interior_only"}:
            category_scores[
                ...,
                self.color_token_start : self.color_token_end,
            ] = is_color.unsqueeze(-1)
        # Keep the prior zero-sum over vocabulary entries so the gate controls
        # category preference rather than total logit mass.
        category_scores = category_scores - category_scores.mean(
            dim=-1,
            keepdim=True,
        )
        category_scores = torch.where(
            active.unsqueeze(-1),
            category_scores,
            torch.zeros_like(category_scores),
        )

        normalized = rms_norm(hidden_states, 1e-5)
        gate = torch.tanh(
            (
                normalized
                * self.gate_weight.to(normalized.dtype).view(1, 1, -1)
            ).sum(dim=-1, keepdim=True)
            / math.sqrt(self.hidden_size)
            + self.gate_bias.to(normalized.dtype)
        )
        delta = gate.to(category_scores.dtype) * category_scores
        diagnostics = {
            "gate": gate.detach().to(torch.float32).mean(),
            "gate_abs": gate.detach().to(torch.float32).abs().mean(),
            "prior_rms": delta.detach().square().mean().sqrt(),
            "input_eos_fraction": is_eos.detach().to(torch.float32).mean(),
            "input_interior_fraction": (
                is_color.detach().to(torch.float32).mean()
            ),
        }
        return delta.to(hidden_states.dtype), diagnostics

    def forward(
        self,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
        query_inputs: torch.Tensor,
    ) -> torch.Tensor:
        if logits.shape != (
            hidden_states.shape[0],
            hidden_states.shape[1],
            self.vocab_size,
        ):
            raise ValueError("logits must match batch/tokens and vocabulary")
        delta, _ = self.logit_delta(hidden_states, query_inputs)
        return logits + delta.to(logits.dtype)


class DenseLocalContrastResidual(nn.Module):
    """Add a cheap, zero-start local spatial correction to a dense state.

    The dense transformer output remains the primary state.  On the grid
    suffix, this module computes ``neighbor_mean - center`` and multiplies it
    by a cell-conditioned scalar gate.  The gate starts at exactly zero, so
    attaching the module to an existing checkpoint does not change its
    function.  A signed gate can learn either smoothing or sharpening without
    replacing global attention or dropping any recurrent computation.

    ``permuted_grid`` uses the identical parameters and operations after a
    fixed permutation of cell identities, then reverses the permutation.  It
    is the causal control for genuine row/column adjacency.  ``flat_1d`` uses
    only predecessor/successor neighbors and tests generic sequence locality.
    """

    MODES = frozenset(("grid", "permuted_grid", "flat_1d"))

    def __init__(
        self,
        *,
        hidden_size: int,
        grid_tokens: int,
        prefix_tokens: int,
        mode: DenseLocalMode = "grid",
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if grid_tokens <= 0:
            raise ValueError("grid_tokens must be positive")
        if prefix_tokens < 0:
            raise ValueError("prefix_tokens must be nonnegative")
        grid_side = math.isqrt(grid_tokens)
        if grid_side * grid_side != grid_tokens:
            raise ValueError("grid_tokens must form a square grid")
        if mode not in self.MODES:
            raise ValueError(
                "mode must be 'grid', 'permuted_grid', or 'flat_1d'"
            )
        if norm_eps <= 0:
            raise ValueError("norm_eps must be positive")

        self.hidden_size = hidden_size
        self.grid_tokens = grid_tokens
        self.prefix_tokens = prefix_tokens
        self.grid_side = grid_side
        self.mode: DenseLocalMode = mode
        self.norm_eps = norm_eps

        # A vector-conditioned scalar keeps the prior inexpensive at the
        # large batches used for TTT. Both tensors remain in the auxiliary
        # Adam group rather than Muon.
        self.gate_weight = nn.Parameter(torch.zeros(hidden_size))
        self.gate_bias = nn.Parameter(torch.zeros(()))

        # 29 is coprime to 900 (the production 30x30 grid), and remains
        # coprime to common square test grids unless the grid contains 29 as a
        # factor. Fall back to the first available coprime multiplier.
        multiplier = next(
            candidate
            for candidate in (29, 31, 17, 13, 11, 7, 5, 3, 1)
            if math.gcd(candidate, grid_tokens) == 1
        )
        indices = torch.arange(grid_tokens, dtype=torch.long)
        permutation = (indices * multiplier + 17) % grid_tokens
        self.register_buffer(
            "_permutation",
            permutation,
            persistent=False,
        )
        self.register_buffer(
            "_inverse_permutation",
            torch.argsort(permutation),
            persistent=False,
        )

    def _grid_neighbor_mean(self, cells: torch.Tensor) -> torch.Tensor:
        batch_size, token_count, hidden_size = cells.shape
        if token_count != self.grid_tokens:
            raise ValueError("grid suffix has the wrong token count")
        grid = cells.transpose(1, 2).reshape(
            batch_size,
            hidden_size,
            self.grid_side,
            self.grid_side,
        )
        # avg_pool with zero padding gives a cheap depthwise 3x3 sum after
        # multiplication by nine. Divide by an explicit valid-neighbor count
        # so edges and corners are not attenuated by the padding.
        neighbor_sum = (
            F.avg_pool2d(grid, kernel_size=3, stride=1, padding=1) * 9
            - grid
        )
        counts = F.avg_pool2d(
            torch.ones(
                1,
                1,
                self.grid_side,
                self.grid_side,
                device=grid.device,
                dtype=torch.float32,
            ),
            kernel_size=3,
            stride=1,
            padding=1,
        ) * 9 - 1
        neighbor_mean = neighbor_sum / counts.to(grid.dtype).clamp_min(1)
        return neighbor_mean.flatten(2).transpose(1, 2)

    def _neighbor_mean(self, cells: torch.Tensor) -> torch.Tensor:
        if self.mode == "grid":
            return self._grid_neighbor_mean(cells)
        if self.mode == "permuted_grid":
            permuted = cells.index_select(1, self._permutation)
            neighbor_mean = self._grid_neighbor_mean(permuted)
            return neighbor_mean.index_select(1, self._inverse_permutation)

        previous = F.pad(cells[:, :-1], (0, 0, 1, 0))
        following = F.pad(cells[:, 1:], (0, 0, 0, 1))
        counts = torch.full(
            (1, self.grid_tokens, 1),
            2,
            device=cells.device,
            dtype=cells.dtype,
        )
        counts[:, 0] = 1
        counts[:, -1] = 1
        return (previous + following) / counts

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the dense state plus its gated local contrast residual."""

        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape [batch, tokens, hidden]"
            )
        expected_tokens = self.prefix_tokens + self.grid_tokens
        if hidden_states.shape[1:] != (expected_tokens, self.hidden_size):
            raise ValueError(
                "hidden_states must match prefix + square grid and hidden size"
            )

        cells = hidden_states[:, self.prefix_tokens :]
        normalized = rms_norm(cells, self.norm_eps)
        contrast = self._neighbor_mean(normalized) - normalized
        gate = torch.tanh(
            (
                normalized
                * self.gate_weight.to(normalized.dtype).view(1, 1, -1)
            ).sum(dim=-1, keepdim=True)
            / math.sqrt(self.hidden_size)
            + self.gate_bias.to(normalized.dtype)
        )
        grid_residual = gate * contrast
        residual = F.pad(
            grid_residual,
            (0, 0, self.prefix_tokens, 0),
        )
        output = hidden_states + residual.to(hidden_states.dtype)
        base_rms = (
            hidden_states.detach().to(torch.float32).square().mean().sqrt()
        )
        residual_rms = (
            residual.detach().to(torch.float32).square().mean().sqrt()
        )
        diagnostics = {
            "gate": gate.detach().to(torch.float32).mean(),
            "gate_abs": gate.detach().to(torch.float32).abs().mean(),
            "contrast_rms": (
                contrast.detach().to(torch.float32).square().mean().sqrt()
            ),
            "residual_rms": residual_rms,
            "residual_rms_ratio": residual_rms / base_rms.clamp_min(1e-8),
        }
        return output, diagnostics


class SupportEditLogitPrior(nn.Module):
    """Apply an aligned support-derived color transition prior to dense logits.

    ARC represents colors as ten contiguous vocabulary entries.  For every
    batch item, this module counts aligned ``input_color -> output_color``
    support cells and row-normalizes the resulting 10x10 table.  The default
    mode gives source colors never observed in valid supports an identity
    (copy) transition.  Two capacity-matched causal controls either remove the
    copy fallback (unseen rows are neutral) or use only identity rows and
    ignore support edits.  PAD, EOS, MASK, and all other non-color tokens are
    excluded from both the table and its application.

    The table is not itself learned.  A zero-initialized projection of the
    dense hidden state learns a bounded, per-cell signed gate over its centered
    log-probabilities.  Consequently, :meth:`forward` is bitwise identical to
    its input logits at initialization while gradients can immediately reach
    the gate.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        mask_token_id: int,
        pad_token_id: int = 0,
        eos_token_id: int = 1,
        color_token_start: int = 2,
        num_colors: int = 10,
        probability_floor: float = 1e-6,
        mode: SupportEditMode = "support_with_copy_fallback",
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if num_colors <= 0:
            raise ValueError("num_colors must be positive")
        color_token_end = color_token_start + num_colors
        if color_token_start < 0 or color_token_end > vocab_size:
            raise ValueError("color token range must fit inside the vocabulary")
        if not 0 < probability_floor < 1:
            raise ValueError("probability_floor must be between zero and one")
        if mode not in {
            "support_with_copy_fallback",
            "observed_only_neutral",
            "identity_copy_only",
        }:
            raise ValueError(
                "mode must be 'support_with_copy_fallback', "
                "'observed_only_neutral', or 'identity_copy_only'"
            )
        special_ids = (pad_token_id, eos_token_id, mask_token_id)
        if any(not 0 <= token_id < vocab_size for token_id in special_ids):
            raise ValueError("PAD, EOS, and MASK ids must be inside the vocabulary")
        if len(set(special_ids)) != len(special_ids):
            raise ValueError("PAD, EOS, and MASK ids must be distinct")
        if any(
            color_token_start <= token_id < color_token_end
            for token_id in special_ids
        ):
            raise ValueError("PAD, EOS, and MASK ids must not overlap colors")

        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.mask_token_id = mask_token_id
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.color_token_start = color_token_start
        self.num_colors = num_colors
        self.color_token_end = color_token_end
        self.probability_floor = probability_floor
        self.mode = mode

        # Keep the scalar gate one-dimensional so Muon assigns it to the
        # auxiliary Adam group instead of orthogonalizing a degenerate 1xH
        # matrix.
        self.gate_weight = nn.Parameter(torch.zeros(hidden_size))
        self.gate_bias = nn.Parameter(torch.zeros(()))

    def _is_color(self, tokens: torch.Tensor) -> torch.Tensor:
        return (tokens >= self.color_token_start) & (
            tokens < self.color_token_end
        )

    def build_transition_distributions(
        self,
        support_inputs: torch.Tensor,
        support_labels: torch.Tensor,
        support_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``[batch, 10, 10]`` distributions and observed source rows."""

        if support_inputs.shape != support_labels.shape:
            raise ValueError("support inputs and labels must have equal shapes")
        if support_inputs.ndim != 3:
            raise ValueError(
                "support inputs and labels must have shape "
                "[batch, supports, tokens]"
            )
        batch_size, support_count, _ = support_inputs.shape
        if support_mask.shape != (batch_size, support_count):
            raise ValueError(
                "support_mask must have shape [batch, supports]"
            )

        source = support_inputs.to(torch.long) - self.color_token_start
        target = support_labels.to(torch.long) - self.color_token_start
        input_colors = self._is_color(support_inputs)
        output_colors = self._is_color(support_labels)
        # A position-wise edit table is meaningful only when the support input
        # and output occupy the same canvas. Resizing/movement tasks fall back
        # to the conservative copy row rather than accumulating coincidental
        # top-left overlaps as color transformations.
        aligned_support = (
            input_colors == output_colors
        ).all(dim=-1) & support_mask.to(torch.bool)
        valid = (
            aligned_support.unsqueeze(-1)
            & input_colors
            & output_colors
        )
        pair_ids = source * self.num_colors + target
        safe_pair_ids = torch.where(
            valid,
            pair_ids,
            torch.zeros_like(pair_ids),
        )

        counts = torch.zeros(
            batch_size,
            self.num_colors * self.num_colors,
            device=support_inputs.device,
            dtype=torch.float32,
        )
        counts.scatter_add_(
            1,
            safe_pair_ids.reshape(batch_size, -1),
            valid.reshape(batch_size, -1).to(counts.dtype),
        )
        counts = counts.view(batch_size, self.num_colors, self.num_colors)
        row_counts = counts.sum(dim=-1, keepdim=True)
        seen_rows = row_counts.squeeze(-1) > 0
        empirical = counts / row_counts.clamp_min(1)
        identity = torch.eye(
            self.num_colors,
            device=support_inputs.device,
            dtype=counts.dtype,
        ).unsqueeze(0)
        if self.mode == "identity_copy_only":
            distributions = identity.expand(batch_size, -1, -1)
        elif self.mode == "observed_only_neutral":
            neutral = torch.full_like(
                identity,
                1 / self.num_colors,
            )
            distributions = torch.where(
                seen_rows.unsqueeze(-1),
                empirical,
                neutral,
            )
        else:
            distributions = torch.where(
                seen_rows.unsqueeze(-1),
                empirical,
                identity,
            )
        return distributions, seen_rows

    def logit_delta(
        self,
        hidden_states: torch.Tensor,
        query_inputs: torch.Tensor,
        support_inputs: torch.Tensor,
        support_labels: torch.Tensor,
        support_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Construct the gated additive vocabulary-logit residual."""

        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape [batch, tokens, hidden]"
            )
        batch_size, token_count, hidden_size = hidden_states.shape
        if hidden_size != self.hidden_size:
            raise ValueError("hidden_states has the wrong hidden size")
        if query_inputs.shape != (batch_size, token_count):
            raise ValueError("query_inputs must match the hidden-state cells")
        if support_inputs.shape[0] != batch_size:
            raise ValueError("support batch must match the query batch")

        distributions, seen_rows = self.build_transition_distributions(
            support_inputs,
            support_labels,
            support_mask,
        )
        source_rows = query_inputs.to(torch.long) - self.color_token_start
        valid_query = self._is_color(query_inputs)
        safe_source_rows = source_rows.clamp(0, self.num_colors - 1)
        batch_indices = torch.arange(
            batch_size,
            device=query_inputs.device,
        ).view(batch_size, 1)
        selected = distributions[batch_indices, safe_source_rows]
        query_seen_rows = (
            seen_rows[batch_indices, safe_source_rows] & valid_query
        )
        query_color_count = valid_query.detach().float().sum()
        query_seen_fraction = (
            query_seen_rows.detach().float().sum()
            / query_color_count.clamp_min(1)
        )
        if self.mode == "support_with_copy_fallback":
            copy_fallback = valid_query & ~query_seen_rows
            copy_fallback_fraction = (
                copy_fallback.detach().float().sum()
                / query_color_count.clamp_min(1)
            )
        else:
            copy_fallback_fraction = torch.zeros(
                (),
                device=query_inputs.device,
                dtype=torch.float32,
            )

        log_prior = selected.clamp_min(self.probability_floor).log()
        # Centering makes a confident transition positively favor its target,
        # rather than only suppressing alternatives, while avoiding a generic
        # shift in total color-token mass.
        log_prior = log_prior - log_prior.mean(dim=-1, keepdim=True)
        if self.mode == "observed_only_neutral":
            # Do not rely on subtracting two rounded log(0.1) values to
            # produce an exact zero.  This mask is also the causal definition
            # of the observed-only control.
            log_prior = torch.where(
                query_seen_rows.unsqueeze(-1),
                log_prior,
                torch.zeros_like(log_prior),
            )
        log_prior = torch.where(
            valid_query.unsqueeze(-1),
            log_prior,
            torch.zeros_like(log_prior),
        )
        gate = torch.tanh(
            (
                hidden_states
                * self.gate_weight.to(hidden_states.dtype).view(1, 1, -1)
            ).sum(dim=-1, keepdim=True)
            + self.gate_bias.to(hidden_states.dtype)
        )
        color_delta = gate.to(log_prior.dtype) * log_prior
        delta = F.pad(
            color_delta,
            (
                self.color_token_start,
                self.vocab_size - self.color_token_end,
            ),
        )
        diagnostics = {
            "gate_abs": gate.detach().float().abs().mean(),
            "prior_rms": delta.detach().float().square().mean().sqrt(),
            "seen_row_fraction": seen_rows.detach().float().mean(),
            "query_seen_transition_fraction": query_seen_fraction,
            "query_copy_fallback_fraction": copy_fallback_fraction,
            "transition_distributions": distributions.detach(),
        }
        return delta.to(hidden_states.dtype), diagnostics

    def forward(
        self,
        logits: torch.Tensor,
        hidden_states: torch.Tensor,
        query_inputs: torch.Tensor,
        support_inputs: torch.Tensor,
        support_labels: torch.Tensor,
        support_mask: torch.Tensor,
    ) -> torch.Tensor:
        if logits.ndim != 3 or logits.shape[-1] != self.vocab_size:
            raise ValueError(
                "logits must have shape [batch, tokens, vocab_size]"
            )
        if logits.shape[:2] != hidden_states.shape[:2]:
            raise ValueError("logits and hidden_states must share batch/tokens")
        delta, _ = self.logit_delta(
            hidden_states,
            query_inputs,
            support_inputs,
            support_labels,
            support_mask,
        )
        return logits + delta.to(logits.dtype)


DenseFusionMode = Literal["role_separated", "summed_state"]


class RoleSeparatedDenseFusion(nn.Module):
    """Low-rank fusion that preserves the identities of dense input roles.

    ``role_separated`` applies one shared low-rank projection to each role and
    gives the mixer four ordered codes.  Sharing the projection keeps the
    parameter cost modest while the ordered concatenation tells the mixer where
    information came from.

    ``summed_state`` is a capacity-matched control: it sums the four roles
    first and repeats that sum across the same four projection/mixer slots.
    Both modes therefore have identical parameters and projection shapes; only
    access to pre-sum role identity differs.
    """

    MODES = frozenset(("role_separated", "summed_state"))

    def __init__(
        self,
        *,
        hidden_size: int,
        rank: int,
        clock_features: int = 9,
        mode: DenseFusionMode = "role_separated",
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or rank <= 0:
            raise ValueError("hidden_size and rank must be positive")
        if clock_features <= 0:
            raise ValueError("clock_features must be positive")
        if mode not in self.MODES:
            raise ValueError(
                "mode must be 'role_separated' or 'summed_state'"
            )
        if norm_eps <= 0:
            raise ValueError("norm_eps must be positive")

        self.hidden_size = hidden_size
        self.rank = rank
        self.clock_features = clock_features
        self.mode: DenseFusionMode = mode
        self.norm_eps = norm_eps

        self.role_projection = CastedLinear(hidden_size, rank, bias=False)
        self.fusion_down = CastedLinear(
            4 * rank + clock_features,
            rank,
            bias=True,
        )
        self.fusion_up = CastedLinear(rank, hidden_size, bias=False)
        with torch.no_grad():
            self.fusion_up.weight.zero_()

    def _role_grid(
        self,
        value: torch.Tensor,
        *,
        batch_size: int,
        token_count: int,
        name: str,
    ) -> torch.Tensor:
        if value.shape == (batch_size, self.hidden_size):
            return value.unsqueeze(1).expand(-1, token_count, -1)
        if value.shape == (batch_size, 1, self.hidden_size):
            return value.expand(-1, token_count, -1)
        if value.shape == (batch_size, token_count, self.hidden_size):
            return value
        raise ValueError(
            f"{name} must have shape [batch, hidden], "
            "[batch, 1, hidden], or [batch, tokens, hidden]"
        )

    def _clock_grid(
        self,
        loop_context: LoopResidualContext | torch.Tensor,
        *,
        batch_size: int,
        token_count: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if isinstance(loop_context, LoopResidualContext):
            clock = loop_clock(loop_context, dtype=dtype)
        else:
            clock = loop_context.to(dtype)
        if clock.shape == (batch_size, self.clock_features):
            return clock.unsqueeze(1).expand(-1, token_count, -1)
        if clock.shape == (batch_size, 1, self.clock_features):
            return clock.expand(-1, token_count, -1)
        if clock.shape == (batch_size, token_count, self.clock_features):
            return clock
        raise ValueError(
            "loop clock must have shape [batch, clock_features], "
            "[batch, 1, clock_features], or "
            "[batch, tokens, clock_features]"
        )

    def forward(
        self,
        hidden_state: torch.Tensor,
        input_injection: torch.Tensor,
        immutable_input_embedding: torch.Tensor,
        task_vector: torch.Tensor,
        loop_context: LoopResidualContext | torch.Tensor,
    ) -> torch.Tensor:
        """Return a zero-start additive residual with the hidden-state shape."""

        if hidden_state.ndim != 3:
            raise ValueError(
                "hidden_state must have shape [batch, tokens, hidden]"
            )
        batch_size, token_count, hidden_size = hidden_state.shape
        if hidden_size != self.hidden_size:
            raise ValueError("hidden_state has the wrong hidden size")
        injection = self._role_grid(
            input_injection,
            batch_size=batch_size,
            token_count=token_count,
            name="input_injection",
        )
        immutable = self._role_grid(
            immutable_input_embedding,
            batch_size=batch_size,
            token_count=token_count,
            name="immutable_input_embedding",
        )
        task = self._role_grid(
            task_vector,
            batch_size=batch_size,
            token_count=token_count,
            name="task_vector",
        )
        roles = (hidden_state, injection, immutable, task)

        if self.mode == "role_separated":
            role_tensor = torch.stack(roles, dim=-2)
            role_codes = self.role_projection(
                rms_norm(role_tensor, self.norm_eps)
            )
        else:
            summed_state = roles[0] + roles[1] + roles[2] + roles[3]
            repeated_sum = torch.stack(
                (summed_state,) * len(roles),
                dim=-2,
            )
            role_codes = self.role_projection(
                rms_norm(repeated_sum, self.norm_eps)
            )

        clock = self._clock_grid(
            loop_context,
            batch_size=batch_size,
            token_count=token_count,
            dtype=hidden_state.dtype,
        )
        fused_inputs = torch.cat(
            (role_codes.flatten(start_dim=-2), clock),
            dim=-1,
        )
        return self.fusion_up(F.silu(self.fusion_down(fused_inputs)))
