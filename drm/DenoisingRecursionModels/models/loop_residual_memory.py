"""Function-preserving residual memory for unrolled DRM reasoning calls.

The physical recurrent block is shallow, but one DRM core forward unrolls it
several times.  These modules treat those calls as effective depth:

``LoopAttentionResidual``
    Routes each raw recurrent update over an embedding anchor and earlier raw
    updates, following Attention Residuals over loop time.
``PredictiveCodingResidual``
    Lets the current latent predict its incoming injection, then uses a
    precision-weighted innovation to correct the latent before the block.

Every path that changes the pretrained latent is exactly zero initialized.
Attaching either module to an existing dense or ClockFiLM checkpoint therefore
preserves its function before continuation training.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from models.layers import CastedLinear, rms_norm
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LoopResidualContext:
    """Task and loop-clock context for one recurrent-block invocation."""

    task_vector: torch.Tensor
    outer_timestep: torch.Tensor
    mask_fraction: torch.Tensor
    inner_step: int
    inner_steps: int
    mode: int
    loop_call: int
    total_loop_calls: int


@dataclass(frozen=True)
class LoopAttentionSource:
    """One raw recurrent update available to later depth routing."""

    value: torch.Tensor
    loop_call: int
    mode: int


def loop_clock(
    context: LoopResidualContext,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a bounded nine-feature outer/inner recurrent clock."""

    outer = context.outer_timestep.to(torch.float32).reshape(-1).clamp(0, 1)
    mask = context.mask_fraction.to(torch.float32).reshape(-1).clamp(0, 1)
    inner = torch.full_like(
        outer,
        float(context.inner_step) / max(context.inner_steps, 1),
    )
    mode = torch.full_like(outer, float(context.mode))
    call = torch.full_like(
        outer,
        float(context.loop_call) / max(context.total_loop_calls - 1, 1),
    )
    write_phase = torch.full_like(
        outer,
        float(context.inner_step >= context.inner_steps),
    )
    clock = torch.stack(
        (
            outer,
            mask,
            inner,
            mode,
            call,
            write_phase,
            call.square(),
            torch.sin(math.pi * call),
            torch.cos(math.pi * call),
        ),
        dim=-1,
    )
    return clock.to(dtype)


class LoopAttentionResidual(nn.Module):
    """Attention Residuals over raw updates from unrolled recurrent calls.

    Values remain full width.  ``key_dim=0`` uses full-width RMS-normalized
    keys; a positive value uses a shared projected key, as in Low-Rank
    Attention Residuals.  Each call has an independent one-dimensional query
    parameter so Muon does not orthogonalize the query table as one matrix.
    """

    HISTORY_SCOPES = frozenset(("full", "mode"))

    def __init__(
        self,
        *,
        hidden_size: int,
        prefix_tokens: int,
        total_loop_calls: int,
        query_slots: int | None = None,
        key_dim: int = 0,
        conditioned: bool = False,
        history_scope: str = "full",
        max_history: int = 0,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or total_loop_calls <= 0:
            raise ValueError("hidden_size and total_loop_calls must be positive")
        if query_slots is not None and query_slots <= 0:
            raise ValueError("query_slots must be positive")
        if prefix_tokens < 0:
            raise ValueError("prefix_tokens must be nonnegative")
        if key_dim < 0 or key_dim > hidden_size:
            raise ValueError("key_dim must be zero or at most hidden_size")
        if history_scope not in self.HISTORY_SCOPES:
            raise ValueError(
                "history_scope must be 'full' or 'mode'"
            )
        if max_history < 0:
            raise ValueError("max_history must be nonnegative")

        self.hidden_size = hidden_size
        self.prefix_tokens = prefix_tokens
        self.total_loop_calls = total_loop_calls
        self.query_slots = (
            total_loop_calls if query_slots is None else query_slots
        )
        self.key_dim = hidden_size if key_dim == 0 else key_dim
        self.projected_keys = key_dim > 0
        self.conditioned = conditioned
        self.history_scope = history_scope
        self.max_history = max_history
        self.norm_eps = norm_eps

        if self.projected_keys:
            self.key_projection = CastedLinear(
                hidden_size,
                self.key_dim,
                bias=False,
            )
        self.queries = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(self.key_dim))
                for _ in range(self.query_slots)
            ]
        )
        self.gates = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(()))
                for _ in range(self.query_slots)
            ]
        )
        if conditioned:
            condition_rank = max(32, min(128, hidden_size // 4))
            self.condition_down = CastedLinear(
                2 * hidden_size + 9,
                condition_rank,
                bias=True,
            )
            self.condition_up = CastedLinear(
                condition_rank,
                self.key_dim + 1,
                bias=True,
            )
            with torch.no_grad():
                self.condition_up.weight.zero_()
                self.condition_up.bias.zero_()  # type: ignore[union-attr]

    def _history(
        self,
        history: list[LoopAttentionSource],
        *,
        mode: int,
    ) -> list[LoopAttentionSource]:
        eligible = history
        if self.history_scope == "mode":
            eligible = [source for source in history if source.mode == mode]
        if self.max_history > 0:
            eligible = eligible[-self.max_history :]
        return eligible

    def _key(self, value: torch.Tensor) -> torch.Tensor:
        normalized = rms_norm(value, self.norm_eps)
        if self.projected_keys:
            return self.key_projection(normalized)
        return normalized

    def forward(
        self,
        hidden_states: torch.Tensor,
        current_states: torch.Tensor,
        *,
        anchor: torch.Tensor,
        history: list[LoopAttentionSource],
        context: LoopResidualContext,
    ) -> tuple[
        torch.Tensor,
        LoopAttentionSource,
        dict[str, torch.Tensor],
    ]:
        if hidden_states.shape != current_states.shape:
            raise ValueError("attention residual states must have equal shapes")
        if anchor.shape != current_states.shape:
            raise ValueError("attention residual anchor has the wrong shape")
        if current_states.ndim != 3:
            raise ValueError("attention residual expects [batch, tokens, hidden]")
        if current_states.shape[-1] != self.hidden_size:
            raise ValueError("attention residual received the wrong hidden size")
        if not 0 <= context.loop_call < self.total_loop_calls:
            raise ValueError("attention residual loop_call is out of range")

        current_cells = current_states[:, self.prefix_tokens :]
        before_cells = hidden_states[:, self.prefix_tokens :]
        anchor_cells = anchor[:, self.prefix_tokens :]
        current_delta = current_cells - before_cells
        selected_history = self._history(history, mode=context.mode)
        values = [
            anchor_cells,
            *(source.value for source in selected_history),
            current_delta,
        ]

        # DRM truncates gradients through warm-up cycles.  Sharing query/gate
        # slots by THINK/WRITE phase lets the final gradient window train the
        # same parameters that will also act in earlier cycles.
        query_slot = context.loop_call % self.query_slots
        query = self.queries[query_slot].to(current_cells.dtype)
        raw_gate = self.gates[query_slot].to(current_cells.dtype)
        if self.conditioned:
            pooled = rms_norm(current_cells, self.norm_eps).mean(dim=1)
            task = context.task_vector.to(pooled.dtype)
            if task.shape != pooled.shape:
                raise ValueError(
                    "attention residual task vector must have shape "
                    "[batch, hidden_size]"
                )
            conditioned = self.condition_up(
                F.silu(
                    self.condition_down(
                        torch.cat(
                            (
                                pooled,
                                task,
                                loop_clock(context, dtype=pooled.dtype),
                            ),
                            dim=-1,
                        )
                    )
                )
            )
            query_delta, gate_delta = conditioned.split(
                (self.key_dim, 1),
                dim=-1,
            )
            query = query.unsqueeze(0) + query_delta
            raw_gate = raw_gate + gate_delta.squeeze(-1)

        score_terms: list[torch.Tensor] = []
        for value in values:
            key = self._key(value)
            if query.ndim == 1:
                score = (key * query.view(1, 1, -1)).sum(dim=-1)
            else:
                score = (key * query.unsqueeze(1)).sum(dim=-1)
            score_terms.append(score / math.sqrt(self.key_dim))
        scores = torch.stack(score_terms, dim=-1)
        weights = torch.softmax(scores.to(torch.float32), dim=-1).to(
            current_cells.dtype
        )

        retrieved = torch.zeros_like(current_delta)
        for source_index, value in enumerate(values):
            retrieved = retrieved + (
                weights[..., source_index].unsqueeze(-1) * value
            )
        gate = torch.tanh(raw_gate)
        gate_view = (
            gate.view(1, 1, 1)
            if gate.ndim == 0
            else gate.view(-1, 1, 1)
        )
        correction = gate_view * (retrieved - current_delta)
        corrected_cells = current_cells + correction
        output = torch.cat(
            (
                current_states[:, : self.prefix_tokens],
                corrected_cells,
            ),
            dim=1,
        )

        probabilities = weights.to(torch.float32)
        entropy = -(
            probabilities * probabilities.clamp_min(1e-9).log()
        ).sum(dim=-1)
        source_count = len(values)
        normalized_entropy = (
            entropy / math.log(source_count)
            if source_count > 1
            else torch.zeros_like(entropy)
        )
        ages = [float(context.loop_call + 1)]
        ages.extend(
            float(context.loop_call - source.loop_call)
            for source in selected_history
        )
        ages.append(0.0)
        age_tensor = probabilities.new_tensor(ages)
        effective_age = (
            probabilities * age_tensor.view(1, 1, -1)
        ).sum(dim=-1)
        source_load = probabilities.mean(dim=(0, 1))
        padded_load = probabilities.new_zeros(self.total_loop_calls + 1)
        # Column zero is the embedding anchor.  Historical deltas retain their
        # absolute call column, and the current delta occupies call + 1.
        padded_load[0] = source_load[0]
        for source_index, source in enumerate(selected_history, start=1):
            padded_load[source.loop_call + 1] = source_load[source_index]
        padded_load[context.loop_call + 1] = source_load[-1]

        current_rms = current_delta.to(torch.float32).square().mean().sqrt()
        retrieved_rms = retrieved.to(torch.float32).square().mean().sqrt()
        diagnostics = {
            "entropy": normalized_entropy.mean(),
            "effective_sources": entropy.exp().mean(),
            "max_weight": probabilities.max(dim=-1).values.mean(),
            "anchor_weight": probabilities[..., 0].mean(),
            "current_weight": probabilities[..., -1].mean(),
            "off_diagonal_weight": (
                1.0
                - probabilities[..., 0]
                - probabilities[..., -1]
            ).mean(),
            "effective_age": effective_age.mean(),
            "gate": gate.to(torch.float32).mean(),
            "gate_abs": gate.to(torch.float32).abs().mean(),
            "query_norm": query.to(torch.float32).square().mean().sqrt(),
            "retrieval_rms_ratio": retrieved_rms
            / current_rms.clamp_min(1e-8),
            "correction_rms": correction.to(torch.float32).square().mean().sqrt(),
            "source_load": padded_load,
        }
        source = LoopAttentionSource(
            value=current_delta,
            loop_call=context.loop_call,
            mode=context.mode,
        )
        return output, source, diagnostics


class PredictiveCodingResidual(nn.Module):
    """Precision-weighted prediction-error correction before a recurrent call."""

    def __init__(
        self,
        *,
        hidden_size: int,
        grid_tokens: int,
        prefix_tokens: int,
        rank: int = 64,
        error_context: bool = True,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or rank <= 0:
            raise ValueError("hidden_size and rank must be positive")
        if prefix_tokens < 0 or grid_tokens <= 0:
            raise ValueError("grid_tokens must be positive")
        grid_side = math.isqrt(grid_tokens)
        if grid_side * grid_side != grid_tokens:
            raise ValueError("predictive coding requires a square grid")

        self.hidden_size = hidden_size
        self.grid_tokens = grid_tokens
        self.prefix_tokens = prefix_tokens
        self.rank = rank
        self.grid_side = grid_side
        self.error_context_enabled = error_context
        self.norm_eps = norm_eps

        self.predictor_down = CastedLinear(hidden_size, rank, bias=False)
        self.predictor_task = CastedLinear(hidden_size, rank, bias=False)
        self.predictor_clock = CastedLinear(9, rank, bias=True)
        self.predictor_up = CastedLinear(rank, hidden_size, bias=False)
        # Precision is a scalar auxiliary control, not a hidden matrix.  Keep
        # its vector/bias one-dimensional so the Muon splitter assigns both to
        # auxiliary Adam alongside residual gates and pseudo-queries.
        self.precision_weight = nn.Parameter(torch.zeros(rank))
        self.precision_bias = nn.Parameter(torch.zeros(()))

        self.corrector_down = CastedLinear(
            2 * hidden_size,
            rank,
            bias=False,
        )
        self.corrector_task = CastedLinear(hidden_size, rank, bias=False)
        self.corrector_clock = CastedLinear(9, rank, bias=True)
        kernel = torch.zeros(rank, 1, 3, 3)
        with torch.no_grad():
            kernel[:, 0, 1, 1] = 1.0
            kernel[:, 0, 0, 1] = 0.125
            kernel[:, 0, 2, 1] = 0.125
            kernel[:, 0, 1, 0] = 0.125
            kernel[:, 0, 1, 2] = 0.125
        self.spatial_kernel = nn.Parameter(kernel)
        self.corrector_up = CastedLinear(rank, hidden_size, bias=False)

        if error_context:
            context_rank = max(32, min(128, rank))
            self.context_down = CastedLinear(
                3 * hidden_size + 9,
                context_rank,
                bias=True,
            )
            self.context_up = CastedLinear(
                context_rank,
                hidden_size,
                bias=False,
            )

        with torch.no_grad():
            self.predictor_up.weight.zero_()
            self.corrector_up.weight.zero_()
            if error_context:
                self.context_up.weight.zero_()

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_injection: torch.Tensor,
        *,
        context: LoopResidualContext,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        dict[str, torch.Tensor],
    ]:
        if hidden_states.shape != input_injection.shape:
            raise ValueError("predictive coding states must have equal shapes")
        expected_tokens = self.prefix_tokens + self.grid_tokens
        if (
            hidden_states.ndim != 3
            or hidden_states.shape[1] != expected_tokens
            or hidden_states.shape[-1] != self.hidden_size
        ):
            raise ValueError(
                "predictive coding received an incompatible latent shape"
            )

        cells = hidden_states[:, self.prefix_tokens :]
        injection = input_injection[:, self.prefix_tokens :]
        # Internal normalized targets are deliberately detached.  The
        # predictor learns from its NLL; the answer loss cannot make the
        # observation or predictive state move merely to reduce innovation.
        predictive_state = rms_norm(cells, self.norm_eps).detach()
        observation = rms_norm(injection, self.norm_eps).detach()
        task = context.task_vector.to(cells.dtype)
        if task.shape != (cells.shape[0], self.hidden_size):
            raise ValueError(
                "predictive coding task vector must have shape "
                "[batch, hidden_size]"
            )
        clock = loop_clock(context, dtype=cells.dtype)
        predictor_features = (
            self.predictor_down(predictive_state)
            + self.predictor_task(task).unsqueeze(1)
            + self.predictor_clock(clock).unsqueeze(1)
        )
        predictor_features = F.silu(predictor_features)
        prediction = predictive_state + self.predictor_up(
            predictor_features
        )
        error = observation - prediction

        raw_log_precision = (
            predictor_features
            * self.precision_weight.to(predictor_features.dtype).view(
                1,
                1,
                -1,
            )
        ).sum(dim=-1) + self.precision_bias.to(predictor_features.dtype)
        log_precision = 2.0 * torch.tanh(raw_log_precision)
        precision = torch.exp(log_precision)
        nll_per_cell = 0.5 * (
            precision.unsqueeze(-1) * error.to(torch.float32).square()
            - log_precision.unsqueeze(-1)
        )
        nll_per_example = nll_per_cell.mean(dim=(1, 2))

        weighted_error = (
            torch.exp(0.5 * log_precision)
            .to(error.dtype)
            .unsqueeze(-1)
            * error
        )
        signed_error = torch.cat(
            (
                F.relu(weighted_error),
                F.relu(-weighted_error),
            ),
            dim=-1,
        ).detach()
        correction_features = (
            self.corrector_down(signed_error)
            + self.corrector_task(task).unsqueeze(1)
            + self.corrector_clock(clock).unsqueeze(1)
        )
        correction_features = F.silu(correction_features)
        image = correction_features.transpose(1, 2).reshape(
            cells.shape[0],
            self.rank,
            self.grid_side,
            self.grid_side,
        )
        spatial = F.conv2d(
            image,
            self.spatial_kernel.to(image.dtype),
            padding=1,
            groups=self.rank,
        )
        correction = self.corrector_up(
            spatial.flatten(2).transpose(1, 2)
        )
        corrected_cells = cells + correction
        corrected = torch.cat(
            (
                hidden_states[:, : self.prefix_tokens],
                corrected_cells,
            ),
            dim=1,
        )

        prediction_error_context = None
        if self.error_context_enabled:
            pooled_error = weighted_error.detach().mean(dim=1)
            pooled_absolute_error = (
                weighted_error.detach().abs().mean(dim=1)
            )
            context_features = torch.cat(
                (
                    pooled_error,
                    pooled_absolute_error,
                    task,
                    clock,
                ),
                dim=-1,
            )
            prediction_error_context = self.context_up(
                F.silu(self.context_down(context_features))
            )

        diagnostics = {
            "nll_per_example": nll_per_example,
            "error_rms": error.detach().to(torch.float32).square().mean().sqrt(),
            "precision_mean": precision.detach().to(torch.float32).mean(),
            "precision_std": precision.detach().to(torch.float32).std(),
            "precision_min": precision.detach().to(torch.float32).min(),
            "precision_max": precision.detach().to(torch.float32).max(),
            "correction_rms": correction.detach().to(torch.float32).square().mean().sqrt(),
            "error_context_rms": (
                correction.new_zeros((), dtype=torch.float32)
                if prediction_error_context is None
                else prediction_error_context.detach()
                .to(torch.float32)
                .square()
                .mean()
                .sqrt()
            ),
        }
        return corrected, prediction_error_context, diagnostics
