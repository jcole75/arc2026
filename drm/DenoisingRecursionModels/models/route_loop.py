"""Token-level sparse FFN routing for Mixture of Looped Experts (MoLE-DRM).

The dense SwiGLU remains an always-active shared path.  Routed experts are
zero-initialized residuals, so enabling this module and converting a dense
checkpoint preserves the source function exactly before continuation training.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from models.layers import CastedLinear, SwiGLU, rms_norm


@dataclass
class RouteLoopContext:
    """The two DRM clocks and task context visible to every routed layer."""

    task_vector: torch.Tensor
    outer_timestep: torch.Tensor
    mask_fraction: torch.Tensor
    inner_step: int
    inner_steps: int
    mode: int
    route_call: int
    collector: list[dict[str, torch.Tensor]] = field(default_factory=list)


class RouteLoopExpert(nn.Module):
    """Moderately bottlenecked, zero-output expert delta."""

    def __init__(self, hidden_size: int, rank: int) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("route-loop expert rank must be positive")
        self.down = CastedLinear(hidden_size, rank, bias=False)
        self.up = CastedLinear(rank, hidden_size, bias=False)
        with torch.no_grad():
            self.up.weight.zero_()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.up(F.silu(self.down(hidden_states)))


class SparseRoutedSwiGLU(nn.Module):
    """Shared SwiGLU plus sparse, cell-local top-k expert residuals.

    Routing combines local cell state with a puzzle-global/task score.  A
    task-level shortlist limits the cell router to a coherent expert subspace.
    Prefix tokens always use only the shared dense path.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        expansion: float,
        grid_tokens: int,
        prefix_tokens: int,
        num_experts: int,
        top_k: int,
        expert_rank: int,
        task_shortlist: int,
        layer_index: int,
        routing_mode: str,
        iter_norm: bool,
        norm_eps: float,
        forced_experts: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        if num_experts < 2:
            raise ValueError("route-loop routing requires at least two experts")
        if not 1 <= top_k <= num_experts:
            raise ValueError("route-loop top_k must be in [1, num_experts]")
        if not top_k <= task_shortlist <= num_experts:
            raise ValueError(
                "route-loop task shortlist must be between top_k and num_experts"
            )
        if routing_mode not in {"learned", "fixed", "cyclic"}:
            raise ValueError(
                "route-loop routing_mode must be learned, fixed, or cyclic"
            )
        if forced_experts and (
            len(forced_experts) != top_k
            or len(set(forced_experts)) != top_k
            or min(forced_experts) < 0
            or max(forced_experts) >= num_experts
        ):
            raise ValueError(
                "route-loop forced_experts must contain top_k distinct valid indices"
            )

        self.shared = SwiGLU(hidden_size=hidden_size, expansion=expansion)
        self.experts = nn.ModuleList(
            [RouteLoopExpert(hidden_size, expert_rank) for _ in range(num_experts)]
        )
        self.local_router = CastedLinear(hidden_size, num_experts, bias=True)
        self.global_router = CastedLinear(
            2 * hidden_size, num_experts, bias=True
        )
        clock_hidden = max(16, hidden_size // 8)
        self.clock_router = nn.Sequential(
            CastedLinear(4, clock_hidden, bias=True),
            nn.GELU(),
            CastedLinear(clock_hidden, num_experts, bias=True),
        )
        self.iter_modulation = (
            nn.Sequential(
                CastedLinear(hidden_size + 4, clock_hidden, bias=True),
                nn.GELU(),
                CastedLinear(clock_hidden, 2 * hidden_size, bias=True),
            )
            if iter_norm
            else None
        )
        # A uniform router and identity iteration modulation make conversion
        # deterministic while expert up-projections preserve the dense output.
        with torch.no_grad():
            for projection in (
                self.local_router,
                self.global_router,
                self.clock_router[-1],
            ):
                projection.weight.zero_()
                projection.bias.zero_()
            if self.iter_modulation is not None:
                self.iter_modulation[-1].weight.zero_()
                self.iter_modulation[-1].bias.zero_()

        self.grid_tokens = grid_tokens
        self.prefix_tokens = prefix_tokens
        self.num_experts = num_experts
        self.top_k = top_k
        self.task_shortlist = task_shortlist
        self.layer_index = layer_index
        self.routing_mode = routing_mode
        self.norm_eps = norm_eps
        self.forced_experts = forced_experts

    def _clock_features(
        self,
        context: RouteLoopContext,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        outer = context.outer_timestep.to(torch.float32).reshape(-1)
        # Timesteps are normalized by the caller; clamp also protects manual
        # diagnostic overrides.
        outer = outer.clamp(0, 1)
        mask = context.mask_fraction.to(torch.float32).reshape(-1).clamp(0, 1)
        inner = torch.full_like(
            outer,
            float(context.inner_step) / max(context.inner_steps, 1),
        )
        mode = torch.full_like(outer, float(context.mode))
        return torch.stack((outer, mask, inner, mode), dim=-1).to(dtype)

    def _deterministic_indices(
        self,
        batch_size: int,
        cell_count: int,
        context: RouteLoopContext,
        device: torch.device,
    ) -> torch.Tensor:
        if self.forced_experts:
            base = torch.tensor(
                self.forced_experts, device=device, dtype=torch.long
            )
        else:
            start = 0
            if self.routing_mode == "cyclic":
                start = (
                    context.route_call + self.layer_index
                ) % self.num_experts
            base = torch.remainder(
                torch.arange(self.top_k, device=device) + start,
                self.num_experts,
            )
        return base.view(1, 1, -1).expand(batch_size, cell_count, -1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        route_loop_context: RouteLoopContext | None = None,
    ) -> torch.Tensor:
        if route_loop_context is None:
            raise ValueError("route-loop FFN requires a RouteLoopContext")
        expected_tokens = self.prefix_tokens + self.grid_tokens
        if hidden_states.shape[1] != expected_tokens:
            raise ValueError(
                f"route-loop FFN expected {expected_tokens} tokens, "
                f"got {hidden_states.shape[1]}"
            )

        context = route_loop_context
        clock = self._clock_features(context, dtype=hidden_states.dtype)
        routed_input = hidden_states
        if self.iter_modulation is not None:
            normalized = rms_norm(hidden_states, self.norm_eps)
            token_clock = clock.unsqueeze(1).expand(
                -1, hidden_states.shape[1], -1
            )
            scale, shift = self.iter_modulation(
                torch.cat((normalized, token_clock), dim=-1)
            ).chunk(2, dim=-1)
            routed_input = hidden_states + scale * normalized + shift

        shared_output = self.shared(routed_input)
        cells = routed_input[:, self.prefix_tokens :]
        global_state = cells.mean(dim=1)
        task_vector = context.task_vector.to(cells.dtype)
        if task_vector.shape != global_state.shape:
            raise ValueError(
                "route-loop task vector must have shape [batch, hidden_size]"
            )
        global_logits = (
            self.global_router(torch.cat((global_state, task_vector), dim=-1))
            + self.clock_router(clock)
        ).to(torch.float32)
        local_logits = (
            self.local_router(cells).to(torch.float32)
            + global_logits.unsqueeze(1)
        )

        if self.routing_mode == "learned" and not self.forced_experts:
            shortlist = global_logits.topk(
                self.task_shortlist, dim=-1, sorted=False
            ).indices
            allowed = torch.zeros_like(global_logits, dtype=torch.bool)
            allowed.scatter_(1, shortlist, True)
            selection_logits = local_logits.masked_fill(
                ~allowed.unsqueeze(1), -torch.inf
            )
            selected_logits, expert_indices = selection_logits.topk(
                self.top_k, dim=-1, sorted=False
            )
            expert_weights = torch.softmax(selected_logits, dim=-1).to(
                cells.dtype
            )
        elif self.routing_mode == "fixed" and not self.forced_experts:
            # Task-only scores give every cell and every inner/outer loop of a
            # puzzle the same learned coalition.  This is the M1 control for
            # conditional capacity without dynamic rerouting.
            fixed_logits = self.global_router(
                torch.cat((task_vector, task_vector), dim=-1)
            ).to(torch.float32)
            selected_logits, fixed_indices = fixed_logits.topk(
                self.top_k, dim=-1, sorted=False
            )
            expert_indices = fixed_indices.unsqueeze(1).expand(
                -1, cells.shape[1], -1
            )
            expert_weights = torch.softmax(
                selected_logits, dim=-1
            ).to(cells.dtype).unsqueeze(1).expand(
                -1, cells.shape[1], -1
            )
        else:
            expert_indices = self._deterministic_indices(
                cells.shape[0], cells.shape[1], context, cells.device
            )
            selected_logits = local_logits.gather(2, expert_indices)
            expert_weights = torch.full_like(
                selected_logits,
                1.0 / self.top_k,
                dtype=cells.dtype,
            )

        expert_update = torch.zeros_like(cells)
        for expert_index, expert in enumerate(self.experts):
            membership = expert_indices == expert_index
            if not membership.any():
                continue
            flat_membership = membership.reshape(-1, self.top_k)
            active_cells = flat_membership.any(dim=-1)
            flat_cells = cells.reshape(-1, cells.shape[-1])
            selected_cells = flat_cells[active_cells]
            selected_membership = flat_membership[active_cells]
            selected_weights = (
                expert_weights.reshape(-1, self.top_k)[active_cells]
                * selected_membership.to(expert_weights.dtype)
            ).sum(dim=-1)
            delta = expert(selected_cells) * selected_weights.unsqueeze(-1)
            flat_update = expert_update.reshape(-1, expert_update.shape[-1])
            flat_update[active_cells] = flat_update[active_cells] + delta

        full_update = torch.zeros_like(hidden_states)
        full_update[:, self.prefix_tokens :] = expert_update

        probabilities = torch.softmax(local_logits, dim=-1)
        mean_probability = probabilities.mean(dim=(0, 1))
        balance_loss = self.num_experts * torch.square(
            mean_probability - (1.0 / self.num_experts)
        ).sum()
        z_loss = torch.square(torch.logsumexp(local_logits, dim=-1)).mean()
        entropy = -(
            probabilities * probabilities.clamp_min(1e-9).log()
        ).sum(dim=-1).mean()
        selected_load = torch.bincount(
            expert_indices.detach().reshape(-1),
            minlength=self.num_experts,
        ).to(torch.float32)
        selected_load = selected_load / selected_load.sum().clamp_min(1)
        context.collector.append(
            {
                "balance_loss": balance_loss,
                "z_loss": z_loss,
                "entropy": entropy.detach(),
                "load": selected_load,
                "outer_timestep": context.outer_timestep.detach().mean(),
                "inner_step": torch.tensor(
                    context.inner_step,
                    device=hidden_states.device,
                    dtype=torch.float32,
                ),
                "mode": torch.tensor(
                    context.mode,
                    device=hidden_states.device,
                    dtype=torch.float32,
                ),
            }
        )
        return shared_output + full_update
