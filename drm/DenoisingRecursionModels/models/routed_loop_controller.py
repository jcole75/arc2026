"""Loop-heavy routed residual controllers for recurrent DRM states.

The controller is placed after the ordinary recurrent transformer block.  All
operator output projections are zero initialized, so attaching any controller
to a dense checkpoint preserves its logits exactly before continuation
training.  Three execution modes share one policy/value interface:

``option_critic``
    Select a temporally sticky, structurally asymmetric latent operator.
``adaptive_depth``
    Route through operators while learning CONTINUE/HALT/REOPEN decisions.
``branching``
    Materialize all option successors, compare the sibling set, and commit one.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from models.active_token_workspace import ActiveTokenWorkspace
from models.aligned_factorized_workspace import AlignedFactorizedWorkspace
from models.layers import CastedLinear, rms_norm
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class RoutedLoopControllerContext:
    """Task and two-clock context for one recurrent-block invocation."""

    task_vector: torch.Tensor
    outer_timestep: torch.Tensor
    mask_fraction: torch.Tensor
    inner_step: int
    inner_steps: int
    mode: int
    route_call: int
    total_route_calls: int
    policy_uniforms: torch.Tensor | None = None
    # Optional zero-start precision-weighted prediction-error summary.  It is
    # additive so existing policy/value/ClockFiLM tensor shapes stay checkpoint
    # compatible.
    predictive_error_context: torch.Tensor | None = None


class _ZeroOutputOperator(nn.Module):
    """Base class for role operators with an exactly zero initial residual."""

    def __init__(self, hidden_size: int, rank: int) -> None:
        super().__init__()
        self.up = CastedLinear(rank, hidden_size, bias=False)
        with torch.no_grad():
            self.up.weight.zero_()

    def _project(self, features: torch.Tensor) -> torch.Tensor:
        return self.up(F.silu(features))


class PointwiseOperator(_ZeroOutputOperator):
    """Cell-local channel transform (PERCEIVE/LOCALIZE role)."""

    def __init__(self, hidden_size: int, rank: int) -> None:
        super().__init__(hidden_size, rank)
        self.down = CastedLinear(hidden_size, rank, bias=False)

    def forward(
        self,
        cells: torch.Tensor,
        task_vector: torch.Tensor,
    ) -> torch.Tensor:
        del task_vector
        return self._project(self.down(cells))


class SpatialOperator(_ZeroOutputOperator):
    """Depthwise spatial transform (TRANSFORM/CONSTRUCT role)."""

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        grid_side: int,
    ) -> None:
        super().__init__(hidden_size, rank)
        self.down = CastedLinear(hidden_size, rank, bias=False)
        self.grid_side = grid_side
        kernel = torch.zeros(rank, 1, 3, 3)
        with torch.no_grad():
            kernel[:, 0, 1, 1] = 1.0
            kernel[:, 0, 0, 1] = 0.125
            kernel[:, 0, 2, 1] = 0.125
            kernel[:, 0, 1, 0] = 0.125
            kernel[:, 0, 1, 2] = 0.125
        self.kernel = nn.Parameter(kernel)

    def forward(
        self,
        cells: torch.Tensor,
        task_vector: torch.Tensor,
    ) -> torch.Tensor:
        del task_vector
        batch_size, cell_count, _ = cells.shape
        if cell_count != self.grid_side * self.grid_side:
            raise ValueError("spatial routed operator received a non-square grid")
        features = self.down(cells)
        image = features.transpose(1, 2).reshape(
            batch_size,
            features.shape[-1],
            self.grid_side,
            self.grid_side,
        )
        mixed = F.conv2d(
            image,
            self.kernel.to(image.dtype),
            padding=1,
            groups=features.shape[-1],
        )
        return self._project(
            mixed.flatten(2).transpose(1, 2)
        )


class AxialRelationOperator(_ZeroOutputOperator):
    """Row/column/global relational transform (RELATE role)."""

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        grid_side: int,
    ) -> None:
        super().__init__(hidden_size, rank)
        self.down = CastedLinear(hidden_size, rank, bias=False)
        self.mix = CastedLinear(4 * rank, rank, bias=True)
        self.grid_side = grid_side

    def forward(
        self,
        cells: torch.Tensor,
        task_vector: torch.Tensor,
    ) -> torch.Tensor:
        del task_vector
        batch_size, cell_count, _ = cells.shape
        if cell_count != self.grid_side * self.grid_side:
            raise ValueError("axial routed operator received a non-square grid")
        features = self.down(cells).reshape(
            batch_size,
            self.grid_side,
            self.grid_side,
            -1,
        )
        row = features.mean(dim=2, keepdim=True).expand_as(features)
        column = features.mean(dim=1, keepdim=True).expand_as(features)
        global_state = features.mean(
            dim=(1, 2), keepdim=True
        ).expand_as(features)
        mixed = self.mix(
            torch.cat((features, row, column, global_state), dim=-1)
        )
        return self._project(mixed.reshape(batch_size, cell_count, -1))


class VerifierOperator(_ZeroOutputOperator):
    """Compare cells with task and grid summaries (VERIFY/REPAIR role)."""

    def __init__(self, hidden_size: int, rank: int) -> None:
        super().__init__(hidden_size, rank)
        self.down = CastedLinear(3 * hidden_size, rank, bias=True)

    def forward(
        self,
        cells: torch.Tensor,
        task_vector: torch.Tensor,
    ) -> torch.Tensor:
        global_state = cells.mean(dim=1, keepdim=True).expand_as(cells)
        task = task_vector.unsqueeze(1).expand_as(cells)
        return self._project(
            self.down(torch.cat((cells, global_state, task), dim=-1))
        )


class StructuredOperatorBank(nn.Module):
    """A heterogeneous operator bank whose roles repeat after four options."""

    def __init__(
        self,
        *,
        hidden_size: int,
        rank: int,
        grid_side: int,
        num_options: int,
    ) -> None:
        super().__init__()
        roles: list[nn.Module] = []
        for option_index in range(num_options):
            role = option_index % 4
            if role == 0:
                roles.append(PointwiseOperator(hidden_size, rank))
            elif role == 1:
                roles.append(
                    AxialRelationOperator(hidden_size, rank, grid_side)
                )
            elif role == 2:
                roles.append(SpatialOperator(hidden_size, rank, grid_side))
            else:
                roles.append(VerifierOperator(hidden_size, rank))
        self.operators = nn.ModuleList(roles)

    def forward(
        self,
        cells: torch.Tensor,
        task_vector: torch.Tensor,
    ) -> torch.Tensor:
        """Return every option residual as ``[batch, options, cells, hidden]``."""
        return torch.stack(
            [
                operator(cells, task_vector)
                for operator in self.operators
            ],
            dim=1,
        )


class RoutedLoopController(nn.Module):
    """Post-block latent controller with options, pondering, or branch search."""

    MODES = frozenset(("option_critic", "adaptive_depth", "branching"))

    def __init__(  # noqa: PLR0913
        self,
        *,
        hidden_size: int,
        grid_tokens: int,
        prefix_tokens: int,
        mode: str,
        num_options: int = 4,
        rank: int = 128,
        microsteps: int = 2,
        option_dwell: int = 2,
        temperature: float = 1.0,
        budget_target: float = 0.67,
        balance_weight: float = 0.01,
        z_weight: float = 0.001,
        budget_weight: float = 0.01,
        clock_film: bool = False,
        active_tokens: int = 0,
        active_token_rank: int = 64,
        active_token_temperature: float = 1.0,
        active_token_balance_weight: float = 0.01,
        active_token_forced_opcode: int = -1,
        active_token_oracle_write_token: int = -1,
        active_token_oracle_write_call: int = -1,
        active_token_oracle_write_microstep: int = -1,
        active_token_workspace_kind: str = "coupled",
        active_token_pretrained_checkpoint: str = "",
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(
                f"routed loop controller mode must be one of {sorted(self.MODES)}"
            )
        if num_options < 2:
            raise ValueError("routed loop controller needs at least two options")
        if rank <= 0 or microsteps <= 0 or option_dwell <= 0:
            raise ValueError("rank, microsteps, and option_dwell must be positive")
        if temperature <= 0:
            raise ValueError("controller temperature must be positive")
        if not 0 < budget_target <= 1:
            raise ValueError("controller budget_target must be in (0, 1]")
        if min(balance_weight, z_weight, budget_weight) < 0:
            raise ValueError("controller auxiliary weights must be nonnegative")
        if active_tokens < 0:
            raise ValueError("active_tokens must be nonnegative")
        if active_tokens > 0 and active_token_rank <= 0:
            raise ValueError("active_token_rank must be positive")
        if active_token_temperature <= 0:
            raise ValueError("active_token_temperature must be positive")
        if active_token_balance_weight < 0:
            raise ValueError("active_token_balance_weight must be nonnegative")
        if active_token_workspace_kind not in {"coupled", "factorized_aligned"}:
            raise ValueError("unknown active-token workspace kind")
        if active_token_workspace_kind == "factorized_aligned" and not active_token_pretrained_checkpoint:
            raise ValueError("factorized aligned workspace requires a checkpoint")
        if not -1 <= active_token_forced_opcode < len(
            ActiveTokenWorkspace.OPCODES
        ):
            raise ValueError("active_token_forced_opcode is out of range")
        if active_tokens == 0 and active_token_forced_opcode != -1:
            raise ValueError("a forced opcode requires active tokens")
        oracle_fields = (
            active_token_oracle_write_token,
            active_token_oracle_write_call,
            active_token_oracle_write_microstep,
        )
        oracle_enabled = any(value >= 0 for value in oracle_fields)
        if oracle_enabled and not all(value >= 0 for value in oracle_fields):
            raise ValueError(
                "active-token oracle requires token, call, and microstep"
            )
        if oracle_enabled and active_tokens == 0:
            raise ValueError("active-token oracle requires active tokens")
        if oracle_enabled and active_token_forced_opcode != -1:
            raise ValueError(
                "active-token oracle cannot be combined with a forced opcode"
            )
        if active_token_oracle_write_token >= active_tokens and oracle_enabled:
            raise ValueError("active-token oracle token is out of range")
        if active_token_oracle_write_microstep >= microsteps and oracle_enabled:
            raise ValueError("active-token oracle microstep is out of range")
        grid_side = math.isqrt(grid_tokens)
        if grid_side * grid_side != grid_tokens:
            raise ValueError("routed loop controller requires a square grid")

        self.mode = mode
        self.num_options = num_options
        self.grid_tokens = grid_tokens
        self.prefix_tokens = prefix_tokens
        self.microsteps = microsteps
        self.option_dwell = option_dwell
        self.temperature = temperature
        self.budget_target = budget_target
        self.balance_weight = balance_weight
        self.z_weight = z_weight
        self.budget_weight = budget_weight
        self.clock_film_enabled = clock_film
        self.active_tokens = active_tokens
        self.active_token_balance_weight = active_token_balance_weight
        self.active_token_forced_opcode = active_token_forced_opcode
        self.active_token_oracle_write_token = (
            active_token_oracle_write_token
        )
        self.active_token_oracle_write_call = active_token_oracle_write_call
        self.active_token_oracle_write_microstep = (
            active_token_oracle_write_microstep
        )
        self.norm_eps = norm_eps
        self.hidden_size = hidden_size

        self.operator_bank = StructuredOperatorBank(
            hidden_size=hidden_size,
            rank=rank,
            grid_side=grid_side,
            num_options=num_options,
        )
        if active_tokens > 0:
            if active_token_workspace_kind == "factorized_aligned":
                self.active_token_workspace = AlignedFactorizedWorkspace(
                    hidden_size=hidden_size,
                    grid_tokens=grid_tokens,
                    num_tokens=active_tokens,
                    rank=active_token_rank,
                    pretrained_checkpoint=active_token_pretrained_checkpoint,
                    temperature=active_token_temperature,
                    norm_eps=norm_eps,
                )
            else:
                self.active_token_workspace = ActiveTokenWorkspace(
                    hidden_size=hidden_size,
                    grid_tokens=grid_tokens,
                    num_tokens=active_tokens,
                    rank=active_token_rank,
                    temperature=active_token_temperature,
                    norm_eps=norm_eps,
                )
        policy_hidden = max(32, hidden_size // 2)
        policy_input = 3 * hidden_size + 9
        self.option_embeddings = nn.Parameter(
            torch.zeros(num_options, hidden_size)
        )
        self.policy = nn.Sequential(
            CastedLinear(policy_input, policy_hidden, bias=True),
            nn.GELU(),
            CastedLinear(policy_hidden, num_options, bias=True),
        )
        self.depth_policy = nn.Sequential(
            CastedLinear(policy_input, policy_hidden, bias=True),
            nn.GELU(),
            CastedLinear(policy_hidden, 3, bias=True),
        )
        self.value = nn.Sequential(
            CastedLinear(policy_input, policy_hidden, bias=True),
            nn.GELU(),
            CastedLinear(policy_hidden, 1, bias=True),
        )
        self.branch_compare = nn.Sequential(
            CastedLinear(3 * hidden_size, policy_hidden, bias=True),
            nn.GELU(),
            CastedLinear(policy_hidden, 1, bias=True),
        )
        if clock_film:
            film_hidden = 64
            self.clock_film = nn.Sequential(
                CastedLinear(hidden_size + 9, film_hidden, bias=True),
                nn.GELU(),
                CastedLinear(film_hidden, 2 * hidden_size, bias=True),
            )
        with torch.no_grad():
            self.policy[-1].weight.zero_()
            self.policy[-1].bias.zero_()  # type: ignore[union-attr]
            self.depth_policy[-1].weight.zero_()
            # Deep-start: CONTINUE wins before the controller has evidence.
            self.depth_policy[-1].bias.copy_(  # type: ignore[union-attr]
                torch.tensor((2.0, -2.0, -2.0))
            )
            self.value[-1].weight.zero_()
            self.value[-1].bias.zero_()  # type: ignore[union-attr]
            self.branch_compare[-1].weight.zero_()
            self.branch_compare[-1].bias.zero_()  # type: ignore[union-attr]
            if clock_film:
                self.clock_film[-1].weight.zero_()
                self.clock_film[-1].bias.zero_()  # type: ignore[union-attr]

    def _clock(
        self,
        context: RoutedLoopControllerContext,
        *,
        dtype: torch.dtype,
        microstep: int,
        active: torch.Tensor,
        latent_change: torch.Tensor,
    ) -> torch.Tensor:
        outer = context.outer_timestep.to(torch.float32).reshape(-1).clamp(0, 1)
        mask = context.mask_fraction.to(torch.float32).reshape(-1).clamp(0, 1)
        inner = torch.full_like(
            outer,
            float(context.inner_step) / max(context.inner_steps, 1),
        )
        mode = torch.full_like(outer, float(context.mode))
        route_call = torch.full_like(
            outer,
            float(context.route_call)
            / max(context.total_route_calls - 1, 1),
        )
        write_phase = torch.full_like(
            outer,
            float(context.inner_step >= context.inner_steps),
        )
        controller_step = torch.full_like(
            outer,
            float(microstep) / max(self.microsteps - 1, 1),
        )
        return torch.stack(
            (
                outer,
                mask,
                inner,
                mode,
                route_call,
                write_phase,
                controller_step,
                active.to(torch.float32),
                latent_change.to(torch.float32).clamp(0, 10),
            ),
            dim=-1,
        ).to(dtype)

    def _features(
        self,
        state: torch.Tensor,
        context: RoutedLoopControllerContext,
        previous_option: torch.Tensor,
        *,
        microstep: int,
        active: torch.Tensor,
        latent_change: torch.Tensor,
    ) -> torch.Tensor:
        cells = state[:, self.prefix_tokens :]
        pooled = rms_norm(cells, self.norm_eps).mean(dim=1)
        if context.predictive_error_context is not None:
            error_context = context.predictive_error_context.to(pooled.dtype)
            if error_context.shape != pooled.shape:
                raise ValueError(
                    "predictive error context must have shape "
                    "[batch, hidden_size]"
                )
            pooled = pooled + error_context
        task = context.task_vector.to(pooled.dtype)
        if task.shape != pooled.shape:
            raise ValueError(
                "controller task vector must have shape [batch, hidden_size]"
            )
        clock = self._clock(
            context,
            dtype=pooled.dtype,
            microstep=microstep,
            active=active,
            latent_change=latent_change,
        )
        return torch.cat((pooled, task, previous_option, clock), dim=-1)

    def _hard_choice(
        self,
        logits: torch.Tensor,
        *,
        forced_route: int | None,
        phase: int,
        uniform: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if forced_route is not None:
            if not 0 <= forced_route < self.num_options:
                raise ValueError("forced controller route is outside option bank")
            indices = torch.full(
                (logits.shape[0],),
                forced_route,
                device=logits.device,
                dtype=torch.long,
            )
            return F.one_hot(indices, self.num_options).to(logits.dtype)
        probabilities = torch.softmax(logits / self.temperature, dim=-1)
        if self.training:
            if uniform is not None:
                return self._categorical_choice(
                    probabilities,
                    uniform=uniform,
                    straight_through=False,
                )
            # Exact-capacity expert-choice routing prevents the uniform
            # zero-initialized policy from starving every option except index
            # zero. Routes greedily claim their highest-scoring unassigned
            # examples, and priority rotates across recurrent calls.
            batch_size = logits.shape[0]
            route_order = [
                (phase + offset) % self.num_options
                for offset in range(self.num_options)
            ]
            base, remainder = divmod(batch_size, self.num_options)
            assignments = torch.full(
                (batch_size,),
                -1,
                device=logits.device,
                dtype=torch.long,
            )
            unassigned = torch.ones(
                batch_size,
                device=logits.device,
                dtype=torch.bool,
            )
            for priority, route_index in enumerate(route_order[:-1]):
                capacity = base + int(priority < remainder)
                if capacity == 0:
                    continue
                scores = logits[:, route_index].masked_fill(
                    ~unassigned, -torch.inf
                )
                selected = torch.topk(
                    scores,
                    k=capacity,
                    sorted=False,
                ).indices
                assignments[selected] = route_index
                unassigned[selected] = False
            assignments[unassigned] = route_order[-1]
            hard = F.one_hot(
                assignments,
                self.num_options,
            ).to(probabilities.dtype)
            # Straight-through hard routing is deterministic.  This keeps
            # recovery and DRM remasking RNG independent of the controller.
            return hard + probabilities - probabilities.detach()
        hard = F.one_hot(
            probabilities.argmax(dim=-1),
            self.num_options,
        ).to(probabilities.dtype)
        return hard

    @staticmethod
    def _categorical_choice(
        probabilities: torch.Tensor,
        *,
        uniform: torch.Tensor | None,
        straight_through: bool,
    ) -> torch.Tensor:
        """Choose a categorical action without consuming the global RNG."""
        if uniform is None:
            indices = probabilities.argmax(dim=-1)
        else:
            if uniform.shape != probabilities.shape[:1]:
                raise ValueError(
                    "controller policy uniform must have shape [batch]"
                )
            threshold = uniform.to(probabilities.dtype).clamp(
                min=0,
                max=1 - torch.finfo(probabilities.dtype).eps,
            )
            indices = (
                threshold.unsqueeze(1)
                > probabilities.cumsum(dim=-1)
            ).sum(dim=-1).clamp_max(probabilities.shape[-1] - 1)
        hard = F.one_hot(
            indices,
            probabilities.shape[-1],
        ).to(probabilities.dtype)
        if straight_through:
            return hard + probabilities - probabilities.detach()
        return hard

    def _option_update(
        self,
        state: torch.Tensor,
        task_vector: torch.Tensor,
        route: torch.Tensor,
        execution_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply only the selected heterogeneous operator to each example.

        The selected route is a hard straight-through one-hot.  Grouping by
        its detached index avoids materializing a ``[B, O, T, D]`` tensor for
        OptionLoop and PonderRoute.  Multiplying by the selected straight-
        through gate retains a local router gradient without evaluating every
        counterfactual operator.  RouteTree deliberately evaluates every
        sibling operator because comparing counterfactual successors is its
        defining operation, but it scores compact detached summaries instead
        of retaining a duplicate ``[B, O, T, D]`` successor tensor.
        """
        cells = state[:, self.prefix_tokens :]
        task_vector = task_vector.to(cells.dtype)
        selected = route.detach().argmax(dim=-1)
        update = torch.zeros_like(cells)
        eligible = torch.ones_like(selected, dtype=torch.bool)
        if execution_mask is not None:
            eligible = execution_mask.detach() > 0.5
        for option_index, operator in enumerate(self.operator_bank.operators):
            indices = torch.nonzero(
                eligible & (selected == option_index),
                as_tuple=False,
            ).flatten()
            if indices.numel() == 0:
                continue
            option_update = operator(
                cells.index_select(0, indices),
                task_vector.index_select(0, indices),
            )
            update = update.index_copy(0, indices, option_update)

        selected_gate = route.gather(
            1,
            selected.unsqueeze(1),
        ).to(update.dtype)
        update = update * selected_gate.unsqueeze(-1)
        full_update = torch.zeros_like(state)
        full_update[:, self.prefix_tokens :] = update
        return state + full_update, update

    def _apply_clock_film(
        self,
        state: torch.Tensor,
        features: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        """Apply zero-start loop-clock modulation to routed grid state."""
        if not self.clock_film_enabled:
            return state
        film_input = torch.cat(
            (
                features[:, : self.hidden_size],
                features[:, -9:],
            ),
            dim=-1,
        )
        scale, shift = self.clock_film(film_input).chunk(2, dim=-1)
        gate = active.to(scale.dtype).unsqueeze(1)
        scale = torch.tanh(scale) * gate
        shift = shift * gate
        cells = state[:, self.prefix_tokens :]
        cells = (
            cells * (1.0 + scale.to(cells.dtype).unsqueeze(1))
            + shift.to(cells.dtype).unsqueeze(1)
        )
        return torch.cat(
            (state[:, : self.prefix_tokens], cells),
            dim=1,
        )

    def forward(  # noqa: PLR0912, PLR0915
        self,
        hidden_states: torch.Tensor,
        *,
        context: RoutedLoopControllerContext,
        forced_route: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        expected_tokens = self.prefix_tokens + self.grid_tokens
        if hidden_states.ndim != 3 or hidden_states.shape[1] != expected_tokens:
            raise ValueError(
                f"controller expected [batch, {expected_tokens}, hidden]"
            )
        batch_size = hidden_states.shape[0]
        policy_uniforms = context.policy_uniforms
        if policy_uniforms is not None:
            expected_uniform_shape = (
                batch_size,
                self.microsteps,
                2,
            )
            if policy_uniforms.shape != expected_uniform_shape:
                raise ValueError(
                    "controller policy uniforms must have shape "
                    f"{expected_uniform_shape}"
                )
        state = hidden_states
        previous_option = torch.zeros(
            batch_size,
            hidden_states.shape[-1],
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        active = torch.ones(
            batch_size,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        depth = torch.zeros_like(active)
        expected_active = torch.ones_like(active, dtype=torch.float32)
        expected_depth = torch.zeros_like(expected_active)
        latent_change = torch.zeros_like(active)

        route_probabilities: list[torch.Tensor] = []
        route_logits: list[torch.Tensor] = []
        selected_routes: list[torch.Tensor] = []
        argmax_routes: list[torch.Tensor] = []
        route_margins: list[torch.Tensor] = []
        route_execution_masks: list[torch.Tensor] = []
        route_regularizer_masks: list[torch.Tensor] = []
        policy_log_probs: list[torch.Tensor] = []
        policy_entropies: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        depth_probabilities: list[torch.Tensor] = []
        depth_actions: list[torch.Tensor] = []
        option_termination_distributions: list[torch.Tensor] = []
        termination_probabilities: list[torch.Tensor] = []
        termination_actions: list[torch.Tensor] = []
        sticky_route: torch.Tensor | None = None
        active_token_state: torch.Tensor | None = None
        active_token_diagnostics: list[dict[str, torch.Tensor]] = []
        if hasattr(self, "active_token_workspace"):
            active_token_state = self.active_token_workspace.initialize(
                state[:, self.prefix_tokens :],
                context.task_vector.to(state.dtype),
            )

        for microstep in range(self.microsteps):
            previous_cells = state[
                :, self.prefix_tokens :
            ].detach()
            option_uniform = (
                policy_uniforms[:, microstep, 0]
                if policy_uniforms is not None
                else None
            )
            action_uniform = (
                policy_uniforms[:, microstep, 1]
                if policy_uniforms is not None
                else None
            )
            features = self._features(
                state,
                context,
                previous_option,
                microstep=microstep,
                active=active,
                latent_change=latent_change,
            )
            logits = self.policy(features).to(torch.float32)
            effective_logits = logits
            probabilities = torch.softmax(
                effective_logits / self.temperature,
                dim=-1,
            )
            phase = context.route_call * self.microsteps + microstep
            route = self._hard_choice(
                logits,
                forced_route=forced_route,
                phase=phase,
                uniform=option_uniform,
            )

            termination_log_prob = logits.new_zeros(batch_size)
            termination_probability = logits.new_zeros(batch_size)
            termination_entropy = logits.new_zeros(batch_size)
            option_decision_mask = logits.new_ones(batch_size)
            termination_decision_mask = logits.new_zeros(batch_size)
            route_execution_mask = logits.new_ones(batch_size)
            route_regularizer_mask = logits.new_ones(batch_size)
            if self.mode == "option_critic":
                if sticky_route is None:
                    sticky_route = route
                elif microstep < self.option_dwell:
                    route = sticky_route
                    option_decision_mask.zero_()
                else:
                    termination_logits = self.depth_policy(features)[
                        :, :2
                    ].to(torch.float32)
                    termination_probs = torch.softmax(
                        termination_logits, dim=-1
                    )
                    termination_choice = self._categorical_choice(
                        termination_probs,
                        uniform=(
                            action_uniform if self.training else None
                        ),
                        straight_through=(
                            self.training and action_uniform is None
                        ),
                    )
                    route = (
                        termination_choice[:, :1] * sticky_route
                        + termination_choice[:, 1:] * route
                    )
                    sticky_route = route
                    termination_index = termination_choice.detach().argmax(
                        dim=-1
                    )
                    termination_log_prob = torch.log_softmax(
                        termination_logits, dim=-1
                    ).gather(
                        1, termination_index.unsqueeze(1)
                    ).squeeze(1)
                    option_termination_distributions.append(
                        termination_probs
                    )
                    termination_actions.append(termination_choice)
                    termination_probability = termination_probs[:, 1]
                    termination_decision_mask.fill_(1)
                    option_decision_mask = termination_choice[
                        :, 1
                    ].detach()
                    termination_entropy = -(
                        termination_probs
                        * termination_probs.clamp_min(1e-9).log()
                    ).sum(dim=-1)

            selected = route.detach().argmax(dim=-1)
            selected_log_prob = torch.log_softmax(
                effective_logits / self.temperature,
                dim=-1,
            ).gather(1, selected.unsqueeze(1)).squeeze(1)
            route_entropy = -(
                probabilities * probabilities.clamp_min(1e-9).log()
            ).sum(dim=-1)
            entropy = (
                option_decision_mask * route_entropy
                + termination_decision_mask * termination_entropy
            )

            if self.mode == "branching":
                cells = state[:, self.prefix_tokens :]
                task_vector = context.task_vector.to(cells.dtype)
                sampled_policy = self.training and policy_uniforms is not None
                if sampled_policy:
                    # Sampled RL needs every sibling only to form detached
                    # critic summaries.  Avoid retaining four operator
                    # backward graphs, then recompute just the committed
                    # operator below.
                    with torch.no_grad():
                        option_updates = [
                            operator(cells, task_vector)
                            for operator in self.operator_bank.operators
                        ]
                else:
                    option_updates = [
                        operator(cells, task_vector)
                        for operator in self.operator_bank.operators
                    ]
                # The sibling critic needs compact successor summaries, not
                # gradients through a second full copy of every candidate.
                # Detaching here avoids retaining four float32-normalization
                # graphs and the duplicate [B, O, T, D] candidate stack.
                summaries = torch.stack(
                    [
                        rms_norm(
                            (cells + update).detach(),
                            self.norm_eps,
                        ).mean(dim=1)
                        for update in option_updates
                    ],
                    dim=1,
                )
                sibling_mean = summaries.mean(dim=1, keepdim=True).expand_as(
                    summaries
                )
                task = context.task_vector.to(summaries.dtype)
                task = task.unsqueeze(1).expand_as(summaries)
                branch_scores = self.branch_compare(
                    torch.cat((summaries, sibling_mean, task), dim=-1)
                ).squeeze(-1).to(torch.float32)
                branch_logits = logits + branch_scores
                effective_logits = branch_logits
                probabilities = torch.softmax(
                    effective_logits / self.temperature,
                    dim=-1,
                )
                route = self._hard_choice(
                    branch_logits,
                    forced_route=forced_route,
                    phase=phase,
                    uniform=option_uniform,
                )
                selected = route.detach().argmax(dim=-1)
                selected_log_prob = torch.log_softmax(
                    effective_logits / self.temperature,
                    dim=-1,
                ).gather(1, selected.unsqueeze(1)).squeeze(1)
                route_entropy = -(
                    probabilities * probabilities.clamp_min(1e-9).log()
                ).sum(dim=-1)
                entropy = route_entropy
                if sampled_policy:
                    state, _ = self._option_update(
                        state,
                        context.task_vector,
                        route,
                    )
                else:
                    chosen_update = sum(
                        route[:, option_index]
                        .to(update.dtype)
                        .view(-1, 1, 1)
                        * update
                        for option_index, update in enumerate(option_updates)
                    )
                    chosen_cells = cells + chosen_update
                    state = torch.cat(
                        (state[:, : self.prefix_tokens], chosen_cells),
                        dim=1,
                    )
                # ``branch_scores`` are action-conditioned sibling Q/logit
                # estimates and therefore must not be used as a REINFORCE
                # baseline.  The value head sees the pre-action state and is
                # independent of the route sampled at this microstep.
                values.append(
                    self.value(features).squeeze(-1).to(torch.float32)
                )
            else:
                if self.mode == "adaptive_depth":
                    depth_logits = self.depth_policy(features).to(torch.float32)
                    depth_probs = torch.softmax(depth_logits, dim=-1)
                    depth_choice = self._categorical_choice(
                        depth_probs,
                        uniform=(
                            action_uniform if self.training else None
                        ),
                        straight_through=(
                            self.training and action_uniform is None
                        ),
                    )
                    depth_index = depth_choice.detach().argmax(dim=-1)
                    termination_log_prob = torch.log_softmax(
                        depth_logits, dim=-1
                    ).gather(
                        1, depth_index.unsqueeze(1)
                    ).squeeze(1)
                    termination_decision_mask.fill_(1)
                    depth_entropy_for_policy = -(
                        depth_probs * depth_probs.clamp_min(1e-9).log()
                    ).sum(dim=-1)
                    if self.training and policy_uniforms is not None:
                        # The sampled hard trajectory is intentionally not
                        # straight-through.  Maintain a differentiable
                        # expected-compute surrogate so the budget penalty
                        # can still train the depth policy.
                        expected_active = (
                            expected_active
                            * (depth_probs[:, 0] + depth_probs[:, 2])
                            + (1.0 - expected_active) * depth_probs[:, 2]
                        ).clamp(0, 1)
                        expected_depth = expected_depth + expected_active
                    continue_gate = depth_choice[:, 0]
                    halt_gate = depth_choice[:, 1]
                    reopen_gate = depth_choice[:, 2]
                    active = (
                        active * (continue_gate + reopen_gate)
                        + (1.0 - active) * reopen_gate
                    ).clamp(0, 1)
                    proposed_state, _ = self._option_update(
                        state,
                        context.task_vector,
                        route,
                        # Retain the counterfactual update during supervised
                        # straight-through training so HALT receives a quality
                        # gradient. Evaluation executes only active/reopened
                        # examples and realizes the learned depth saving.
                        execution_mask=None if self.training else active,
                    )
                    applied = active.to(state.dtype).view(-1, 1, 1)
                    state = state + applied * (proposed_state - state)
                    depth_probabilities.append(depth_probs)
                    depth_actions.append(depth_choice)
                    termination_probability = depth_probs[:, 1]
                    # Explicitly reference halt_gate so all three policy
                    # actions remain visible in the graph and diagnostics.
                    active = active * (1.0 - 0.0 * halt_gate)
                    option_decision_mask = active.detach()
                    # A HALT (or an inactive CONTINUE) computes a route
                    # proposal, but does not execute it.  Do not let those
                    # proposals masquerade as utilization or dominate the
                    # route-balancing objectives.  OptionLoop deliberately
                    # leaves this mask at one: a sticky option still executes
                    # during dwell, and its proposal-level z/balance
                    # regularization is part of the supervised formulation.
                    route_execution_mask = option_decision_mask
                    route_regularizer_mask = option_decision_mask
                    entropy = (
                        option_decision_mask * route_entropy
                        + depth_entropy_for_policy
                    )
                else:
                    proposed_state, _ = self._option_update(
                        state,
                        context.task_vector,
                        route,
                    )
                    state = proposed_state
                values.append(self.value(features).squeeze(-1).to(torch.float32))

            state = self._apply_clock_film(state, features, active)
            if hasattr(self, "active_token_workspace"):
                if active_token_state is None:
                    raise RuntimeError("active-token controller lost its state")
                oracle_enabled = self.active_token_oracle_write_token >= 0
                oracle_site = (
                    oracle_enabled
                    and context.route_call
                    == self.active_token_oracle_write_call
                    and microstep
                    == self.active_token_oracle_write_microstep
                )
                active_token_state, active_residual, active_output = (
                    self.active_token_workspace.step(
                        state[:, self.prefix_tokens :],
                        active_token_state,
                        context.task_vector.to(state.dtype),
                        microstep=microstep,
                        active=active,
                        forced_opcode=(
                            self.active_token_workspace.HALT_OPCODE
                            if oracle_enabled
                            else None
                            if self.active_token_forced_opcode < 0
                            else self.active_token_forced_opcode
                        ),
                        forced_write_token=(
                            self.active_token_oracle_write_token
                            if oracle_site
                            else None
                        ),
                    )
                )
                state = torch.cat(
                    (
                        state[:, : self.prefix_tokens],
                        state[:, self.prefix_tokens :] + active_residual,
                    ),
                    dim=1,
                )
                active_token_diagnostics.append(active_output)
            depth = depth + active.to(depth.dtype)
            route_probabilities.append(probabilities)
            route_logits.append(effective_logits)
            selected_routes.append(selected)
            argmax_routes.append(probabilities.detach().argmax(dim=-1))
            top_probabilities = torch.topk(
                probabilities,
                k=2,
                dim=-1,
            ).values
            route_margins.append(
                top_probabilities[:, 0] - top_probabilities[:, 1]
            )
            route_execution_masks.append(route_execution_mask)
            route_regularizer_masks.append(route_regularizer_mask)
            policy_log_probs.append(
                option_decision_mask * selected_log_prob
                + termination_decision_mask * termination_log_prob
            )
            policy_entropies.append(entropy)
            termination_probabilities.append(termination_probability)
            proposed_option = (
                route.to(self.option_embeddings.dtype)
                @ self.option_embeddings
            ).to(hidden_states.dtype)
            if self.mode == "adaptive_depth":
                option_gate = active.to(hidden_states.dtype).unsqueeze(1)
                previous_option = (
                    option_gate * proposed_option
                    + (1.0 - option_gate) * previous_option
                )
            else:
                previous_option = proposed_option
            latent_change = (
                state[:, self.prefix_tokens :].detach().to(torch.float32)
                - previous_cells.to(torch.float32)
            ).square().mean(dim=(1, 2)).sqrt()

        stacked_probabilities = torch.stack(route_probabilities, dim=1)
        stacked_regularizer_mask = torch.stack(
            route_regularizer_masks,
            dim=1,
        ).to(torch.float32)
        regularizer_count = stacked_regularizer_mask.sum()
        logits_z = torch.logsumexp(
            torch.stack(route_logits, dim=1),
            dim=-1,
        )
        if self.mode == "adaptive_depth":
            mean_probability = (
                stacked_probabilities
                * stacked_regularizer_mask.unsqueeze(-1)
            ).sum(dim=(0, 1)) / regularizer_count.clamp_min(1)
            has_regularized_route = (regularizer_count > 0).to(
                mean_probability.dtype
            )
            balance_loss = self.num_options * torch.square(
                mean_probability - (1.0 / self.num_options)
            ).sum() * has_regularized_route
            z_loss = (
                logits_z.square() * stacked_regularizer_mask
            ).sum() / regularizer_count.clamp_min(1)
        else:
            # Preserve the original supervised OptionLoop/RouteTree
            # objectives exactly.  Their operators execute on every
            # microstep, including sticky OptionLoop dwell.
            mean_probability = stacked_probabilities.mean(dim=(0, 1))
            balance_loss = self.num_options * torch.square(
                mean_probability - (1.0 / self.num_options)
            ).sum()
            z_loss = logits_z.square().mean()
        if (
            self.mode == "adaptive_depth"
            and self.training
            and policy_uniforms is not None
        ):
            mean_depth_fraction = expected_depth.mean() / self.microsteps
        else:
            mean_depth_fraction = depth.mean() / self.microsteps
        budget_loss = torch.square(
            mean_depth_fraction - self.budget_target
        )
        aux_loss = (
            self.balance_weight * balance_loss
            + self.z_weight * z_loss
            + (
                self.budget_weight * budget_loss
                if self.mode == "adaptive_depth"
                else 0.0
            )
        )
        if active_token_diagnostics:
            active_token_balance_loss = torch.stack(
                [item["balance_loss"] for item in active_token_diagnostics]
            ).mean()
            aux_loss = (
                aux_loss
                + self.active_token_balance_weight
                * active_token_balance_loss
            )
        else:
            active_token_balance_loss = hidden_states.new_zeros(
                (),
                dtype=torch.float32,
            )

        route_indices = torch.stack(selected_routes, dim=1)
        stacked_execution_mask = torch.stack(
            route_execution_masks,
            dim=1,
        ).to(torch.float32)
        stacked_policy_log_probs = torch.stack(policy_log_probs, dim=1)
        stacked_values = torch.stack(values, dim=1)
        stacked_termination = torch.stack(
            termination_probabilities,
            dim=1,
        )
        load = torch.bincount(
            route_indices.detach().reshape(-1),
            weights=stacked_execution_mask.detach().reshape(-1),
            minlength=self.num_options,
        ).to(torch.float32)
        load = load / load.sum().clamp_min(1)
        argmax_load = torch.bincount(
            torch.stack(argmax_routes, dim=1).reshape(-1),
            weights=stacked_regularizer_mask.detach().reshape(-1),
            minlength=self.num_options,
        ).to(torch.float32)
        argmax_load = argmax_load / argmax_load.sum().clamp_min(1)
        stacked_route_margins = torch.stack(route_margins, dim=1)
        if self.mode == "adaptive_depth":
            route_margin = (
                stacked_route_margins * stacked_regularizer_mask
            ).sum() / regularizer_count.clamp_min(1)
        else:
            route_margin = stacked_route_margins.mean()
        diagnostics = {
            "aux_loss": aux_loss,
            "balance_loss": balance_loss.detach(),
            "z_loss": z_loss.detach(),
            "budget_loss": budget_loss.detach(),
            "entropy": torch.stack(policy_entropies, dim=1).mean().detach(),
            "policy_entropy": torch.stack(
                policy_entropies, dim=1
            ).sum(dim=1),
            "policy_entropy_term": torch.stack(
                policy_entropies, dim=1
            ),
            "load": load,
            "route_loads": load,
            "argmax_load": argmax_load,
            "route_margin": route_margin.detach(),
            "route_probabilities": stacked_probabilities,
            "route_execution_mask": stacked_execution_mask,
            "route_regularizer_mask": stacked_regularizer_mask,
            "mean_depth": depth.mean().detach(),
            "depths": depth.detach(),
            "termination": stacked_termination.detach(),
            "policy_log_prob": stacked_policy_log_probs.sum(dim=1),
            "policy_term": stacked_policy_log_probs,
            "value": stacked_values.mean(dim=1),
            "value_term": stacked_values,
            "budget_term": budget_loss,
            "route_indices": route_indices,
            "active_token_balance_loss": active_token_balance_loss.detach(),
        }
        if active_token_diagnostics:
            diagnostics.update(
                {
                    "active_token_opcode_entropy": torch.stack(
                        [
                            item["opcode_entropy"]
                            for item in active_token_diagnostics
                        ]
                    ).mean(),
                    "active_token_pointer_entropy": torch.stack(
                        [
                            item["pointer_entropy"]
                            for item in active_token_diagnostics
                        ]
                    ).mean(),
                    "active_token_write_rate": torch.stack(
                        [item["write_rate"] for item in active_token_diagnostics]
                    ).mean(),
                    "active_token_halt_rate": torch.stack(
                        [item["halt_rate"] for item in active_token_diagnostics]
                    ).mean(),
                    "active_token_oracle_write_rate": torch.stack(
                        [
                            item["oracle_write_rate"]
                            for item in active_token_diagnostics
                        ]
                    ).mean(),
                    "active_token_update_rms": torch.stack(
                        [
                            item["token_update_rms"]
                            for item in active_token_diagnostics
                        ]
                    ).mean(),
                    "active_token_residual_rms": torch.stack(
                        [item["residual_rms"] for item in active_token_diagnostics]
                    ).mean(),
                    "active_token_opcode_load": torch.stack(
                        [item["opcode_load"] for item in active_token_diagnostics]
                    ).mean(dim=0),
                }
            )
        else:
            zero = hidden_states.new_zeros((), dtype=torch.float32)
            diagnostics.update(
                {
                    "active_token_opcode_entropy": zero,
                    "active_token_pointer_entropy": zero,
                    "active_token_write_rate": zero,
                    "active_token_halt_rate": zero,
                    "active_token_oracle_write_rate": zero,
                    "active_token_update_rms": zero,
                    "active_token_residual_rms": zero,
                    "active_token_opcode_load": hidden_states.new_zeros(
                        len(ActiveTokenWorkspace.OPCODES),
                        dtype=torch.float32,
                    ),
                }
            )
        if depth_probabilities:
            action_probabilities = torch.stack(depth_probabilities, dim=1)
            actions = torch.stack(depth_actions, dim=1)
            diagnostics.update(
                {
                    "continue_rate": actions[..., 0].detach().mean(),
                    "halt_rate": actions[..., 1].detach().mean(),
                    "reopen_rate": actions[..., 2].detach().mean(),
                    "depth_entropy": -(
                        action_probabilities
                        * action_probabilities.clamp_min(1e-9).log()
                    ).sum(dim=-1).mean().detach(),
                }
            )
        else:
            zero = hidden_states.new_zeros((), dtype=torch.float32)
            diagnostics.update(
                {
                    "continue_rate": zero,
                    "halt_rate": zero,
                    "reopen_rate": zero,
                    "depth_entropy": zero,
                }
            )
        if option_termination_distributions:
            option_termination_probabilities = torch.stack(
                option_termination_distributions, dim=1
            )
            option_termination_actions = torch.stack(
                termination_actions, dim=1
            )
            diagnostics.update(
                {
                    "option_termination_rate": (
                        option_termination_actions[..., 1].detach().mean()
                    ),
                    "option_termination_entropy": -(
                        option_termination_probabilities
                        * option_termination_probabilities
                        .clamp_min(1e-9)
                        .log()
                    ).sum(dim=-1).mean().detach(),
                }
            )
        else:
            zero = hidden_states.new_zeros((), dtype=torch.float32)
            diagnostics.update(
                {
                    "option_termination_rate": zero,
                    "option_termination_entropy": zero,
                }
            )
        return state, diagnostics
