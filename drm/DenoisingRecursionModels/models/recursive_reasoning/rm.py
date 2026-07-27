from typing import Tuple, List, Dict
from dataclasses import dataclass
from itertools import combinations
import math
import torch
import torch.nn.functional as F
from torch import nn
from pydantic import BaseModel
from models.common import trunc_normal_init_
from models.layers import (
    rms_norm,
    SwiGLU,
    SpatialConvSwiGLU,
    Attention,
    RotaryEmbedding,
    CosSin,
    CastedEmbedding,
    CastedLinear,
)
from models.sparse_embedding import CastedSparseEmbedding
from models.route_loop import RouteLoopContext, SparseRoutedSwiGLU
from models.grid_features.basic_structure_auxiliary import (
    TargetIndependentBasicStructure,
)
from models.grid_features.change_map_auxiliary import TargetIndependentChangeMap
from diffusion.schedulers import DiscreteScheduler

IGNORE_LABEL_ID = -100

@dataclass
class RecurrentState:
    """Per-step recurrence state (decode_latent is decoded; scratchpad_latent is not)."""
    decode_latent: torch.Tensor
    scratchpad_latent: torch.Tensor
    # Normalized outer denoising clock and current masked-cell fraction.  These
    # are carried explicitly so RouteLoop routing sees the real DRM timestep
    # during both training and iterative evaluation.
    outer_timestep: torch.Tensor | None = None
    mask_fraction: torch.Tensor | None = None


@dataclass
class ACTLoopState:
    """ACT wrapper state (tracks halting + active batch data)."""
    recurrent_state: RecurrentState

    step_count: torch.Tensor
    is_halted: torch.Tensor

    active_batch: Dict[str, torch.Tensor]
    task_prefix: torch.Tensor | None


class RecursiveReasoningConfig(BaseModel):
    batch_size: int
    seq_len: int
    puzzle_emb_ndim: int = 0
    num_puzzle_identifiers: int
    vocab_size: int
    mask_token_id: int

    H_cycles: int
    L_cycles: int
    H_layers: int
    L_layers: int

    hidden_size: int
    expansion: float
    num_heads: int
    pos_encodings: str

    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    halt_max_steps: int
    halt_exploration_prob: float
    # Keep training the correctness/confidence head while optionally preventing
    # its auxiliary BCE from steering the shared recurrent representation.
    halt_loss_backprop_to_backbone: bool = True

    forward_dtype: str = "bfloat16"
    mlp_t: bool = False
    puzzle_emb_len: int = 16
    no_ACT_continue: bool = True
    diffusion_num_training_steps: int = 1000
    diffusion_num_inference_steps: int = 20
    diffusion_schedule: str = 'linear'
    diffusion_noise_type: str = 'uniform'
    diffusion_inference_confidence_masking: bool = False

    state_perturbation: bool = False
    # DRM-style: reinitialize recurrence state from diffusion/inference every step.
    discrete_diffusion_init: bool = False
    noise_scaling: str = 'latents'
    support_context: bool = False
    support_encoder_channels: int = 64
    # The historical ARC objective ignores padded canvas cells and gives EOS
    # the same weight as colors. These knobs allow checkpoint-compatible
    # continuation experiments that explicitly stabilize output boundaries.
    eos_loss_weight: float = 1.0
    pad_loss_weight: float = 0.0
    support_diffmap: bool = False
    support_pooling: str = "mean"
    change_map_aux: bool = False
    change_map_aux_channels: int = 64
    change_map_aux_blocks: int = 2
    basic_structure_aux: bool = False
    basic_structure_aux_channels: int = 64
    basic_structure_aux_blocks: int = 2
    spatial_mlp: bool = False
    spatial_mlp_kernel_size: int = 3
    support_prefix_memory: bool = False
    recurrent_conditioning: bool = False
    # Share the semantic token basis between clean inputs, noisy target
    # inputs, and optionally the vocabulary output projection.
    token_weight_sharing: str = "none"
    # Routed Recurrent Layer Model (R²LM). A value greater than zero replaces
    # the ordinary layer stack with one always-active anchor followed by one
    # or more routed experts. ``single`` preserves the original one-selected
    # expert behavior. ``leave_one_out`` runs every expert except the routed
    # index, producing overlapping dropout folds for inference ensembling.
    routed_num_experts: int = 0
    routed_execution_mode: str = "single"
    routed_training_strategy: str = "learned"
    routed_route_granularity: str = "example"
    routed_router_bootstrap_steps: int = 2000
    routed_router_exploration_prob: float = 0.05
    # Loss-free load-balancing bias for ``balanced_learned`` routing.  The
    # bias changes hard assignments but is excluded from router gradients.
    # ``capacity_learned`` instead gives every route an exact per-call quota
    # and lets routes claim examples according to their learned scores.
    # ``group_capacity_learned`` balances unique puzzle identifiers so every
    # sampled task's examples stay on one coherent route within a call.
    routed_router_bias_update_rate: float = 0.001
    routed_router_balance_weight: float = 0.01
    routed_router_z_weight: float = 0.001
    routed_router_supervision_weight: float = 1.0
    routed_router_gate_gradient: bool = True
    routed_expert_weight_sharing: bool = False
    routed_adapter_rank: int = 32
    # Evaluation-only multiplier for cooperative route adapters.  Training
    # always uses 1.0 so a post-training sweep can test whether the learned
    # specialist residuals are under- or over-expressed without changing the
    # checkpoint or the shared transformer path.
    routed_adapter_eval_scale: float = 1.0
    # Cooperative R²LM routes one of the unordered expert pairs at every
    # recurrent block call.  The expensive optional transformer is shared;
    # the selected experts contribute lightweight residual adapters.
    routed_step_routing: bool = False
    # ``supervised_window_standardized`` keeps each candidate on a balanced
    # fixed route during warm-up calls whose router logits never receive the
    # tournament loss, then uses standardized learned scores only in the final
    # recurrent gradient window.
    routed_inference_strategy: str = "learned"
    # Deterministic candidate-level allocation for inference.  Repeating a
    # route index gives a stronger expert more candidate views while retaining
    # occasional views from complementary experts.  Batch sizes used for AIRV
    # evaluation should be divisible by the schedule length so allocations do
    # not shift at batch boundaries.
    routed_inference_fixed_schedule: tuple[int, ...] = ()
    routed_inference_soft_temperature: float = 1.0
    routed_intermediate_loss_weight: float = 0.0
    # Nonnegative values force one expert for controlled evaluation/oracle
    # sweeps. The default -1 uses normal random/learned routing.
    routed_forced_expert: int = -1
    # A dense two-layer block can retain the additive route embedding from a
    # compacted fixed-expert R²LM without keeping the router or unused experts.
    recurrent_interlayer_bias: bool = False
    # Mixture of Looped Experts (MoLE-DRM / RouteLoop-DRM).  This is distinct
    # from whole-block R²LM: grid cells route through sparse FFN deltas while
    # attention and the pretrained dense FFN remain shared.
    route_loop_num_experts: int = 0
    route_loop_top_k: int = 2
    route_loop_expert_rank: int = 128
    route_loop_task_shortlist: int = 3
    route_loop_routing_mode: str = "learned"
    route_loop_forced_experts: tuple[int, ...] = ()
    route_loop_iter_norm: bool = True
    route_loop_router_balance_weight: float = 0.01
    route_loop_router_z_weight: float = 0.001

    @property
    def warmup_cycles(self) -> int:
        """Number of warm-up recurrences executed under no_grad."""
        return max(self.H_cycles - 1, 0)

    @property
    def grad_cycles(self) -> int:
        """Number of recurrences executed inside the gradient window."""
        return self.L_cycles

class Layer(nn.Module):
    def __init__(
        self,
        config: RecursiveReasoningConfig,
        *,
        layer_index: int = 0,
    ) -> None:
        super().__init__()

        self.config = config
        if self.config.mlp_t:
            if self.config.puzzle_emb_len == 0:
                self.puzzle_emb_len = -(self.config.puzzle_emb_ndim // -self.config.hidden_size)
            else:
                self.puzzle_emb_len = self.config.puzzle_emb_len
            self.mlp_t = SwiGLU(
                hidden_size=self.config.seq_len + self.puzzle_emb_len,
                expansion=config.expansion,
            )
        else:
            self.self_attn = Attention(
                hidden_size=config.hidden_size,
                head_dim=config.hidden_size // config.num_heads,
                num_heads=config.num_heads,
                num_key_value_heads=config.num_heads,
                causal=False
            )
        if config.route_loop_num_experts > 0:
            if config.spatial_mlp:
                raise ValueError(
                    "route-loop FFN and spatial_mlp cannot be enabled together"
                )
            self.mlp = SparseRoutedSwiGLU(
                hidden_size=config.hidden_size,
                expansion=config.expansion,
                grid_tokens=config.seq_len,
                prefix_tokens=config.puzzle_emb_len,
                num_experts=config.route_loop_num_experts,
                top_k=config.route_loop_top_k,
                expert_rank=config.route_loop_expert_rank,
                task_shortlist=config.route_loop_task_shortlist,
                layer_index=layer_index,
                routing_mode=config.route_loop_routing_mode,
                iter_norm=config.route_loop_iter_norm,
                norm_eps=config.rms_norm_eps,
                forced_experts=config.route_loop_forced_experts,
            )
        elif config.spatial_mlp:
            self.mlp = SpatialConvSwiGLU(
                hidden_size=config.hidden_size,
                expansion=config.expansion,
                grid_tokens=config.seq_len,
                prefix_tokens=config.puzzle_emb_len,
                kernel_size=config.spatial_mlp_kernel_size,
            )
        else:
            self.mlp = SwiGLU(
                hidden_size=config.hidden_size,
                expansion=config.expansion,
            )
        self.norm_eps = config.rms_norm_eps

    def forward(
        self,
        cos_sin: CosSin,
        hidden_states: torch.Tensor,
        route_loop_context: RouteLoopContext | None = None,
    ) -> torch.Tensor:
        if self.config.mlp_t:
            hidden_states = hidden_states.transpose(1, 2)
            out = self.mlp_t(hidden_states)
            hidden_states = rms_norm(hidden_states + out, variance_epsilon=self.norm_eps)
            hidden_states = hidden_states.transpose(1, 2)
        else:
            hidden_states = rms_norm(
                hidden_states + self.self_attn(cos_sin=cos_sin, hidden_states=hidden_states),
                variance_epsilon=self.norm_eps,
            )
        if isinstance(self.mlp, SparseRoutedSwiGLU):
            out = self.mlp(
                hidden_states,
                route_loop_context=route_loop_context,
            )
        else:
            out = self.mlp(hidden_states)
        hidden_states = rms_norm(hidden_states + out, variance_epsilon=self.norm_eps)
        return hidden_states

class RecurrentBlock(nn.Module):
    """Stack of layers that is applied repeatedly during recurrence."""
    def __init__(
        self,
        layers: List[Layer],
        *,
        hidden_size: int,
        interlayer_bias: bool = False,
    ):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)
        self.interlayer_bias = (
            nn.Parameter(torch.zeros(len(layers) - 1, hidden_size))
            if interlayer_bias and len(layers) > 1
            else None
        )

    def forward(
        self, hidden_states: torch.Tensor, input_injection: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        hidden_states = hidden_states + input_injection
        for layer_index, layer in enumerate(self.layers):
            if self.interlayer_bias is not None and layer_index > 0:
                hidden_states = hidden_states + self.interlayer_bias[
                    layer_index - 1
                ].to(hidden_states.dtype).view(1, 1, -1)
            hidden_states = layer(hidden_states=hidden_states, **kwargs)
        return hidden_states


class RoutedLayerAdapter(nn.Module):
    """Zero-initialized route-specific residual around a shared expert."""

    def __init__(self, hidden_size: int, rank: int, norm_eps: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("routed adapter rank must be positive")
        self.down = CastedLinear(hidden_size, rank, bias=False)
        self.up = CastedLinear(rank, hidden_size, bias=False)
        self.norm_eps = norm_eps
        with torch.no_grad():
            self.up.weight.zero_()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        update = self.up(F.silu(self.down(rms_norm(hidden_states, self.norm_eps))))
        return hidden_states + update


class RoutedRecurrentBlock(nn.Module):
    """Run an anchor followed by either one expert or a leave-one-out fold."""

    def __init__(self, config: RecursiveReasoningConfig) -> None:
        super().__init__()
        if config.routed_num_experts < 2:
            raise ValueError("routed_num_experts must be at least two")
        if config.routed_execution_mode == "single":
            if config.L_layers != 2:
                raise ValueError("single-expert R²LM requires L_layers=2")
        elif config.routed_execution_mode == "top2_adapters":
            if config.L_layers != 2:
                raise ValueError("top-two adapter R²LM requires L_layers=2")
            if not config.routed_expert_weight_sharing:
                raise ValueError(
                    "top-two adapter R²LM requires routed_expert_weight_sharing=true"
                )
        elif config.routed_execution_mode == "leave_one_out":
            if config.L_layers != config.routed_num_experts:
                raise ValueError(
                    "leave-one-out R²LM requires L_layers=routed_num_experts "
                    "(one anchor plus every expert except one)"
                )
        else:
            raise ValueError(
                "routed_execution_mode must be 'single', 'top2_adapters', "
                "or 'leave_one_out'"
            )
        self.num_experts = config.routed_num_experts
        self.execution_mode = config.routed_execution_mode
        self.anchor = Layer(config)
        self.expert_weight_sharing = config.routed_expert_weight_sharing
        self.adapter_eval_scale = config.routed_adapter_eval_scale
        expert_count = 1 if self.expert_weight_sharing else self.num_experts
        self.experts = nn.ModuleList([Layer(config) for _ in range(expert_count)])
        self.route_embeddings = nn.Parameter(
            torch.zeros(self.num_experts, config.hidden_size)
        )
        self.adapters = nn.ModuleList(
            [
                RoutedLayerAdapter(
                    config.hidden_size,
                    config.routed_adapter_rank,
                    config.rms_norm_eps,
                )
                for _ in range(self.num_experts)
            ]
            if self.expert_weight_sharing
            else []
        )
        if self.execution_mode == "top2_adapters":
            pair_routes = list(combinations(range(self.num_experts), 2))
            self.route_pairs = tuple(pair_routes)
            self.register_buffer(
                "route_expert_pairs",
                torch.tensor(pair_routes, dtype=torch.long),
                persistent=True,
            )
            # A selected adapter can learn to abstain.  The adapter projection
            # itself is zero initialized, so this gate does not perturb the
            # shared two-layer computation at initialization.
            self.adapter_gate_logits = nn.Parameter(
                torch.full((self.num_experts,), -1.5)
            )

    @property
    def num_routes(self) -> int:
        if self.execution_mode == "top2_adapters":
            return int(self.route_expert_pairs.shape[0])
        return self.num_experts

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_injection: torch.Tensor,
        *,
        route_indices: torch.Tensor,
        route_gains: torch.Tensor | None = None,
        route_weights: torch.Tensor | None = None,
        route_partitions: tuple[torch.Tensor, ...] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if route_indices.shape != (hidden_states.shape[0],):
            raise ValueError("route_indices must have shape [batch]")
        if route_indices.dtype != torch.long:
            raise TypeError("route_indices must use torch.long")
        if route_gains is not None and route_gains.shape != route_indices.shape:
            raise ValueError("route_gains must have shape [batch]")
        if route_weights is not None:
            if self.execution_mode != "top2_adapters":
                raise ValueError("soft route weights require top-two adapters")
            if route_weights.shape != (
                hidden_states.shape[0],
                self.num_routes,
            ):
                raise ValueError("route_weights must have shape [batch, routes]")
            if route_gains is not None:
                raise ValueError("soft route weights cannot use hard route gains")
        if route_weights is None and route_partitions is None:
            route_partitions = tuple(
                torch.nonzero(route_indices == expert_index, as_tuple=False).flatten()
                for expert_index in range(self.num_routes)
            )
        if route_partitions is not None and len(route_partitions) != self.num_routes:
            raise ValueError("route_partitions must contain one index tensor per route")

        anchored = self.anchor(
            hidden_states=hidden_states + input_injection,
            **kwargs,
        )
        if route_weights is not None:
            pair_weights = route_weights.to(anchored.dtype)
            expert_weights = torch.zeros(
                anchored.shape[0],
                self.num_experts,
                device=anchored.device,
                dtype=anchored.dtype,
            )
            for route_index, pair in enumerate(self.route_pairs):
                contribution = 0.5 * pair_weights[:, route_index]
                expert_weights[:, pair[0]] += contribution
                expert_weights[:, pair[1]] += contribution
            route_embedding = expert_weights @ self.route_embeddings.to(
                anchored.dtype
            )
            expert_input = anchored + route_embedding.unsqueeze(1)
            adapter_update = torch.zeros_like(expert_input)
            for expert_index in range(self.num_experts):
                adapted = self.adapters[expert_index](expert_input)
                gate = torch.sigmoid(
                    self.adapter_gate_logits[expert_index]
                ).to(expert_input.dtype)
                adapter_update = adapter_update + (
                    expert_weights[:, expert_index].view(-1, 1, 1)
                    * gate
                    * (adapted - expert_input)
                )
            expert_input = (
                expert_input + self.adapter_eval_scale * adapter_update
            )
            return self.experts[0](hidden_states=expert_input, **kwargs)
        assert route_partitions is not None
        routed = torch.zeros_like(anchored)
        for route_index, batch_indices in enumerate(route_partitions):
            if batch_indices.numel() == 0:
                continue
            expert_input = anchored.index_select(0, batch_indices)
            if self.execution_mode == "single":
                expert_input = expert_input + self.route_embeddings[
                    route_index
                ].to(expert_input.dtype).view(1, 1, -1)
                if self.expert_weight_sharing:
                    expert_input = self.adapters[route_index](expert_input)
                    expert = self.experts[0]
                else:
                    expert = self.experts[route_index]
                expert_output = expert(hidden_states=expert_input, **kwargs)
            elif self.execution_mode == "top2_adapters":
                pair = self.route_pairs[route_index]
                route_embedding = self.route_embeddings[list(pair)].mean(dim=0)
                expert_input = expert_input + route_embedding.to(
                    expert_input.dtype
                ).view(1, 1, -1)
                adapter_update = torch.zeros_like(expert_input)
                for expert_index in pair:
                    adapted = self.adapters[expert_index](expert_input)
                    gate = torch.sigmoid(
                        self.adapter_gate_logits[expert_index]
                    ).to(expert_input.dtype)
                    adapter_update = adapter_update + gate * (
                        adapted - expert_input
                    )
                adapter_scale = 1.0 if self.training else self.adapter_eval_scale
                expert_input = expert_input + 0.5 * adapter_scale * adapter_update
                expert_output = self.experts[0](
                    hidden_states=expert_input,
                    **kwargs,
                )
            else:
                # The routed index is the omitted fold. Do not inject a route
                # embedding: diversity should arise from the actual missing
                # layer rather than an explicit fold identifier.
                expert_output = expert_input
                for expert_index in range(self.num_experts):
                    if expert_index == route_index:
                        continue
                    if self.expert_weight_sharing:
                        expert_output = self.adapters[expert_index](expert_output)
                        expert = self.experts[0]
                    else:
                        expert = self.experts[expert_index]
                    expert_output = expert(hidden_states=expert_output, **kwargs)
            if route_gains is not None:
                gain = route_gains.index_select(0, batch_indices).to(
                    expert_output.dtype
                )
                expert_output = expert_output * gain.view(-1, 1, 1)
            routed = routed.index_copy(0, batch_indices, expert_output)
        return routed


class SupportPrefixMemory(nn.Module):
    """Turn a demonstration-derived task vector into shared memory registers.

    Initialization exactly matches the original prefix: the first slot receives
    the task vector and every remaining slot is zero. Training can learn how
    strongly to inject the task vector into each slot and can learn shared,
    task-independent register seeds. No task identifier is used.
    """

    def __init__(self, hidden_size: int, prefix_tokens: int) -> None:
        super().__init__()
        if prefix_tokens <= 0:
            raise ValueError("support prefix memory requires at least one token")
        self.task_scales = nn.Parameter(torch.zeros(prefix_tokens, 1))
        self.memory_tokens = nn.Parameter(torch.zeros(prefix_tokens, hidden_size))
        with torch.no_grad():
            self.task_scales[0, 0] = 1

    def forward(self, task_vector: torch.Tensor) -> torch.Tensor:
        scales = self.task_scales.to(task_vector.dtype)
        memory = self.memory_tokens.to(task_vector.dtype)
        return task_vector.unsqueeze(1) * scales.unsqueeze(0) + memory.unsqueeze(0)


class RecurrentConditioning(nn.Module):
    """Zero-initialized mode and microstep signals for a tied recurrent block."""

    THINK_MODE = 0
    WRITE_MODE = 1

    def __init__(self, hidden_size: int, scratch_steps: int) -> None:
        super().__init__()
        if scratch_steps <= 0:
            raise ValueError("recurrent conditioning requires scratch_steps > 0")
        # One microstep for each scratch update plus the final write update.
        self.step_embeddings = nn.Parameter(
            torch.zeros(scratch_steps + 1, hidden_size)
        )
        self.mode_embeddings = nn.Parameter(torch.zeros(2, hidden_size))

    def forward(
        self,
        step: int,
        mode: int,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if not 0 <= step < self.step_embeddings.shape[0]:
            raise IndexError(f"invalid recurrent step {step}")
        if mode not in (self.THINK_MODE, self.WRITE_MODE):
            raise IndexError(f"invalid recurrent mode {mode}")
        return (
            self.step_embeddings[step] + self.mode_embeddings[mode]
        ).to(dtype).view(1, 1, -1)


class SupportSetEncoder(nn.Module):
    """Amortize a task prefix from demonstration input/output pairs.

    Each support pair is encoded independently by a small shared 2-D network,
    then aggregated with a masked DeepSets mean.  It never receives the current
    row's output: training batches provide leave-one-out supports, while test
    batches receive only examples from the companion train split.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        channels: int,
        *,
        diffmap: bool = False,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        if pooling not in {"mean", "mean_max", "query_attention"}:
            raise ValueError(
                "support pooling must be one of: mean, mean_max, query_attention"
            )
        self.vocab_size = vocab_size
        self.diffmap = diffmap
        self.pooling = pooling
        token_dim = max(channels // 2, 16)
        self.token_embedding = nn.Embedding(vocab_size, token_dim, padding_idx=0)
        self.transition_dim = max(channels // 4, 8) if diffmap else 0
        self.transition_embedding = (
            nn.Embedding(
                vocab_size * vocab_size,
                self.transition_dim,
                padding_idx=0,
            )
            if diffmap
            else None
        )
        pair_channels = 2 * token_dim + self.transition_dim + int(diffmap)
        self.pair_encoder = nn.Sequential(
            nn.Conv2d(pair_channels, channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, 2 * channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(2 * channels, 2 * channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        pair_vector_dim = 2 * channels
        if pooling == "query_attention":
            self.query_projection = nn.Linear(pair_vector_dim, pair_vector_dim)
            self.key_projection = nn.Linear(pair_vector_dim, pair_vector_dim)
            self.value_projection = nn.Linear(pair_vector_dim, pair_vector_dim)
            self.query_residual_projection = nn.Linear(
                pair_vector_dim, pair_vector_dim
            )
        project_input_dim = (
            2 * pair_vector_dim if pooling == "mean_max" else pair_vector_dim
        )
        self.project = nn.Sequential(
            nn.Linear(project_input_dim, 2 * channels),
            nn.GELU(),
            nn.Linear(2 * channels, hidden_size),
        )
        self.no_support = nn.Parameter(torch.zeros(hidden_size))
        self.output_scale = hidden_size ** -0.5

    def _encode_pair_grid(
        self,
        inputs: torch.Tensor,
        labels: torch.Tensor,
        *,
        include_diffmap: bool,
    ) -> torch.Tensor:
        input_tokens = self.token_embedding(inputs.to(torch.long))
        label_tokens = self.token_embedding(labels.to(torch.long))
        features = [input_tokens, label_tokens]
        if self.transition_embedding is not None:
            if include_diffmap:
                transition_ids = (
                    inputs.to(torch.long) * self.vocab_size + labels.to(torch.long)
                )
                transition = self.transition_embedding(transition_ids)
                changed = (inputs != labels).to(transition.dtype).unsqueeze(-1)
            else:
                transition = torch.zeros(
                    *inputs.shape,
                    self.transition_dim,
                    device=inputs.device,
                    dtype=input_tokens.dtype,
                )
                changed = torch.zeros(
                    *inputs.shape,
                    1,
                    device=inputs.device,
                    dtype=input_tokens.dtype,
                )
            features.extend((transition, changed))
        return torch.cat(features, dim=-1)

    def forward(
        self,
        support_inputs: torch.Tensor,
        support_labels: torch.Tensor,
        support_mask: torch.Tensor,
        query_inputs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, support_count, seq_len = support_inputs.shape
        grid_size = math.isqrt(seq_len)
        if grid_size * grid_size != seq_len:
            raise ValueError(f"support sequence length must be square, got {seq_len}")
        valid_support = support_mask.to(torch.bool)

        pair_grid = self._encode_pair_grid(
            support_inputs,
            support_labels,
            include_diffmap=self.diffmap,
        )
        pair_grid = pair_grid.view(
            batch_size * support_count, grid_size, grid_size, -1
        ).permute(0, 3, 1, 2)
        pair_vectors = self.pair_encoder(pair_grid).flatten(1)
        pair_vectors = pair_vectors.view(batch_size, support_count, -1)

        weights = valid_support.to(pair_vectors.dtype).unsqueeze(-1)
        counts = weights.sum(dim=1).clamp_min(1)
        mean_pooled = (pair_vectors * weights).sum(dim=1) / counts
        if self.pooling == "mean":
            pooled = mean_pooled
        elif self.pooling == "mean_max":
            floor = torch.finfo(pair_vectors.dtype).min
            max_pooled = pair_vectors.masked_fill(
                ~valid_support.unsqueeze(-1), floor
            )
            max_pooled = max_pooled.max(dim=1).values
            max_pooled = torch.where(
                valid_support.any(dim=1, keepdim=True),
                max_pooled,
                torch.zeros_like(max_pooled),
            )
            pooled = torch.cat((mean_pooled, max_pooled), dim=-1)
        else:
            if query_inputs is None:
                raise ValueError("query_attention support pooling requires query_inputs")
            query_labels = torch.zeros_like(query_inputs)
            query_grid = self._encode_pair_grid(
                query_inputs,
                query_labels,
                include_diffmap=False,
            )
            query_grid = query_grid.view(
                batch_size, grid_size, grid_size, -1
            ).permute(0, 3, 1, 2)
            query_vector = self.pair_encoder(query_grid).flatten(1)
            query = F.normalize(
                self.query_projection(query_vector).to(torch.float32), dim=-1
            )
            keys = F.normalize(
                self.key_projection(pair_vectors).to(torch.float32), dim=-1
            )
            scores = 4.0 * (keys * query.unsqueeze(1)).sum(dim=-1)
            scores = scores.masked_fill(~valid_support, -1e4)
            attention = torch.softmax(scores, dim=1)
            attention = attention * valid_support.to(attention.dtype)
            attention = attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-6)
            attended = (
                self.value_projection(pair_vectors) * attention.unsqueeze(-1)
            ).sum(dim=1)
            query_residual = torch.tanh(
                self.query_residual_projection(query_vector)
            )
            pooled = (mean_pooled + attended + 0.25 * query_residual) / math.sqrt(
                2.0625
            )
        task_vector = self.project(pooled) * self.output_scale
        has_support = valid_support.any(dim=1, keepdim=True)
        return torch.where(has_support, task_vector, self.no_support.unsqueeze(0))


class RecursiveReasoningCore(nn.Module):
    """Core recurrence model (embeddings, heads, and recurrent block)."""
    def __init__(self, config: RecursiveReasoningConfig) -> None:
        super().__init__()
        self.config = config
        if (
            self.config.route_loop_num_experts > 0
            and self.config.routed_num_experts > 0
        ):
            raise ValueError(
                "RouteLoop token routing and R²LM block routing are mutually exclusive"
            )
        if self.config.route_loop_num_experts < 0:
            raise ValueError("route_loop_num_experts must be nonnegative")
        if self.config.route_loop_num_experts == 1:
            raise ValueError(
                "route_loop_num_experts must be zero or at least two"
            )
        if self.config.route_loop_router_balance_weight < 0:
            raise ValueError(
                "route_loop_router_balance_weight must be nonnegative"
            )
        if self.config.route_loop_router_z_weight < 0:
            raise ValueError("route_loop_router_z_weight must be nonnegative")
        if self.config.routed_training_strategy not in {
            "random",
            "learned",
            "balanced_learned",
            "capacity_learned",
            "group_capacity_learned",
        }:
            raise ValueError(
                "routed_training_strategy must be 'random', 'learned', "
                "'balanced_learned', 'capacity_learned', or "
                "'group_capacity_learned'"
            )
        if self.config.routed_execution_mode not in {
            "single",
            "top2_adapters",
            "leave_one_out",
        }:
            raise ValueError(
                "routed_execution_mode must be 'single', 'top2_adapters', "
                "or 'leave_one_out'"
            )
        if self.config.routed_route_granularity not in {"batch", "example"}:
            raise ValueError(
                "routed_route_granularity must be 'batch' or 'example'"
            )
        if (
            self.config.routed_training_strategy
            in {"capacity_learned", "group_capacity_learned"}
            and self.config.routed_route_granularity != "example"
        ):
            raise ValueError(
                "capacity routing requires example-level granularity"
            )
        if not 0 <= self.config.routed_router_exploration_prob <= 1:
            raise ValueError(
                "routed_router_exploration_prob must be between zero and one"
            )
        if self.config.routed_router_bootstrap_steps < 0:
            raise ValueError("routed_router_bootstrap_steps must be nonnegative")
        if self.config.routed_router_bias_update_rate < 0:
            raise ValueError("routed_router_bias_update_rate must be nonnegative")
        if self.config.routed_adapter_eval_scale < 0:
            raise ValueError("routed_adapter_eval_scale must be nonnegative")
        if self.config.routed_inference_soft_temperature <= 0:
            raise ValueError(
                "routed_inference_soft_temperature must be positive"
            )
        if self.config.routed_inference_strategy not in {
            "learned",
            "random",
            "capacity_learned",
            "group_capacity_learned",
            "balanced_fixed",
            "scheduled_fixed",
            "centered_learned",
            "standardized_learned",
            "group_learned",
            "group_centered_learned",
            "group_standardized_learned",
            "supervised_window_standardized",
            "supervised_window_sticky_standardized",
            "supervised_window_group_warmup_standardized",
            "supervised_window_soft_standardized",
        }:
            raise ValueError(
                "routed_inference_strategy must be 'learned', 'random', or "
                "a balanced inference ensemble"
            )
        if self.config.routed_intermediate_loss_weight < 0:
            raise ValueError("routed_intermediate_loss_weight must be nonnegative")
        if self.config.routed_forced_expert < -1:
            raise ValueError("routed_forced_expert must be -1 or nonnegative")
        configured_route_count = self.config.routed_num_experts
        if self.config.routed_execution_mode == "top2_adapters":
            configured_route_count = math.comb(
                self.config.routed_num_experts, 2
            )
        if (
            self.config.routed_forced_expert >= configured_route_count
            and configured_route_count > 0
        ):
            raise ValueError("routed_forced_expert is outside the expert bank")
        if self.config.routed_inference_strategy == "scheduled_fixed":
            if not self.config.routed_inference_fixed_schedule:
                raise ValueError(
                    "scheduled_fixed inference requires a nonempty fixed schedule"
                )
            if any(
                route < 0 or route >= configured_route_count
                for route in self.config.routed_inference_fixed_schedule
            ):
                raise ValueError(
                    "routed_inference_fixed_schedule contains an invalid route"
                )
        if (
            self.config.routed_num_experts == 0
            and self.config.routed_forced_expert != -1
        ):
            raise ValueError("routed_forced_expert requires routed layers")
        self.masking_scheduler = DiscreteScheduler(
            num_train_timesteps=self.config.diffusion_num_training_steps,
            num_inference_timesteps=self.config.diffusion_num_inference_steps,
            schedule=config.diffusion_schedule,
            noise_type=config.diffusion_noise_type,
            confidence_masking=self.config.diffusion_inference_confidence_masking
        )

        self.forward_dtype = getattr(torch, self.config.forward_dtype)
        self.embed_scale = math.sqrt(self.config.hidden_size)
        embed_init_std = 1.0 / self.embed_scale

        self.embed_tokens = CastedEmbedding(
            self.config.vocab_size,
            self.config.hidden_size,
            init_std=embed_init_std,
            cast_to=self.forward_dtype,
        )
        self.embed_tokens_labels = CastedEmbedding(
            self.config.vocab_size,
            self.config.hidden_size,
            init_std=embed_init_std,
            cast_to=self.forward_dtype,
        )
        self.lm_head = CastedLinear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.q_head = CastedLinear(self.config.hidden_size, 2, bias=True)
        if self.config.token_weight_sharing not in {
            "none",
            "input_label",
            "input_label_output",
        }:
            raise ValueError(
                "token_weight_sharing must be one of "
                "'none', 'input_label', or 'input_label_output'"
            )
        if self.config.token_weight_sharing != "none":
            self._tie_token_weights(average_existing=False)
            # ``load_state_dict(assign=True)`` replaces Parameter objects and
            # would otherwise break aliases. Re-tie after every checkpoint
            # load; averaging also gives a deterministic conversion from an
            # untied pretrained checkpoint.
            self.register_load_state_dict_post_hook(self._retie_token_weights_after_load)

        if self.config.puzzle_emb_len == 0:
            self.puzzle_emb_len = -(self.config.puzzle_emb_ndim // -self.config.hidden_size)
        else:
            self.puzzle_emb_len = self.config.puzzle_emb_len
        if self.config.support_context:
            if self.config.puzzle_emb_ndim != 0:
                raise ValueError("support_context requires puzzle_emb_ndim=0")
            self.support_encoder = SupportSetEncoder(
                vocab_size=self.config.vocab_size,
                hidden_size=self.config.hidden_size,
                channels=self.config.support_encoder_channels,
                diffmap=self.config.support_diffmap,
                pooling=self.config.support_pooling,
            )
            if self.config.support_prefix_memory:
                self.support_prefix_memory = SupportPrefixMemory(
                    hidden_size=self.config.hidden_size,
                    prefix_tokens=self.puzzle_emb_len,
                )
        if self.config.puzzle_emb_ndim > 0:
            self.puzzle_emb = CastedSparseEmbedding(
                self.config.num_puzzle_identifiers,
                self.config.puzzle_emb_ndim,
                batch_size=self.config.batch_size,
                init_std=0,
                cast_to=self.forward_dtype,
            )
        if self.config.change_map_aux:
            self.change_map_predictor = TargetIndependentChangeMap(
                vocab_size=self.config.vocab_size,
                task_dim=self.config.hidden_size,
                channels=self.config.change_map_aux_channels,
                num_blocks=self.config.change_map_aux_blocks,
            )
        if self.config.basic_structure_aux:
            if self.config.change_map_aux:
                raise ValueError(
                    "basic_structure_aux already includes change-map prediction"
                )
            self.basic_structure_predictor = TargetIndependentBasicStructure(
                vocab_size=self.config.vocab_size,
                task_dim=self.config.hidden_size,
                channels=self.config.basic_structure_aux_channels,
                num_blocks=self.config.basic_structure_aux_blocks,
            )

        if self.config.pos_encodings == "rope":
            self.rotary_emb = RotaryEmbedding(
                dim=self.config.hidden_size // self.config.num_heads,
                max_position_embeddings=self.config.seq_len + self.puzzle_emb_len,
                base=self.config.rope_theta,
            )
        elif self.config.pos_encodings == "learned":
            self.embed_pos = CastedEmbedding(
                self.config.seq_len + self.puzzle_emb_len,
                self.config.hidden_size,
                init_std=embed_init_std,
                cast_to=self.forward_dtype,
            )

        if self.config.routed_num_experts > 0:
            self.recurrent_block = RoutedRecurrentBlock(self.config)
            self.routed_choice_count = self.recurrent_block.num_routes
            router_hidden = max(32, self.config.hidden_size // 4)
            self.layer_router = nn.Sequential(
                CastedLinear(
                    self.config.hidden_size
                    * (3 if self.config.routed_step_routing else 2),
                    router_hidden,
                    bias=True,
                ),
                nn.GELU(),
                CastedLinear(
                    router_hidden,
                    self.routed_choice_count,
                    bias=True,
                ),
            )
            with torch.no_grad():
                self.layer_router[-1].weight.zero_()
                self.layer_router[-1].bias.zero_()  # type: ignore[union-attr]
            self.register_buffer(
                "router_training_calls",
                torch.zeros((), dtype=torch.long),
            )
            self.register_buffer(
                "router_load_bias",
                torch.zeros(self.routed_choice_count, dtype=torch.float32),
            )
            self.register_buffer(
                "router_eval_calls",
                torch.zeros((), dtype=torch.long),
                persistent=False,
            )
            if self.config.routed_step_routing:
                recurrent_calls = self.config.H_cycles * (
                    self.config.L_cycles + 1
                )
                self.router_step_embeddings = nn.Parameter(
                    torch.zeros(recurrent_calls, self.config.hidden_size)
                )
                self.router_mode_embeddings = nn.Parameter(
                    torch.zeros(2, self.config.hidden_size)
                )
        else:
            self.recurrent_block = RecurrentBlock(
                layers=[
                    Layer(self.config, layer_index=layer_index)
                    for layer_index in range(self.config.L_layers)
                ],
                hidden_size=self.config.hidden_size,
                interlayer_bias=self.config.recurrent_interlayer_bias,
            )
        if self.config.recurrent_conditioning:
            self.recurrent_conditioning = RecurrentConditioning(
                hidden_size=self.config.hidden_size,
                scratch_steps=self.config.grad_cycles,
            )

        self.decode_init = nn.Buffer(
            trunc_normal_init_(torch.empty(self.config.hidden_size, dtype=self.forward_dtype), std=1),
            persistent=True,
        )
        self.scratchpad_init = nn.Buffer(
            trunc_normal_init_(torch.empty(self.config.hidden_size, dtype=self.forward_dtype), std=1),
            persistent=True,
        )

        with torch.no_grad():
            self.q_head.weight.zero_()
            self.q_head.bias.fill_(-5)  # type: ignore

    def _token_weights_to_share(self) -> list[nn.Parameter]:
        weights = [
            self.embed_tokens.embedding_weight,
            self.embed_tokens_labels.embedding_weight,
        ]
        if self.config.token_weight_sharing == "input_label_output":
            weights.append(self.lm_head.weight)
        return weights

    def _tie_token_weights(self, *, average_existing: bool) -> None:
        weights = self._token_weights_to_share()
        if average_existing:
            with torch.no_grad():
                shared_value = torch.stack(
                    [weight.detach().to(torch.float32) for weight in weights],
                    dim=0,
                ).mean(dim=0).to(weights[0].dtype)
            shared = nn.Parameter(
                shared_value,
                requires_grad=any(weight.requires_grad for weight in weights),
            )
        else:
            shared = weights[0]
        self.embed_tokens.embedding_weight = shared
        self.embed_tokens_labels.embedding_weight = shared
        if self.config.token_weight_sharing == "input_label_output":
            self.lm_head.weight = shared

    def _retie_token_weights_after_load(
        self,
        _module: nn.Module,
        _incompatible_keys: object,
    ) -> None:
        self._tie_token_weights(average_existing=True)

    def _select_routed_layers(
        self,
        batch: Dict[str, torch.Tensor],
        input_embeddings: torch.Tensor,
        task_prefix: torch.Tensor | None,
        *,
        hidden_states: torch.Tensor | None = None,
        route_step: int | None = None,
        route_mode: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Choose one routed expert or cooperative expert pair per item."""
        if self.config.routed_num_experts <= 0:
            raise RuntimeError("routed layer selection is disabled")
        batch_size = input_embeddings.shape[0]
        route_override = batch.get("routed_layer_indices")
        if (
            not self.training
            and self.config.routed_inference_strategy == "scheduled_fixed"
            and route_override is None
            and self.config.routed_forced_expert < 0
        ):
            # Preserve one route for each candidate through every recurrent
            # call.  This is an inference allocation policy, not a selector,
            # so avoid evaluating the router MLP entirely.
            schedule = torch.as_tensor(
                self.config.routed_inference_fixed_schedule,
                device=input_embeddings.device,
                dtype=torch.long,
            )
            route_indices = schedule.index_select(
                0,
                torch.remainder(
                    torch.arange(batch_size, device=input_embeddings.device),
                    schedule.numel(),
                ),
            )
            router_logits = torch.zeros(
                batch_size,
                self.routed_choice_count,
                device=input_embeddings.device,
                dtype=torch.float32,
            )
            return route_indices, router_logits, None
        if (
            not self.training
            and self.config.routed_inference_strategy
            in {
                "supervised_window_standardized",
                "supervised_window_sticky_standardized",
                "supervised_window_group_warmup_standardized",
                "supervised_window_soft_standardized",
            }
            and route_step is not None
            and route_step
            < (self.config.H_cycles - 1) * (self.config.L_cycles + 1)
            and route_override is None
            and self.config.routed_forced_expert < 0
        ):
            # These warm-up calls never receive tournament supervision.  Their
            # deterministic route does not depend on router logits, so avoid
            # ten unnecessary selector MLP evaluations per forward in the c4
            # proxy while retaining a correctly shaped diagnostic tensor.
            if (
                self.config.routed_inference_strategy
                == "supervised_window_group_warmup_standardized"
            ):
                identifiers = batch["puzzle_identifiers"].reshape(-1)
                if identifiers.shape != (batch_size,):
                    raise ValueError(
                        "puzzle_identifiers must match routed batch size"
                    )
                _groups = batch.get("_routed_inference_group_identifiers")
                inverse_groups = batch.get("_routed_inference_inverse_groups")
                if _groups is None or inverse_groups is None:
                    _groups, inverse_groups = torch.unique(
                        identifiers,
                        sorted=True,
                        return_inverse=True,
                    )
                    batch["_routed_inference_group_identifiers"] = _groups
                    batch["_routed_inference_inverse_groups"] = inverse_groups
                elif inverse_groups.shape != (batch_size,):
                    raise ValueError(
                        "cached inference groups do not match batch size"
                    )
                group_routes = torch.remainder(
                    torch.arange(
                        _groups.shape[0],
                        device=input_embeddings.device,
                    ),
                    self.routed_choice_count,
                )
                route_indices = group_routes.index_select(0, inverse_groups)
            else:
                route_indices = torch.remainder(
                    torch.arange(batch_size, device=input_embeddings.device),
                    self.routed_choice_count,
                )
            router_logits = torch.zeros(
                batch_size,
                self.routed_choice_count,
                device=input_embeddings.device,
                dtype=torch.float32,
            )
            return route_indices, router_logits, None
        query_vector = input_embeddings[:, self.puzzle_emb_len :].mean(dim=1)
        if task_prefix is None:
            task_vector = torch.zeros_like(query_vector)
        else:
            task_vector = task_prefix[:, 0].to(query_vector.dtype)
        router_components = [
            rms_norm(task_vector, variance_epsilon=self.config.rms_norm_eps),
            rms_norm(query_vector, variance_epsilon=self.config.rms_norm_eps),
        ]
        if self.config.routed_step_routing:
            if hidden_states is None or route_step is None or route_mode is None:
                raise ValueError(
                    "step routing requires hidden_states, route_step, and route_mode"
                )
            if not 0 <= route_step < self.router_step_embeddings.shape[0]:
                raise IndexError(f"invalid routed recurrent step {route_step}")
            if route_mode not in (
                RecurrentConditioning.THINK_MODE,
                RecurrentConditioning.WRITE_MODE,
            ):
                raise IndexError(f"invalid routed recurrent mode {route_mode}")
            state_vector = hidden_states[:, self.puzzle_emb_len :].mean(dim=1)
            state_vector = state_vector + self.router_step_embeddings[
                route_step
            ].to(state_vector.dtype)
            state_vector = state_vector + self.router_mode_embeddings[
                route_mode
            ].to(state_vector.dtype)
            router_components.append(
                rms_norm(
                    state_vector,
                    variance_epsilon=self.config.rms_norm_eps,
                )
            )
        router_input = torch.cat(router_components, dim=-1)
        router_logits = self.layer_router(router_input).to(torch.float32)
        if route_override is None and self.config.routed_forced_expert >= 0:
            route_override = torch.as_tensor(
                self.config.routed_forced_expert,
                device=router_logits.device,
            )
        if route_override is not None:
            route_indices = route_override.to(
                device=router_logits.device,
                dtype=torch.long,
            )
            if route_indices.numel() == 1:
                route_indices = route_indices.expand(batch_size)
            elif route_indices.ndim == 2:
                if route_step is None:
                    raise ValueError(
                        "a routed schedule requires step-dependent routing"
                    )
                if route_indices.shape[0] != batch_size:
                    raise ValueError(
                        "routed_layer_indices schedule must have shape [batch, steps]"
                    )
                route_indices = route_indices[:, route_step]
            else:
                route_indices = route_indices.reshape(-1)
            if route_indices.shape != (batch_size,):
                raise ValueError(
                    "routed_layer_indices must be scalar, [batch], or [batch, steps]"
                )
        else:
            selection_logits = router_logits
            if self.config.routed_training_strategy == "balanced_learned":
                selection_logits = selection_logits + self.router_load_bias
            learned_indices = selection_logits.argmax(dim=-1)
            if self.config.routed_route_granularity == "batch":
                learned_indices = selection_logits.mean(dim=0).argmax().expand(
                    batch_size
                )

            if self.training:
                if self.config.routed_route_granularity == "batch":
                    random_indices = torch.randint(
                        self.routed_choice_count,
                        (),
                        device=router_logits.device,
                    ).expand(batch_size)
                else:
                    random_indices = torch.randint(
                        self.routed_choice_count,
                        (batch_size,),
                        device=router_logits.device,
                    )
                if self.config.routed_training_strategy == "random":
                    route_indices = random_indices
                elif self.config.routed_training_strategy in {
                    "capacity_learned",
                    "group_capacity_learned",
                }:
                    bootstrap = (
                        self.router_training_calls
                        < self.config.routed_router_bootstrap_steps
                    )
                    capacity_logits = selection_logits
                    inverse_groups = None
                    if (
                        self.config.routed_training_strategy
                        == "group_capacity_learned"
                    ):
                        inverse_groups = batch.get(
                            "_routed_capacity_inverse_groups"
                        )
                        groups = batch.get("_routed_capacity_groups")
                        if inverse_groups is None or groups is None:
                            identifiers = batch["puzzle_identifiers"].reshape(-1)
                            if identifiers.shape != (batch_size,):
                                raise ValueError(
                                    "puzzle_identifiers must have shape [batch]"
                                )
                            groups, inverse_groups = torch.unique(
                                identifiers,
                                sorted=True,
                                return_inverse=True,
                            )
                            # A recurrent forward invokes the router many
                            # times with the same batch. Cache grouping tensors
                            # to avoid repeating a GPU sort on every call.
                            batch["_routed_capacity_groups"] = groups
                            batch["_routed_capacity_inverse_groups"] = (
                                inverse_groups
                            )
                        elif inverse_groups.shape != (batch_size,):
                            raise ValueError(
                                "cached puzzle groups do not match batch size"
                            )
                        group_count = groups.shape[0]
                        capacity_logits = torch.zeros(
                            group_count,
                            self.routed_choice_count,
                            device=selection_logits.device,
                            dtype=selection_logits.dtype,
                        )
                        capacity_logits.index_add_(
                            0,
                            inverse_groups,
                            selection_logits,
                        )
                        group_sizes = torch.bincount(
                            inverse_groups,
                            minlength=group_count,
                        ).to(selection_logits.dtype)
                        capacity_logits = (
                            capacity_logits / group_sizes.unsqueeze(1)
                        )
                    explore = (
                        torch.rand(
                            capacity_logits.shape[0],
                            device=router_logits.device,
                        )
                        < self.config.routed_router_exploration_prob
                    )
                    random_scores = torch.rand_like(capacity_logits)
                    capacity_scores = torch.where(
                        explore.unsqueeze(-1),
                        random_scores,
                        capacity_logits,
                    )
                    capacity_scores = torch.where(
                        bootstrap,
                        random_scores,
                        capacity_scores,
                    )
                    route_indices = self._capacity_constrained_routes(
                        capacity_scores
                    )
                    if inverse_groups is not None:
                        route_indices = route_indices.index_select(
                            0,
                            inverse_groups,
                        )
                else:
                    bootstrap = (
                        self.router_training_calls
                        < self.config.routed_router_bootstrap_steps
                    )
                    explore = (
                        torch.rand(batch_size, device=router_logits.device)
                        < self.config.routed_router_exploration_prob
                    )
                    explored_indices = torch.where(
                        explore,
                        random_indices,
                        learned_indices,
                    )
                    route_indices = torch.where(
                        bootstrap,
                        random_indices,
                        explored_indices,
                    )
                if self.config.routed_training_strategy == "balanced_learned":
                    with torch.no_grad():
                        route_load = torch.bincount(
                            route_indices,
                            minlength=self.routed_choice_count,
                        ).to(self.router_load_bias.dtype)
                        route_load = route_load / max(batch_size, 1)
                        self.router_load_bias.add_(
                            self.config.routed_router_bias_update_rate
                            * ((1.0 / self.routed_choice_count) - route_load)
                        )
                        # Only relative biases affect routing.  Removing the
                        # mean prevents an unobservable common-mode drift.
                        self.router_load_bias.sub_(self.router_load_bias.mean())
                self.router_training_calls.add_(1)
            elif self.config.routed_inference_strategy == "random":
                if self.config.routed_route_granularity == "batch":
                    route_indices = torch.remainder(
                        self.router_eval_calls,
                        self.routed_choice_count,
                    ).expand(batch_size)
                else:
                    route_indices = torch.remainder(
                        torch.arange(batch_size, device=router_logits.device)
                        + self.router_eval_calls,
                        self.routed_choice_count,
                    )
                self.router_eval_calls.add_(1)
            elif self.config.routed_inference_strategy == "capacity_learned":
                route_indices = self._capacity_constrained_routes(
                    selection_logits,
                    phase=self.router_eval_calls,
                )
                self.router_eval_calls.add_(1)
            elif self.config.routed_inference_strategy in {
                "group_learned",
                "group_capacity_learned",
                "group_centered_learned",
                "group_standardized_learned",
            }:
                group_scores, inverse_groups = self._group_mean_route_scores(
                    batch,
                    selection_logits,
                )
                if (
                    self.config.routed_inference_strategy
                    == "group_capacity_learned"
                ):
                    group_routes = self._capacity_constrained_routes(
                        group_scores,
                        phase=self.router_eval_calls,
                    )
                    self.router_eval_calls.add_(1)
                elif (
                    self.config.routed_inference_strategy
                    == "group_centered_learned"
                ):
                    group_routes = (
                        group_scores
                        - group_scores.mean(dim=0, keepdim=True)
                    ).argmax(dim=-1)
                elif (
                    self.config.routed_inference_strategy
                    == "group_standardized_learned"
                ):
                    group_routes = self._standardized_route_scores(
                        group_scores
                    ).argmax(dim=-1)
                else:
                    group_routes = group_scores.argmax(dim=-1)
                route_indices = group_routes.index_select(0, inverse_groups)
            elif self.config.routed_inference_strategy in {
                "supervised_window_standardized",
                "supervised_window_sticky_standardized",
                "supervised_window_group_warmup_standardized",
                "supervised_window_soft_standardized",
            }:
                if route_step is None:
                    raise ValueError(
                        "supervised-window routing requires step routing"
                    )
                gradient_start = (self.config.H_cycles - 1) * (
                    self.config.L_cycles + 1
                )
                if route_step < gradient_start:
                    # The tournament target mask excludes these warm-up calls.
                    # Give every candidate one stable route instead of trusting
                    # semantically unsupervised router logits.
                    route_indices = torch.remainder(
                        torch.arange(
                            batch_size,
                            device=router_logits.device,
                        ),
                        self.routed_choice_count,
                    )
                else:
                    sticky_routes = batch.get(
                        "_routed_supervised_window_sticky_routes"
                    )
                    if (
                        self.config.routed_inference_strategy
                        == "supervised_window_sticky_standardized"
                        and route_step > gradient_start
                        and sticky_routes is not None
                    ):
                        if sticky_routes.shape != (batch_size,):
                            raise ValueError(
                                "cached supervised-window routes do not match batch size"
                            )
                        route_indices = sticky_routes
                    else:
                        route_indices = self._standardized_route_scores(
                            selection_logits
                        ).argmax(dim=-1)
                        if (
                            self.config.routed_inference_strategy
                            == "supervised_window_sticky_standardized"
                            and route_step == gradient_start
                        ):
                            batch[
                                "_routed_supervised_window_sticky_routes"
                            ] = route_indices
            elif self.config.routed_inference_strategy == "balanced_fixed":
                # Evaluation preserves batch row order through every recurrent
                # call, so this gives each candidate one coherent fixed route
                # while covering the complete route bank in a single pass.
                route_indices = torch.remainder(
                    torch.arange(batch_size, device=router_logits.device),
                    self.routed_choice_count,
                )
            elif self.config.routed_inference_strategy == "centered_learned":
                # Remove route-wide logit priors estimated on this inference
                # batch while preserving conditional example/step variation.
                centered_logits = selection_logits - selection_logits.mean(
                    dim=0, keepdim=True
                )
                route_indices = centered_logits.argmax(dim=-1)
            elif self.config.routed_inference_strategy == "standardized_learned":
                route_indices = self._standardized_route_scores(
                    selection_logits
                ).argmax(dim=-1)
            else:
                route_indices = learned_indices

        # Internally generated routes are bounded by construction.  Only
        # synchronize CUDA to validate user-supplied/forced overrides.
        if route_override is not None and bool(
            ((route_indices < 0) | (route_indices >= self.routed_choice_count))
            .any()
            .item()
        ):
            raise ValueError("routed layer index is outside the expert bank")

        route_probabilities = torch.softmax(router_logits, dim=-1)
        selected_probabilities = route_probabilities.gather(
            1,
            route_indices.unsqueeze(1),
        ).squeeze(1)
        route_gains = None
        if self.training and self.config.routed_router_gate_gradient:
            route_gains = selected_probabilities / selected_probabilities.detach().clamp_min(
                1e-6
            )
        return route_indices, router_logits, route_gains

    @staticmethod
    def _standardized_route_scores(route_scores: torch.Tensor) -> torch.Tensor:
        """Remove route-wide location and scale calibration errors."""
        centered = route_scores - route_scores.mean(dim=0, keepdim=True)
        scale = centered.square().mean(dim=0, keepdim=True).sqrt().clamp_min(1e-6)
        return centered / scale

    @staticmethod
    def _group_mean_route_scores(
        batch: Dict[str, torch.Tensor],
        route_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Average candidate scores per puzzle for task-coherent routing."""
        identifiers = batch["puzzle_identifiers"].reshape(-1)
        if identifiers.shape != (route_scores.shape[0],):
            raise ValueError("puzzle_identifiers must match routed batch size")
        cached_identifiers = batch.get("_routed_inference_group_identifiers")
        inverse_groups = batch.get("_routed_inference_inverse_groups")
        if cached_identifiers is None or inverse_groups is None:
            cached_identifiers, inverse_groups = torch.unique(
                identifiers,
                sorted=True,
                return_inverse=True,
            )
            batch["_routed_inference_group_identifiers"] = cached_identifiers
            batch["_routed_inference_inverse_groups"] = inverse_groups
        elif inverse_groups.shape != identifiers.shape:
            raise ValueError("cached inference groups do not match batch size")
        group_count = cached_identifiers.shape[0]
        group_scores = torch.zeros(
            group_count,
            route_scores.shape[1],
            device=route_scores.device,
            dtype=route_scores.dtype,
        )
        group_scores.index_add_(0, inverse_groups, route_scores)
        group_sizes = torch.bincount(
            inverse_groups,
            minlength=group_count,
        ).to(route_scores.dtype)
        return group_scores / group_sizes.unsqueeze(1), inverse_groups

    def _capacity_constrained_routes(
        self,
        route_scores: torch.Tensor,
        *,
        phase: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Greedily assign exact, rotating per-route batch capacities.

        Earlier routes claim their highest-scoring unassigned examples.  The
        persisted routed-call counter rotates priority, so no route owns the
        favorable first claim across training or after a recovery resume.
        """
        if route_scores.ndim != 2:
            raise ValueError("capacity routing scores must have shape [batch, routes]")
        batch_size, route_count = route_scores.shape
        if route_count != self.routed_choice_count:
            raise ValueError("capacity routing score count does not match routes")
        if batch_size == 0:
            return torch.empty(0, device=route_scores.device, dtype=torch.long)

        if phase is None:
            phase = self.router_training_calls
        route_order = torch.remainder(
            torch.arange(route_count, device=route_scores.device)
            + phase,
            route_count,
        )
        base_capacity, extra_capacity = divmod(batch_size, route_count)
        assignments = torch.full(
            (batch_size,), -1, device=route_scores.device, dtype=torch.long
        )
        unassigned = torch.ones(
            batch_size, device=route_scores.device, dtype=torch.bool
        )
        for priority in range(route_count - 1):
            capacity = base_capacity + int(priority < extra_capacity)
            if capacity == 0:
                continue
            route_index = route_order[priority]
            scores = route_scores.index_select(
                1, route_index.reshape(1)
            ).squeeze(1)
            scores = scores.masked_fill(~unassigned, -torch.inf)
            selected = torch.topk(scores, k=capacity, sorted=False).indices
            assignments[selected] = route_index
            unassigned[selected] = False
        assignments[unassigned] = route_order[-1]
        return assignments

    def encode_task(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor | None:
        if self.config.support_context:
            task_vector = self.support_encoder(
                batch["support_inputs"],
                batch["support_labels"],
                batch["support_mask"],
                query_inputs=batch["inputs"],
            ).to(self.forward_dtype)
        elif self.config.puzzle_emb_ndim > 0:
            task_vector = self.puzzle_emb(batch["puzzle_identifiers"])
            pad_count = self.puzzle_emb_len * self.config.hidden_size - task_vector.shape[-1]
            if pad_count > 0:
                task_vector = F.pad(task_vector, (0, pad_count))
            return task_vector.view(-1, self.puzzle_emb_len, self.config.hidden_size)
        else:
            return None

        if self.puzzle_emb_len <= 0:
            return None
        if self.config.support_prefix_memory:
            return self.support_prefix_memory(task_vector)
        zero_tail = torch.zeros(
            task_vector.shape[0],
            self.puzzle_emb_len - 1,
            self.config.hidden_size,
            device=task_vector.device,
            dtype=task_vector.dtype,
        )
        return torch.cat((task_vector.unsqueeze(1), zero_tail), dim=1)

    def _embed_inputs(self, input: torch.Tensor, task_prefix: torch.Tensor | None):
        embedding = self.embed_tokens(input)
        if task_prefix is not None:
            embedding = torch.cat((task_prefix, embedding), dim=-2)

        if self.config.pos_encodings == "learned":
            embedding = 0.707106781 * (
                embedding + self.embed_pos.embedding_weight.to(self.forward_dtype)
            )
        return self.embed_scale * embedding

    def _embed_labels(self, input: torch.Tensor, task_prefix: torch.Tensor | None):
        embedding = self.embed_tokens_labels(input)
        if task_prefix is not None:
            embedding = torch.cat((task_prefix, embedding), dim=-2)

        if self.config.pos_encodings == "learned":
            embedding = 0.707106781 * (
                embedding + self.embed_pos.embedding_weight.to(self.forward_dtype)
            )
        return self.embed_scale * embedding

    def _time_embedding(self, timesteps, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.

        Args:
            timesteps: (B,) tensor of time indices.
            dim: embedding dimension.

        Returns:
            (B, dim) tensor of positional embeddings.
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half
        ).to(timesteps.device)
        args = timesteps[:, None].float() * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def empty_state(self, batch_size: int):
        return RecurrentState(
            decode_latent=torch.empty(
                batch_size,
                self.config.seq_len + self.puzzle_emb_len,
                self.config.hidden_size,
                dtype=self.forward_dtype,
            ),
            scratchpad_latent=torch.empty(
                batch_size,
                self.config.seq_len + self.puzzle_emb_len,
                self.config.hidden_size,
                dtype=self.forward_dtype,
            ),
        )

    def reset_state(self, reset_flag: torch.Tensor, carry: RecurrentState):
        return RecurrentState(
            decode_latent=torch.where(
                reset_flag.view(-1, 1, 1), self.decode_init, carry.decode_latent
            ),
            scratchpad_latent=torch.where(
                reset_flag.view(-1, 1, 1), self.scratchpad_init, carry.scratchpad_latent
            ),
            outer_timestep=carry.outer_timestep,
            mask_fraction=carry.mask_fraction,
        )

    def diffusion_state(self, batch, task_prefix: torch.Tensor | None):
        batch_size = batch["labels"].shape[0]
        device = batch["labels"].device
        if "routed_decode_latent_override" in batch:
            decode_latent = batch["routed_decode_latent_override"]
            scratchpad_latent = batch["routed_scratchpad_latent_override"]
            expected_shape = (
                batch_size,
                self.config.seq_len + self.puzzle_emb_len,
                self.config.hidden_size,
            )
            if decode_latent.shape != expected_shape:
                raise ValueError(
                    "routed_decode_latent_override has the wrong shape"
                )
            if scratchpad_latent.shape != expected_shape:
                raise ValueError(
                    "routed_scratchpad_latent_override has the wrong shape"
                )
            return RecurrentState(
                decode_latent=decode_latent,
                scratchpad_latent=scratchpad_latent,
                outer_timestep=torch.zeros(
                    batch_size, device=device, dtype=torch.float32
                ),
                mask_fraction=torch.zeros(
                    batch_size, device=device, dtype=torch.float32
                ),
            )
        safe_labels = batch["labels"].clone()

        safe_labels[safe_labels == IGNORE_LABEL_ID] = 0
        noise = self.masking_scheduler.get_noise(safe_labels, device)

        timesteps = torch.randint(
            0, self.masking_scheduler.num_train_timesteps, (batch_size,), device=device
        ).long()
        mask_ratios = self.masking_scheduler.get_mask_ratios(timesteps).unsqueeze(-1)
        mask = noise < mask_ratios

        safe_labels = torch.where(mask, self.config.mask_token_id, safe_labels)

        total_embedding = self._embed_labels(safe_labels, task_prefix)

        return RecurrentState(
            decode_latent=total_embedding,
            scratchpad_latent=(
                self.scratchpad_init
                .to(device)
                .expand(batch_size, total_embedding.shape[1], -1)
                .clone()
            ),
            outer_timestep=(
                timesteps.to(torch.float32)
                / max(self.masking_scheduler.num_train_timesteps - 1, 1)
            ),
            mask_fraction=mask.to(torch.float32).mean(dim=-1),
        )

    def inference_state(self, batch, task_prefix: torch.Tensor | None):
        batch_size = batch["labels"].shape[0]
        device = batch["labels"].device

        masked_tensor = torch.full_like(
            input=batch["labels"],
            fill_value=self.config.mask_token_id,
            dtype=torch.long,
        )

        final_embed = self._embed_labels(masked_tensor, task_prefix)

        return RecurrentState(
            decode_latent=final_embed,
            scratchpad_latent=(
                self.scratchpad_init
                .to(device)
                .expand(batch_size, self.config.seq_len + self.puzzle_emb_len, -1)
                .clone()
            ),
            outer_timestep=torch.ones(
                batch_size, device=device, dtype=torch.float32
            ),
            mask_fraction=torch.ones(
                batch_size, device=device, dtype=torch.float32
            ),
        )

    @torch.no_grad
    def noise_latent(self, latent, scheduler):
        """Add scaled noise to a latent using the provided noise scheduler."""
        batch_size = latent.shape[0]

        if self.config.noise_scaling == 'token_embeds':
            embed_w = self.embed_tokens.embedding_weight
            mean = embed_w.mean(dim=0, keepdim=True)
            std = embed_w.std(dim=0, keepdim=True).clamp_min(1e-6)
        elif self.config.noise_scaling == 'latents':
            mean = latent.mean(dim=(0, 1), keepdim=True)
            std = latent.std(dim=(0, 1), keepdim=True).clamp_min(1e-6)

        eps = torch.randn_like(latent)
        eps.mul_(std).add_(mean)
        timesteps = torch.randint(
            low=0, high=int(scheduler.config.num_train_timesteps * 0.1),
            size=(batch_size,), device=latent.device, dtype=torch.long,
        )

        return scheduler.add_noise(latent, eps, timesteps)

    def forward(
        self,
        carry: RecurrentState,
        batch: Dict[str, torch.Tensor],
        task_prefix: torch.Tensor | None,
        state_noise_scheduler=None,
    ) -> tuple[
        RecurrentState,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        dict[str, torch.Tensor] | None,
    ]:
        seq_info = dict(
            cos_sin=self.rotary_emb() if hasattr(self, "rotary_emb") else None,
        )

        input_embeddings = self._embed_inputs(batch["inputs"], task_prefix)
        decode_latent, scratchpad_latent = carry.decode_latent, carry.scratchpad_latent
        routing_outputs = None
        route_indices = None
        route_gains = None
        route_weights = None
        route_partitions = None
        step_router_logits: list[torch.Tensor] = []
        step_route_indices: list[torch.Tensor] = []
        intermediate_logits: list[torch.Tensor] = []
        route_call_index = 0
        route_loop_collector: list[dict[str, torch.Tensor]] = []
        if task_prefix is None:
            route_loop_task_vector = torch.zeros(
                input_embeddings.shape[0],
                self.config.hidden_size,
                device=input_embeddings.device,
                dtype=input_embeddings.dtype,
            )
        else:
            route_loop_task_vector = task_prefix[:, 0]
        route_loop_outer_timestep = carry.outer_timestep
        if route_loop_outer_timestep is None:
            route_loop_outer_timestep = torch.zeros(
                input_embeddings.shape[0],
                device=input_embeddings.device,
                dtype=torch.float32,
            )
        route_loop_mask_fraction = carry.mask_fraction
        if route_loop_mask_fraction is None:
            route_loop_mask_fraction = torch.zeros_like(
                route_loop_outer_timestep
            )
        if (
            self.config.routed_num_experts > 0
            and not self.config.routed_step_routing
        ):
            route_indices, router_logits, route_gains = self._select_routed_layers(
                batch,
                input_embeddings,
                task_prefix,
            )
            routing_outputs = {
                "router_logits": router_logits,
                "route_indices": route_indices,
            }
            route_partitions = tuple(
                torch.nonzero(route_indices == expert_index, as_tuple=False).flatten()
                for expert_index in range(self.routed_choice_count)
            )

        def conditioned(
            input_injection: torch.Tensor,
            *,
            step: int,
            mode: int,
        ) -> torch.Tensor:
            if not self.config.recurrent_conditioning:
                return input_injection
            return input_injection + self.recurrent_conditioning(
                step,
                mode,
                dtype=input_injection.dtype,
            )

        def recurrent_update(
            hidden_states: torch.Tensor,
            input_injection: torch.Tensor,
            *,
            step: int,
            mode: int,
        ) -> torch.Tensor:
            nonlocal route_call_index
            local_route_indices = route_indices
            local_route_gains = route_gains
            local_route_weights = route_weights
            local_route_partitions = route_partitions
            if (
                self.config.routed_num_experts > 0
                and self.config.routed_step_routing
            ):
                (
                    local_route_indices,
                    local_router_logits,
                    local_route_gains,
                ) = self._select_routed_layers(
                    batch,
                    input_embeddings,
                    task_prefix,
                    hidden_states=hidden_states,
                    route_step=route_call_index,
                    route_mode=mode,
                )
                step_router_logits.append(local_router_logits)
                step_route_indices.append(local_route_indices)
                if (
                    not self.training
                    and self.config.routed_inference_strategy
                    == "supervised_window_soft_standardized"
                    and route_call_index
                    >= (self.config.H_cycles - 1)
                    * (self.config.L_cycles + 1)
                ):
                    normalized_scores = self._standardized_route_scores(
                        local_router_logits
                    )
                    local_route_weights = torch.softmax(
                        normalized_scores
                        / self.config.routed_inference_soft_temperature,
                        dim=-1,
                    )
                    local_route_partitions = None
                else:
                    local_route_partitions = tuple(
                        torch.nonzero(
                            local_route_indices == route_index,
                            as_tuple=False,
                        ).flatten()
                        for route_index in range(self.routed_choice_count)
                    )
                route_call_index += 1
            route_loop_context = None
            if self.config.route_loop_num_experts > 0:
                route_loop_context = RouteLoopContext(
                    task_vector=route_loop_task_vector,
                    outer_timestep=route_loop_outer_timestep,
                    mask_fraction=route_loop_mask_fraction,
                    inner_step=step,
                    inner_steps=self.config.grad_cycles,
                    mode=mode,
                    route_call=route_call_index,
                    collector=route_loop_collector,
                )
                route_call_index += 1
            if local_route_indices is None:
                return self.recurrent_block(
                    hidden_states,
                    input_injection,
                    route_loop_context=route_loop_context,
                    **seq_info,
                )
            return self.recurrent_block(
                hidden_states,
                input_injection,
                route_indices=local_route_indices,
                route_gains=local_route_gains,
                route_weights=local_route_weights,
                route_partitions=local_route_partitions,
                **seq_info,
            )

        # Warm-up recurrences (no grad). These advance the recursion state before the gradient window.
        with torch.no_grad():
            for _warmup_step in range(self.config.warmup_cycles):
                for _grad_step in range(self.config.grad_cycles):
                    scratchpad_latent = recurrent_update(
                        scratchpad_latent,
                        conditioned(
                            decode_latent + input_embeddings,
                            step=_grad_step,
                            mode=RecurrentConditioning.THINK_MODE,
                        ),
                        step=_grad_step,
                        mode=RecurrentConditioning.THINK_MODE,
                    )
                decode_latent = recurrent_update(
                    decode_latent,
                    conditioned(
                        scratchpad_latent,
                        step=self.config.grad_cycles,
                        mode=RecurrentConditioning.WRITE_MODE,
                    ),
                    step=self.config.grad_cycles,
                    mode=RecurrentConditioning.WRITE_MODE,
                )

        # Gradient window recurrences (with grad).
        for _grad_step in range(self.config.grad_cycles):
            scratchpad_latent = recurrent_update(
                scratchpad_latent,
                conditioned(
                    decode_latent + input_embeddings,
                    step=_grad_step,
                    mode=RecurrentConditioning.THINK_MODE,
                ),
                step=_grad_step,
                mode=RecurrentConditioning.THINK_MODE,
            )
            if self.config.routed_intermediate_loss_weight > 0:
                intermediate_logits.append(
                    self.lm_head(scratchpad_latent)[:, self.puzzle_emb_len :]
                )
        decode_latent = recurrent_update(
            decode_latent,
            conditioned(
                scratchpad_latent,
                step=self.config.grad_cycles,
                mode=RecurrentConditioning.WRITE_MODE,
            ),
            step=self.config.grad_cycles,
            mode=RecurrentConditioning.WRITE_MODE,
        )

        if self.config.routed_step_routing:
            expected_route_calls = self.config.H_cycles * (
                self.config.L_cycles + 1
            )
            if route_call_index != expected_route_calls:
                raise RuntimeError(
                    f"expected {expected_route_calls} routed calls, got {route_call_index}"
                )
            routing_outputs = {
                "router_logits": torch.stack(step_router_logits, dim=1),
                "route_indices": torch.stack(step_route_indices, dim=1),
            }
        if intermediate_logits:
            if routing_outputs is None:
                routing_outputs = {}
            routing_outputs["intermediate_logits"] = torch.stack(
                intermediate_logits,
                dim=1,
            )
        if route_loop_collector:
            if routing_outputs is None:
                routing_outputs = {}
            balance_loss = torch.stack(
                [item["balance_loss"] for item in route_loop_collector]
            ).mean()
            z_loss = torch.stack(
                [item["z_loss"] for item in route_loop_collector]
            ).mean()
            routing_outputs.update(
                {
                    "route_loop_aux_loss": input_embeddings.shape[0]
                    * (
                        self.config.route_loop_router_balance_weight
                        * balance_loss
                        + self.config.route_loop_router_z_weight * z_loss
                    ),
                    "route_loop_balance_loss": balance_loss.detach(),
                    "route_loop_z_loss": z_loss.detach(),
                    "route_loop_entropy": torch.stack(
                        [item["entropy"] for item in route_loop_collector]
                    ).mean(),
                    "route_loop_expert_load": torch.stack(
                        [item["load"] for item in route_loop_collector]
                    ).mean(dim=0),
                    "route_loop_calls": torch.tensor(
                        len(route_loop_collector),
                        device=input_embeddings.device,
                        dtype=torch.float32,
                    ),
                }
            )

        # Only decode from the answer latent.
        output = self.lm_head(decode_latent)[:, self.puzzle_emb_len:]
        q_logits = self._decode_q_logits(decode_latent)

        # Apply a single perturbation at the end of the window (SPRM-style),
        # after decoding.
        if not torch.is_inference_mode_enabled() and self.config.state_perturbation:
            decode_latent = self.noise_latent(decode_latent, state_noise_scheduler)
            scratchpad_latent = self.noise_latent(scratchpad_latent, state_noise_scheduler)

        new_state = RecurrentState(
            decode_latent=decode_latent.detach(),
            scratchpad_latent=scratchpad_latent.detach(),
            outer_timestep=route_loop_outer_timestep,
            mask_fraction=route_loop_mask_fraction,
        )
        return (
            new_state,
            output,
            (q_logits[..., 0], q_logits[..., 1]),
            routing_outputs,
        )

    def _decode_q_logits(self, decode_latent: torch.Tensor) -> torch.Tensor:
        q_features = decode_latent[:, 0]
        if not self.config.halt_loss_backprop_to_backbone:
            q_features = q_features.detach()
        return self.q_head(q_features).to(torch.float32)

class RecursiveReasoningModel(nn.Module):
    """ACT wrapper."""

    def __init__(self, config_dict: dict):
        super().__init__()
        self.config = RecursiveReasoningConfig(**config_dict)
        self.core = RecursiveReasoningCore(self.config)
        self.state_noise_scheduler = None

    @property
    def puzzle_emb(self):
        return self.core.puzzle_emb

    def set_state_noise_scheduler(self, scheduler):
        """Set the scheduler used for state perturbation noise."""
        self.state_noise_scheduler = scheduler

    def uses_drm_inference(self) -> bool:
        """Whether evaluation should run the DRM timestep loop."""
        return self.config.discrete_diffusion_init

    def get_drm_inference_timesteps(self) -> List[int]:
        """Return DRM timesteps for iterative evaluation denoising."""
        return self.core.masking_scheduler.get_timesteps()

    def get_routed_choice_count(self) -> int:
        """Number of selectable experts or cooperative expert pairs."""
        return int(getattr(self.core, "routed_choice_count", 0))

    def get_drm_eval_puzzle_prefix(self, carry: ACTLoopState) -> torch.Tensor:
        """Freeze the puzzle prefix once per eval batch (pretrain_drm behavior)."""
        return carry.recurrent_state.decode_latent[:, :self.core.puzzle_emb_len, :].clone()

    def predict_basic_structure(
        self,
        batch: Dict[str, torch.Tensor],
        task_prefix: torch.Tensor | None,
        predictor: nn.Module | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Run the target-independent structure critic once for an eval batch."""
        if predictor is None:
            predictor = getattr(self.core, "basic_structure_predictor", None)
        if predictor is None:
            raise RuntimeError(
                "basic-structure predictions require arch.basic_structure_aux=true"
            )
        if task_prefix is None:
            task_vector = torch.zeros(
                batch["inputs"].shape[0],
                self.config.hidden_size,
                device=batch["inputs"].device,
                dtype=self.core.forward_dtype,
            )
        else:
            task_vector = task_prefix[:, 0]
        return predictor(batch["inputs"], task_vector)

    @torch.no_grad()
    def update_drm_eval_carry(
        self,
        carry: ACTLoopState,
        preds: Dict[str, torch.Tensor],
        timestep: int,
        mask_token_id: int,
        puzzle_prefix: torch.Tensor,
    ) -> ACTLoopState:
        """
        Apply one DRM remasking step to predictions and inject back into decode_latent.
        """
        scheduler = self.core.masking_scheduler
        grid_predictions = preds["preds"].clone()
        device = grid_predictions.device

        if scheduler.confidence_masking:
            logits = preds["logits"]
            non_zero = grid_predictions != 0
            num_non_zero = non_zero.sum(dim=1)

            proportion = float(timestep) / scheduler.num_train_timesteps
            num_to_mask = (proportion * num_non_zero.float()).int()
            num_to_mask = torch.clamp(
                num_to_mask,
                min=torch.tensor(0, device=device),
                max=num_non_zero,
            )

            for batch_idx in range(grid_predictions.shape[0]):
                total_to_mask = num_to_mask[batch_idx].item()
                if total_to_mask == 0:
                    continue

                non_zero_positions = torch.where(non_zero[batch_idx])[0]
                logits_non_zero = logits[batch_idx][non_zero[batch_idx]]
                confidences = torch.softmax(logits_non_zero, dim=-1).max(dim=-1).values

                num_low_confidence = int(0.99 * total_to_mask)
                num_random = total_to_mask - num_low_confidence

                sorted_confidence_indices = torch.argsort(confidences)
                low_conf_indices = sorted_confidence_indices[:num_low_confidence]

                remaining_indices = sorted_confidence_indices[num_low_confidence:]
                random_perm = torch.randperm(remaining_indices.shape[0], device=device)
                random_indices = remaining_indices[random_perm[:num_random]]

                combined_indices = torch.cat([low_conf_indices, random_indices])
                positions_to_mask = non_zero_positions[combined_indices]
                grid_predictions[batch_idx, positions_to_mask] = mask_token_id
        else:
            noise = scheduler.get_noise(grid_predictions, device=device)
            mask = noise < float(timestep) / scheduler.num_train_timesteps
            grid_predictions = torch.where(mask, mask_token_id, grid_predictions)

        full_y_embedding = self.core._embed_labels(grid_predictions, carry.task_prefix)
        previous_y_embedding = full_y_embedding[:, self.core.puzzle_emb_len:, :]
        decode_latent = torch.cat([puzzle_prefix, previous_y_embedding], dim=1)
        new_state = RecurrentState(
            decode_latent=decode_latent,
            scratchpad_latent=carry.recurrent_state.scratchpad_latent,
            outer_timestep=torch.full(
                (decode_latent.shape[0],),
                float(timestep)
                / max(scheduler.num_train_timesteps - 1, 1),
                device=decode_latent.device,
                dtype=torch.float32,
            ),
            mask_fraction=(
                grid_predictions == mask_token_id
            ).to(torch.float32).mean(dim=-1),
        )
        return ACTLoopState(
            recurrent_state=new_state,
            step_count=carry.step_count,
            is_halted=carry.is_halted,
            active_batch=carry.active_batch,
            task_prefix=carry.task_prefix,
        )

    def initial_carry(self, batch: Dict[str, torch.Tensor]):
        batch_size = batch["inputs"].shape[0]
        task_prefix = self.core.encode_task(batch)

        if self.training:
            recurrent_state = self.core.diffusion_state(batch, task_prefix)
        else:
            recurrent_state = self.core.inference_state(batch, task_prefix)

        return ACTLoopState(
            recurrent_state=recurrent_state,
            step_count=torch.zeros((batch_size, ), dtype=torch.int32),
            is_halted=torch.zeros((batch_size, ), dtype=torch.bool),
            active_batch={k: v.clone() for k, v in batch.items()},
            task_prefix=task_prefix,
        )

    def _init_recurrent_state_for_batch(
        self, batch: Dict[str, torch.Tensor], task_prefix: torch.Tensor | None
    ) -> RecurrentState:
        """Initialize recurrence state for a fresh batch (train vs. eval behavior)."""
        if self.training:
            return self.core.diffusion_state(batch, task_prefix)
        return self.core.inference_state(batch, task_prefix)

    def _merge_active_batch(self, carry: ACTLoopState, new_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        pretrain.py streams new batches every step. For any item that has not halted,
        keep its previous data so the recursion continues on the same example.
        """
        halted = carry.is_halted
        return {
            k: torch.where(
                halted.view((-1, ) + (1, ) * (new_batch[k].ndim - 1)),
                new_batch[k],
                v
            )
            for k, v in carry.active_batch.items()
        }

    def forward(self, carry: ACTLoopState, batch: Dict[str, torch.Tensor]) -> Tuple[ACTLoopState, Dict[str, torch.Tensor]]:

        if self.config.discrete_diffusion_init and self.training:
            # DRM training: each call gets a freshly diffused state.
            new_task_prefix = self.core.encode_task(batch)
            new_recurrent_state = self._init_recurrent_state_for_batch(batch, new_task_prefix)
            new_steps = torch.zeros_like(carry.step_count)
            new_active_batch = batch
        elif self.config.discrete_diffusion_init:
            # DRM eval: keep recurrent_state so update_drm_eval_carry can drive iterative denoising.
            new_recurrent_state = carry.recurrent_state
            new_steps = carry.step_count
            new_active_batch = batch
            new_task_prefix = carry.task_prefix
        else:
            new_recurrent_state = carry.recurrent_state
            new_steps = torch.where(carry.is_halted, 0, carry.step_count)
            new_active_batch = self._merge_active_batch(carry, batch)
            candidate_task_prefix = self.core.encode_task(batch)
            if carry.task_prefix is None:
                new_task_prefix = candidate_task_prefix
            elif candidate_task_prefix is None:
                new_task_prefix = carry.task_prefix
            else:
                new_task_prefix = torch.where(
                    carry.is_halted.view(-1, 1, 1),
                    candidate_task_prefix,
                    carry.task_prefix,
                )


        (
            new_recurrent_state,
            logits,
            (q_halt_logits, q_continue_logits),
            routing_outputs,
        ) = self.core(
            new_recurrent_state,
            new_active_batch,
            task_prefix=new_task_prefix,
            state_noise_scheduler=self.state_noise_scheduler,
        )

        outputs = {
            "logits": logits,
            "q_halt_logits": q_halt_logits,
            "q_continue_logits": q_continue_logits
        }
        if routing_outputs is not None:
            outputs.update(routing_outputs)
        if self.training and hasattr(self.core, "change_map_predictor"):
            if new_task_prefix is None:
                feature_task_vector = torch.zeros(
                    new_active_batch["inputs"].shape[0],
                    self.config.hidden_size,
                    device=new_active_batch["inputs"].device,
                    dtype=self.core.forward_dtype,
                )
            else:
                feature_task_vector = new_task_prefix[:, 0]
            outputs["change_map_logits"] = self.core.change_map_predictor(
                new_active_batch["inputs"],
                feature_task_vector,
            )
        if self.training and hasattr(self.core, "basic_structure_predictor"):
            if new_task_prefix is None:
                feature_task_vector = torch.zeros(
                    new_active_batch["inputs"].shape[0],
                    self.config.hidden_size,
                    device=new_active_batch["inputs"].device,
                    dtype=self.core.forward_dtype,
                )
            else:
                feature_task_vector = new_task_prefix[:, 0]
            outputs["basic_structure_predictions"] = (
                self.core.basic_structure_predictor(
                    new_active_batch["inputs"],
                    feature_task_vector,
                )
            )

        with torch.no_grad():

            new_steps = new_steps + 1
            is_last_step = new_steps >= self.config.halt_max_steps
            halted = is_last_step

            if self.config.discrete_diffusion_init:
                # DRM: halting is controlled externally so we set True to allow all steps to count for metrics when needed
                halted = torch.ones_like(carry.is_halted, dtype=torch.bool)
            elif self.training and (self.config.halt_max_steps > 1):

                halt_by_q_only = self.config.no_ACT_continue
                if halt_by_q_only:
                    halted = halted | (q_halt_logits > 0)
                else:
                    halted = halted | (q_halt_logits > q_continue_logits)

                min_halt_steps = (torch.rand_like(q_halt_logits) < self.config.halt_exploration_prob) * torch.randint_like(new_steps, low=2, high=self.config.halt_max_steps + 1)
                halted = halted & (new_steps >= min_halt_steps)

        return ACTLoopState(
            new_recurrent_state, new_steps, halted, new_active_batch, new_task_prefix
        ), outputs
