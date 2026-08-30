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
from models.routed_loop_controller import (
    RoutedLoopController,
    RoutedLoopControllerContext,
)
from models.loop_residual_memory import (
    LoopAttentionResidual,
    LoopAttentionSource,
    LoopResidualContext,
    PredictiveCodingResidual,
)
from models.refinement_memory_atoms import (
    RefinementMemoryAtoms,
    RefinementMemoryUpdateContext,
)
from models.dense_priors import (
    DenseInputShapeLogitPrior,
    DenseLocalContrastResidual,
    RoleSeparatedDenseFusion,
    SupportEditLogitPrior,
)
from models.support_role_terminal_prior import SupportRoleTerminalPrior
from models.adversarial_assistant import (
    AdversarialAssistantRecurrence,
)
from models.observed_innovation_assistant import (
    ObservedCellInnovationAssistant,
)
from models.input_denoising_adapter import (
    InputDenoisingAdapter,
    same_shape_negative_candidates,
    support_context_consistency_loss,
    valid_input_cell_mask,
)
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
    # RMA-DRM's fixed-size task/session state.  It persists across eval
    # remasking steps but is detached at the same boundary as Y and Z.
    memory_code: torch.Tensor | None = None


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
    # Reverse-process timestep allocation.  Two preserves the historical
    # quadratic schedule exactly; support-only frontiers may screen alternatives.
    diffusion_inference_timestep_skew_exponent: float = 2.0
    diffusion_schedule: str = "linear"
    diffusion_noise_type: str = "uniform"
    # Training-only distribution over the forward diffusion clock.  The
    # historical objective is exactly [0, 1].  Restricting this interval lets
    # TTT/pretraining test signal-rich mask-time sampling without changing the
    # reverse process used at inference.
    diffusion_training_timestep_min_fraction: float = 0.0
    diffusion_training_timestep_max_fraction: float = 1.0
    # SCDD-inspired training-only visible-token corruption.  Zero preserves
    # the historical absorbing-MASK objective exactly.  Positive values add a
    # symmetric mid-timestep uniform non-MASK transition; the deployed reverse
    # process remains DRM and is therefore not a faithful SCDD sampler.
    diffusion_uniform_transition_peak: float = 0.0
    diffusion_inference_confidence_masking: bool = False
    # MDPO-style Running Confidence Remasking (RCR). Unlike the historical
    # confidence scheduler, this keeps the token and confidence recorded when
    # a cell was last filled, then globally revokes the lowest-confidence
    # committed cells as the mask budget shrinks.
    diffusion_inference_running_confidence_remasking: bool = False
    # DUEL-compatible deterministic monotonic control. Unlike historical
    # confidence remasking, committed tokens are immutable. ``none`` preserves
    # the deployed decoder; alternatives rank still-masked cells only.
    diffusion_inference_monotonic_rule: str = "none"
    # Training-free D4-equivariant spatial-frontier control. Confidence seeds
    # predicted connected components, then commits only through expanding
    # Chebyshev neighbourhoods at the historical fixed cardinality.
    diffusion_inference_spatial_frontier: bool = False
    # Stability-Weighted Decoding (SWD): rank current clean-token predictions
    # by confidence times exp(-lambda * KL(previous || current)). This is a
    # separate, stateful, training-free policy rather than an RCR modifier.
    diffusion_inference_stability_weighted_decoding: bool = False
    diffusion_inference_stability_penalty: float = 5.0
    # Experimental SLIM-RL-style monotonic decoder. It is intentionally
    # separate from the historical fixed-cardinality confidence remasking.
    diffusion_inference_tau_budget: bool = False
    diffusion_inference_tau_threshold: float = 0.9
    diffusion_inference_tau_budget_multiplier: float = 1.0
    diffusion_inference_tau_progress_floor: bool = False
    # BACD adapts its confidence threshold from the confidence recorded at
    # earlier monotonic commits, bounded by the published 0.6/0.9 defaults.
    diffusion_inference_bacd: bool = False
    diffusion_inference_bacd_lower_threshold: float = 0.6
    diffusion_inference_bacd_upper_threshold: float = 0.9
    # DiffusionGemma-style categorical sampler: sample clean tokens under a
    # linear temperature schedule and retain the lowest-entropy prefix whose
    # cumulative entropy fits this budget, renoising the other positions.
    diffusion_inference_entropy_budget: bool = False
    diffusion_inference_entropy_budget_value: float = 0.1
    diffusion_inference_entropy_temperature_start: float = 0.8
    diffusion_inference_entropy_temperature_end: float = 0.4
    # IDDM-inspired stay/prior/flip transition. Lambda=1 is the fully
    # forgetting random-remasking endpoint for a linear absorbing-MASK
    # schedule; lower values retain more of the current discrete state.
    diffusion_inference_iddm: bool = False
    diffusion_inference_iddm_lambda: float = 1.0
    # TAPS perturbs the encoded task prefix only during the early reverse
    # process, then restores the exact clean prefix for final refinement.
    diffusion_inference_time_annealed_perturbation: bool = False
    diffusion_inference_taps_maximum_scale: float = 0.2
    diffusion_inference_taps_mixing_coefficient: float = 0.9
    diffusion_inference_taps_start_remaining_fraction: float = 0.9
    diffusion_inference_taps_end_remaining_fraction: float = 0.3
    diffusion_inference_taps_schedule: str = "cosine"

    state_perturbation: bool = False
    # DRM-style: reinitialize recurrence state from diffusion/inference every step.
    discrete_diffusion_init: bool = False
    noise_scaling: str = "latents"
    support_context: bool = False
    support_encoder_type: str = "conv"
    support_encoder_channels: int = 64
    support_codet5_model_path: str = "/kaggle/input/codet5_small"
    support_codet5_source: str = "jcole75/codet5-small"
    support_codet5_max_length: int = 3200
    support_codet5_prompt_format: str = "legacy"
    support_codet5_freeze: bool = True
    support_codet5_dtype: str = "bfloat16"
    support_codet5_zero_init_output: bool = False
    support_codet5_pooling: str = "auto"
    support_codet5_encoder_microbatch_size: int = 0
    support_codet5_sort_by_length: bool = False
    support_codet5_encoder_layer_limit: int = 0
    support_codet5_encoder_layer_indices: tuple[int, ...] = ()
    support_codet5_attention_backend: str = "eager"
    support_codet5_projection_autocast: bool = False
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
    # Preserve full dense attention while interpolating its grid suffix from
    # flattened 1-D RoPE toward separable row/column RoPE. Per-head gates start
    # at zero, so an existing dense checkpoint is exactly unchanged.
    dense_grid_rope_residual: bool = False
    # A nonnegative value uses a fixed, parameter-free interpolation instead.
    # This gives up zero-start equivalence but avoids the substantial backward
    # cost of learning a gate through every recurrent attention call.
    dense_grid_rope_fixed_mix: float = -1.0
    # ``raw`` blends phasors and therefore phase plus amplitude. ``unit``
    # isolates phase/geometry; ``amplitude_1d`` is its spectral-filter control.
    dense_grid_rope_fixed_mode: str = "raw"
    # In amplitude-only mode this exponent controls the strength of the
    # precomputed coordinate-agreement mask without changing its geometry.
    # Zero is the exact 1-D dense control; one is the original chord magnitude.
    dense_grid_rope_fixed_amplitude_power: float = 1.0
    support_prefix_memory: bool = False
    recurrent_conditioning: bool = False
    # Refinement Memory Atom DRM (RMA-DRM).  The atom bank is a slow learned
    # functional dictionary; a small support-initialized code is either static
    # (M0) or consolidated once per macrocycle (M1).
    refinement_memory_atoms: bool = False
    refinement_memory_num_atoms: int = 32
    refinement_memory_atom_rank: int = 8
    refinement_memory_active_atoms: int = 4
    refinement_memory_update_mode: str = "recurrent"
    refinement_memory_update_rank: int = 128
    refinement_memory_temperature: float = 1.0
    refinement_memory_update_scale: float = 0.1
    # Causal eval ablation: retain the compiled c0 while using the same M1
    # parameters and checkpoint.
    refinement_memory_freeze_updates_at_eval: bool = False
    # Causal carrier test: after c0 is compiled, replace the recurrent support
    # prefix and updater task-vector reread with zeros.  The support encoder is
    # still executed exactly once to initialize the memory code.
    refinement_memory_suppress_support_prefix: bool = False
    # Carrier forcing: during training, compile c0 from the intact task prefix
    # and then hide that prefix from a deterministic fraction of examples.
    # The probability can ramp linearly from zero over the configured number
    # of optimizer steps.  Evaluation always keeps the prefix unless the
    # explicit suppression ablation above is enabled.
    refinement_memory_support_prefix_dropout: float = 0.0
    refinement_memory_support_prefix_dropout_warmup_steps: int = 0
    refinement_memory_support_prefix_dropout_seed: int = 0
    # Reconstruct the support-derived task representation through c0 alone.
    # This target does not use query labels.
    refinement_memory_carrier_aux_weight: float = 0.0
    # M2 support-grounded code refinement.  A compact transformer predicts
    # demonstration outputs from their inputs plus c; inference-time updates
    # take an accepted gradient step on this support-only energy.
    refinement_memory_support_probe: bool = False
    refinement_memory_support_probe_width: int = 64
    refinement_memory_support_probe_layers: int = 2
    refinement_memory_support_probe_heads: int = 4
    refinement_memory_support_probe_aux_weight: float = 0.0
    refinement_memory_grounded_step_scale: float = 0.05
    # Causal evaluation intervention: permute compact codes across examples
    # while leaving model weights and (unless separately suppressed) prefixes
    # unchanged.
    refinement_memory_shuffle_code_at_eval: bool = False
    # Stronger causal control: keep the memory module and checkpoint layout
    # intact but set its THINK-path read gate to exactly zero at evaluation.
    refinement_memory_disable_read_at_eval: bool = False
    # Task-code alignment screen.  The loss head can replay the same stochastic
    # query stream with a cross-task c0 assignment, then train a bounded margin
    # between correct-code and wrong-code query losses.  Keeping duplication
    # separate from its weight permits an equal-compute zero-margin control.
    refinement_memory_alignment_duplicate_wrong_stream: bool = False
    refinement_memory_alignment_weight: float = 0.0
    refinement_memory_alignment_margin: float = 0.05
    # Parameter-matched generic-adapter control: replace every compiled c0 with
    # the same all-zero atom logits at evaluation.  The atom bank and read gate
    # remain active, but no task information can pass through the code.
    refinement_memory_constant_code_at_eval: bool = False
    # Natural incomplete-memory intervention: compile c0 from only the first
    # N valid demonstrations while grounded updates retain access to the full
    # support-derived target.  Zero uses all demonstrations.
    refinement_memory_c0_support_limit_at_eval: int = 0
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
    # Dense elastic recurrence.  An empty tuple preserves the historical
    # fixed ``L_cycles`` path.  During training, pretrain.py selects one entry
    # per optimizer step with a deterministic balanced schedule; evaluation
    # always uses the configured fixed ``L_cycles`` value.
    elastic_recurrence_depths: tuple[int, ...] = ()
    # Optional exact-resume schedule over the allowed depths. Repeating a
    # depth gives it greater training probability without introducing a
    # stochastic sampler. For example, a ten-entry schedule containing six
    # fours and one each of 2/3/5/6 anchors 60% of updates at C4 while keeping
    # exactly C4 mean compute. When empty, the allowed depths themselves form
    # the historical balanced round robin.
    elastic_recurrence_schedule: tuple[int, ...] = ()
    # Retain exactly one intermediate THINK state.  Its supervised objective
    # is linearly exchanged for final-to-intermediate self-distillation over
    # ``elastic_ilsd_ramp_steps``.  Both zero weights remove the extra readout.
    elastic_intermediate_loss_weight: float = 0.0
    elastic_ilsd_weight: float = 0.0
    elastic_ilsd_ramp_steps: int = 0
    elastic_ilsd_temperature: float = 1.0
    # Nonnegative values force one expert for controlled evaluation/oracle
    # sweeps. The default -1 uses normal random/learned routing.
    routed_forced_expert: int = -1
    # A dense two-layer block can retain the additive route embedding from a
    # compacted fixed-expert R²LM without keeping the router or unused experts.
    recurrent_interlayer_bias: bool = False
    # Deterministic dense routing over loop phase. ``alternating_pairs`` stores
    # four layers but executes only one two-layer pair per recurrent call:
    # THINK steps alternate pairs and WRITE uses the first pair. ``cyclic_single``
    # stores a deeper bank but executes one physical layer per recurrent call,
    # advancing by recurrent step. ``reversive_pairs`` alternates a two-layer
    # block's forward and reverse compositions. ``staggered_single_pair``
    # alternates singleton refinement with the forward pair, and
    # ``permutative_pairs`` walks overlapping edges of a three-layer bank.
    # ``forward_reverse_pair`` applies the full two-layer composition and its
    # layer-order reversal inside each THINK update.
    # Initializing deeper banks cyclically from a shallower checkpoint gives
    # loop-time specialization without changing transformer applications when
    # L_cycles is adjusted accordingly.
    recurrent_layer_schedule: str = "all"
    # Evaluation can intentionally use a simpler execution order while
    # preserving the trained recurrence weights. ``same`` is historical
    # behavior; ``forward_only`` runs the stored two-layer block as (0, 1) on
    # every recurrent call. It is useful for testing whether reverse-order
    # training improves a canonical forward-only inference trajectory.
    recurrent_layer_inference_schedule: str = "same"
    # Optional third recurrence axis inside the dense block. Each selected
    # physical layer is applied consecutively this many times before execution
    # advances to the next layer. ``last`` repeats only the final active layer
    # in each scheduled block call, while ``all`` repeats every active layer.
    # A value of one exactly preserves historical checkpoint behavior and adds
    # no parameters.
    recurrent_layer_microcycles: int = 1
    recurrent_layer_microcycle_scope: str = "all"
    # Latent exploration in the native scratchpad units. Training and
    # inference scales are separate so noise-trained dynamics can be evaluated
    # both cleanly and with matched stochastic rollouts. Noise is injected
    # immediately before every deep/core recurrence call; zero preserves the
    # historical path bitwise.
    training_scratchpad_noise_std: float = 0.0
    inference_scratchpad_noise_std: float = 0.0
    # Coherent parameter-space augmentation for the recurrent Transformer.
    # One RMS-scaled Gaussian draw is sampled per optimizer step and held fixed
    # across every tied recurrence. Evaluation always clears the perturbation.
    training_recurrent_weight_noise_relative_std: float = 0.0
    training_recurrent_weight_noise_seed: int = 0
    # Subtract this checkpoint/global-step offset before applying the warmup
    # and annealing schedule. This lets a resumed continuation receive the
    # same local perturbation schedule as a fresh run without changing the
    # historical zero-offset behavior.
    training_recurrent_weight_noise_schedule_offset_step: int = 0
    training_recurrent_weight_noise_warmup_steps: int = 0
    training_recurrent_weight_noise_anneal_start_step: int = 0
    training_recurrent_weight_noise_anneal_end_step: int = 0
    # A positive value restricts coherent weight noise to the first N THINK
    # calls of each refinement window.  The remaining THINK calls and the
    # terminal WRITE call are clean.  Zero preserves the historical behavior
    # (the same coherent draw is active for every recurrent call).
    training_recurrent_weight_noise_noisy_think_cycles: int = 0
    # Optional focal modulation of the primary token objective.  The clock is
    # optimizer-step based and therefore exact-resume safe.  A zero gamma
    # preserves the historical loss bit-for-bit; start_step=0 enables focal
    # loss from the first optimizer update.
    focal_loss_gamma: float = 0.0
    focal_loss_start_step: int = 0
    focal_loss_ramp_steps: int = 0
    # Adversarial--Assistant Recurrence (AAR): a bounded, train-only
    # gradient-reversed scratchpad perturbation and/or an inference-retained
    # zero-start low-rank repair residual. The shared dense transformer keeps
    # its historical layer-call budget.
    adversarial_assistant_mode: str = "none"
    adversarial_assistant_rank: int = 64
    adversarial_assistant_epsilon: float = 0.05
    adversarial_assistant_grl_weight: float = 0.25
    adversarial_assistant_attack_probability: float = 0.5
    adversarial_assistant_warmup_steps: int = 250
    # Observed-cell innovation assistant.  Unlike a free-form residual, it
    # reconstructs only embeddings of unmasked query cells and can feed the
    # resulting masked innovation back through a zero-start adapter.
    observed_innovation_assistant: bool = False
    observed_innovation_rank: int = 64
    observed_innovation_aux_weight: float = 0.01
    observed_innovation_feedback: bool = True
    # CJ-DRM-lite: independent mild query-input masking with a small
    # target-independent reconstruction branch.  Feedback residual is off for
    # the first experiment (reconstruction-only control).
    input_denoising: bool = False
    input_denoising_aux_weight: float = 0.03
    input_denoising_feedback: bool = False
    input_denoising_clean_probability: float = 0.50
    input_denoising_mask_rates: tuple[float, ...] = (0.10, 0.25)
    # Keep the auxiliary/corruption fixed through ``start_fraction``, linearly
    # anneal both to zero by ``end_fraction``, then consolidate on the exact
    # clean-input ordinary objective.  Start=end=1 preserves fixed behavior.
    input_denoising_anneal_start_fraction: float = 1.0
    input_denoising_anneal_end_fraction: float = 1.0
    input_denoising_channels: int = 64
    input_denoising_blocks: int = 2
    input_denoising_feedback_rank: int = 64
    input_denoising_candidate_conditioning: bool = False
    input_denoising_candidate_fusion_blocks: int = 1
    input_denoising_candidate_contrastive_weight: float = 0.0
    input_denoising_candidate_contrastive_margin: float = 0.25
    # LIFT-inspired cell selection for diffusion fine-tuning. ``none`` is the
    # historical dense target loss. ``random_matched`` provides an equal-
    # sparsity control; ``lift2`` and ``lift3`` rank target cells by stopped-
    # gradient gold confidence as a function of the sampled diffusion clock.
    # This is intentionally not called exact LIFT because DRM does not create
    # the paper's separate t+rho confidence view before its gradient pass.
    learnability_loss_mode: str = "none"
    learnability_vanilla_coefficient: float = 3.0
    # Support-context consistency: corrupt demonstration cells, keep at least
    # one clean pair, and pull the noisy task vector toward a stopped-gradient
    # clean encoding.  Weight 0 disables support corruption entirely.
    input_denoising_context_consistency_weight: float = 0.0
    input_denoising_support_mask_rates: tuple[float, ...] = (0.10, 0.25)
    input_denoising_support_corrupt_inputs: bool = True
    input_denoising_support_corrupt_labels: bool = True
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
    # Post-block routed loop controllers.  Unlike RouteLoop's token-local FFN
    # deltas, these controllers make an explicit option/depth decision after
    # every recurrent block call and can execute several learned microsteps.
    routed_loop_controller_mode: str = "none"
    routed_loop_controller_num_options: int = 4
    routed_loop_controller_rank: int = 128
    routed_loop_controller_microsteps: int = 2
    routed_loop_controller_option_dwell: int = 2
    routed_loop_controller_temperature: float = 1.0
    routed_loop_controller_budget_target: float = 0.67
    routed_loop_controller_balance_weight: float = 0.01
    routed_loop_controller_z_weight: float = 0.001
    routed_loop_controller_budget_weight: float = 0.01
    routed_loop_controller_policy_loss_weight: float = 0.0
    routed_loop_controller_value_loss_weight: float = 0.0
    routed_loop_controller_entropy_loss_weight: float = 0.0
    routed_loop_controller_stochastic_policy: bool = False
    routed_loop_controller_clock_film: bool = False
    # Optional typed active-token workspace inside each controller call.  The
    # tokens persist across controller microsteps, point into grid cells, choose
    # READ/COMPARE/WRITE/HALT opcodes, and write through a zero-start adapter.
    routed_loop_controller_active_tokens: int = 0
    routed_loop_controller_active_token_rank: int = 64
    routed_loop_controller_active_token_temperature: float = 1.0
    routed_loop_controller_active_token_balance_weight: float = 0.01
    routed_loop_controller_active_token_forced_opcode: int = -1
    # Conservative causal oracle. When all three values are nonnegative, all
    # active tokens HALT except the selected token, which WRITEs at one routed
    # controller call and microstep.
    routed_loop_controller_active_token_oracle_write_token: int = -1
    routed_loop_controller_active_token_oracle_write_call: int = -1
    routed_loop_controller_active_token_oracle_write_microstep: int = -1
    routed_loop_controller_active_token_workspace_kind: str = "coupled"
    routed_loop_controller_active_token_pretrained_checkpoint: str = ""
    # Nonnegative values force one option at every controller site for
    # counterfactual evaluation. The default -1 uses learned routing.
    routed_loop_controller_forced_route: int = -1
    # Attention Residuals over effective depth (the unrolled recurrent calls).
    # A zero key dimension uses full-width normalized keys; positive dimensions
    # use the projected low-rank variant while retaining full-width values.
    loop_attention_residual: bool = False
    loop_attention_key_dim: int = 0
    loop_attention_conditioned: bool = False
    loop_attention_history_scope: str = "full"
    # Zero keeps all calls in this core forward; positive values bound prior
    # raw updates while always retaining the embedding anchor/current update.
    loop_attention_max_history: int = 0
    # Precision-weighted internal prediction errors can correct each latent
    # before its recurrent block and optionally condition the routed controller.
    predictive_coding_residual: bool = False
    predictive_coding_rank: int = 64
    predictive_coding_aux_weight: float = 0.0
    predictive_coding_error_context: bool = False
    # Additive dense priors. They neither skip nor replace the shared
    # transformer. ``dense_source_fusion_mode`` isolates whether preserving
    # pre-sum role identity helps beyond a parameter-matched summed adapter.
    dense_edit_logit_prior: bool = False
    dense_edit_logit_prior_mode: str = "support_with_copy_fallback"
    support_role_terminal_prior: bool = False
    support_role_terminal_synthetic_checkpoint: str = ""
    support_role_terminal_binder_checkpoint: str = ""
    support_role_terminal_force_zero: bool = False
    support_role_terminal_mask_mode: str = "dense"
    dense_source_fusion_mode: str = "none"
    dense_source_fusion_rank: int = 32
    # A zero-gated signed residual over fixed local neighbor contrast. The
    # dense transformer and every recurrent call remain unchanged.
    dense_local_contrast_mode: str = "none"
    # Preserve immutable input canvas categories at the output without copying
    # the input colors themselves.
    dense_input_shape_prior_mode: str = "none"

    @property
    def warmup_cycles(self) -> int:
        """Number of warm-up recurrences executed under no_grad."""
        return max(self.H_cycles - 1, 0)

    @property
    def grad_cycles(self) -> int:
        """Number of recurrences executed inside the gradient window."""
        return self.L_cycles


def elastic_recurrence_depth_for_step(
    depths: tuple[int, ...] | list[int],
    optimizer_step: int,
) -> int:
    """Select one cycle count with an exact-resume balanced round robin."""
    if optimizer_step <= 0:
        raise ValueError("elastic recurrence optimizer step must be positive")
    if not depths:
        raise ValueError("elastic recurrence schedule requires at least one depth")
    return int(depths[(optimizer_step - 1) % len(depths)])


def elastic_intermediate_cycle_for_step(
    *,
    selected_depth: int,
    optimizer_step: int,
    schedule_length: int,
) -> int:
    """Balance the one retained student across visits of each depth arm."""
    if selected_depth <= 0:
        raise ValueError("selected elastic recurrence depth must be positive")
    if optimizer_step <= 0:
        raise ValueError("elastic recurrence optimizer step must be positive")
    if schedule_length <= 0:
        raise ValueError("elastic recurrence schedule length must be positive")
    depth_occurrence = (optimizer_step - 1) // schedule_length
    return depth_occurrence % selected_depth + 1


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
                causal=False,
                grid_rope_residual=config.dense_grid_rope_residual,
                grid_rope_fixed_mix=(
                    config.dense_grid_rope_fixed_mix if config.dense_grid_rope_fixed_mix >= 0 else None
                ),
                grid_rope_fixed_mode=config.dense_grid_rope_fixed_mode,
                grid_rope_fixed_amplitude_power=(config.dense_grid_rope_fixed_amplitude_power),
                grid_tokens=config.seq_len,
                prefix_tokens=config.puzzle_emb_len,
                rope_theta=config.rope_theta,
            )
        if config.route_loop_num_experts > 0:
            if config.spatial_mlp:
                raise ValueError("route-loop FFN and spatial_mlp cannot be enabled together")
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


def _training_weight_noise_scale(
    config: RecursiveReasoningConfig,
    train_step: int,
) -> float:
    """Warm up, hold, then cosine-anneal recurrent weight noise to zero."""
    base = float(config.training_recurrent_weight_noise_relative_std)
    if base == 0:
        return 0.0
    train_step -= int(getattr(config, "training_recurrent_weight_noise_schedule_offset_step", 0))
    if train_step < 0:
        return 0.0
    warmup = int(config.training_recurrent_weight_noise_warmup_steps)
    if warmup > 0 and train_step < warmup:
        return base * max(train_step, 0) / warmup
    start = int(config.training_recurrent_weight_noise_anneal_start_step)
    end = int(config.training_recurrent_weight_noise_anneal_end_step)
    if end > start and train_step > start:
        if train_step >= end:
            return 0.0
        progress = (train_step - start) / (end - start)
        return base * 0.5 * (1.0 + math.cos(math.pi * progress))
    return base


def _cycle_weight_noise_scale(
    base_scale: float,
    *,
    think_step: int,
    write_mode: bool,
    noisy_think_cycles: int,
) -> float:
    """Restrict a coherent draw to early THINK calls when requested."""
    if noisy_think_cycles <= 0:
        return base_scale
    if write_mode or think_step >= noisy_think_cycles:
        return 0.0
    return base_scale


def _explicit_recurrent_weight_noise_controls(
    batch: Dict[str, torch.Tensor],
    *,
    batch_size: int,
) -> tuple[float, int, str] | None:
    """Read one coherent, caller-owned parameter-noise draw from a batch.

    Unlike the pretraining schedule, these controls are valid in evaluation
    mode as well as training mode.  This lets a rollout collector enable one
    episode-consistent noisy policy and then omit the controls during clean
    learner replay.  All controls are deliberately batch-coherent: allowing
    row-wise seeds here would silently mix weights inside one matrix multiply.
    """

    relative_key = "coherent_recurrent_weight_noise_relative_std"
    seed_key = "coherent_recurrent_weight_noise_seed"
    scope_key = "coherent_recurrent_weight_noise_scope"
    relative_values = batch.get(relative_key)
    seed_values = batch.get(seed_key)
    if (relative_values is None) != (seed_values is None):
        raise ValueError("coherent recurrent-weight noise requires both relative-std and seed controls")
    if relative_values is None or seed_values is None:
        return None
    if relative_values.shape != (batch_size,) or seed_values.shape != (batch_size,):
        raise ValueError("coherent recurrent-weight noise controls must have shape (batch_size,)")
    relative_std = float(relative_values[0].item())
    seed = int(seed_values[0].item())
    if bool((relative_values != relative_std).any().item()) or bool((seed_values != seed).any().item()):
        raise ValueError("coherent recurrent-weight noise controls must be batch coherent")
    if not math.isfinite(relative_std) or relative_std < 0:
        raise ValueError("coherent recurrent-weight noise relative std must be finite and nonnegative")
    if seed < 0:
        raise ValueError("coherent recurrent-weight noise seed must be nonnegative")
    scope_values = batch.get(scope_key)
    scope_code = 0
    if scope_values is not None:
        if scope_values.shape != (batch_size,):
            raise ValueError("coherent recurrent-weight noise scope must have shape (batch_size,)")
        scope_code = int(scope_values[0].item())
        if bool((scope_values != scope_code).any().item()):
            raise ValueError("coherent recurrent-weight noise scope must be batch coherent")
    if scope_code not in {0, 1}:
        raise ValueError("coherent recurrent-weight noise scope must be 0 (all) or 1 (mlp)")
    return relative_std, seed, "all" if scope_code == 0 else "mlp"


class RecurrentBlock(nn.Module):
    """Stack of layers that is applied repeatedly during recurrence."""

    def __init__(
        self,
        layers: List[Layer],
        *,
        hidden_size: int,
        interlayer_bias: bool = False,
        layer_schedule: str = "all",
        inference_schedule: str = "same",
        layer_microcycles: int = 1,
        layer_microcycle_scope: str = "all",
    ):
        super().__init__()
        if layer_schedule not in {
            "all",
            "alternating_pairs",
            "cyclic_single",
            "reversive_pairs",
            "staggered_single_pair",
            "permutative_pairs",
            "forward_reverse_pair",
        }:
            raise ValueError("unsupported recurrent layer schedule")
        if layer_schedule == "alternating_pairs" and len(layers) != 4:
            raise ValueError("alternating_pairs requires exactly four stored layers")
        if layer_schedule == "alternating_pairs" and interlayer_bias:
            raise ValueError("alternating_pairs is incompatible with interlayer_bias")
        if (
            layer_schedule
            in {
                "reversive_pairs",
                "staggered_single_pair",
                "forward_reverse_pair",
            }
            and len(layers) != 2
        ):
            raise ValueError(f"{layer_schedule} requires exactly two stored layers")
        if layer_schedule == "permutative_pairs" and len(layers) != 3:
            raise ValueError("permutative_pairs requires exactly three stored layers")
        if layer_schedule != "all" and interlayer_bias:
            raise ValueError("scheduled dense recurrence is incompatible with interlayer_bias")
        if layer_microcycles <= 0:
            raise ValueError("layer_microcycles must be positive")
        if inference_schedule not in {"same", "forward_only"}:
            raise ValueError("inference_schedule must be 'same' or 'forward_only'")
        if inference_schedule == "forward_only" and layer_schedule not in {
            "reversive_pairs",
            "forward_reverse_pair",
        }:
            raise ValueError("forward_only inference is supported only by two-layer reverse schedules")
        if layer_microcycle_scope not in {"all", "last"}:
            raise ValueError("layer_microcycle_scope must be 'all' or 'last'")
        self.layers = torch.nn.ModuleList(layers)
        self.layer_schedule = layer_schedule
        self.inference_schedule = inference_schedule
        self.layer_microcycles = layer_microcycles
        self.layer_microcycle_scope = layer_microcycle_scope
        self.interlayer_bias = (
            nn.Parameter(torch.zeros(len(layers) - 1, hidden_size)) if interlayer_bias and len(layers) > 1 else None
        )

    def set_training_weight_noise(
        self,
        *,
        relative_std: float,
        seed: int,
        scope: str = "all",
    ) -> None:
        """Configure coherent noise on recurrent attention/MLP matrices."""
        if scope not in {"all", "mlp"}:
            raise ValueError("training weight-noise scope must be 'all' or 'mlp'")
        modulus = (1 << 63) - 1
        linear_index = 0
        for name, module in self.named_modules():
            if not isinstance(module, CastedLinear):
                continue
            selected = scope == "all" or ".mlp." in f".{name}."
            module.set_training_weight_noise(
                relative_std=relative_std if selected else 0.0,
                seed=(seed + 0x9E3779B1 * linear_index) % modulus,
            )
            linear_index += 1

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_injection: torch.Tensor,
        *,
        recurrent_step: int = 0,
        write_mode: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = hidden_states + input_injection
        if not self.training and self.inference_schedule == "forward_only":
            # This is deliberately a runtime policy rather than a new layer
            # bank: a reversive-trained checkpoint can be evaluated forward
            # only with exactly the same weights and recurrent-call budget.
            active_layer_indices = (0, 1)
        elif self.layer_schedule == "alternating_pairs":
            pair_index = 0 if write_mode else recurrent_step % 2
            layer_offset = pair_index * 2
            active_layer_indices = (layer_offset, layer_offset + 1)
        elif self.layer_schedule == "cyclic_single":
            layer_offset = recurrent_step % len(self.layers)
            active_layer_indices = (layer_offset,)
        elif self.layer_schedule == "reversive_pairs":
            active_layer_indices = (0, 1) if write_mode or recurrent_step % 2 == 0 else (1, 0)
        elif self.layer_schedule == "forward_reverse_pair":
            # A literal forward pass followed by its layer-order reversal is
            # one recurrent THINK update. WRITE retains the canonical forward
            # composition so decoded state has the usual direction.
            active_layer_indices = (0, 1) if write_mode else (0, 1, 1, 0)
        elif self.layer_schedule == "staggered_single_pair":
            staggered_indices = (
                (0,),
                (0, 1),
                (1,),
                (0,),
                (0, 1),
                (1,),
            )
            active_layer_indices = (0, 1) if write_mode else staggered_indices[recurrent_step % len(staggered_indices)]
        elif self.layer_schedule == "permutative_pairs":
            permutative_indices = (
                (0, 1),
                (1, 2),
                (0, 2),
                (1, 2),
            )
            active_layer_indices = (
                (0, 1) if write_mode else permutative_indices[recurrent_step % len(permutative_indices)]
            )
        else:
            active_layer_indices = tuple(range(len(self.layers)))
        for local_layer_index, layer_index in enumerate(active_layer_indices):
            layer = self.layers[layer_index]
            if self.interlayer_bias is not None and layer_index > 0:
                hidden_states = hidden_states + self.interlayer_bias[layer_index - 1].to(hidden_states.dtype).view(
                    1, 1, -1
                )
            microcycles = (
                self.layer_microcycles
                if (self.layer_microcycle_scope == "all" or local_layer_index == len(active_layer_indices) - 1)
                else 1
            )
            for _microcycle in range(microcycles):
                hidden_states = layer(
                    hidden_states=hidden_states,
                    **kwargs,
                )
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
                raise ValueError("top-two adapter R²LM requires routed_expert_weight_sharing=true")
        elif config.routed_execution_mode == "leave_one_out":
            if config.L_layers != config.routed_num_experts:
                raise ValueError(
                    "leave-one-out R²LM requires L_layers=routed_num_experts (one anchor plus every expert except one)"
                )
        else:
            raise ValueError("routed_execution_mode must be 'single', 'top2_adapters', or 'leave_one_out'")
        self.num_experts = config.routed_num_experts
        self.execution_mode = config.routed_execution_mode
        self.anchor = Layer(config)
        self.expert_weight_sharing = config.routed_expert_weight_sharing
        self.adapter_eval_scale = config.routed_adapter_eval_scale
        expert_count = 1 if self.expert_weight_sharing else self.num_experts
        self.experts = nn.ModuleList([Layer(config) for _ in range(expert_count)])
        self.route_embeddings = nn.Parameter(torch.zeros(self.num_experts, config.hidden_size))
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
            self.adapter_gate_logits = nn.Parameter(torch.full((self.num_experts,), -1.5))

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
            route_embedding = expert_weights @ self.route_embeddings.to(anchored.dtype)
            expert_input = anchored + route_embedding.unsqueeze(1)
            adapter_update = torch.zeros_like(expert_input)
            for expert_index in range(self.num_experts):
                adapted = self.adapters[expert_index](expert_input)
                gate = torch.sigmoid(self.adapter_gate_logits[expert_index]).to(expert_input.dtype)
                adapter_update = adapter_update + (
                    expert_weights[:, expert_index].view(-1, 1, 1) * gate * (adapted - expert_input)
                )
            expert_input = expert_input + self.adapter_eval_scale * adapter_update
            return self.experts[0](hidden_states=expert_input, **kwargs)
        assert route_partitions is not None
        routed = torch.zeros_like(anchored)
        for route_index, batch_indices in enumerate(route_partitions):
            if batch_indices.numel() == 0:
                continue
            expert_input = anchored.index_select(0, batch_indices)
            if self.execution_mode == "single":
                expert_input = expert_input + self.route_embeddings[route_index].to(expert_input.dtype).view(1, 1, -1)
                if self.expert_weight_sharing:
                    expert_input = self.adapters[route_index](expert_input)
                    expert = self.experts[0]
                else:
                    expert = self.experts[route_index]
                expert_output = expert(hidden_states=expert_input, **kwargs)
            elif self.execution_mode == "top2_adapters":
                pair = self.route_pairs[route_index]
                route_embedding = self.route_embeddings[list(pair)].mean(dim=0)
                expert_input = expert_input + route_embedding.to(expert_input.dtype).view(1, 1, -1)
                adapter_update = torch.zeros_like(expert_input)
                for expert_index in pair:
                    adapted = self.adapters[expert_index](expert_input)
                    gate = torch.sigmoid(self.adapter_gate_logits[expert_index]).to(expert_input.dtype)
                    adapter_update = adapter_update + gate * (adapted - expert_input)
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
                gain = route_gains.index_select(0, batch_indices).to(expert_output.dtype)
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
        self.step_embeddings = nn.Parameter(torch.zeros(scratch_steps + 1, hidden_size))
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
        return (self.step_embeddings[step] + self.mode_embeddings[mode]).to(dtype).view(1, 1, -1)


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
            raise ValueError("support pooling must be one of: mean, mean_max, query_attention")
        self.vocab_size = vocab_size
        self.diffmap = diffmap
        self.pooling = pooling
        # Optional; filled by RecursiveReasoningCore after construction so the
        # encoder can suppress MASK×color transition features under corruption.
        self.mask_token_id: int | None = None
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
            self.query_residual_projection = nn.Linear(pair_vector_dim, pair_vector_dim)
        project_input_dim = 2 * pair_vector_dim if pooling == "mean_max" else pair_vector_dim
        self.project = nn.Sequential(
            nn.Linear(project_input_dim, 2 * channels),
            nn.GELU(),
            nn.Linear(2 * channels, hidden_size),
        )
        self.no_support = nn.Parameter(torch.zeros(hidden_size))
        self.output_scale = hidden_size**-0.5

    def _encode_pair_grid(
        self,
        inputs: torch.Tensor,
        labels: torch.Tensor,
        *,
        include_diffmap: bool,
        mask_token_id: int | None = None,
    ) -> torch.Tensor:
        input_tokens = self.token_embedding(inputs.to(torch.long))
        label_tokens = self.token_embedding(labels.to(torch.long))
        features = [input_tokens, label_tokens]
        if self.transition_embedding is not None:
            if include_diffmap:
                # MASK on either side is not a genuine color transition: zero
                # the transition embedding and the changed channel so partial
                # support corruption cannot invent edit evidence.
                transition_ids = inputs.to(torch.long) * self.vocab_size + labels.to(torch.long)
                transition = self.transition_embedding(transition_ids)
                changed = (inputs != labels).to(transition.dtype).unsqueeze(-1)
                if mask_token_id is not None:
                    both_known = inputs.ne(mask_token_id) & labels.ne(mask_token_id)
                    known = both_known.to(transition.dtype).unsqueeze(-1)
                    transition = transition * known
                    changed = changed * known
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
            mask_token_id=self.mask_token_id,
        )
        pair_grid = pair_grid.view(batch_size * support_count, grid_size, grid_size, -1).permute(0, 3, 1, 2)
        pair_vectors = self.pair_encoder(pair_grid).flatten(1)
        pair_vectors = pair_vectors.view(batch_size, support_count, -1)

        weights = valid_support.to(pair_vectors.dtype).unsqueeze(-1)
        counts = weights.sum(dim=1).clamp_min(1)
        mean_pooled = (pair_vectors * weights).sum(dim=1) / counts
        if self.pooling == "mean":
            pooled = mean_pooled
        elif self.pooling == "mean_max":
            floor = torch.finfo(pair_vectors.dtype).min
            max_pooled = pair_vectors.masked_fill(~valid_support.unsqueeze(-1), floor)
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
                mask_token_id=self.mask_token_id,
            )
            query_grid = query_grid.view(batch_size, grid_size, grid_size, -1).permute(0, 3, 1, 2)
            query_vector = self.pair_encoder(query_grid).flatten(1)
            query = F.normalize(self.query_projection(query_vector).to(torch.float32), dim=-1)
            keys = F.normalize(self.key_projection(pair_vectors).to(torch.float32), dim=-1)
            scores = 4.0 * (keys * query.unsqueeze(1)).sum(dim=-1)
            scores = scores.masked_fill(~valid_support, -1e4)
            attention = torch.softmax(scores, dim=1)
            attention = attention * valid_support.to(attention.dtype)
            attention = attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-6)
            attended = (self.value_projection(pair_vectors) * attention.unsqueeze(-1)).sum(dim=1)
            query_residual = torch.tanh(self.query_residual_projection(query_vector))
            pooled = (mean_pooled + attended + 0.25 * query_residual) / math.sqrt(2.0625)
        task_vector = self.project(pooled) * self.output_scale
        has_support = valid_support.any(dim=1, keepdim=True)
        return torch.where(has_support, task_vector, self.no_support.unsqueeze(0))


class RecursiveReasoningCore(nn.Module):
    """Core recurrence model (embeddings, heads, and recurrent block)."""

    def __init__(self, config: RecursiveReasoningConfig) -> None:
        super().__init__()
        self.config = config
        controller_modes = {
            "none",
            "option_critic",
            "adaptive_depth",
            "branching",
        }
        if self.config.routed_loop_controller_mode not in controller_modes:
            raise ValueError(
                "routed_loop_controller_mode must be 'none', 'option_critic', 'adaptive_depth', or 'branching'"
            )
        active_routing_families = sum(
            (
                self.config.routed_num_experts > 0,
                self.config.route_loop_num_experts > 0,
                self.config.routed_loop_controller_mode != "none",
            )
        )
        if active_routing_families > 1:
            raise ValueError(
                "R²LM block routing, RouteLoop token routing, and the routed loop controller are mutually exclusive"
            )
        if self.config.route_loop_num_experts < 0:
            raise ValueError("route_loop_num_experts must be nonnegative")
        if self.config.route_loop_num_experts == 1:
            raise ValueError("route_loop_num_experts must be zero or at least two")
        if self.config.route_loop_router_balance_weight < 0:
            raise ValueError("route_loop_router_balance_weight must be nonnegative")
        if self.config.route_loop_router_z_weight < 0:
            raise ValueError("route_loop_router_z_weight must be nonnegative")
        if self.config.routed_loop_controller_num_options < 2:
            raise ValueError("routed_loop_controller_num_options must be at least two")
        for field_name in (
            "routed_loop_controller_rank",
            "routed_loop_controller_microsteps",
            "routed_loop_controller_option_dwell",
        ):
            if getattr(self.config, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")
        if self.config.routed_loop_controller_temperature <= 0:
            raise ValueError(
                "routed_loop_controller_temperature must be positive"
            )
        if self.config.routed_loop_controller_active_tokens < 0:
            raise ValueError(
                "routed_loop_controller_active_tokens must be nonnegative"
            )
        if (
            self.config.routed_loop_controller_active_tokens > 0
            and self.config.routed_loop_controller_active_token_rank <= 0
        ):
            raise ValueError(
                "routed_loop_controller_active_token_rank must be positive"
            )
        if self.config.routed_loop_controller_active_token_temperature <= 0:
            raise ValueError(
                "routed_loop_controller_active_token_temperature must be "
                "positive"
            )
        if self.config.routed_loop_controller_active_token_workspace_kind not in {
            "coupled",
            "factorized_aligned",
        }:
            raise ValueError("unknown active-token workspace kind")
        if (
            self.config.routed_loop_controller_active_token_workspace_kind
            == "factorized_aligned"
            and not self.config
            .routed_loop_controller_active_token_pretrained_checkpoint
        ):
            raise ValueError(
                "factorized aligned workspace requires a pretrained checkpoint"
            )
        if not -1 <= (
            self.config.routed_loop_controller_active_token_forced_opcode
        ) < 4:
            raise ValueError(
                "routed_loop_controller_active_token_forced_opcode must be "
                "-1 or an opcode index"
            )
        if (
            self.config.routed_loop_controller_active_tokens == 0
            and self.config
            .routed_loop_controller_active_token_forced_opcode != -1
        ):
            raise ValueError("a forced opcode requires active tokens")
        oracle_fields = (
            self.config
            .routed_loop_controller_active_token_oracle_write_token,
            self.config
            .routed_loop_controller_active_token_oracle_write_call,
            self.config
            .routed_loop_controller_active_token_oracle_write_microstep,
        )
        oracle_enabled = any(value >= 0 for value in oracle_fields)
        if oracle_enabled and not all(value >= 0 for value in oracle_fields):
            raise ValueError(
                "active-token oracle requires token, call, and microstep"
            )
        if (
            oracle_enabled
            and self.config.routed_loop_controller_active_tokens == 0
        ):
            raise ValueError("active-token oracle requires active tokens")
        if (
            oracle_enabled
            and self.config
            .routed_loop_controller_active_token_forced_opcode != -1
        ):
            raise ValueError(
                "active-token oracle cannot be combined with a forced opcode"
            )
        if (
            oracle_enabled
            and self.config
            .routed_loop_controller_active_token_oracle_write_token
            >= self.config.routed_loop_controller_active_tokens
        ):
            raise ValueError("active-token oracle token is out of range")
        if (
            oracle_enabled
            and self.config
            .routed_loop_controller_active_token_oracle_write_microstep
            >= self.config.routed_loop_controller_microsteps
        ):
            raise ValueError("active-token oracle microstep is out of range")
        if not 0 < self.config.routed_loop_controller_budget_target <= 1:
            raise ValueError("routed_loop_controller_budget_target must be in (0, 1]")
        for field_name in (
            "routed_loop_controller_balance_weight",
            "routed_loop_controller_z_weight",
            "routed_loop_controller_budget_weight",
            "routed_loop_controller_policy_loss_weight",
            "routed_loop_controller_value_loss_weight",
            "routed_loop_controller_entropy_loss_weight",
            "routed_loop_controller_active_token_balance_weight",
        ):
            if getattr(self.config, field_name) < 0:
                raise ValueError(f"{field_name} must be nonnegative")
        if (
            self.config.routed_loop_controller_policy_loss_weight > 0
            and not self.config.routed_loop_controller_stochastic_policy
        ):
            raise ValueError(
                "routed loop controller policy loss requires sampled "
                "categorical actions"
            )
        if (
            self.config.routed_loop_controller_stochastic_policy
            and self.config.routed_loop_controller_mode == "none"
        ):
            raise ValueError(
                "routed loop stochastic policy requires an active controller"
            )
        if (
            self.config.routed_loop_controller_clock_film
            and self.config.routed_loop_controller_mode == "none"
        ):
            raise ValueError(
                "routed loop clock FiLM requires an active controller"
            )
        if (
            self.config.routed_loop_controller_active_tokens > 0
            and self.config.routed_loop_controller_mode == "none"
        ):
            raise ValueError(
                "active tokens require an active routed loop controller"
            )
        if self.config.routed_loop_controller_forced_route < -1:
            raise ValueError("routed_loop_controller_forced_route must be -1 or an option index")
        if self.config.routed_loop_controller_forced_route >= self.config.routed_loop_controller_num_options:
            raise ValueError("routed_loop_controller_forced_route is outside the option bank")
        if self.config.routed_loop_controller_mode == "none" and self.config.routed_loop_controller_forced_route != -1:
            raise ValueError("routed_loop_controller_forced_route requires an active controller")
        if (
            self.config.routed_loop_controller_forced_route >= 0
            and self.config.routed_loop_controller_policy_loss_weight > 0
        ):
            raise ValueError(
                "forced controller routes cannot train a sampled policy loss"
            )
        if self.config.refinement_memory_update_mode not in {
            "static",
            "recurrent",
            "grounded",
            "carrier_grounded",
        }:
            raise ValueError(
                "refinement_memory_update_mode must be 'static', 'recurrent', "
                "'grounded', or 'carrier_grounded'"
            )
        for field_name in (
            "refinement_memory_num_atoms",
            "refinement_memory_atom_rank",
            "refinement_memory_active_atoms",
            "refinement_memory_update_rank",
        ):
            if getattr(self.config, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")
        if (
            self.config.refinement_memory_active_atoms
            > self.config.refinement_memory_num_atoms
        ):
            raise ValueError(
                "refinement_memory_active_atoms cannot exceed num_atoms"
            )
        for field_name in (
            "refinement_memory_temperature",
            "refinement_memory_update_scale",
        ):
            value = float(getattr(self.config, field_name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field_name} must be finite and positive")
        if self.config.refinement_memory_atoms and not self.config.support_context:
            raise ValueError(
                "refinement memory atoms require support_context=true"
            )
        if (
            self.config.refinement_memory_suppress_support_prefix
            and not self.config.refinement_memory_atoms
        ):
            raise ValueError(
                "support-prefix suppression requires refinement memory atoms"
            )
        prefix_dropout = float(
            self.config.refinement_memory_support_prefix_dropout
        )
        if not math.isfinite(prefix_dropout) or not 0 <= prefix_dropout <= 1:
            raise ValueError(
                "refinement_memory_support_prefix_dropout must be finite and "
                "in [0, 1]"
            )
        if (
            self.config.refinement_memory_support_prefix_dropout_warmup_steps
            < 0
        ):
            raise ValueError(
                "refinement memory prefix-dropout warmup must be nonnegative"
            )
        carrier_weight = float(
            self.config.refinement_memory_carrier_aux_weight
        )
        if not math.isfinite(carrier_weight) or carrier_weight < 0:
            raise ValueError(
                "refinement_memory_carrier_aux_weight must be finite and "
                "nonnegative"
            )
        alignment_weight = float(
            self.config.refinement_memory_alignment_weight
        )
        if not math.isfinite(alignment_weight) or alignment_weight < 0:
            raise ValueError(
                "refinement_memory_alignment_weight must be finite and "
                "nonnegative"
            )
        alignment_margin = float(
            self.config.refinement_memory_alignment_margin
        )
        if not math.isfinite(alignment_margin) or alignment_margin < 0:
            raise ValueError(
                "refinement_memory_alignment_margin must be finite and "
                "nonnegative"
            )
        if (
            alignment_weight > 0
            and not self.config.refinement_memory_alignment_duplicate_wrong_stream
        ):
            raise ValueError(
                "positive refinement-memory alignment weight requires the "
                "duplicated wrong-code stream"
            )
        support_probe_weight = float(
            self.config.refinement_memory_support_probe_aux_weight
        )
        if not math.isfinite(support_probe_weight) or support_probe_weight < 0:
            raise ValueError(
                "refinement_memory_support_probe_aux_weight must be finite "
                "and nonnegative"
            )
        grounded_step_scale = float(
            self.config.refinement_memory_grounded_step_scale
        )
        if not math.isfinite(grounded_step_scale) or grounded_step_scale <= 0:
            raise ValueError(
                "refinement_memory_grounded_step_scale must be finite and "
                "positive"
            )
        if self.config.refinement_memory_support_probe:
            for field_name in (
                "refinement_memory_support_probe_width",
                "refinement_memory_support_probe_layers",
                "refinement_memory_support_probe_heads",
            ):
                if getattr(self.config, field_name) <= 0:
                    raise ValueError(f"{field_name} must be positive")
            if (
                self.config.refinement_memory_support_probe_width
                % self.config.refinement_memory_support_probe_heads
                != 0
            ):
                raise ValueError(
                    "refinement memory support-probe width must be divisible "
                    "by its head count"
                )
        if (
            support_probe_weight > 0
            and not self.config.refinement_memory_support_probe
        ):
            raise ValueError(
                "support-probe auxiliary loss requires the support probe"
            )
        if (
            self.config.refinement_memory_update_mode == "grounded"
            and not self.config.refinement_memory_support_probe
        ):
            raise ValueError(
                "grounded refinement memory requires the support probe"
            )
        if (
            (
                prefix_dropout > 0
                or carrier_weight > 0
                or support_probe_weight > 0
                or self.config.refinement_memory_support_probe
                or self.config.refinement_memory_shuffle_code_at_eval
                or self.config.refinement_memory_disable_read_at_eval
                or self.config.refinement_memory_constant_code_at_eval
                or self.config.refinement_memory_alignment_duplicate_wrong_stream
                or alignment_weight > 0
                or self.config.refinement_memory_c0_support_limit_at_eval > 0
            )
            and not self.config.refinement_memory_atoms
        ):
            raise ValueError(
                "refinement-memory carrier controls require refinement "
                "memory atoms"
            )
        if (
            self.config.refinement_memory_constant_code_at_eval
            and self.config.refinement_memory_shuffle_code_at_eval
        ):
            raise ValueError(
                "constant-code and shuffled-code evaluation controls are "
                "mutually exclusive"
            )
        if self.config.refinement_memory_c0_support_limit_at_eval < 0:
            raise ValueError(
                "refinement_memory_c0_support_limit_at_eval must be "
                "nonnegative"
            )
        if (
            self.config.refinement_memory_atoms
            and self.config.refinement_memory_update_mode
            in {"recurrent", "grounded", "carrier_grounded"}
            and self.config.H_cycles < 2
        ):
            raise ValueError(
                "recurrent refinement memory requires at least two H cycles"
            )
        if self.config.loop_attention_key_dim < 0:
            raise ValueError("loop_attention_key_dim must be nonnegative")
        if self.config.loop_attention_key_dim > self.config.hidden_size:
            raise ValueError("loop_attention_key_dim cannot exceed hidden_size")
        if self.config.loop_attention_history_scope not in {"full", "mode"}:
            raise ValueError("loop_attention_history_scope must be 'full' or 'mode'")
        if self.config.loop_attention_max_history < 0:
            raise ValueError("loop_attention_max_history must be nonnegative")
        if self.config.loop_attention_conditioned and not self.config.loop_attention_residual:
            raise ValueError("conditioned loop attention requires loop attention residuals")
        if self.config.predictive_coding_rank <= 0:
            raise ValueError("predictive_coding_rank must be positive")
        if self.config.predictive_coding_aux_weight < 0:
            raise ValueError("predictive_coding_aux_weight must be nonnegative")
        if self.config.predictive_coding_error_context and not self.config.predictive_coding_residual:
            raise ValueError("predictive error context requires predictive coding")
        if self.config.dense_source_fusion_mode not in {
            "none",
            "role_separated",
            "summed_state",
        }:
            raise ValueError("dense_source_fusion_mode must be 'none', 'role_separated', or 'summed_state'")
        if self.config.dense_source_fusion_rank <= 0:
            raise ValueError("dense_source_fusion_rank must be positive")
        if self.config.dense_local_contrast_mode not in {
            "none",
            "grid",
            "permuted_grid",
            "flat_1d",
        }:
            raise ValueError("dense_local_contrast_mode must be 'none', 'grid', 'permuted_grid', or 'flat_1d'")
        if self.config.dense_input_shape_prior_mode not in {
            "none",
            "full",
            "eos_only",
            "interior_only",
        }:
            raise ValueError("dense_input_shape_prior_mode must be 'none', 'full', 'eos_only', or 'interior_only'")
        if self.config.recurrent_layer_schedule not in {
            "all",
            "alternating_pairs",
            "cyclic_single",
            "reversive_pairs",
            "staggered_single_pair",
            "permutative_pairs",
            "forward_reverse_pair",
        }:
            raise ValueError("unsupported recurrent_layer_schedule")
        if self.config.recurrent_layer_inference_schedule not in {
            "same",
            "forward_only",
        }:
            raise ValueError("recurrent_layer_inference_schedule must be 'same' or 'forward_only'")
        if (
            self.config.recurrent_layer_inference_schedule == "forward_only"
            and self.config.recurrent_layer_schedule
            not in {
                "reversive_pairs",
                "forward_reverse_pair",
            }
        ):
            raise ValueError("forward_only recurrent-layer inference requires a two-layer reverse schedule")
        for name in (
            "training_scratchpad_noise_std",
            "inference_scratchpad_noise_std",
            "training_recurrent_weight_noise_relative_std",
        ):
            value = getattr(self.config, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.config.training_recurrent_weight_noise_seed < 0:
            raise ValueError("training_recurrent_weight_noise_seed must be nonnegative")
        for name in (
            "training_recurrent_weight_noise_schedule_offset_step",
            "training_recurrent_weight_noise_warmup_steps",
            "training_recurrent_weight_noise_anneal_start_step",
            "training_recurrent_weight_noise_anneal_end_step",
            "training_recurrent_weight_noise_noisy_think_cycles",
            "focal_loss_start_step",
            "focal_loss_ramp_steps",
        ):
            if getattr(self.config, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if (
            self.config.training_recurrent_weight_noise_anneal_end_step
            and self.config.training_recurrent_weight_noise_anneal_end_step
            <= self.config.training_recurrent_weight_noise_anneal_start_step
        ):
            raise ValueError("weight-noise anneal end must exceed its start")
        if not math.isfinite(self.config.focal_loss_gamma) or self.config.focal_loss_gamma < 0:
            raise ValueError("focal_loss_gamma must be finite and nonnegative")
        if self.config.adversarial_assistant_mode not in {
            "none",
            "assistant_only",
            "attack_only",
            "aar",
        }:
            raise ValueError("adversarial_assistant_mode must be 'none', 'assistant_only', 'attack_only', or 'aar'")
        if self.config.adversarial_assistant_rank <= 0:
            raise ValueError("adversarial_assistant_rank must be positive")
        for name in (
            "adversarial_assistant_epsilon",
            "adversarial_assistant_grl_weight",
        ):
            value = getattr(self.config, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 <= self.config.adversarial_assistant_attack_probability <= 1:
            raise ValueError("adversarial_assistant_attack_probability must be in [0, 1]")
        if self.config.adversarial_assistant_warmup_steps < 0:
            raise ValueError("adversarial_assistant_warmup_steps must be nonnegative")
        if self.config.observed_innovation_rank <= 0:
            raise ValueError("observed_innovation_rank must be positive")
        if (
            not math.isfinite(self.config.observed_innovation_aux_weight)
            or self.config.observed_innovation_aux_weight < 0
        ):
            raise ValueError("observed_innovation_aux_weight must be finite and nonnegative")
        if self.config.input_denoising:
            if self.config.input_denoising_channels <= 0:
                raise ValueError("input_denoising_channels must be positive")
            if self.config.input_denoising_blocks <= 0:
                raise ValueError("input_denoising_blocks must be positive")
            if self.config.input_denoising_feedback_rank <= 0:
                raise ValueError("input_denoising_feedback_rank must be positive")
            if self.config.input_denoising_candidate_fusion_blocks <= 0:
                raise ValueError("input_denoising_candidate_fusion_blocks must be positive")
            if (
                not math.isfinite(self.config.input_denoising_candidate_contrastive_weight)
                or self.config.input_denoising_candidate_contrastive_weight < 0
            ):
                raise ValueError("input_denoising_candidate_contrastive_weight must be finite and nonnegative")
            if (
                not math.isfinite(self.config.input_denoising_candidate_contrastive_margin)
                or self.config.input_denoising_candidate_contrastive_margin < 0
            ):
                raise ValueError("input_denoising_candidate_contrastive_margin must be finite and nonnegative")
            if (
                self.config.input_denoising_candidate_contrastive_weight > 0
                and not self.config.input_denoising_candidate_conditioning
            ):
                raise ValueError("candidate contrastive input denoising requires candidate conditioning")
            if not math.isfinite(self.config.input_denoising_aux_weight) or self.config.input_denoising_aux_weight < 0:
                raise ValueError("input_denoising_aux_weight must be finite and nonnegative")
            if not 0.0 <= self.config.input_denoising_clean_probability <= 1.0:
                raise ValueError("input_denoising_clean_probability must be in [0, 1]")
            if not (
                math.isfinite(self.config.input_denoising_anneal_start_fraction)
                and 0.0 <= self.config.input_denoising_anneal_start_fraction <= 1.0
            ):
                raise ValueError("input_denoising_anneal_start_fraction must be finite and in [0, 1]")
            if not (
                math.isfinite(self.config.input_denoising_anneal_end_fraction)
                and 0.0 <= self.config.input_denoising_anneal_end_fraction <= 1.0
            ):
                raise ValueError("input_denoising_anneal_end_fraction must be finite and in [0, 1]")
            if self.config.input_denoising_anneal_start_fraction > self.config.input_denoising_anneal_end_fraction:
                raise ValueError(
                    "input_denoising_anneal_start_fraction must not exceed input_denoising_anneal_end_fraction"
                )
            if not self.config.input_denoising_mask_rates:
                raise ValueError("input_denoising_mask_rates must be non-empty when input_denoising is enabled")
            if any(
                (not math.isfinite(rate)) or rate < 0.0 or rate > 1.0 for rate in self.config.input_denoising_mask_rates
            ):
                raise ValueError("input_denoising_mask_rates entries must be finite in [0, 1]")
            if (
                not math.isfinite(self.config.input_denoising_context_consistency_weight)
                or self.config.input_denoising_context_consistency_weight < 0
            ):
                raise ValueError("input_denoising_context_consistency_weight must be finite and nonnegative")
            if self.config.input_denoising_context_consistency_weight > 0:
                if not self.config.input_denoising_support_mask_rates:
                    raise ValueError(
                        "input_denoising_support_mask_rates must be non-empty when context consistency is enabled"
                    )
                if any(
                    (not math.isfinite(rate)) or rate < 0.0 or rate > 1.0
                    for rate in self.config.input_denoising_support_mask_rates
                ):
                    raise ValueError("input_denoising_support_mask_rates entries must be finite in [0, 1]")
                if not (
                    self.config.input_denoising_support_corrupt_inputs
                    or self.config.input_denoising_support_corrupt_labels
                ):
                    raise ValueError("context consistency requires corrupting support inputs and/or labels")
        if self.config.adversarial_assistant_mode != "none" and (
            self.config.routed_num_experts > 0
            or self.config.route_loop_num_experts > 0
            or self.config.routed_loop_controller_mode != "none"
        ):
            raise ValueError("adversarial-assistant recurrence requires the dense non-routed recurrent block")
        if self.config.routed_num_experts > 0 and self.config.recurrent_layer_schedule != "all":
            raise ValueError("scheduled dense recurrence is incompatible with routed layers")
        if self.config.recurrent_layer_microcycles <= 0:
            raise ValueError("recurrent_layer_microcycles must be positive")
        if self.config.recurrent_layer_microcycle_scope not in {
            "all",
            "last",
        }:
            raise ValueError("recurrent_layer_microcycle_scope must be 'all' or 'last'")
        if self.config.routed_num_experts > 0 and self.config.recurrent_layer_microcycles != 1:
            raise ValueError("per-layer microcycles are supported only by dense blocks")
        if self.config.recurrent_layer_schedule == "alternating_pairs" and self.config.L_layers != 4:
            raise ValueError("alternating_pairs requires L_layers=4")
        if self.config.recurrent_layer_schedule == "cyclic_single" and self.config.L_layers < 2:
            raise ValueError("cyclic_single requires at least two stored layers")
        if (
            self.config.recurrent_layer_schedule
            in {
                "reversive_pairs",
                "staggered_single_pair",
                "forward_reverse_pair",
            }
            and self.config.L_layers != 2
        ):
            raise ValueError(f"{self.config.recurrent_layer_schedule} requires L_layers=2")
        if self.config.recurrent_layer_schedule == "permutative_pairs" and self.config.L_layers != 3:
            raise ValueError("permutative_pairs requires L_layers=3")
        if self.config.recurrent_layer_schedule != "all" and self.config.recurrent_interlayer_bias:
            raise ValueError("scheduled dense recurrence is incompatible with recurrent interlayer bias")
        if self.config.dense_edit_logit_prior and not self.config.support_context:
            raise ValueError(
                "dense edit-logit prior requires support_context"
            )
        if self.config.support_role_terminal_prior and not self.config.support_context:
            raise ValueError("support role terminal prior requires support_context")
        if self.config.support_role_terminal_prior and self.config.dense_edit_logit_prior:
            raise ValueError(
                "support role terminal prior and dense edit prior are mutually exclusive"
            )
        if self.config.support_role_terminal_prior and (
            not self.config.support_role_terminal_synthetic_checkpoint
            or not self.config.support_role_terminal_binder_checkpoint
        ):
            raise ValueError(
                "support role terminal prior requires synthetic and binder checkpoints"
            )
        if self.config.support_role_terminal_force_zero and not self.config.support_role_terminal_prior:
            raise ValueError(
                "support_role_terminal_force_zero requires support_role_terminal_prior"
            )
        if self.config.dense_edit_logit_prior_mode not in {
            "support_with_copy_fallback",
            "observed_only_neutral",
            "identity_copy_only",
        }:
            raise ValueError(
                "dense_edit_logit_prior_mode must be "
                "'support_with_copy_fallback', "
                "'observed_only_neutral', or 'identity_copy_only'"
            )
        if (
            self.config.dense_edit_logit_prior_mode != "support_with_copy_fallback"
            and not self.config.dense_edit_logit_prior
        ):
            raise ValueError("a non-default dense_edit_logit_prior_mode requires dense_edit_logit_prior")
        if (
            self.config.dense_grid_rope_residual or self.config.dense_grid_rope_fixed_mix >= 0
        ) and self.config.pos_encodings != "rope":
            raise ValueError("dense grid RoPE residual requires rope position encodings")
        if self.config.dense_grid_rope_fixed_mix != -1.0 and not 0.0 <= self.config.dense_grid_rope_fixed_mix <= 1.0:
            raise ValueError("dense_grid_rope_fixed_mix must be -1 or between zero and one")
        if self.config.dense_grid_rope_fixed_mode not in {
            "raw",
            "unit",
            "amplitude_1d",
        }:
            raise ValueError("dense_grid_rope_fixed_mode must be 'raw', 'unit', or 'amplitude_1d'")
        if self.config.dense_grid_rope_fixed_mix < 0 and self.config.dense_grid_rope_fixed_mode != "raw":
            raise ValueError("non-raw dense_grid_rope_fixed_mode requires a fixed mix")
        if (
            not math.isfinite(self.config.dense_grid_rope_fixed_amplitude_power)
            or self.config.dense_grid_rope_fixed_amplitude_power < 0
        ):
            raise ValueError("dense_grid_rope_fixed_amplitude_power must be finite and nonnegative")
        if (
            self.config.dense_grid_rope_fixed_mode != "amplitude_1d"
            and self.config.dense_grid_rope_fixed_amplitude_power != 1.0
        ):
            raise ValueError("a non-default dense_grid_rope_fixed_amplitude_power requires amplitude_1d mode")
        if self.config.dense_grid_rope_residual and self.config.dense_grid_rope_fixed_mix >= 0:
            raise ValueError("learned and fixed dense grid RoPE are mutually exclusive")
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
            raise ValueError("routed_execution_mode must be 'single', 'top2_adapters', or 'leave_one_out'")
        if self.config.routed_route_granularity not in {"batch", "example"}:
            raise ValueError("routed_route_granularity must be 'batch' or 'example'")
        if (
            self.config.routed_training_strategy in {"capacity_learned", "group_capacity_learned"}
            and self.config.routed_route_granularity != "example"
        ):
            raise ValueError("capacity routing requires example-level granularity")
        if not 0 <= self.config.routed_router_exploration_prob <= 1:
            raise ValueError("routed_router_exploration_prob must be between zero and one")
        if self.config.routed_router_bootstrap_steps < 0:
            raise ValueError("routed_router_bootstrap_steps must be nonnegative")
        if self.config.routed_router_bias_update_rate < 0:
            raise ValueError("routed_router_bias_update_rate must be nonnegative")
        if self.config.routed_adapter_eval_scale < 0:
            raise ValueError("routed_adapter_eval_scale must be nonnegative")
        if self.config.routed_inference_soft_temperature <= 0:
            raise ValueError("routed_inference_soft_temperature must be positive")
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
            raise ValueError("routed_inference_strategy must be 'learned', 'random', or a balanced inference ensemble")
        if self.config.routed_intermediate_loss_weight < 0:
            raise ValueError("routed_intermediate_loss_weight must be nonnegative")
        elastic_depths = tuple(self.config.elastic_recurrence_depths)
        elastic_schedule = tuple(self.config.elastic_recurrence_schedule)
        if any(depth <= 0 for depth in elastic_depths):
            raise ValueError("elastic_recurrence_depths must contain positive values")
        if len(set(elastic_depths)) != len(elastic_depths):
            raise ValueError("elastic_recurrence_depths must not contain duplicates")
        if elastic_schedule and not elastic_depths:
            raise ValueError("elastic_recurrence_schedule requires elastic_recurrence_depths")
        if any(depth <= 0 for depth in elastic_schedule):
            raise ValueError("elastic_recurrence_schedule must contain positive values")
        if any(depth not in elastic_depths for depth in elastic_schedule):
            raise ValueError("elastic_recurrence_schedule must use configured elastic depths")
        for field_name in (
            "elastic_intermediate_loss_weight",
            "elastic_ilsd_weight",
        ):
            value = float(getattr(self.config, field_name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field_name} must be finite and nonnegative")
        if self.config.elastic_ilsd_ramp_steps < 0:
            raise ValueError("elastic_ilsd_ramp_steps must be nonnegative")
        if not math.isfinite(self.config.elastic_ilsd_temperature) or self.config.elastic_ilsd_temperature <= 0:
            raise ValueError("elastic_ilsd_temperature must be finite and positive")
        elastic_training = bool(elastic_depths) or (
            self.config.elastic_intermediate_loss_weight > 0 or self.config.elastic_ilsd_weight > 0
        )
        if elastic_training and active_routing_families:
            raise ValueError("elastic recurrence and ILSD require the dense non-routed core")
        if elastic_training and self.config.routed_intermediate_loss_weight > 0:
            raise ValueError("elastic and routed intermediate objectives are mutually exclusive")
        if self.config.routed_forced_expert < -1:
            raise ValueError("routed_forced_expert must be -1 or nonnegative")
        configured_route_count = self.config.routed_num_experts
        if self.config.routed_execution_mode == "top2_adapters":
            configured_route_count = math.comb(self.config.routed_num_experts, 2)
        if self.config.routed_forced_expert >= configured_route_count and configured_route_count > 0:
            raise ValueError("routed_forced_expert is outside the expert bank")
        if self.config.routed_inference_strategy == "scheduled_fixed":
            if not self.config.routed_inference_fixed_schedule:
                raise ValueError("scheduled_fixed inference requires a nonempty fixed schedule")
            if any(
                route < 0 or route >= configured_route_count for route in self.config.routed_inference_fixed_schedule
            ):
                raise ValueError("routed_inference_fixed_schedule contains an invalid route")
        if self.config.routed_num_experts == 0 and self.config.routed_forced_expert != -1:
            raise ValueError("routed_forced_expert requires routed layers")
        self.masking_scheduler = DiscreteScheduler(
            num_train_timesteps=self.config.diffusion_num_training_steps,
            num_inference_timesteps=self.config.diffusion_num_inference_steps,
            schedule=config.diffusion_schedule,
            noise_type=config.diffusion_noise_type,
            confidence_masking=self.config.diffusion_inference_confidence_masking,
            inference_skew_exponent=(self.config.diffusion_inference_timestep_skew_exponent),
        )
        training_timestep_min = self.config.diffusion_training_timestep_min_fraction
        training_timestep_max = self.config.diffusion_training_timestep_max_fraction
        if not (
            math.isfinite(training_timestep_min)
            and math.isfinite(training_timestep_max)
            and 0.0 <= training_timestep_min < training_timestep_max <= 1.0
        ):
            raise ValueError("diffusion training timestep fractions must satisfy 0 <= min < max <= 1")
        if (
            not math.isfinite(self.config.diffusion_uniform_transition_peak)
            or not 0.0 <= self.config.diffusion_uniform_transition_peak <= 0.2
        ):
            raise ValueError("diffusion_uniform_transition_peak must be in [0, 0.2]")
        if not 0.0 < self.config.diffusion_inference_tau_threshold < 1.0:
            raise ValueError("diffusion_inference_tau_threshold must be strictly between zero and one")
        if self.config.diffusion_inference_tau_budget_multiplier < 1.0:
            raise ValueError("diffusion_inference_tau_budget_multiplier must be at least one")
        if not (
            0.0
            < self.config.diffusion_inference_bacd_lower_threshold
            <= self.config.diffusion_inference_bacd_upper_threshold
            < 1.0
        ):
            raise ValueError("BACD thresholds must satisfy 0 < lower <= upper < 1")
        if (
            not math.isfinite(self.config.diffusion_inference_entropy_budget_value)
            or self.config.diffusion_inference_entropy_budget_value <= 0
        ):
            raise ValueError("diffusion_inference_entropy_budget_value must be positive")
        if (
            not math.isfinite(self.config.diffusion_inference_entropy_temperature_start)
            or self.config.diffusion_inference_entropy_temperature_start <= 0
        ):
            raise ValueError("diffusion_inference_entropy_temperature_start must be positive")
        if (
            not math.isfinite(self.config.diffusion_inference_entropy_temperature_end)
            or self.config.diffusion_inference_entropy_temperature_end <= 0
        ):
            raise ValueError("diffusion_inference_entropy_temperature_end must be positive")
        if (
            not math.isfinite(self.config.diffusion_inference_iddm_lambda)
            or not 0.0 <= self.config.diffusion_inference_iddm_lambda <= 1.0
        ):
            raise ValueError("diffusion_inference_iddm_lambda must be in [0, 1]")
        if (
            not math.isfinite(self.config.diffusion_inference_taps_maximum_scale)
            or self.config.diffusion_inference_taps_maximum_scale < 0
        ):
            raise ValueError("diffusion_inference_taps_maximum_scale must be nonnegative")
        if (
            not math.isfinite(self.config.diffusion_inference_taps_mixing_coefficient)
            or not 0 <= self.config.diffusion_inference_taps_mixing_coefficient <= 1
        ):
            raise ValueError("diffusion_inference_taps_mixing_coefficient must be in [0, 1]")
        if not (
            0
            <= self.config.diffusion_inference_taps_end_remaining_fraction
            < self.config.diffusion_inference_taps_start_remaining_fraction
            <= 1
        ):
            raise ValueError("TAPS remaining-fraction window must satisfy 0 <= end < start <= 1")
        if self.config.diffusion_inference_taps_schedule not in {
            "linear",
            "cosine",
        }:
            raise ValueError("diffusion_inference_taps_schedule must be linear or cosine")
        if (
            not math.isfinite(self.config.diffusion_inference_stability_penalty)
            or self.config.diffusion_inference_stability_penalty < 0
        ):
            raise ValueError("diffusion_inference_stability_penalty must be finite and nonnegative")
        if self.config.diffusion_inference_monotonic_rule not in {
            "none",
            "confidence",
            "margin",
        }:
            raise ValueError("diffusion_inference_monotonic_rule must be none, confidence, or margin")
        enabled_schedulers = sum(
            bool(enabled)
            for enabled in (
                self.config.diffusion_inference_tau_budget,
                self.config.diffusion_inference_bacd,
                self.config.diffusion_inference_entropy_budget,
                self.config.diffusion_inference_confidence_masking,
                self.config.diffusion_inference_running_confidence_remasking,
                self.config.diffusion_inference_monotonic_rule != "none",
                self.config.diffusion_inference_spatial_frontier,
                self.config.diffusion_inference_stability_weighted_decoding,
                self.config.diffusion_inference_iddm,
            )
        )
        if enabled_schedulers > 1:
            raise ValueError(
                "tau-budget, BACD, entropy-budget, IDDM, historical confidence "
                "remasking, running-confidence remasking, monotonic unmasking, "
                "spatial-frontier, and SWD are mutually exclusive"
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
            raise ValueError("token_weight_sharing must be one of 'none', 'input_label', or 'input_label_output'")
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
            if self.config.support_encoder_type in {"conv", "conv_codet5"}:
                self.support_encoder = SupportSetEncoder(
                    vocab_size=self.config.vocab_size,
                    hidden_size=self.config.hidden_size,
                    channels=self.config.support_encoder_channels,
                    diffmap=self.config.support_diffmap,
                    pooling=self.config.support_pooling,
                )
                self.support_encoder.mask_token_id = self.config.mask_token_id
            elif self.config.support_encoder_type == "codet5":
                from models.codet5_support import CodeT5SupportEncoder

                if self.config.support_diffmap:
                    raise ValueError("CodeT5 support encoder does not use support_diffmap")
                if self.config.input_denoising_context_consistency_weight > 0:
                    raise ValueError(
                        "CodeT5 support encoder does not yet support the grid-context consistency auxiliary"
                    )
                self.support_encoder = CodeT5SupportEncoder(
                    model_path=self.config.support_codet5_model_path,
                    hidden_size=self.config.hidden_size,
                    freeze=self.config.support_codet5_freeze,
                    encoder_dtype=self.config.support_codet5_dtype,
                    zero_init_output=self.config.support_codet5_zero_init_output,
                    pooling=self.config.support_codet5_pooling,
                    encoder_microbatch_size=(self.config.support_codet5_encoder_microbatch_size),
                    sort_by_length=self.config.support_codet5_sort_by_length,
                    encoder_layer_limit=(self.config.support_codet5_encoder_layer_limit),
                    encoder_layer_indices=(self.config.support_codet5_encoder_layer_indices),
                    attention_backend=self.config.support_codet5_attention_backend,
                    projection_autocast=(self.config.support_codet5_projection_autocast),
                )
            else:
                raise ValueError("support_encoder_type must be 'conv', 'codet5', or 'conv_codet5'")
            if self.config.support_encoder_type == "conv_codet5":
                from models.codet5_support import CodeT5SupportEncoder

                if self.config.input_denoising_context_consistency_weight > 0:
                    raise ValueError(
                        "CodeT5 residual conditioning does not yet support the grid-context consistency auxiliary"
                    )
                self.support_codet5_encoder = CodeT5SupportEncoder(
                    model_path=self.config.support_codet5_model_path,
                    hidden_size=self.config.hidden_size,
                    freeze=self.config.support_codet5_freeze,
                    encoder_dtype=self.config.support_codet5_dtype,
                    zero_init_output=self.config.support_codet5_zero_init_output,
                    pooling=self.config.support_codet5_pooling,
                    encoder_microbatch_size=(self.config.support_codet5_encoder_microbatch_size),
                    sort_by_length=self.config.support_codet5_sort_by_length,
                    encoder_layer_limit=(self.config.support_codet5_encoder_layer_limit),
                    encoder_layer_indices=(self.config.support_codet5_encoder_layer_indices),
                    attention_backend=self.config.support_codet5_attention_backend,
                    projection_autocast=(self.config.support_codet5_projection_autocast),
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
                raise ValueError("basic_structure_aux already includes change-map prediction")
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
                    self.config.hidden_size * (3 if self.config.routed_step_routing else 2),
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
                recurrent_calls = self.config.H_cycles * (self.config.L_cycles + 1)
                self.router_step_embeddings = nn.Parameter(torch.zeros(recurrent_calls, self.config.hidden_size))
                self.router_mode_embeddings = nn.Parameter(torch.zeros(2, self.config.hidden_size))
        else:
            self.recurrent_block = RecurrentBlock(
                layers=[Layer(self.config, layer_index=layer_index) for layer_index in range(self.config.L_layers)],
                hidden_size=self.config.hidden_size,
                interlayer_bias=self.config.recurrent_interlayer_bias,
                layer_schedule=self.config.recurrent_layer_schedule,
                inference_schedule=(self.config.recurrent_layer_inference_schedule),
                layer_microcycles=self.config.recurrent_layer_microcycles,
                layer_microcycle_scope=(self.config.recurrent_layer_microcycle_scope),
            )
        if self.config.routed_loop_controller_mode != "none":
            self.routed_loop_controller = RoutedLoopController(
                hidden_size=self.config.hidden_size,
                grid_tokens=self.config.seq_len,
                prefix_tokens=self.puzzle_emb_len,
                mode=self.config.routed_loop_controller_mode,
                num_options=self.config.routed_loop_controller_num_options,
                rank=self.config.routed_loop_controller_rank,
                microsteps=self.config.routed_loop_controller_microsteps,
                option_dwell=self.config.routed_loop_controller_option_dwell,
                temperature=self.config.routed_loop_controller_temperature,
                budget_target=self.config.routed_loop_controller_budget_target,
                balance_weight=self.config.routed_loop_controller_balance_weight,
                z_weight=self.config.routed_loop_controller_z_weight,
                budget_weight=self.config.routed_loop_controller_budget_weight,
                clock_film=self.config.routed_loop_controller_clock_film,
                active_tokens=(
                    self.config.routed_loop_controller_active_tokens
                ),
                active_token_rank=(
                    self.config.routed_loop_controller_active_token_rank
                ),
                active_token_temperature=(
                    self.config.routed_loop_controller_active_token_temperature
                ),
                active_token_balance_weight=(
                    self.config
                    .routed_loop_controller_active_token_balance_weight
                ),
                active_token_forced_opcode=(
                    self.config
                    .routed_loop_controller_active_token_forced_opcode
                ),
                active_token_oracle_write_token=(
                    self.config
                    .routed_loop_controller_active_token_oracle_write_token
                ),
                active_token_oracle_write_call=(
                    self.config
                    .routed_loop_controller_active_token_oracle_write_call
                ),
                active_token_oracle_write_microstep=(
                    self.config
                    .routed_loop_controller_active_token_oracle_write_microstep
                ),
                active_token_workspace_kind=(
                    self.config.routed_loop_controller_active_token_workspace_kind
                ),
                active_token_pretrained_checkpoint=(
                    self.config
                    .routed_loop_controller_active_token_pretrained_checkpoint
                ),
                norm_eps=self.config.rms_norm_eps,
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

        # Instantiate optional continuation modules only after every base-model
        # tensor, and restore the active CPU/device RNG afterward.  This keeps
        # both source-model initialization and downstream stochastic data
        # augmentation identical across source-matched experiment arms.
        total_loop_calls = self.config.H_cycles * (self.config.grad_cycles + 1)
        if (
            self.config.refinement_memory_atoms
            or self.config.loop_attention_residual
            or self.config.predictive_coding_residual
            or self.config.dense_edit_logit_prior
            or self.config.support_role_terminal_prior
            or self.config.dense_source_fusion_mode != "none"
            or self.config.dense_local_contrast_mode != "none"
            or self.config.dense_input_shape_prior_mode != "none"
            or self.config.adversarial_assistant_mode != "none"
            or self.config.observed_innovation_assistant
            or self.config.input_denoising
        ):
            module_device = self.decode_init.device
            rng_devices: list[int] = []
            if module_device.type == "cuda":
                rng_devices.append(torch.cuda.current_device() if module_device.index is None else module_device.index)
            with torch.random.fork_rng(devices=rng_devices):
                if self.config.refinement_memory_atoms:
                    self.refinement_memory_atoms = RefinementMemoryAtoms(
                        hidden_size=self.config.hidden_size,
                        prefix_tokens=self.puzzle_emb_len,
                        num_atoms=self.config.refinement_memory_num_atoms,
                        atom_rank=self.config.refinement_memory_atom_rank,
                        active_atoms=self.config.refinement_memory_active_atoms,
                        update_mode=self.config.refinement_memory_update_mode,
                        update_rank=self.config.refinement_memory_update_rank,
                        temperature=self.config.refinement_memory_temperature,
                        update_scale=self.config.refinement_memory_update_scale,
                        grid_tokens=self.config.seq_len,
                        vocab_size=self.config.vocab_size,
                        support_probe=(
                            self.config.refinement_memory_support_probe
                        ),
                        support_probe_width=(
                            self.config.refinement_memory_support_probe_width
                        ),
                        support_probe_layers=(
                            self.config.refinement_memory_support_probe_layers
                        ),
                        support_probe_heads=(
                            self.config.refinement_memory_support_probe_heads
                        ),
                        grounded_step_scale=(
                            self.config.refinement_memory_grounded_step_scale
                        ),
                        norm_eps=self.config.rms_norm_eps,
                    )
                if self.config.loop_attention_residual:
                    self.loop_attention_residual = LoopAttentionResidual(
                        hidden_size=self.config.hidden_size,
                        prefix_tokens=self.puzzle_emb_len,
                        total_loop_calls=total_loop_calls,
                        query_slots=self.config.grad_cycles + 1,
                        key_dim=self.config.loop_attention_key_dim,
                        conditioned=self.config.loop_attention_conditioned,
                        history_scope=self.config.loop_attention_history_scope,
                        max_history=self.config.loop_attention_max_history,
                        norm_eps=self.config.rms_norm_eps,
                    )
                if self.config.predictive_coding_residual:
                    self.predictive_coding_residual = PredictiveCodingResidual(
                        hidden_size=self.config.hidden_size,
                        grid_tokens=self.config.seq_len,
                        prefix_tokens=self.puzzle_emb_len,
                        rank=self.config.predictive_coding_rank,
                        error_context=self.config.predictive_coding_error_context,
                        norm_eps=self.config.rms_norm_eps,
                    )
                if self.config.dense_edit_logit_prior:
                    self.support_edit_logit_prior = SupportEditLogitPrior(
                        hidden_size=self.config.hidden_size,
                        vocab_size=self.config.vocab_size,
                        mask_token_id=self.config.mask_token_id,
                        mode=self.config.dense_edit_logit_prior_mode,
                    )
                if self.config.support_role_terminal_prior:
                    self.support_role_terminal_prior = SupportRoleTerminalPrior(
                        hidden_size=self.config.hidden_size,
                        vocab_size=self.config.vocab_size,
                        mask_token_id=self.config.mask_token_id,
                        synthetic_checkpoint=(
                            self.config.support_role_terminal_synthetic_checkpoint
                        ),
                        binder_checkpoint=(
                            self.config.support_role_terminal_binder_checkpoint
                        ),
                        force_zero=self.config.support_role_terminal_force_zero,
                        mask_mode=self.config.support_role_terminal_mask_mode,
                    )
                if self.config.dense_source_fusion_mode != "none":
                    self.dense_source_fusion = RoleSeparatedDenseFusion(
                        hidden_size=self.config.hidden_size,
                        rank=self.config.dense_source_fusion_rank,
                        mode=self.config.dense_source_fusion_mode,
                        norm_eps=self.config.rms_norm_eps,
                    )
                if self.config.dense_local_contrast_mode != "none":
                    self.dense_local_contrast = DenseLocalContrastResidual(
                        hidden_size=self.config.hidden_size,
                        grid_tokens=self.config.seq_len,
                        prefix_tokens=self.puzzle_emb_len,
                        mode=self.config.dense_local_contrast_mode,
                        norm_eps=self.config.rms_norm_eps,
                    )
                if self.config.dense_input_shape_prior_mode != "none":
                    self.dense_input_shape_prior = DenseInputShapeLogitPrior(
                        hidden_size=self.config.hidden_size,
                        vocab_size=self.config.vocab_size,
                        mask_token_id=self.config.mask_token_id,
                        mode=self.config.dense_input_shape_prior_mode,
                    )
                if self.config.adversarial_assistant_mode != "none":
                    self.adversarial_assistant = AdversarialAssistantRecurrence(
                        hidden_size=self.config.hidden_size,
                        prefix_tokens=self.puzzle_emb_len,
                        rank=self.config.adversarial_assistant_rank,
                        mode=self.config.adversarial_assistant_mode,
                        norm_eps=self.config.rms_norm_eps,
                    )
                if self.config.observed_innovation_assistant:
                    self.observed_innovation_assistant = ObservedCellInnovationAssistant(
                        hidden_size=self.config.hidden_size,
                        rank=self.config.observed_innovation_rank,
                        reconstruction_weight=(self.config.observed_innovation_aux_weight),
                        feedback_enabled=(self.config.observed_innovation_feedback),
                        norm_eps=self.config.rms_norm_eps,
                    )
                if self.config.input_denoising:
                    self.input_denoiser = InputDenoisingAdapter(
                        vocab_size=self.config.vocab_size,
                        task_dim=self.config.hidden_size,
                        hidden_size=self.config.hidden_size,
                        mask_token_id=self.config.mask_token_id,
                        channels=self.config.input_denoising_channels,
                        num_blocks=self.config.input_denoising_blocks,
                        reconstruction_weight=(self.config.input_denoising_aux_weight),
                        feedback_enabled=(self.config.input_denoising_feedback),
                        feedback_rank=(self.config.input_denoising_feedback_rank),
                        candidate_conditioning=(self.config.input_denoising_candidate_conditioning),
                        candidate_fusion_blocks=(self.config.input_denoising_candidate_fusion_blocks),
                        norm_eps=self.config.rms_norm_eps,
                    )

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
                shared_value = (
                    torch.stack(
                        [weight.detach().to(torch.float32) for weight in weights],
                        dim=0,
                    )
                    .mean(dim=0)
                    .to(weights[0].dtype)
                )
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
            and route_step < (self.config.H_cycles - 1) * (self.config.L_cycles + 1)
            and route_override is None
            and self.config.routed_forced_expert < 0
        ):
            # These warm-up calls never receive tournament supervision.  Their
            # deterministic route does not depend on router logits, so avoid
            # ten unnecessary selector MLP evaluations per forward in the c4
            # proxy while retaining a correctly shaped diagnostic tensor.
            if self.config.routed_inference_strategy == "supervised_window_group_warmup_standardized":
                identifiers = batch["puzzle_identifiers"].reshape(-1)
                if identifiers.shape != (batch_size,):
                    raise ValueError("puzzle_identifiers must match routed batch size")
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
                    raise ValueError("cached inference groups do not match batch size")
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
                raise ValueError("step routing requires hidden_states, route_step, and route_mode")
            if not 0 <= route_step < self.router_step_embeddings.shape[0]:
                raise IndexError(f"invalid routed recurrent step {route_step}")
            if route_mode not in (
                RecurrentConditioning.THINK_MODE,
                RecurrentConditioning.WRITE_MODE,
            ):
                raise IndexError(f"invalid routed recurrent mode {route_mode}")
            state_vector = hidden_states[:, self.puzzle_emb_len :].mean(dim=1)
            state_vector = state_vector + self.router_step_embeddings[route_step].to(state_vector.dtype)
            state_vector = state_vector + self.router_mode_embeddings[route_mode].to(state_vector.dtype)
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
                    raise ValueError("a routed schedule requires step-dependent routing")
                if route_indices.shape[0] != batch_size:
                    raise ValueError("routed_layer_indices schedule must have shape [batch, steps]")
                route_indices = route_indices[:, route_step]
            else:
                route_indices = route_indices.reshape(-1)
            if route_indices.shape != (batch_size,):
                raise ValueError("routed_layer_indices must be scalar, [batch], or [batch, steps]")
        else:
            selection_logits = router_logits
            if self.config.routed_training_strategy == "balanced_learned":
                selection_logits = selection_logits + self.router_load_bias
            learned_indices = selection_logits.argmax(dim=-1)
            if self.config.routed_route_granularity == "batch":
                learned_indices = selection_logits.mean(dim=0).argmax().expand(batch_size)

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
                    bootstrap = self.router_training_calls < self.config.routed_router_bootstrap_steps
                    capacity_logits = selection_logits
                    inverse_groups = None
                    if self.config.routed_training_strategy == "group_capacity_learned":
                        inverse_groups = batch.get("_routed_capacity_inverse_groups")
                        groups = batch.get("_routed_capacity_groups")
                        if inverse_groups is None or groups is None:
                            identifiers = batch["puzzle_identifiers"].reshape(-1)
                            if identifiers.shape != (batch_size,):
                                raise ValueError("puzzle_identifiers must have shape [batch]")
                            groups, inverse_groups = torch.unique(
                                identifiers,
                                sorted=True,
                                return_inverse=True,
                            )
                            # A recurrent forward invokes the router many
                            # times with the same batch. Cache grouping tensors
                            # to avoid repeating a GPU sort on every call.
                            batch["_routed_capacity_groups"] = groups
                            batch["_routed_capacity_inverse_groups"] = inverse_groups
                        elif inverse_groups.shape != (batch_size,):
                            raise ValueError("cached puzzle groups do not match batch size")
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
                        capacity_logits = capacity_logits / group_sizes.unsqueeze(1)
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
                    route_indices = self._capacity_constrained_routes(capacity_scores)
                    if inverse_groups is not None:
                        route_indices = route_indices.index_select(
                            0,
                            inverse_groups,
                        )
                else:
                    bootstrap = self.router_training_calls < self.config.routed_router_bootstrap_steps
                    explore = (
                        torch.rand(batch_size, device=router_logits.device) < self.config.routed_router_exploration_prob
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
                            self.config.routed_router_bias_update_rate * ((1.0 / self.routed_choice_count) - route_load)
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
                        torch.arange(batch_size, device=router_logits.device) + self.router_eval_calls,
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
                if self.config.routed_inference_strategy == "group_capacity_learned":
                    group_routes = self._capacity_constrained_routes(
                        group_scores,
                        phase=self.router_eval_calls,
                    )
                    self.router_eval_calls.add_(1)
                elif self.config.routed_inference_strategy == "group_centered_learned":
                    group_routes = (group_scores - group_scores.mean(dim=0, keepdim=True)).argmax(dim=-1)
                elif self.config.routed_inference_strategy == "group_standardized_learned":
                    group_routes = self._standardized_route_scores(group_scores).argmax(dim=-1)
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
                    raise ValueError("supervised-window routing requires step routing")
                gradient_start = (self.config.H_cycles - 1) * (self.config.L_cycles + 1)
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
                    sticky_routes = batch.get("_routed_supervised_window_sticky_routes")
                    if (
                        self.config.routed_inference_strategy == "supervised_window_sticky_standardized"
                        and route_step > gradient_start
                        and sticky_routes is not None
                    ):
                        if sticky_routes.shape != (batch_size,):
                            raise ValueError("cached supervised-window routes do not match batch size")
                        route_indices = sticky_routes
                    else:
                        route_indices = self._standardized_route_scores(selection_logits).argmax(dim=-1)
                        if (
                            self.config.routed_inference_strategy == "supervised_window_sticky_standardized"
                            and route_step == gradient_start
                        ):
                            batch["_routed_supervised_window_sticky_routes"] = route_indices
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
                centered_logits = selection_logits - selection_logits.mean(dim=0, keepdim=True)
                route_indices = centered_logits.argmax(dim=-1)
            elif self.config.routed_inference_strategy == "standardized_learned":
                route_indices = self._standardized_route_scores(selection_logits).argmax(dim=-1)
            else:
                route_indices = learned_indices

        # Internally generated routes are bounded by construction.  Only
        # synchronize CUDA to validate user-supplied/forced overrides.
        if route_override is not None and bool(
            ((route_indices < 0) | (route_indices >= self.routed_choice_count)).any().item()
        ):
            raise ValueError("routed layer index is outside the expert bank")

        route_probabilities = torch.softmax(router_logits, dim=-1)
        selected_probabilities = route_probabilities.gather(
            1,
            route_indices.unsqueeze(1),
        ).squeeze(1)
        route_gains = None
        if self.training and self.config.routed_router_gate_gradient:
            route_gains = selected_probabilities / selected_probabilities.detach().clamp_min(1e-6)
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
            torch.arange(route_count, device=route_scores.device) + phase,
            route_count,
        )
        base_capacity, extra_capacity = divmod(batch_size, route_count)
        assignments = torch.full((batch_size,), -1, device=route_scores.device, dtype=torch.long)
        unassigned = torch.ones(batch_size, device=route_scores.device, dtype=torch.bool)
        for priority in range(route_count - 1):
            capacity = base_capacity + int(priority < extra_capacity)
            if capacity == 0:
                continue
            route_index = route_order[priority]
            scores = route_scores.index_select(1, route_index.reshape(1)).squeeze(1)
            scores = scores.masked_fill(~unassigned, -torch.inf)
            selected = torch.topk(scores, k=capacity, sorted=False).indices
            assignments[selected] = route_index
            unassigned[selected] = False
        assignments[unassigned] = route_order[-1]
        return assignments

    def encode_task(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor | None:
        if self.config.support_context:
            # Training may replace support_* with mildly corrupted demos while
            # clean_support_* holds the teacher view for context consistency.
            if self.config.support_encoder_type == "codet5":
                task_vector = self.support_encoder(
                    batch["support_text_input_ids"],
                    batch["support_text_attention_mask"],
                    batch["support_mask"].to(torch.bool).any(dim=1),
                ).to(self.forward_dtype)
            else:
                task_vector = self.support_encoder(
                    batch["support_inputs"],
                    batch["support_labels"],
                    batch["support_mask"],
                    query_inputs=batch["inputs"],
                ).to(self.forward_dtype)
                if self.config.support_encoder_type == "conv_codet5":
                    codet5_vector = self.support_codet5_encoder(
                        batch["support_text_input_ids"],
                        batch["support_text_attention_mask"],
                        batch["support_mask"].to(torch.bool).any(dim=1),
                    ).to(self.forward_dtype)
                    task_vector = task_vector + codet5_vector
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
            embedding = 0.707106781 * (embedding + self.embed_pos.embedding_weight.to(self.forward_dtype))
        return self.embed_scale * embedding

    def _embed_labels(self, input: torch.Tensor, task_prefix: torch.Tensor | None):
        embedding = self.embed_tokens_labels(input)
        if task_prefix is not None:
            embedding = torch.cat((task_prefix, embedding), dim=-2)

        if self.config.pos_encodings == "learned":
            embedding = 0.707106781 * (embedding + self.embed_pos.embedding_weight.to(self.forward_dtype))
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
        freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half).to(
            timesteps.device
        )
        args = timesteps[:, None].float() * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def _initial_memory_code(
        self,
        task_prefix: torch.Tensor | None,
        batch: Dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        if not hasattr(self, "refinement_memory_atoms"):
            return None
        if task_prefix is None or task_prefix.shape[1] == 0:
            raise RuntimeError(
                "refinement memory requires a support-derived task prefix"
            )
        initial_task_prefix = task_prefix
        support_limit = int(
            self.config.refinement_memory_c0_support_limit_at_eval
        )
        if not self.training and support_limit > 0:
            if batch is None:
                raise ValueError(
                    "limited-support c0 compilation requires the active batch"
                )
            support_mask = batch.get("support_mask")
            if support_mask is None:
                raise KeyError(
                    "limited-support c0 compilation requires support_mask"
                )
            valid = support_mask.to(torch.bool)
            limited_mask = valid & (valid.to(torch.int64).cumsum(dim=1) <= support_limit)
            limited_batch = dict(batch)
            limited_batch["support_mask"] = limited_mask
            initial_task_prefix = self.encode_task(limited_batch)
            if initial_task_prefix is None:
                raise RuntimeError(
                    "limited-support c0 compilation produced no task prefix"
                )
        code = self.refinement_memory_atoms.initialize_code(
            initial_task_prefix[:, 0]
        )
        if batch is not None and "refinement_memory_wrong_code_indices" in batch:
            wrong_indices = batch["refinement_memory_wrong_code_indices"]
            if not self.training:
                raise ValueError(
                    "wrong-code assignment is a training-only intervention"
                )
            if wrong_indices.shape != (code.shape[0],):
                raise ValueError(
                    "refinement-memory wrong-code indices must have shape "
                    "(batch_size,)"
                )
            if wrong_indices.dtype != torch.long:
                raise TypeError(
                    "refinement-memory wrong-code indices must use torch.long"
                )
            if bool(
                ((wrong_indices < 0) | (wrong_indices >= code.shape[0]))
                .any()
                .item()
            ):
                raise ValueError(
                    "refinement-memory wrong-code indices are out of range"
                )
            code = code.index_select(0, wrong_indices)
        if (
            not self.training
            and self.config.refinement_memory_constant_code_at_eval
        ):
            code = torch.zeros_like(code)
        if (
            not self.training
            and self.config.refinement_memory_shuffle_code_at_eval
            and code.shape[0] > 1
        ):
            code = code.roll(shifts=1, dims=0)
        return code

    def _refinement_memory_prefix_keep_mask(
        self,
        task_prefix: torch.Tensor | None,
        batch: Dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        """Resolve the task-coherent post-c0 carrier-forcing mask."""

        if task_prefix is None:
            return None
        batch_size = task_prefix.shape[0]
        if self.config.refinement_memory_suppress_support_prefix:
            return torch.zeros(
                batch_size,
                device=task_prefix.device,
                dtype=torch.bool,
            )
        if (
            self.training
            and self.config.refinement_memory_support_prefix_dropout > 0
        ):
            if batch is None:
                raise ValueError(
                    "carrier-forcing prefix dropout requires batch controls"
                )
            keep = batch.get("refinement_memory_support_prefix_keep")
            if keep is None:
                raise KeyError(
                    "carrier-forcing prefix dropout requires deterministic "
                    "keep controls"
                )
            if keep.shape != (batch_size,):
                raise ValueError(
                    "refinement-memory prefix keep controls must have shape "
                    "(batch_size,)"
                )
            return keep.to(device=task_prefix.device, dtype=torch.bool)
        return torch.ones(
            batch_size,
            device=task_prefix.device,
            dtype=torch.bool,
        )

    def _recurrent_task_prefix(
        self,
        task_prefix: torch.Tensor | None,
        batch: Dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        """Return the prefix visible after optional c0-only compilation."""

        keep = self._refinement_memory_prefix_keep_mask(task_prefix, batch)
        if task_prefix is None or keep is None:
            return task_prefix
        return task_prefix * keep[:, None, None].to(task_prefix.dtype)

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
            memory_code=(
                torch.empty(
                    batch_size,
                    self.config.refinement_memory_num_atoms,
                    dtype=self.forward_dtype,
                )
                if hasattr(self, "refinement_memory_atoms")
                else None
            ),
        )

    def reset_state(self, reset_flag: torch.Tensor, carry: RecurrentState):
        return RecurrentState(
            decode_latent=torch.where(reset_flag.view(-1, 1, 1), self.decode_init, carry.decode_latent),
            scratchpad_latent=torch.where(reset_flag.view(-1, 1, 1), self.scratchpad_init, carry.scratchpad_latent),
            outer_timestep=carry.outer_timestep,
            mask_fraction=carry.mask_fraction,
            memory_code=carry.memory_code,
        )

    def diffusion_state(self, batch, task_prefix: torch.Tensor | None):
        batch_size = batch["labels"].shape[0]
        device = batch["labels"].device
        memory_code = self._initial_memory_code(task_prefix, batch)
        if "refinement_memory_code_override" in batch:
            override = batch["refinement_memory_code_override"]
            expected = (
                batch_size,
                self.config.refinement_memory_num_atoms,
            )
            if override.shape != expected:
                raise ValueError(
                    "refinement_memory_code_override has the wrong shape"
                )
            memory_code = override
        if "routed_decode_latent_override" in batch:
            decode_latent = batch["routed_decode_latent_override"]
            scratchpad_latent = batch["routed_scratchpad_latent_override"]
            expected_shape = (
                batch_size,
                self.config.seq_len + self.puzzle_emb_len,
                self.config.hidden_size,
            )
            if decode_latent.shape != expected_shape:
                raise ValueError("routed_decode_latent_override has the wrong shape")
            if scratchpad_latent.shape != expected_shape:
                raise ValueError("routed_scratchpad_latent_override has the wrong shape")
            return RecurrentState(
                decode_latent=decode_latent,
                scratchpad_latent=scratchpad_latent,
                outer_timestep=torch.zeros(
                    batch_size, device=device, dtype=torch.float32
                ),
                mask_fraction=torch.zeros(
                    batch_size, device=device, dtype=torch.float32
                ),
                memory_code=memory_code,
            )
        safe_labels = batch["labels"].clone()

        safe_labels[safe_labels == IGNORE_LABEL_ID] = 0
        if "drm_training_initial_tokens" in batch:
            initial_tokens = batch["drm_training_initial_tokens"]
            timesteps = batch.get("drm_training_initial_timesteps")
            mask = batch.get("drm_training_initial_mask")
            if initial_tokens.shape != safe_labels.shape:
                raise ValueError("DRM training initial tokens must match label shape")
            if timesteps is None or timesteps.shape != (batch_size,):
                raise ValueError("DRM training initial timesteps must match batch size")
            if mask is None or mask.shape != safe_labels.shape:
                raise ValueError("DRM training initial mask must match labels")
            if mask.dtype != torch.bool:
                raise ValueError("DRM training initial mask must be boolean")
            if (timesteps < 0).any() or (timesteps >= self.masking_scheduler.num_train_timesteps).any():
                raise ValueError("DRM training initial timestep is out of range")
            safe_labels = initial_tokens.to(device=device, dtype=torch.long)
            if (safe_labels < 0).any() or (safe_labels >= self.config.vocab_size).any():
                raise ValueError("DRM training initial token is out of vocabulary")
        else:
            noise = self.masking_scheduler.get_noise(safe_labels, device)

            timestep_count = self.masking_scheduler.num_train_timesteps
            timestep_low = math.ceil(self.config.diffusion_training_timestep_min_fraction * timestep_count)
            timestep_high = math.ceil(self.config.diffusion_training_timestep_max_fraction * timestep_count)
            timesteps = torch.randint(
                timestep_low,
                timestep_high,
                (batch_size,),
                device=device,
            ).long()
            mask_ratios = self.masking_scheduler.get_mask_ratios(timesteps).unsqueeze(-1)
            mask = noise < mask_ratios
            uniform_peak = self.config.diffusion_uniform_transition_peak
            if uniform_peak > 0:
                time_fraction = timesteps.to(torch.float32) / max(
                    self.masking_scheduler.num_train_timesteps - 1,
                    1,
                )
                uniform_ratios = (uniform_peak * 4.0 * time_fraction * (1.0 - time_fraction)).unsqueeze(-1)
                if bool((mask_ratios + uniform_ratios > 1.0 + 1e-6).any()):
                    raise ValueError("MASK plus uniform transition probability exceeds one")
                uniform_transition = (~mask) & (noise < mask_ratios + uniform_ratios)
                random_tokens = torch.randint(
                    0,
                    self.config.vocab_size - 1,
                    safe_labels.shape,
                    device=device,
                    dtype=torch.long,
                )
                clean_before_noise = safe_labels
                safe_labels = torch.where(
                    uniform_transition,
                    random_tokens,
                    safe_labels,
                )
                valid = batch["labels"] != IGNORE_LABEL_ID
                batch["diffusion_uniform_transition_fraction"] = (
                    (uniform_transition & valid).to(torch.float32).mean(dim=-1)
                )
                batch["diffusion_uniform_transition_changed_fraction"] = (
                    (uniform_transition & valid & (safe_labels != clean_before_noise)).to(torch.float32).mean(dim=-1)
                )
            safe_labels = torch.where(
                mask,
                self.config.mask_token_id,
                safe_labels,
            )

        timestep_count = self.masking_scheduler.num_train_timesteps
        batch["diffusion_training_timestep_fraction"] = timesteps.detach().to(torch.float32) / timestep_count
        batch["diffusion_training_mask_ratio"] = (
            self.masking_scheduler.get_mask_ratios(timesteps).detach().to(torch.float32)
        )

        total_embedding = self._embed_labels(
            safe_labels,
            self._recurrent_task_prefix(task_prefix, batch),
        )

        return RecurrentState(
            decode_latent=total_embedding,
            scratchpad_latent=(
                self.scratchpad_init.to(device).expand(batch_size, total_embedding.shape[1], -1).clone()
            ),
            outer_timestep=(timesteps.to(torch.float32) / max(self.masking_scheduler.num_train_timesteps - 1, 1)),
            mask_fraction=mask.to(torch.float32).mean(dim=-1),
            memory_code=memory_code,
        )

    def inference_state(self, batch, task_prefix: torch.Tensor | None):
        batch_size = batch["labels"].shape[0]
        device = batch["labels"].device
        memory_code = self._initial_memory_code(task_prefix, batch)
        if "refinement_memory_code_override" in batch:
            override = batch["refinement_memory_code_override"]
            expected = (
                batch_size,
                self.config.refinement_memory_num_atoms,
            )
            if override.shape != expected:
                raise ValueError(
                    "refinement_memory_code_override has the wrong shape"
                )
            memory_code = override

        masked_tensor = torch.full_like(
            input=batch["labels"],
            fill_value=self.config.mask_token_id,
            dtype=torch.long,
        )

        final_embed = self._embed_labels(
            masked_tensor,
            self._recurrent_task_prefix(task_prefix, batch),
        )

        return RecurrentState(
            decode_latent=final_embed,
            scratchpad_latent=(
                self.scratchpad_init.to(device)
                .expand(batch_size, self.config.seq_len + self.puzzle_emb_len, -1)
                .clone()
            ),
            outer_timestep=torch.ones(
                batch_size, device=device, dtype=torch.float32
            ),
            mask_fraction=torch.ones(
                batch_size, device=device, dtype=torch.float32
            ),
            memory_code=memory_code,
        )

    @torch.no_grad
    def noise_latent(self, latent, scheduler):
        """Add scaled noise to a latent using the provided noise scheduler."""
        batch_size = latent.shape[0]

        if self.config.noise_scaling == "token_embeds":
            embed_w = self.embed_tokens.embedding_weight
            mean = embed_w.mean(dim=0, keepdim=True)
            std = embed_w.std(dim=0, keepdim=True).clamp_min(1e-6)
        elif self.config.noise_scaling == "latents":
            mean = latent.mean(dim=(0, 1), keepdim=True)
            std = latent.std(dim=(0, 1), keepdim=True).clamp_min(1e-6)

        eps = torch.randn_like(latent)
        eps.mul_(std).add_(mean)
        timesteps = torch.randint(
            low=0,
            high=int(scheduler.config.num_train_timesteps * 0.1),
            size=(batch_size,),
            device=latent.device,
            dtype=torch.long,
        )

        return scheduler.add_noise(latent, eps, timesteps)

    def _training_recurrence_schedule(
        self,
        batch: Dict[str, torch.Tensor],
        batch_size: int,
    ) -> tuple[int, int | None, int | None]:
        """Resolve train-only elastic depth and the single retained student."""
        auxiliary_enabled = self.config.elastic_intermediate_loss_weight > 0 or self.config.elastic_ilsd_weight > 0
        configured_depths = tuple(self.config.elastic_recurrence_depths)
        if not self.training or (not configured_depths and not auxiliary_enabled):
            return self.config.grad_cycles, None, None

        depth_controls = batch.get("elastic_recurrence_depth")
        step_controls = batch.get("elastic_recurrence_train_step")
        if depth_controls is None or step_controls is None:
            raise ValueError("elastic recurrence training requires depth and train-step controls")
        expected_shape = (batch_size,)
        if depth_controls.shape != expected_shape:
            raise ValueError("elastic recurrence depth must have shape (batch_size,)")
        if step_controls.shape != expected_shape:
            raise ValueError("elastic recurrence train step must have shape (batch_size,)")
        selected_depth = int(depth_controls[0].item())
        optimizer_step = int(step_controls[0].item())
        if bool((depth_controls != selected_depth).any().item()):
            raise ValueError("elastic recurrence depth must be batch coherent")
        if bool((step_controls != optimizer_step).any().item()):
            raise ValueError("elastic recurrence train step must be batch coherent")

        schedule_depths = (
            tuple(self.config.elastic_recurrence_schedule) or configured_depths or (self.config.grad_cycles,)
        )
        expected_depth = elastic_recurrence_depth_for_step(
            schedule_depths,
            optimizer_step,
        )
        if selected_depth != expected_depth:
            raise ValueError("elastic recurrence depth does not match its optimizer-step schedule")
        student_cycle = None
        if auxiliary_enabled:
            student_cycle = elastic_intermediate_cycle_for_step(
                selected_depth=selected_depth,
                optimizer_step=optimizer_step,
                schedule_length=len(schedule_depths),
            )
        return selected_depth, optimizer_step, student_cycle

    def forward(
        self,
        carry: RecurrentState,
        batch: Dict[str, torch.Tensor],
        task_prefix: torch.Tensor | None,
        state_noise_scheduler=None,
        bypass_training_only_input_denoising: bool = False,
    ) -> tuple[
        RecurrentState,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        dict[str, torch.Tensor] | None,
    ]:
        seq_info = dict(
            cos_sin=self.rotary_emb() if hasattr(self, "rotary_emb") else None,
        )

        prefix_keep_mask = self._refinement_memory_prefix_keep_mask(
            task_prefix,
            batch,
        )
        recurrent_task_prefix = self._recurrent_task_prefix(
            task_prefix,
            batch,
        )
        input_embeddings = self._embed_inputs(
            batch["inputs"], recurrent_task_prefix
        )
        (
            grad_cycles,
            elastic_optimizer_step,
            elastic_student_cycle,
        ) = self._training_recurrence_schedule(
            batch,
            input_embeddings.shape[0],
        )
        decode_latent, scratchpad_latent = carry.decode_latent, carry.scratchpad_latent
        memory_code = carry.memory_code
        carrier_c0_loss: torch.Tensor | None = None
        carrier_c0_diagnostics: dict[str, torch.Tensor] | None = None
        support_probe_c0_loss: torch.Tensor | None = None
        support_probe_c0_diagnostics: dict[str, torch.Tensor] | None = None
        if hasattr(self, "refinement_memory_atoms"):
            if memory_code is None:
                raise RuntimeError("refinement memory carry has no memory code")
            expected_code_shape = (
                input_embeddings.shape[0],
                self.config.refinement_memory_num_atoms,
            )
            if memory_code.shape != expected_code_shape:
                raise ValueError(
                    "refinement memory code has an unexpected shape"
                )
            if (
                self.config.refinement_memory_carrier_aux_weight > 0
                or self.config.refinement_memory_support_probe_aux_weight > 0
            ):
                if task_prefix is None:
                    raise RuntimeError(
                        "carrier reconstruction requires the intact task prefix"
                    )
                carrier_c0 = self._initial_memory_code(task_prefix, batch)
                if carrier_c0 is None:
                    raise RuntimeError(
                        "carrier reconstruction could not compile c0"
                    )
                if self.config.refinement_memory_carrier_aux_weight > 0:
                    (
                        carrier_c0_loss,
                        carrier_c0_diagnostics,
                    ) = self.refinement_memory_atoms.reconstruct_task(
                        carrier_c0,
                        task_prefix[:, 0],
                    )
                if (
                    self.config.refinement_memory_support_probe_aux_weight
                    > 0
                ):
                    (
                        support_probe_c0_loss,
                        support_probe_c0_diagnostics,
                    ) = self.refinement_memory_atoms.support_probe_loss(
                        carrier_c0,
                        support_inputs=batch["support_inputs"],
                        support_labels=batch["support_labels"],
                        support_mask=batch["support_mask"],
                    )
        routing_outputs = None
        route_indices = None
        route_gains = None
        route_weights = None
        route_partitions = None
        step_router_logits: list[torch.Tensor] = []
        step_route_indices: list[torch.Tensor] = []
        intermediate_logits: list[torch.Tensor] = []
        elastic_student_latent: torch.Tensor | None = None
        route_call_index = 0
        route_loop_collector: list[dict[str, torch.Tensor]] = []
        controller_call_index = 0
        controller_total_calls = self.config.H_cycles * (grad_cycles + 1)
        loop_residual_call_index = 0
        loop_residual_total_calls = controller_total_calls
        loop_attention_history: list[LoopAttentionSource] = []
        loop_attention_diagnostics: list[dict[str, torch.Tensor]] = []
        predictive_coding_diagnostics: list[dict[str, torch.Tensor]] = []
        predictive_coding_optimization: list[torch.Tensor] = []
        dense_source_fusion_diagnostics: list[dict[str, torch.Tensor]] = []
        dense_local_contrast_diagnostics: list[dict[str, torch.Tensor]] = []
        aar_attack_diagnostics: list[dict[str, torch.Tensor]] = []
        aar_assistant_diagnostics: list[dict[str, torch.Tensor]] = []
        observed_innovation_diagnostics: list[dict[str, torch.Tensor]] = []
        observed_innovation_optimization: list[torch.Tensor] = []
        input_denoising_bundle: dict[str, torch.Tensor] | None = None
        if not isinstance(bypass_training_only_input_denoising, bool):
            raise TypeError("input-denoising replay bypass must be boolean")
        refinement_memory_read_diagnostics: list[
            dict[str, torch.Tensor]
        ] = []
        refinement_memory_update_diagnostics: list[
            dict[str, torch.Tensor]
        ] = []
        effective_prefix_tokens = (
            input_embeddings.shape[1] - batch["inputs"].shape[1]
        )
        if effective_prefix_tokens not in {0, self.puzzle_emb_len}:
            raise RuntimeError("input embeddings have an unexpected prefix length")
        # CJ-DRM-lite: reconstruct masked query inputs before the target
        # recurrence so any optional feedback residual can be clamped into the
        # input injection.  The adapter never reads labels or decode_latent.
        if hasattr(self, "input_denoiser") and self.training and not bypass_training_only_input_denoising:
            required = (
                "clean_inputs",
                "input_corruption_mask",
                "input_timesteps",
            )
            missing = [key for key in required if key not in batch]
            if missing:
                raise KeyError("input denoising requires training controls: " + ", ".join(missing))
            if task_prefix is None:
                denoise_task_vector = torch.zeros(
                    batch["inputs"].shape[0],
                    self.config.hidden_size,
                    device=batch["inputs"].device,
                    dtype=self.forward_dtype,
                )
            else:
                denoise_task_vector = task_prefix[:, 0]
            denoise_output = self.input_denoiser(
                batch["inputs"],
                clean_targets=batch["clean_inputs"],
                corruption_mask=batch["input_corruption_mask"],
                task_vector=denoise_task_vector,
                timesteps=batch["input_timesteps"],
                candidate_outputs=(batch["labels"] if self.config.input_denoising_candidate_conditioning else None),
            )
            input_denoising_scale = batch.get("input_denoising_aux_scale")
            if input_denoising_scale is None:
                input_denoising_scale = torch.ones(
                    batch["inputs"].shape[0],
                    device=batch["inputs"].device,
                    dtype=torch.float32,
                )
            if input_denoising_scale.shape != (batch["inputs"].shape[0],):
                raise ValueError("input_denoising_aux_scale must have shape [batch]")
            scale_mean = input_denoising_scale.to(torch.float32).mean()
            input_denoising_diagnostics = {
                f"input_denoising_{name}": value for name, value in denoise_output.diagnostics.items()
            }
            input_denoising_diagnostics["input_denoising_reconstruction_weight"] = (
                denoise_output.diagnostics["reconstruction_weight"] * scale_mean
            )
            input_denoising_diagnostics["input_denoising_anneal_scale"] = scale_mean
            effective_clean_probability = batch.get("input_denoising_effective_clean_probability")
            if effective_clean_probability is not None:
                input_denoising_diagnostics["input_denoising_effective_clean_probability"] = (
                    effective_clean_probability.to(torch.float32).mean()
                )
            auxiliary_loss_per_example = denoise_output.auxiliary_loss_per_example * input_denoising_scale.to(
                denoise_output.auxiliary_loss_per_example.dtype
            )
            contrastive_weight = float(self.config.input_denoising_candidate_contrastive_weight)
            if (
                self.config.input_denoising_candidate_conditioning
                and contrastive_weight > 0
            ):
                negative_candidates = same_shape_negative_candidates(
                    batch["labels"],
                    mask_token_id=self.config.mask_token_id,
                )
                negative_output = self.input_denoiser(
                    batch["inputs"],
                    clean_targets=batch["clean_inputs"],
                    corruption_mask=batch["input_corruption_mask"],
                    task_vector=denoise_task_vector,
                    timesteps=batch["input_timesteps"],
                    candidate_outputs=negative_candidates,
                )
                contrastive_margin = float(self.config.input_denoising_candidate_contrastive_margin)
                contrastive_loss = F.relu(
                    contrastive_margin
                    + denoise_output.reconstruction_loss_per_example
                    - negative_output.reconstruction_loss_per_example
                )
                contrastive_loss = contrastive_loss * input_denoising_scale.to(contrastive_loss.dtype)
                auxiliary_loss_per_example = auxiliary_loss_per_example + contrastive_weight * contrastive_loss
                input_denoising_diagnostics.update(
                    {
                        "input_denoising_candidate_negative_reconstruction_loss": (
                            negative_output.reconstruction_loss_per_example.mean()
                        ),
                        "input_denoising_candidate_contrastive_loss": (contrastive_loss.mean()),
                        "input_denoising_candidate_contrastive_active_fraction": (
                            (contrastive_loss > 0).to(torch.float32).mean()
                        ),
                    }
                )
            input_denoising_bundle = {
                "input_denoising_logits": denoise_output.logits,
                "input_denoising_auxiliary_loss_per_example": (auxiliary_loss_per_example),
                "input_denoising_reconstruction_loss_per_example": (denoise_output.reconstruction_loss_per_example),
                **input_denoising_diagnostics,
            }
            if self.config.input_denoising_feedback and denoise_output.feedback is not None:
                grid = input_embeddings[:, effective_prefix_tokens:]
                feedback_scale = input_denoising_scale.to(grid.dtype).view(-1, 1, 1)
                grid = grid + denoise_output.feedback.to(grid.dtype) * feedback_scale
                if effective_prefix_tokens > 0:
                    input_embeddings = torch.cat(
                        (
                            input_embeddings[:, :effective_prefix_tokens],
                            grid,
                        ),
                        dim=1,
                    )
                else:
                    input_embeddings = grid
        elif (
            hasattr(self, "input_denoiser")
            and not self.training
            and any(
                key in batch
                for key in (
                    "clean_inputs",
                    "input_corruption_mask",
                    "input_timesteps",
                )
            )
        ):
            raise ValueError(
                "input-denoising training controls are training-only; evaluation must use clean clamped inputs"
            )
        observed_query_embeddings = input_embeddings[:, effective_prefix_tokens:]
        # ARC colors occupy [2, mask_token_id): never reconstruct padding,
        # EOS, or the deliberately hidden mask token as an observed cell.
        # When CJ-DRM-lite corrupts inputs, observed cells are the surviving
        # clean colors; masked tokens are not treated as observed.
        observed_query_mask = batch["inputs"].ge(2) & batch["inputs"].lt(self.config.mask_token_id)
        controller_uniforms = batch.get("routed_loop_controller_uniforms")
        if controller_uniforms is not None:
            expected_uniform_shape = (
                input_embeddings.shape[0],
                controller_total_calls,
                self.config.routed_loop_controller_microsteps,
                2,
            )
            if controller_uniforms.shape != expected_uniform_shape:
                raise ValueError(f"routed loop controller uniforms must have shape {expected_uniform_shape}")
        if self.training and self.config.routed_loop_controller_stochastic_policy and controller_uniforms is None:
            raise ValueError("sampled routed loop training requires stateless policy uniforms in the batch")
        aar_attack_uniforms = batch.get("adversarial_assistant_attack_uniforms")
        aar_train_steps = batch.get("adversarial_assistant_train_step")
        weight_noise_steps = batch.get("training_recurrent_weight_noise_step")
        configured_weight_noise = float(self.config.training_recurrent_weight_noise_relative_std)
        explicit_weight_noise = _explicit_recurrent_weight_noise_controls(
            batch,
            batch_size=input_embeddings.shape[0],
        )
        if explicit_weight_noise is not None:
            if self.training and configured_weight_noise > 0:
                raise ValueError(
                    "explicit coherent recurrent-weight noise cannot be combined "
                    "with configured training recurrent-weight noise"
                )
            (
                effective_weight_noise,
                weight_noise_seed,
                weight_noise_scope,
            ) = explicit_weight_noise
        elif self.training and configured_weight_noise > 0:
            if weight_noise_steps is None:
                raise ValueError("training recurrent-weight noise requires train-step controls")
            if weight_noise_steps.shape != (input_embeddings.shape[0],):
                raise ValueError("training recurrent-weight noise step must have shape (batch_size,)")
            train_step = int(weight_noise_steps[0].item())
            if bool((weight_noise_steps != train_step).any().item()):
                raise ValueError("training recurrent-weight noise step must be batch coherent")
            effective_weight_noise = _training_weight_noise_scale(
                self.config,
                train_step,
            )
            weight_noise_seed = (int(self.config.training_recurrent_weight_noise_seed) + 0x6A09E667 * train_step) % (
                (1 << 63) - 1
            )
            weight_noise_scope = "all"
        else:
            if not self.training and weight_noise_steps is not None:
                raise ValueError("training recurrent-weight noise controls are training-only")
            effective_weight_noise = 0.0
            weight_noise_seed = 0
            weight_noise_scope = "all"
        if not hasattr(self.recurrent_block, "set_training_weight_noise"):
            if effective_weight_noise > 0:
                raise ValueError("training recurrent-weight noise requires a shared dense block")
        else:
            self.recurrent_block.set_training_weight_noise(
                relative_std=effective_weight_noise,
                seed=weight_noise_seed,
                scope=weight_noise_scope,
            )
        if hasattr(self, "adversarial_assistant") and self.adversarial_assistant.has_adversary:
            expected_attack_shape = (
                input_embeddings.shape[0],
                grad_cycles,
            )
            if self.training:
                if aar_attack_uniforms is None or aar_train_steps is None:
                    raise ValueError(
                        "adversarial-assistant attack training requires deterministic uniforms and train-step tensors"
                    )
                if aar_attack_uniforms.shape != expected_attack_shape:
                    raise ValueError(f"adversarial-assistant attack uniforms must have shape {expected_attack_shape}")
                if aar_train_steps.shape != (input_embeddings.shape[0],):
                    raise ValueError("adversarial-assistant train step must have shape (batch_size,)")
            elif aar_attack_uniforms is not None or aar_train_steps is not None:
                raise ValueError("adversarial-assistant attack controls are training-only")
        controller_diagnostics: list[dict[str, torch.Tensor]] = []
        controller_optimization: list[dict[str, torch.Tensor]] = []
        if recurrent_task_prefix is None:
            route_loop_task_vector = torch.zeros(
                input_embeddings.shape[0],
                self.config.hidden_size,
                device=input_embeddings.device,
                dtype=input_embeddings.dtype,
            )
        else:
            route_loop_task_vector = recurrent_task_prefix[:, 0]
        route_loop_outer_timestep = carry.outer_timestep
        if route_loop_outer_timestep is None:
            route_loop_outer_timestep = torch.zeros(
                input_embeddings.shape[0],
                device=input_embeddings.device,
                dtype=torch.float32,
            )
        route_loop_mask_fraction = carry.mask_fraction
        if route_loop_mask_fraction is None:
            route_loop_mask_fraction = torch.zeros_like(route_loop_outer_timestep)
        if self.config.routed_num_experts > 0 and not self.config.routed_step_routing:
            route_indices, router_logits, route_gains = self._select_routed_layers(
                batch,
                input_embeddings,
                recurrent_task_prefix,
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
            nonlocal controller_call_index
            nonlocal loop_residual_call_index
            nonlocal memory_code
            local_route_indices = route_indices
            local_route_gains = route_gains
            local_route_weights = route_weights
            local_route_partitions = route_partitions
            noisy_think_cycles = int(self.config.training_recurrent_weight_noise_noisy_think_cycles)
            if noisy_think_cycles > 0 and hasattr(self.recurrent_block, "set_training_weight_noise"):
                cycle_noise = _cycle_weight_noise_scale(
                    effective_weight_noise,
                    think_step=step,
                    write_mode=mode == RecurrentConditioning.WRITE_MODE,
                    noisy_think_cycles=noisy_think_cycles,
                )
                self.recurrent_block.set_training_weight_noise(
                    relative_std=cycle_noise,
                    seed=weight_noise_seed,
                    scope=weight_noise_scope,
                )
            if self.config.routed_num_experts > 0 and self.config.routed_step_routing:
                (
                    local_route_indices,
                    local_router_logits,
                    local_route_gains,
                ) = self._select_routed_layers(
                    batch,
                    input_embeddings,
                    recurrent_task_prefix,
                    hidden_states=hidden_states,
                    route_step=route_call_index,
                    route_mode=mode,
                )
                step_router_logits.append(local_router_logits)
                step_route_indices.append(local_route_indices)
                if (
                    not self.training
                    and self.config.routed_inference_strategy == "supervised_window_soft_standardized"
                    and route_call_index >= (self.config.H_cycles - 1) * (grad_cycles + 1)
                ):
                    normalized_scores = self._standardized_route_scores(local_router_logits)
                    local_route_weights = torch.softmax(
                        normalized_scores / self.config.routed_inference_soft_temperature,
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
                    inner_steps=grad_cycles,
                    mode=mode,
                    route_call=route_call_index,
                    collector=route_loop_collector,
                )
                route_call_index += 1
            loop_residual_context = None
            prediction_error_context = None
            if (
                hasattr(self, "loop_attention_residual")
                or hasattr(self, "predictive_coding_residual")
                or hasattr(self, "dense_source_fusion")
            ):
                loop_residual_context = LoopResidualContext(
                    task_vector=route_loop_task_vector,
                    outer_timestep=route_loop_outer_timestep,
                    mask_fraction=route_loop_mask_fraction,
                    inner_step=step,
                    inner_steps=grad_cycles,
                    mode=mode,
                    loop_call=loop_residual_call_index,
                    total_loop_calls=loop_residual_total_calls,
                )
            if hasattr(self, "predictive_coding_residual"):
                if loop_residual_context is None:
                    raise RuntimeError("predictive coding is missing loop context")
                (
                    hidden_states,
                    prediction_error_context,
                    predictive_output,
                ) = self.predictive_coding_residual(
                    hidden_states,
                    input_injection,
                    context=loop_residual_context,
                )
                predictive_coding_diagnostics.append(
                    {key: value.detach() for key, value in predictive_output.items() if key != "nll_per_example"}
                    | {"nll": predictive_output["nll_per_example"].detach().mean()}
                )
                if torch.is_grad_enabled():
                    predictive_coding_optimization.append(predictive_output["nll_per_example"])
            attention_input_states = hidden_states
            block_input_injection = input_injection
            if (
                hasattr(self, "refinement_memory_atoms")
                and mode == RecurrentConditioning.THINK_MODE
            ):
                if memory_code is None:
                    raise RuntimeError(
                        "refinement memory code vanished during recurrence"
                    )
                memory_residual, memory_output = (
                    self.refinement_memory_atoms.read(
                        hidden_states,
                        memory_code,
                        disable=(
                            not self.training
                            and self.config.refinement_memory_disable_read_at_eval
                        ),
                    )
                )
                block_input_injection = (
                    block_input_injection + memory_residual
                )
                refinement_memory_read_diagnostics.append(
                    {
                        key: value.detach()
                        for key, value in memory_output.items()
                    }
                )
            if hasattr(self, "dense_source_fusion"):
                if loop_residual_context is None:
                    raise RuntimeError("dense source fusion is missing loop context")
                fusion = self.dense_source_fusion(
                    hidden_states,
                    input_injection,
                    input_embeddings,
                    route_loop_task_vector,
                    loop_residual_context,
                )
                block_input_injection = input_injection + fusion
                dense_source_fusion_diagnostics.append(
                    {
                        "residual_rms": fusion.detach().to(torch.float32).square().mean().sqrt(),
                        "injection_rms_ratio": (
                            fusion.detach().to(torch.float32).square().mean().sqrt()
                            / input_injection.detach().to(torch.float32).square().mean().sqrt().clamp_min(1e-8)
                        ),
                    }
                )
            if (
                hasattr(self, "adversarial_assistant")
                and self.adversarial_assistant.has_adversary
                and self.training
                and torch.is_grad_enabled()
                and mode == RecurrentConditioning.THINK_MODE
            ):
                if aar_attack_uniforms is None or aar_train_steps is None:
                    raise RuntimeError("validated adversarial-assistant controls vanished")
                train_step = int(aar_train_steps[0].item())
                if self.config.adversarial_assistant_warmup_steps == 0:
                    aar_progress = 1.0
                else:
                    aar_progress = min(
                        1.0,
                        train_step / self.config.adversarial_assistant_warmup_steps,
                    )
                attack_mask = aar_attack_uniforms[:, step] < self.config.adversarial_assistant_attack_probability
                hidden_states, aar_attack_output = self.adversarial_assistant.apply_adversary(
                    hidden_states,
                    attack_mask=attack_mask,
                    epsilon=(self.config.adversarial_assistant_epsilon * aar_progress),
                    grl_weight=(self.config.adversarial_assistant_grl_weight * aar_progress),
                    prefix_tokens=effective_prefix_tokens,
                )
                aar_attack_diagnostics.append(aar_attack_output)
            if local_route_indices is None:
                block_output = self.recurrent_block(
                    hidden_states,
                    block_input_injection,
                    recurrent_step=step,
                    write_mode=mode == RecurrentConditioning.WRITE_MODE,
                    route_loop_context=route_loop_context,
                    **seq_info,
                )
            else:
                block_output = self.recurrent_block(
                    hidden_states,
                    block_input_injection,
                    route_indices=local_route_indices,
                    route_gains=local_route_gains,
                    route_weights=local_route_weights,
                    route_partitions=local_route_partitions,
                    **seq_info,
                )
            if hasattr(self, "adversarial_assistant"):
                block_output, aar_assistant_output = self.adversarial_assistant.apply_assistant(block_output)
                aar_assistant_diagnostics.append(aar_assistant_output)
            if hasattr(self, "observed_innovation_assistant") and mode == RecurrentConditioning.THINK_MODE:
                grid_states = block_output[:, effective_prefix_tokens:]
                innovation_output = self.observed_innovation_assistant(
                    grid_states,
                    observed_query_embeddings,
                    observed_query_mask,
                )
                block_output = torch.cat(
                    (
                        block_output[:, :effective_prefix_tokens],
                        innovation_output.hidden_states,
                    ),
                    dim=1,
                )
                observed_innovation_diagnostics.append(innovation_output.diagnostics)
                if self.training and torch.is_grad_enabled():
                    observed_innovation_optimization.append(innovation_output.auxiliary_loss_per_example)
            if hasattr(self, "dense_local_contrast"):
                (
                    block_output,
                    local_contrast_output,
                ) = self.dense_local_contrast(block_output)
                dense_local_contrast_diagnostics.append(local_contrast_output)
            if hasattr(self, "routed_loop_controller"):
                block_output, controller_output = self.routed_loop_controller(
                    block_output,
                    context=RoutedLoopControllerContext(
                        task_vector=route_loop_task_vector,
                        outer_timestep=route_loop_outer_timestep,
                        mask_fraction=route_loop_mask_fraction,
                        inner_step=step,
                        inner_steps=grad_cycles,
                        mode=mode,
                        route_call=controller_call_index,
                        total_route_calls=controller_total_calls,
                        policy_uniforms=(
                            controller_uniforms[:, controller_call_index] if controller_uniforms is not None else None
                        ),
                        predictive_error_context=prediction_error_context,
                    ),
                    forced_route=(
                        None
                        if self.config.routed_loop_controller_forced_route < 0
                        else self.config.routed_loop_controller_forced_route
                    ),
                )
                controller_call_index += 1
                diagnostic_keys = (
                    "balance_loss",
                    "z_loss",
                    "budget_loss",
                    "entropy",
                    "load",
                    "argmax_load",
                    "route_margin",
                    "mean_depth",
                    "continue_rate",
                    "halt_rate",
                    "reopen_rate",
                    "depth_entropy",
                    "option_termination_rate",
                    "option_termination_entropy",
                    "active_token_balance_loss",
                    "active_token_opcode_entropy",
                    "active_token_pointer_entropy",
                    "active_token_write_rate",
                    "active_token_halt_rate",
                    "active_token_oracle_write_rate",
                    "active_token_update_rms",
                    "active_token_residual_rms",
                    "active_token_opcode_load",
                )
                controller_diagnostics.append({key: controller_output[key].detach() for key in diagnostic_keys})
                if torch.is_grad_enabled():
                    controller_optimization.append(
                        {
                            "aux_loss": controller_output["aux_loss"],
                            "policy_log_prob": controller_output["policy_log_prob"],
                            "policy_term": controller_output["policy_term"],
                            "value": controller_output["value"],
                            "value_term": controller_output["value_term"],
                            "policy_entropy": controller_output["policy_entropy"],
                            "policy_entropy_term": controller_output["policy_entropy_term"],
                        }
                    )
            if hasattr(self, "loop_attention_residual"):
                if loop_residual_context is None:
                    raise RuntimeError("loop attention is missing loop context")
                (
                    block_output,
                    attention_source,
                    attention_output,
                ) = self.loop_attention_residual(
                    attention_input_states,
                    block_output,
                    anchor=input_embeddings,
                    history=loop_attention_history,
                    context=loop_residual_context,
                )
                loop_attention_history.append(attention_source)
                loop_attention_diagnostics.append({key: value.detach() for key, value in attention_output.items()})
            if (
                hasattr(self, "loop_attention_residual")
                or hasattr(self, "predictive_coding_residual")
                or hasattr(self, "dense_source_fusion")
            ):
                loop_residual_call_index += 1
            return block_output

        memory_updates_enabled = bool(
            hasattr(self, "refinement_memory_atoms")
            and self.config.refinement_memory_update_mode
            in {"recurrent", "grounded", "carrier_grounded"}
            and not (
                not self.training
                and self.config.refinement_memory_freeze_updates_at_eval
            )
        )

        def consolidate_memory(
            *,
            scratch_before: torch.Tensor,
            scratch_after: torch.Tensor,
            decode_before: torch.Tensor,
            decode_after: torch.Tensor,
            macrocycle: int,
        ) -> None:
            nonlocal memory_code
            if not memory_updates_enabled:
                return
            if memory_code is None:
                raise RuntimeError(
                    "refinement memory code vanished before consolidation"
                )
            memory_code, update_output = (
                self.refinement_memory_atoms.consolidate(
                    memory_code,
                    scratch_before=scratch_before,
                    scratch_after=scratch_after,
                    decode_before=decode_before,
                    decode_after=decode_after,
                    context=RefinementMemoryUpdateContext(
                        task_vector=(
                            task_prefix[:, 0]
                            if (
                                task_prefix is not None
                                and self.config.refinement_memory_update_mode
                                in {"grounded", "carrier_grounded"}
                            )
                            else route_loop_task_vector
                        ),
                        outer_timestep=route_loop_outer_timestep,
                        mask_fraction=route_loop_mask_fraction,
                        macrocycle=macrocycle,
                        total_macrocycles=self.config.H_cycles,
                        support_inputs=batch.get("support_inputs"),
                        support_labels=batch.get("support_labels"),
                        support_mask=batch.get("support_mask"),
                    ),
                )
            )
            refinement_memory_update_diagnostics.append(
                {
                    key: value.detach()
                    for key, value in update_output.items()
                }
            )

        # Warm-up recurrences (no grad). These advance the recursion state
        # before the gradient window.  The last warm-up consolidation is
        # deferred until gradients are enabled, allowing the shared updater to
        # learn under the existing truncated-gradient contract.
        deferred_memory_update = None
        memory_gradient_anchor = memory_code
        with torch.no_grad():
            for _warmup_step in range(self.config.warmup_cycles):
                scratch_before = scratchpad_latent
                decode_before = decode_latent
                for _grad_step in range(grad_cycles):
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
                        step=grad_cycles,
                        mode=RecurrentConditioning.WRITE_MODE,
                    ),
                    step=grad_cycles,
                    mode=RecurrentConditioning.WRITE_MODE,
                )
                if memory_updates_enabled:
                    memory_observation = (
                        scratch_before.detach(),
                        scratchpad_latent.detach(),
                        decode_before.detach(),
                        decode_latent.detach(),
                        _warmup_step,
                    )
                    if _warmup_step == self.config.warmup_cycles - 1:
                        deferred_memory_update = memory_observation
                    else:
                        consolidate_memory(
                            scratch_before=memory_observation[0],
                            scratch_after=memory_observation[1],
                            decode_before=memory_observation[2],
                            decode_after=memory_observation[3],
                            macrocycle=memory_observation[4],
                        )

        if memory_updates_enabled and memory_gradient_anchor is not None:
            if memory_code is None:
                raise RuntimeError("refinement memory warm-up lost its code")
            # Preserve the warm-up value while giving c0 an identity
            # straight-through path to the final gradient window.  Earlier
            # updater applications remain deliberately truncated.
            memory_code = memory_gradient_anchor + (
                memory_code - memory_gradient_anchor
            ).detach()
        if deferred_memory_update is not None:
            consolidate_memory(
                scratch_before=deferred_memory_update[0],
                scratch_after=deferred_memory_update[1],
                decode_before=deferred_memory_update[2],
                decode_after=deferred_memory_update[3],
                macrocycle=deferred_memory_update[4],
            )

        # Gradient window recurrences (with grad).
        final_scratch_before = scratchpad_latent
        final_decode_before = decode_latent
        for _grad_step in range(grad_cycles):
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
            if elastic_student_cycle == _grad_step + 1:
                elastic_student_latent = scratchpad_latent
            if self.config.routed_intermediate_loss_weight > 0 or bool(
                getattr(self, "rl_retain_intermediate_logits", False)
            ):
                intermediate_logits.append(self.lm_head(scratchpad_latent)[:, self.puzzle_emb_len :])
        decode_latent = recurrent_update(
            decode_latent,
            conditioned(
                scratchpad_latent,
                step=grad_cycles,
                mode=RecurrentConditioning.WRITE_MODE,
            ),
            step=grad_cycles,
            mode=RecurrentConditioning.WRITE_MODE,
        )
        if memory_updates_enabled:
            # The final update is carried into the next outer DRM denoising
            # step.  It is outside the current output loss by construction and
            # is therefore stored without a graph, matching Y/Z carry state.
            with torch.no_grad():
                consolidate_memory(
                    scratch_before=final_scratch_before,
                    scratch_after=scratchpad_latent,
                    decode_before=final_decode_before,
                    decode_after=decode_latent,
                    macrocycle=self.config.H_cycles - 1,
                )

        if self.config.routed_step_routing:
            expected_route_calls = self.config.H_cycles * (grad_cycles + 1)
            if route_call_index != expected_route_calls:
                raise RuntimeError(f"expected {expected_route_calls} routed calls, got {route_call_index}")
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
            balance_loss = torch.stack([item["balance_loss"] for item in route_loop_collector]).mean()
            z_loss = torch.stack([item["z_loss"] for item in route_loop_collector]).mean()
            routing_outputs.update(
                {
                    "route_loop_aux_loss": input_embeddings.shape[0]
                    * (
                        self.config.route_loop_router_balance_weight * balance_loss
                        + self.config.route_loop_router_z_weight * z_loss
                    ),
                    "route_loop_balance_loss": balance_loss.detach(),
                    "route_loop_z_loss": z_loss.detach(),
                    "route_loop_entropy": torch.stack([item["entropy"] for item in route_loop_collector]).mean(),
                    "route_loop_expert_load": torch.stack([item["load"] for item in route_loop_collector]).mean(dim=0),
                    "route_loop_calls": torch.tensor(
                        len(route_loop_collector),
                        device=input_embeddings.device,
                        dtype=torch.float32,
                    ),
                }
            )
        if hasattr(self, "routed_loop_controller"):
            if controller_call_index != controller_total_calls:
                raise RuntimeError(f"expected {controller_total_calls} controller calls, got {controller_call_index}")
            if not controller_diagnostics:
                raise RuntimeError("routed loop controller produced no diagnostics")
            if routing_outputs is None:
                routing_outputs = {}
            scalar_diagnostics = (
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
                "active_token_balance_loss",
                "active_token_opcode_entropy",
                "active_token_pointer_entropy",
                "active_token_write_rate",
                "active_token_halt_rate",
                "active_token_oracle_write_rate",
                "active_token_update_rms",
                "active_token_residual_rms",
            )
            routing_outputs.update(
                {
                    f"routed_loop_controller_{key}": torch.stack([item[key] for item in controller_diagnostics]).mean()
                    for key in scalar_diagnostics
                }
            )
            routing_outputs.update(
                {
                    "routed_loop_controller_option_load": torch.stack(
                        [item["load"] for item in controller_diagnostics]
                    ).mean(dim=0),
                    "routed_loop_controller_argmax_option_load": torch.stack(
                        [item["argmax_load"] for item in controller_diagnostics]
                    ).mean(dim=0),
                    "routed_loop_controller_active_token_opcode_load": (
                        torch.stack(
                            [
                                item["active_token_opcode_load"]
                                for item in controller_diagnostics
                            ]
                        ).mean(dim=0)
                    ),
                    "routed_loop_controller_calls": torch.tensor(
                        controller_call_index,
                        device=input_embeddings.device,
                        dtype=torch.float32,
                    ),
                }
            )
            if controller_optimization:
                policy_terms = torch.cat(
                    [item["policy_term"] for item in controller_optimization],
                    dim=1,
                )
                value_terms = torch.cat(
                    [item["value_term"] for item in controller_optimization],
                    dim=1,
                )
                policy_entropy_terms = torch.cat(
                    [item["policy_entropy_term"] for item in controller_optimization],
                    dim=1,
                )
                routing_outputs.update(
                    {
                        "routed_loop_controller_aux_loss": (
                            input_embeddings.shape[0]
                            * torch.stack([item["aux_loss"] for item in controller_optimization]).mean()
                        ),
                        "routed_loop_controller_policy_terms": policy_terms,
                        "routed_loop_controller_value_terms": value_terms,
                        "routed_loop_controller_policy_entropy_terms": (policy_entropy_terms),
                        # Keep compact trajectory summaries for callers that
                        # request the historical output names.
                        "routed_loop_controller_policy_log_prob": (policy_terms.sum(dim=1)),
                        "routed_loop_controller_value": value_terms.mean(dim=1),
                        "routed_loop_controller_policy_entropy": (policy_entropy_terms.sum(dim=1)),
                    }
                )

        if hasattr(self, "refinement_memory_atoms"):
            expected_reads = self.config.H_cycles * grad_cycles
            if len(refinement_memory_read_diagnostics) != expected_reads:
                raise RuntimeError(
                    f"expected {expected_reads} refinement-memory reads, got "
                    f"{len(refinement_memory_read_diagnostics)}"
                )
            if memory_updates_enabled and (
                len(refinement_memory_update_diagnostics)
                != self.config.H_cycles
            ):
                raise RuntimeError(
                    f"expected {self.config.H_cycles} refinement-memory "
                    "updates, got "
                    f"{len(refinement_memory_update_diagnostics)}"
                )
            if routing_outputs is None:
                routing_outputs = {}
            if prefix_keep_mask is None:
                raise RuntimeError(
                    "refinement memory is missing its prefix keep mask"
                )
            routing_outputs[
                "refinement_memory_support_prefix_keep_fraction"
            ] = prefix_keep_mask.to(torch.float32).mean()
            routing_outputs[
                "refinement_memory_support_prefix_drop_fraction"
            ] = 1.0 - prefix_keep_mask.to(torch.float32).mean()
            configured_probability = batch.get(
                "refinement_memory_support_prefix_dropout_probability"
            )
            routing_outputs[
                "refinement_memory_support_prefix_dropout_probability"
            ] = (
                configured_probability.to(torch.float32).mean()
                if configured_probability is not None
                else input_embeddings.new_zeros((), dtype=torch.float32)
            )
            if carrier_c0_loss is not None:
                if carrier_c0_diagnostics is None or task_prefix is None:
                    raise RuntimeError(
                        "carrier reconstruction diagnostics are incomplete"
                    )
                routing_outputs[
                    "refinement_memory_carrier_c0_loss_per_example"
                ] = carrier_c0_loss
                for name, value in carrier_c0_diagnostics.items():
                    routing_outputs[
                        f"refinement_memory_carrier_c0_{name}"
                    ] = value
                if memory_code is None:
                    raise RuntimeError(
                        "carrier reconstruction lost the final code"
                    )
                with torch.no_grad():
                    _, final_carrier_diagnostics = (
                        self.refinement_memory_atoms.reconstruct_task(
                            memory_code,
                            task_prefix[:, 0],
                        )
                    )
                for name, value in final_carrier_diagnostics.items():
                    routing_outputs[
                        f"refinement_memory_carrier_final_{name}"
                    ] = value
            if support_probe_c0_loss is not None:
                if support_probe_c0_diagnostics is None:
                    raise RuntimeError(
                        "support-probe diagnostics are incomplete"
                    )
                routing_outputs[
                    "refinement_memory_support_probe_c0_loss_per_example"
                ] = support_probe_c0_loss
                for name, value in support_probe_c0_diagnostics.items():
                    routing_outputs[
                        f"refinement_memory_support_probe_c0_{name}"
                    ] = value
                if memory_code is None:
                    raise RuntimeError("support probe lost the final code")
                with torch.no_grad():
                    _, final_probe_diagnostics = (
                        self.refinement_memory_atoms.support_probe_loss(
                            memory_code,
                            support_inputs=batch["support_inputs"],
                            support_labels=batch["support_labels"],
                            support_mask=batch["support_mask"],
                        )
                    )
                for name, value in final_probe_diagnostics.items():
                    routing_outputs[
                        f"refinement_memory_support_probe_final_{name}"
                    ] = value
            read_names = (
                "code_rms",
                "read_gate",
                "read_gate_abs",
                "residual_rms",
                "atom_entropy",
                "effective_atoms",
                "top_weight",
            )
            for name in read_names:
                routing_outputs[f"refinement_memory_{name}"] = torch.stack(
                    [
                        item[name]
                        for item in refinement_memory_read_diagnostics
                    ]
                ).mean()
            routing_outputs["refinement_memory_atom_load"] = torch.stack(
                [
                    item["atom_load"]
                    for item in refinement_memory_read_diagnostics
                ]
            ).mean(dim=0)
            routing_outputs["refinement_memory_reads"] = torch.tensor(
                len(refinement_memory_read_diagnostics),
                device=input_embeddings.device,
                dtype=torch.float32,
            )
            routing_outputs["refinement_memory_updates"] = torch.tensor(
                len(refinement_memory_update_diagnostics),
                device=input_embeddings.device,
                dtype=torch.float32,
            )
            update_names = (
                "update_gate",
                "code_delta_rms",
                "candidate_delta_rms",
                "updated_code_rms",
                "grounded_support_loss_before",
                "grounded_support_loss_after",
                "grounded_support_improvement",
                "grounded_gradient_rms",
                "grounded_accepted_fraction",
            )
            zero = input_embeddings.new_zeros((), dtype=torch.float32)
            for name in update_names:
                routing_outputs[f"refinement_memory_{name}"] = (
                    torch.stack(
                        [
                            item[name]
                            for item in refinement_memory_update_diagnostics
                        ]
                    ).mean()
                    if refinement_memory_update_diagnostics
                    else zero
                )

        if (
            hasattr(self, "loop_attention_residual")
            or hasattr(self, "predictive_coding_residual")
            or hasattr(self, "dense_source_fusion")
        ):
            if loop_residual_call_index != loop_residual_total_calls:
                raise RuntimeError(
                    f"expected {loop_residual_total_calls} loop residual calls, got {loop_residual_call_index}"
                )
        if hasattr(self, "loop_attention_residual"):
            if not loop_attention_diagnostics:
                raise RuntimeError("loop attention residual produced no diagnostics")
            if routing_outputs is None:
                routing_outputs = {}
            attention_scalar_names = (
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
            )
            routing_outputs.update(
                {
                    f"loop_attention_{name}": torch.stack([item[name] for item in loop_attention_diagnostics]).mean()
                    for name in attention_scalar_names
                }
            )
            routing_outputs.update(
                {
                    "loop_attention_source_load": torch.stack(
                        [item["source_load"] for item in loop_attention_diagnostics],
                        dim=0,
                    ),
                    "loop_attention_calls": torch.tensor(
                        loop_residual_call_index,
                        device=input_embeddings.device,
                        dtype=torch.float32,
                    ),
                }
            )
        if hasattr(self, "predictive_coding_residual"):
            if not predictive_coding_diagnostics:
                raise RuntimeError("predictive coding produced no diagnostics")
            if routing_outputs is None:
                routing_outputs = {}
            predictive_scalar_names = (
                "nll",
                "error_rms",
                "precision_mean",
                "precision_std",
                "precision_min",
                "precision_max",
                "correction_rms",
                "error_context_rms",
            )
            routing_outputs.update(
                {
                    f"predictive_coding_{name}": torch.stack(
                        [item[name] for item in predictive_coding_diagnostics]
                    ).mean()
                    for name in predictive_scalar_names
                }
            )
            routing_outputs["predictive_coding_calls"] = torch.tensor(
                loop_residual_call_index,
                device=input_embeddings.device,
                dtype=torch.float32,
            )
            if predictive_coding_optimization:
                routing_outputs["predictive_coding_nll_per_example"] = torch.stack(
                    predictive_coding_optimization,
                    dim=1,
                ).mean(dim=1)
        if hasattr(self, "dense_source_fusion"):
            if not dense_source_fusion_diagnostics:
                raise RuntimeError("dense source fusion produced no diagnostics")
            if routing_outputs is None:
                routing_outputs = {}
            for name in ("residual_rms", "injection_rms_ratio"):
                routing_outputs[f"dense_source_fusion_{name}"] = torch.stack(
                    [item[name] for item in dense_source_fusion_diagnostics]
                ).mean()
        if hasattr(self, "dense_local_contrast"):
            if len(dense_local_contrast_diagnostics) != loop_residual_total_calls:
                raise RuntimeError(
                    f"expected {loop_residual_total_calls} dense local "
                    "contrast calls, got "
                    f"{len(dense_local_contrast_diagnostics)}"
                )
            if routing_outputs is None:
                routing_outputs = {}
            for name in (
                "gate",
                "gate_abs",
                "contrast_rms",
                "residual_rms",
                "residual_rms_ratio",
            ):
                routing_outputs[f"dense_local_contrast_{name}"] = torch.stack(
                    [item[name] for item in dense_local_contrast_diagnostics]
                ).mean()
        if hasattr(self, "adversarial_assistant"):
            if routing_outputs is None:
                routing_outputs = {}
            zero = torch.zeros(
                (),
                device=input_embeddings.device,
                dtype=torch.float32,
            )
            attack_names = (
                "attack_fraction",
                "perturbation_rms",
                "perturbation_relative_rms",
                "raw_rms",
                "epsilon",
                "grl_weight",
            )
            for name in attack_names:
                routing_outputs[f"aar_{name}"] = (
                    torch.stack([item[name] for item in aar_attack_diagnostics]).mean()
                    if aar_attack_diagnostics
                    else zero
                )
            routing_outputs["aar_attack_calls"] = torch.tensor(
                len(aar_attack_diagnostics),
                device=input_embeddings.device,
                dtype=torch.float32,
            )
            routing_outputs["aar_assistant_correction_rms"] = (
                torch.stack([item["correction_rms"] for item in aar_assistant_diagnostics]).mean()
                if aar_assistant_diagnostics
                else zero
            )
            routing_outputs["aar_assistant_calls"] = torch.tensor(
                len(aar_assistant_diagnostics),
                device=input_embeddings.device,
                dtype=torch.float32,
            )
        if hasattr(self, "observed_innovation_assistant"):
            if routing_outputs is None:
                routing_outputs = {}
            zero = torch.zeros(
                (),
                device=input_embeddings.device,
                dtype=torch.float32,
            )
            for name in (
                "reconstruction_rms",
                "innovation_rms",
                "assistant_correction_rms",
                "observed_cell_fraction",
                "observed_cells_per_example",
                "feedback_enabled",
                "reconstruction_weight",
            ):
                routing_outputs[f"observed_innovation_{name}"] = (
                    torch.stack([item[name] for item in observed_innovation_diagnostics]).mean()
                    if observed_innovation_diagnostics
                    else zero
                )
            routing_outputs["observed_innovation_calls"] = torch.tensor(
                len(observed_innovation_diagnostics),
                device=input_embeddings.device,
                dtype=torch.float32,
            )
            if observed_innovation_optimization:
                routing_outputs["observed_innovation_auxiliary_loss_per_example"] = torch.stack(
                    observed_innovation_optimization,
                    dim=1,
                ).mean(dim=1)
        if input_denoising_bundle is not None:
            if routing_outputs is None:
                routing_outputs = {}
            routing_outputs.update(input_denoising_bundle)
        if self.config.dense_grid_rope_residual:
            grid_rope_gates = [
                module.grid_rope_gate
                for module in self.recurrent_block.modules()
                if isinstance(module, Attention) and module.grid_rope_gate is not None
            ]
            if not grid_rope_gates:
                raise RuntimeError("dense grid RoPE has no attention gates")
            if routing_outputs is None:
                routing_outputs = {}
            stacked_grid_rope_gates = torch.cat(grid_rope_gates)
            routing_outputs["dense_grid_rope_gate"] = stacked_grid_rope_gates.to(torch.float32).mean()
            routing_outputs["dense_grid_rope_gate_abs"] = stacked_grid_rope_gates.to(torch.float32).abs().mean()
        elif self.config.dense_grid_rope_fixed_mix >= 0:
            if routing_outputs is None:
                routing_outputs = {}
            fixed_mix = torch.tensor(
                self.config.dense_grid_rope_fixed_mix,
                device=input_embeddings.device,
                dtype=torch.float32,
            )
            routing_outputs["dense_grid_rope_gate"] = fixed_mix
            routing_outputs["dense_grid_rope_gate_abs"] = fixed_mix.abs()

        # Only decode from the answer latent.
        output = self.lm_head(decode_latent)[:, self.puzzle_emb_len :]
        if hasattr(self, "dense_input_shape_prior"):
            shape_delta, shape_diagnostics = self.dense_input_shape_prior.logit_delta(
                decode_latent[:, self.puzzle_emb_len :],
                batch["inputs"],
            )
            output = output + shape_delta.to(output.dtype)
            if routing_outputs is None:
                routing_outputs = {}
            for name in (
                "gate",
                "gate_abs",
                "prior_rms",
                "input_eos_fraction",
                "input_interior_fraction",
            ):
                routing_outputs[f"dense_input_shape_prior_{name}"] = shape_diagnostics[name]
        if hasattr(self, "support_edit_logit_prior"):
            edit_delta, edit_diagnostics = self.support_edit_logit_prior.logit_delta(
                decode_latent[:, self.puzzle_emb_len :],
                batch["inputs"],
                batch["support_inputs"],
                batch["support_labels"],
                batch["support_mask"],
            )
            output = output + edit_delta.to(output.dtype)
            if routing_outputs is None:
                routing_outputs = {}
            for name in (
                "gate_abs",
                "prior_rms",
                "seen_row_fraction",
                "query_seen_transition_fraction",
                "query_copy_fallback_fraction",
            ):
                routing_outputs[f"dense_edit_prior_{name}"] = (
                    edit_diagnostics[name]
                )
        if hasattr(self, "support_role_terminal_prior"):
            role_delta, role_diagnostics = (
                self.support_role_terminal_prior.logit_delta(
                    decode_latent[:, self.puzzle_emb_len :],
                    batch["inputs"],
                    batch["support_inputs"],
                    batch["support_labels"],
                    batch["support_mask"],
                )
            )
            output = output + role_delta.to(output.dtype)
            if routing_outputs is None:
                routing_outputs = {}
            for name in (
                "effective_gain",
                "prior_rms",
                "seen_transition_fraction",
                "change_probability",
                "mask_density",
                "selected_component_density",
            ):
                routing_outputs[f"support_role_terminal_{name}"] = (
                    role_diagnostics[name]
                )
        if elastic_optimizer_step is not None:
            if routing_outputs is None:
                routing_outputs = {}
            routing_outputs["elastic_recurrence_depth"] = torch.tensor(
                grad_cycles,
                device=input_embeddings.device,
                dtype=torch.float32,
            )
            routing_outputs["elastic_recurrence_train_step"] = torch.tensor(
                elastic_optimizer_step,
                device=input_embeddings.device,
                dtype=torch.long,
            )
            if elastic_student_cycle is not None:
                if elastic_student_latent is None:
                    raise RuntimeError("elastic intermediate student state was not retained")
                student_output = self.lm_head(elastic_student_latent)[:, self.puzzle_emb_len :]
                # The student and final teacher must use exactly the same
                # output-side priors.  Diagnostics remain attached to the
                # teacher/final path so historical metric names are unchanged.
                if hasattr(self, "dense_input_shape_prior"):
                    student_shape_delta, _ = self.dense_input_shape_prior.logit_delta(
                        elastic_student_latent[:, self.puzzle_emb_len :],
                        batch["inputs"],
                    )
                    student_output = student_output + student_shape_delta.to(student_output.dtype)
                if hasattr(self, "support_edit_logit_prior"):
                    student_edit_delta, _ = self.support_edit_logit_prior.logit_delta(
                        elastic_student_latent[:, self.puzzle_emb_len :],
                        batch["inputs"],
                        batch["support_inputs"],
                        batch["support_labels"],
                        batch["support_mask"],
                    )
                    student_output = student_output + student_edit_delta.to(student_output.dtype)
                if hasattr(self, "support_role_terminal_prior"):
                    student_role_delta, _ = (
                        self.support_role_terminal_prior.logit_delta(
                            elastic_student_latent[:, self.puzzle_emb_len :],
                            batch["inputs"],
                            batch["support_inputs"],
                            batch["support_labels"],
                            batch["support_mask"],
                        )
                    )
                    student_output = student_output + student_role_delta.to(
                        student_output.dtype
                    )
                routing_outputs["elastic_intermediate_logits"] = student_output
                routing_outputs["elastic_intermediate_cycle"] = torch.tensor(
                    elastic_student_cycle,
                    device=input_embeddings.device,
                    dtype=torch.float32,
                )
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
            memory_code=(
                None if memory_code is None else memory_code.detach()
            ),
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
        # Loaded only after the base checkpoint so external scheduler weights
        # never become an accidental requirement of pretrained DRM state dicts.
        self.revocable_scheduler = None
        self.xflow_step_policy = None
        self.prism_quality_head = None

    @property
    def puzzle_emb(self):
        return self.core.puzzle_emb

    def set_state_noise_scheduler(self, scheduler):
        """Set the scheduler used for state perturbation noise."""
        self.state_noise_scheduler = scheduler

    def set_revocable_scheduler(self, scheduler: nn.Module | None) -> None:
        """Attach a frozen inference-only remasking policy after DRM loading."""

        if scheduler is None:
            self.revocable_scheduler = None
            return
        if not isinstance(scheduler, nn.Module):
            raise TypeError("revocable scheduler must be a torch module")
        scheduler.eval()
        for parameter in scheduler.parameters():
            parameter.requires_grad_(False)
        self.revocable_scheduler = scheduler

    def set_xflow_step_policy(self, policy: nn.Module | None) -> None:
        """Attach a frozen inference-only x-flow step-size policy."""

        if policy is None:
            self.xflow_step_policy = None
            return
        if not isinstance(policy, nn.Module):
            raise TypeError("x-flow step policy must be a torch module")
        policy.eval()
        for parameter in policy.parameters():
            parameter.requires_grad_(False)
        self.xflow_step_policy = policy

    def set_prism_quality_head(self, head: nn.Module | None) -> None:
        """Attach a frozen inference-only PRISM cell-quality adapter."""

        if head is None:
            self.prism_quality_head = None
            return
        head.eval().requires_grad_(False)
        self.prism_quality_head = head

    def uses_drm_inference(self) -> bool:
        """Whether evaluation should run the DRM timestep loop."""
        return self.config.discrete_diffusion_init

    @torch.no_grad()
    def reconstruct_input_from_candidate(
        self,
        batch: Dict[str, torch.Tensor],
        candidate_outputs: torch.Tensor,
        corruption_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Reconstruct known query-input cells while conditioning on a candidate.

        This is the label-safe inference path for the conjoint verifier.  The
        candidate is a proposed output from a prior generation pass; official
        query labels are neither accepted nor read.  Callers choose a
        deterministic subset of the known input cells to mask and rank
        candidates by reconstruction loss or exactness on those known cells.
        """

        if not self.config.input_denoising_candidate_conditioning:
            raise RuntimeError("candidate reconstruction requires candidate-conditioned input denoising")
        input_denoiser = getattr(self.core, "input_denoiser", None)
        if input_denoiser is None:
            raise RuntimeError("model has no input-denoising adapter")
        clean_inputs = batch.get("inputs")
        if clean_inputs is None:
            raise KeyError("candidate reconstruction requires batch['inputs']")
        if candidate_outputs.shape != clean_inputs.shape:
            raise ValueError("candidate outputs must match query-input shape")
        if corruption_mask.shape != clean_inputs.shape:
            raise ValueError("corruption mask must match query-input shape")
        if corruption_mask.dtype != torch.bool:
            raise ValueError("corruption mask must be boolean")
        valid = valid_input_cell_mask(
            clean_inputs,
            mask_token_id=self.config.mask_token_id,
        )
        if bool((corruption_mask & ~valid).any()):
            raise ValueError("corruption mask includes non-grid input cells")
        if not bool(corruption_mask.any()):
            raise ValueError("candidate reconstruction requires masked cells")

        task_prefix = self.core.encode_task(batch)
        if task_prefix is None:
            task_vector = torch.zeros(
                clean_inputs.shape[0],
                self.config.hidden_size,
                device=clean_inputs.device,
                dtype=self.core.forward_dtype,
            )
        else:
            task_vector = task_prefix[:, 0]
        corrupted_inputs = torch.where(
            corruption_mask,
            torch.full_like(clean_inputs, self.config.mask_token_id),
            clean_inputs,
        )
        valid_count = valid.sum(dim=1).clamp_min(1)
        timesteps = corruption_mask.sum(dim=1).to(torch.float32) / valid_count
        output = input_denoiser(
            corrupted_inputs,
            clean_targets=clean_inputs,
            corruption_mask=corruption_mask,
            task_vector=task_vector,
            timesteps=timesteps,
            candidate_outputs=candidate_outputs,
        )
        predictions = output.logits.argmax(dim=-1)
        correct = (predictions == clean_inputs) & corruption_mask
        masked_count = corruption_mask.sum(dim=1).clamp_min(1)
        masked_accuracy = correct.sum(dim=1).to(torch.float32) / masked_count
        masked_exact = (correct | ~corruption_mask).all(dim=1)
        return {
            "logits": output.logits,
            "predictions": predictions,
            "reconstruction_loss": output.reconstruction_loss_per_example,
            "masked_accuracy": masked_accuracy,
            "masked_exact": masked_exact,
            "masked_count": masked_count,
        }

    @torch.no_grad()
    def reconstruct_conjoint_from_candidate(
        self,
        batch: Dict[str, torch.Tensor],
        candidate_outputs: torch.Tensor,
        input_corruption_mask: torch.Tensor,
        output_corruption_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Denoise masked cells on both sides of a proposed input/output pair.

        The known query input and proposed output are independently masked.
        Each side is reconstructed while seeing only the corrupted other side,
        public demonstrations, and its own unmasked cells.  Query labels are
        neither accepted nor read.  Candidate ranking can therefore combine
        inverse input consistency with forward output self-consistency.
        """

        if not self.config.input_denoising_candidate_conditioning:
            raise RuntimeError("conjoint reconstruction requires candidate conditioning")
        input_denoiser = getattr(self.core, "input_denoiser", None)
        if input_denoiser is None:
            raise RuntimeError("model has no input-denoising adapter")
        clean_inputs = batch.get("inputs")
        if clean_inputs is None:
            raise KeyError("conjoint reconstruction requires batch['inputs']")
        if candidate_outputs.shape != clean_inputs.shape:
            raise ValueError("candidate outputs must match encoded query-input shape")
        for name, mask in (
            ("input", input_corruption_mask),
            ("output", output_corruption_mask),
        ):
            if mask.shape != clean_inputs.shape or mask.dtype != torch.bool:
                raise ValueError(f"{name} corruption mask must be boolean and match inputs")
            if not bool(mask.any()):
                raise ValueError(f"{name} corruption mask must contain masked cells")
        input_valid = valid_input_cell_mask(
            clean_inputs,
            mask_token_id=self.config.mask_token_id,
        )
        output_valid = valid_input_cell_mask(
            candidate_outputs,
            mask_token_id=self.config.mask_token_id,
        )
        if bool((input_corruption_mask & ~input_valid).any()):
            raise ValueError("input corruption mask includes non-grid cells")
        if bool((output_corruption_mask & ~output_valid).any()):
            raise ValueError("output corruption mask includes non-grid cells")

        task_prefix = self.core.encode_task(batch)
        if task_prefix is None:
            task_vector = torch.zeros(
                clean_inputs.shape[0],
                self.config.hidden_size,
                device=clean_inputs.device,
                dtype=self.core.forward_dtype,
            )
        else:
            task_vector = task_prefix[:, 0]
        corrupted_inputs = torch.where(
            input_corruption_mask,
            torch.full_like(clean_inputs, self.config.mask_token_id),
            clean_inputs,
        )
        corrupted_outputs = torch.where(
            output_corruption_mask,
            torch.full_like(candidate_outputs, self.config.mask_token_id),
            candidate_outputs,
        )
        input_timesteps = (
            input_corruption_mask.sum(dim=1).to(torch.float32)
            / input_valid.sum(dim=1).clamp_min(1)
        )
        output_timesteps = (
            output_corruption_mask.sum(dim=1).to(torch.float32)
            / output_valid.sum(dim=1).clamp_min(1)
        )
        input_result = input_denoiser(
            corrupted_inputs,
            clean_targets=clean_inputs,
            corruption_mask=input_corruption_mask,
            task_vector=task_vector,
            timesteps=input_timesteps,
            candidate_outputs=corrupted_outputs,
        )
        output_result = input_denoiser(
            corrupted_outputs,
            clean_targets=candidate_outputs,
            corruption_mask=output_corruption_mask,
            task_vector=task_vector,
            timesteps=output_timesteps,
            candidate_outputs=corrupted_inputs,
        )

        def side_metrics(
            logits: torch.Tensor,
            target: torch.Tensor,
            mask: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            prediction = logits.argmax(dim=-1)
            correct = (prediction == target) & mask
            count = mask.sum(dim=1).clamp_min(1)
            accuracy = correct.sum(dim=1).to(torch.float32) / count
            exact = (correct | ~mask).all(dim=1)
            return accuracy, exact, count

        input_accuracy, input_exact, input_count = side_metrics(
            input_result.logits,
            clean_inputs,
            input_corruption_mask,
        )
        output_accuracy, output_exact, output_count = side_metrics(
            output_result.logits,
            candidate_outputs,
            output_corruption_mask,
        )
        joint_loss = 0.5 * (
            input_result.reconstruction_loss_per_example
            + output_result.reconstruction_loss_per_example
        )
        return {
            "input_logits": input_result.logits,
            "output_logits": output_result.logits,
            "input_reconstruction_loss": input_result.reconstruction_loss_per_example,
            "output_reconstruction_loss": output_result.reconstruction_loss_per_example,
            "joint_reconstruction_loss": joint_loss,
            "input_masked_accuracy": input_accuracy,
            "output_masked_accuracy": output_accuracy,
            "input_masked_exact": input_exact,
            "output_masked_exact": output_exact,
            "joint_masked_exact": input_exact & output_exact,
            "input_masked_count": input_count,
            "output_masked_count": output_count,
        }

    def get_drm_inference_timesteps(self) -> List[int]:
        """Return DRM timesteps for iterative evaluation denoising."""
        return self.core.masking_scheduler.get_timesteps()

    def get_routed_choice_count(self) -> int:
        """Number of selectable experts or cooperative expert pairs."""
        return int(getattr(self.core, "routed_choice_count", 0))

    def get_drm_eval_puzzle_prefix(self, carry: ACTLoopState) -> torch.Tensor:
        """Freeze the puzzle prefix once per eval batch (pretrain_drm behavior)."""
        return carry.recurrent_state.decode_latent[:, : self.core.puzzle_emb_len, :].clone()

    @torch.no_grad()
    def initialize_drm_refinement_carry(
        self,
        carry: ACTLoopState,
        draft_grid_tokens: torch.Tensor,
        *,
        initial_timestep: int,
        mask_token_id: int,
    ) -> ACTLoopState:
        """Reset recurrence around an editable completed draft.

        The task prefix is preserved, while scratchpad/ACT state is reset so a
        refinement pass is a genuine second denoising pass rather than extra
        hidden-state recurrence.  ``draft_grid_tokens`` already contains MASK
        at the label-free subset selected for revision.
        """
        if draft_grid_tokens.ndim != 2:
            raise ValueError("refinement draft must have shape [batch, sequence]")
        if draft_grid_tokens.shape[0] != carry.recurrent_state.decode_latent.shape[0]:
            raise ValueError("refinement draft batch size changed")
        if draft_grid_tokens.shape[1] != self.config.seq_len:
            raise ValueError("refinement draft sequence length changed")
        scheduler = self.core.masking_scheduler
        if not 0 < int(initial_timestep) <= scheduler.num_train_timesteps:
            raise ValueError("refinement initial timestep is out of range")
        if int(mask_token_id) != int(self.config.mask_token_id):
            raise ValueError("refinement MASK token does not match the model")

        decode_latent = self.core._embed_labels(
            draft_grid_tokens,
            carry.task_prefix,
        )
        batch_size = draft_grid_tokens.shape[0]
        scratchpad_latent = (
            self.core.scratchpad_init.to(draft_grid_tokens.device)
            .expand(batch_size, decode_latent.shape[1], -1)
            .clone()
        )
        recurrent_state = RecurrentState(
            decode_latent=decode_latent,
            scratchpad_latent=scratchpad_latent,
            outer_timestep=torch.full(
                (batch_size,),
                float(initial_timestep) / max(scheduler.num_train_timesteps - 1, 1),
                device=draft_grid_tokens.device,
                dtype=torch.float32,
            ),
            mask_fraction=(draft_grid_tokens == mask_token_id).to(torch.float32).mean(dim=-1),
        )
        return ACTLoopState(
            recurrent_state=recurrent_state,
            step_count=torch.zeros_like(carry.step_count),
            is_halted=torch.zeros_like(carry.is_halted),
            active_batch=carry.active_batch,
            task_prefix=carry.task_prefix,
        )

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
            raise RuntimeError("basic-structure predictions require arch.basic_structure_aux=true")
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
        self_conditioning_weight: float = 0.0,
        self_conditioning_temperature: float = 1.0,
        xflow_enabled: bool = False,
        xflow_minimum_step_fraction: float = 1.0 / 256.0,
        xflow_reedit_margin: float = 0.1,
        xflow_interpolation: str = "linear",
        xflow_step_fraction_override: torch.Tensor | None = None,
        current_grid_tokens: torch.Tensor | None = None,
        decoder_state: Dict[str, torch.Tensor] | None = None,
        return_grid_tokens: bool = False,
    ) -> ACTLoopState | tuple[ACTLoopState, torch.Tensor]:
        """
        Apply one DRM remasking step and inject it back into ``decode_latent``.

        A positive self-conditioning weight preserves the previous clean-token
        distribution at positions that remain masked. The historical path
        replaces every such position by the single MASK embedding, discarding
        the logits that were just computed. Here the expected vocabulary
        embedding is added as a residual from MASK. At weight zero the method
        follows the historical operations exactly.
        """
        if not 0.0 <= self_conditioning_weight <= 1.0:
            raise ValueError("self_conditioning_weight must be between zero and one")
        if self_conditioning_temperature <= 0:
            raise ValueError("self_conditioning_temperature must be positive")
        if xflow_enabled and self_conditioning_weight > 0:
            raise ValueError("x-flow and historical self-conditioning are exclusive")
        scheduler = self.core.masking_scheduler
        grid_predictions = preds["preds"].clone()
        device = grid_predictions.device
        xflow_state = None

        if xflow_enabled:
            if current_grid_tokens is None:
                raise ValueError("x-flow requires the current discrete grid")
            if decoder_state is None:
                raise ValueError("x-flow requires persistent decoder state")
            if self.revocable_scheduler is not None or any(
                (
                    self.config.diffusion_inference_entropy_budget,
                    self.config.diffusion_inference_bacd,
                    self.config.diffusion_inference_tau_budget,
                    scheduler.confidence_masking,
                    self.config.diffusion_inference_running_confidence_remasking,
                    self.config.diffusion_inference_monotonic_rule != "none",
                    self.config.diffusion_inference_spatial_frontier,
                    self.config.diffusion_inference_iddm,
                )
            ):
                raise ValueError("x-flow must be isolated from other remasking policies")
            logits = preds["logits"]
            if logits.shape[:2] != grid_predictions.shape:
                raise ValueError("x-flow logits must match DRM predictions")
            clean_logits = logits.to(torch.float32).clone()
            clean_logits[..., mask_token_id] = -torch.inf
            probabilities = torch.softmax(clean_logits, dim=-1)
            confidences, clean_predictions = probabilities.max(dim=-1)
            predicted_state = self.core._embed_labels(
                clean_predictions,
                carry.task_prefix,
            )[:, self.core.puzzle_emb_len :]
            mask_tokens = torch.full_like(clean_predictions, mask_token_id)
            mask_state = self.core._embed_labels(
                mask_tokens,
                carry.task_prefix,
            )[:, self.core.puzzle_emb_len :]
            current_state = decoder_state.setdefault(
                "xflow_state",
                carry.recurrent_state.decode_latent[:, self.core.puzzle_emb_len :].clone(),
            )
            progress = decoder_state.setdefault(
                "xflow_progress",
                torch.zeros_like(confidences, dtype=torch.float32),
            )
            if current_state.shape != predicted_state.shape:
                raise ValueError("x-flow state shape changed")
            if progress.shape != confidences.shape:
                raise ValueError("x-flow progress shape changed")
            from models.drm_rl import (
                x_prediction_flow_step,
                xflow_logscale_step_fraction,
                xflow_policy_features,
            )

            if xflow_step_fraction_override is None and self.xflow_step_policy is not None:
                global_progress = 1.0 - float(timestep) / max(
                    scheduler.num_train_timesteps - 1,
                    1,
                )
                policy_features = xflow_policy_features(
                    logits,
                    progress,
                    global_progress,
                    mask_token_id=mask_token_id,
                )
                _alpha, _beta, policy_mean, _concentration = self.xflow_step_policy(policy_features)
                xflow_step_fraction_override = xflow_logscale_step_fraction(policy_mean)

            xflow_state, progress, flow_metrics = x_prediction_flow_step(
                current_state,
                predicted_state,
                mask_state,
                progress,
                confidences,
                minimum_step_fraction=xflow_minimum_step_fraction,
                reedit_margin=xflow_reedit_margin,
                interpolation=xflow_interpolation,
                hard_commit=True,
                terminal=timestep == 0,
                step_fraction_override=xflow_step_fraction_override,
            )
            decoder_state["xflow_state"] = xflow_state
            decoder_state["xflow_progress"] = progress
            decoder_state["xflow_last_step_fraction"] = flow_metrics["step_fraction"]
            decoder_state["xflow_last_reedited"] = flow_metrics["reedited"]
            decoder_state["xflow_last_hard_committed"] = flow_metrics["hard_committed"]
            grid_predictions = torch.full_like(clean_predictions, mask_token_id)
            committed = progress >= 0.99
            grid_predictions[committed] = clean_predictions[committed]
        elif self.revocable_scheduler is not None:
            if current_grid_tokens is None:
                raise ValueError("revocable scheduling requires the current discrete grid")
            if current_grid_tokens.shape != grid_predictions.shape:
                raise ValueError("current scheduler grid must match DRM predictions")
            logits = preds["logits"]
            if logits.shape[:2] != grid_predictions.shape:
                raise ValueError("scheduler logits must match DRM predictions")
            grid_size = math.isqrt(grid_predictions.shape[1])
            if grid_size * grid_size != grid_predictions.shape[1]:
                raise ValueError("revocable scheduler requires a square grid")
            from models.drm_rl import revocable_scheduler_features

            scheduler_input_dim = int(getattr(self.revocable_scheduler, "input_dim", 6))
            scheduler_feature_mode = str(getattr(self.revocable_scheduler, "feature_mode", "summary"))
            quality_probabilities = None
            hidden_states = None
            if scheduler_feature_mode == "remedi_prior" or scheduler_input_dim == 7:
                quality_logits = preds.get("prism_quality_logits")
                if quality_logits is None:
                    raise RuntimeError("RemeDi-prior scheduler requires its source-matched confidence head")
                quality_probabilities = torch.sigmoid(quality_logits)
            elif scheduler_feature_mode == "latent_upm":
                hidden_states = preds.get("revocable_scheduler_hidden_states")
                if hidden_states is None:
                    raise RuntimeError("latent UPM scheduler requires frozen final cell states")
                if hidden_states.shape[-1] + 4 != scheduler_input_dim:
                    raise RuntimeError("latent UPM scheduler hidden width changed")
            elif scheduler_input_dim != 6:
                raise RuntimeError("revocable scheduler has an unsupported feature width")
            features = revocable_scheduler_features(
                logits,
                current_grid_tokens,
                mask_token_id=mask_token_id,
                step_fraction=float(timestep) / scheduler.num_train_timesteps,
                grid_size=grid_size,
                quality_probabilities=quality_probabilities,
                hidden_states=hidden_states,
            )
            eligible = grid_predictions != 0
            # A row with no predicted valid cells has no scheduling action.
            policy_eligible = eligible.clone()
            empty_rows = ~policy_eligible.any(dim=1)
            if bool(empty_rows.any()):
                policy_eligible[empty_rows, 0] = True
            scores = self.revocable_scheduler(features, policy_eligible)
            num_non_zero = eligible.sum(dim=1)
            proportion = float(timestep) / scheduler.num_train_timesteps
            num_to_mask = torch.minimum(
                (proportion * num_non_zero.to(torch.float32)).to(torch.long).clamp_min(0),
                num_non_zero,
            )
            keep_counts = num_non_zero - num_to_mask
            for batch_idx in range(grid_predictions.shape[0]):
                eligible_positions = torch.where(eligible[batch_idx])[0]
                keep_count = int(keep_counts[batch_idx])
                if keep_count == eligible_positions.numel():
                    continue
                keep_mask = torch.zeros_like(eligible[batch_idx])
                if keep_count:
                    eligible_scores = scores[batch_idx, eligible_positions]
                    retained = eligible_positions[
                        torch.topk(
                            eligible_scores,
                            k=keep_count,
                            largest=True,
                            sorted=False,
                        ).indices
                    ]
                    keep_mask[retained] = True
                grid_predictions[batch_idx, eligible[batch_idx] & ~keep_mask] = mask_token_id
        elif self.config.diffusion_inference_stability_weighted_decoding:
            if current_grid_tokens is None:
                raise ValueError("SWD requires the current discrete grid")
            if decoder_state is None:
                raise ValueError("SWD requires persistent decoder state")
            if current_grid_tokens.shape != grid_predictions.shape:
                raise ValueError("current SWD grid must match DRM predictions")
            logits = preds["logits"]
            if logits.shape[:2] != grid_predictions.shape:
                raise ValueError("SWD logits must match DRM predictions")

            from models.drm_rl import stability_weighted_scores

            clean_logits = logits.to(torch.float32).clone()
            clean_logits[..., mask_token_id] = -torch.inf
            clean_probabilities = torch.softmax(clean_logits, dim=-1)
            confidences, clean_predictions = clean_probabilities.max(dim=-1)
            previous_probabilities = decoder_state.get("swd_previous_probabilities")
            if previous_probabilities is None:
                previous_probabilities = torch.ones_like(clean_probabilities)
                previous_probabilities[..., mask_token_id] = 0.0
                previous_probabilities /= previous_probabilities.sum(dim=-1, keepdim=True)
            elif previous_probabilities.shape != clean_probabilities.shape:
                raise ValueError("SWD decoder probability state shape changed")
            scores, instability = stability_weighted_scores(
                clean_probabilities,
                previous_probabilities,
                penalty=self.config.diffusion_inference_stability_penalty,
                base_scores=confidences,
            )

            grid_predictions = clean_predictions.clone()
            eligible = grid_predictions != 0
            num_non_zero = eligible.sum(dim=1)
            proportion = float(timestep) / scheduler.num_train_timesteps
            num_to_mask = torch.minimum(
                (proportion * num_non_zero.to(torch.float32)).to(torch.long).clamp_min(0),
                num_non_zero,
            )
            for batch_idx in range(grid_predictions.shape[0]):
                total_to_mask = int(num_to_mask[batch_idx])
                if total_to_mask == 0:
                    continue
                eligible_positions = torch.where(eligible[batch_idx])[0]
                positions_to_mask = eligible_positions[
                    torch.argsort(
                        scores[batch_idx, eligible_positions],
                        stable=True,
                    )[:total_to_mask]
                ]
                grid_predictions[batch_idx, positions_to_mask] = mask_token_id

            newly_committed = (current_grid_tokens == mask_token_id) & (grid_predictions != mask_token_id)
            decoder_state["swd_previous_probabilities"] = clean_probabilities.detach().clone()
            decoder_state["swd_last_instability"] = instability
            decoder_state["swd_last_scores"] = scores
            decoder_state["swd_last_predictions"] = clean_predictions
            decoder_state["swd_last_newly_committed"] = newly_committed
            decoder_state["swd_last_mask_count"] = num_to_mask
        elif self.config.diffusion_inference_spatial_frontier:
            if current_grid_tokens is None:
                raise ValueError("spatial-frontier decoding requires the current grid")
            if decoder_state is None:
                raise ValueError("spatial-frontier decoding requires persistent decoder state")
            if current_grid_tokens.shape != grid_predictions.shape:
                raise ValueError("current frontier grid must match DRM predictions")
            logits = preds["logits"]
            if logits.shape[:2] != grid_predictions.shape:
                raise ValueError("frontier logits must match DRM predictions")
            grid_size = math.isqrt(grid_predictions.shape[1])
            if grid_size * grid_size != grid_predictions.shape[1]:
                raise ValueError("spatial-frontier decoding requires a square grid")

            clean_logits = logits.to(torch.float32).clone()
            clean_logits[..., mask_token_id] = -torch.inf
            clean_probabilities = torch.softmax(clean_logits, dim=-1)
            confidences, clean_predictions = clean_probabilities.max(dim=-1)
            eligible = clean_predictions != 0
            num_non_zero = eligible.sum(dim=1)
            proportion = float(timestep) / scheduler.num_train_timesteps
            num_to_mask = torch.minimum(
                (proportion * num_non_zero.to(torch.float32)).to(torch.long).clamp_min(0),
                num_non_zero,
            )
            keep_counts = num_non_zero - num_to_mask

            from models.drm_rl import (
                connected_component_confidence_seeds,
                spatial_frontier_keep_mask,
            )

            seed_mask = decoder_state.get("spatial_frontier_seed_mask")
            if seed_mask is None:
                seed_mask = connected_component_confidence_seeds(
                    confidences,
                    eligible,
                    grid_size=grid_size,
                )
                decoder_state["spatial_frontier_seed_mask"] = seed_mask
            elif seed_mask.shape != eligible.shape:
                raise ValueError("spatial-frontier seed state shape changed")
            committed = (current_grid_tokens != mask_token_id) & (current_grid_tokens != 0) & eligible
            keep_mask, radii = spatial_frontier_keep_mask(
                confidences,
                eligible,
                committed,
                seed_mask,
                keep_counts,
                grid_size=grid_size,
            )
            grid_predictions = clean_predictions.to(current_grid_tokens.dtype)
            grid_predictions[eligible & ~keep_mask] = mask_token_id
            decoder_state["spatial_frontier_last_radius"] = radii
            decoder_state["spatial_frontier_last_keep_count"] = keep_counts
            decoder_state["spatial_frontier_last_seed_count"] = (seed_mask & eligible).sum(dim=1)
        elif self.config.diffusion_inference_running_confidence_remasking:
            if current_grid_tokens is None:
                raise ValueError("running-confidence remasking requires the current discrete grid")
            if decoder_state is None:
                raise ValueError("running-confidence remasking requires persistent decoder state")
            if current_grid_tokens.shape != grid_predictions.shape:
                raise ValueError("current running-confidence grid must match DRM predictions")
            logits = preds["logits"]
            if logits.shape[:2] != grid_predictions.shape:
                raise ValueError("running-confidence logits must match DRM predictions")

            # RCR updates only the positions that are currently masked. Tokens
            # already committed keep both their value and the confidence from
            # the call that filled them; a later global ranking may revoke them.
            clean_logits = logits.to(torch.float32).clone()
            clean_logits[..., mask_token_id] = -torch.inf
            clean_probabilities = torch.softmax(clean_logits, dim=-1)
            confidences, clean_predictions = clean_probabilities.max(dim=-1)
            still_masked = current_grid_tokens == mask_token_id
            running_confidence = decoder_state.setdefault(
                "rcr_running_confidence",
                torch.full_like(confidences, torch.inf, dtype=torch.float32),
            )
            if running_confidence.shape != confidences.shape:
                raise ValueError("running-confidence decoder state shape changed")

            candidate_grid = current_grid_tokens.clone()
            candidate_grid[still_masked] = clean_predictions[still_masked]
            running_confidence[still_masked] = confidences[still_masked]

            eligible = candidate_grid != 0
            num_non_zero = eligible.sum(dim=1)
            proportion = float(timestep) / scheduler.num_train_timesteps
            num_to_mask = torch.minimum(
                (proportion * num_non_zero.to(torch.float32)).to(torch.long).clamp_min(0),
                num_non_zero,
            )
            grid_predictions = candidate_grid.clone()
            reedited = torch.zeros(
                candidate_grid.shape[0],
                device=device,
                dtype=torch.long,
            )
            for batch_idx in range(candidate_grid.shape[0]):
                total_to_mask = int(num_to_mask[batch_idx])
                if total_to_mask == 0:
                    continue
                eligible_positions = torch.where(eligible[batch_idx])[0]
                selected = torch.argsort(
                    running_confidence[batch_idx, eligible_positions],
                    stable=True,
                )[:total_to_mask]
                positions_to_mask = eligible_positions[selected]
                reedited[batch_idx] = (current_grid_tokens[batch_idx, positions_to_mask] != mask_token_id).sum()
                grid_predictions[batch_idx, positions_to_mask] = mask_token_id

            decoder_state["rcr_last_reedited"] = reedited
            decoder_state["rcr_last_mask_count"] = num_to_mask
            decoder_state["rcr_last_committed_count"] = (grid_predictions != mask_token_id).sum(dim=1)
        elif self.config.diffusion_inference_monotonic_rule != "none":
            if current_grid_tokens is None:
                raise ValueError("monotonic unmasking requires the current grid")
            if current_grid_tokens.shape != grid_predictions.shape:
                raise ValueError("monotonic unmasking grid must match predictions")
            logits = preds["logits"]
            if logits.shape[:2] != grid_predictions.shape:
                raise ValueError("monotonic unmasking logits must match predictions")

            still_masked = current_grid_tokens == mask_token_id
            total_positions = still_masked.shape[1]
            if timestep == 0:
                commit_count = still_masked.sum(dim=1)
            else:
                scheduled_total = round((1.0 - float(timestep) / scheduler.num_train_timesteps) * total_positions)
                already_committed = (~still_masked).sum(dim=1)
                commit_count = (scheduled_total - already_committed).clamp_min(0)
                commit_count = torch.minimum(commit_count, still_masked.sum(dim=1))

            from models.drm_rl import monotonic_fixed_cardinality_commit_mask

            commit_mask, scores = monotonic_fixed_cardinality_commit_mask(
                logits,
                still_masked,
                commit_count,
                mask_token_id=mask_token_id,
                score_rule=self.config.diffusion_inference_monotonic_rule,
            )
            clean_logits = logits.to(torch.float32).clone()
            clean_logits[..., mask_token_id] = -torch.inf
            clean_predictions = clean_logits.argmax(dim=-1)
            grid_predictions = current_grid_tokens.clone()
            grid_predictions[commit_mask] = clean_predictions[commit_mask].to(grid_predictions.dtype)
            if decoder_state is not None:
                decoder_state["monotonic_last_commit_mask"] = commit_mask
                decoder_state["monotonic_last_scores"] = scores
                decoder_state["monotonic_last_commit_count"] = commit_count
        elif self.config.diffusion_inference_entropy_budget:
            if current_grid_tokens is None:
                raise ValueError("entropy-budget decoding requires the current discrete grid")
            if current_grid_tokens.shape != grid_predictions.shape:
                raise ValueError("current entropy-budget grid must match DRM predictions")
            logits = preds["logits"]
            if logits.shape[:2] != grid_predictions.shape:
                raise ValueError("entropy-budget logits must match DRM predictions")

            clean_logits = logits.to(torch.float32).clone()
            clean_logits[..., mask_token_id] = -torch.inf
            clean_predictions = clean_logits.argmax(dim=-1)
            progress_remaining = float(timestep) / max(
                scheduler.num_train_timesteps - 1,
                1,
            )
            temperature = self.config.diffusion_inference_entropy_temperature_end + progress_remaining * (
                self.config.diffusion_inference_entropy_temperature_start
                - self.config.diffusion_inference_entropy_temperature_end
            )
            probabilities = torch.softmax(clean_logits / temperature, dim=-1)
            entropies = -(probabilities * torch.log(probabilities.clamp_min(torch.finfo(torch.float32).tiny))).sum(
                dim=-1
            )
            sampled_predictions = torch.multinomial(
                probabilities.reshape(-1, probabilities.shape[-1]),
                num_samples=1,
            ).reshape(grid_predictions.shape)
            if timestep == 0:
                # Algorithm 1 returns the deterministic prediction at the
                # maximum horizon rather than a final temperature sample.
                grid_predictions = clean_predictions.to(current_grid_tokens.dtype)
            else:
                from models.drm_rl import entropy_budget_commit_mask

                commit_mask = entropy_budget_commit_mask(
                    entropies,
                    torch.ones_like(current_grid_tokens, dtype=torch.bool),
                    budget=self.config.diffusion_inference_entropy_budget_value,
                )
                # Unlike the monotonic tau policy, the paper sampler recomputes
                # its accepted set and renoises every other position. MASK is
                # DRM's learned representation of that uniform latent prior.
                grid_predictions = torch.full_like(
                    current_grid_tokens,
                    mask_token_id,
                )
                grid_predictions[commit_mask] = sampled_predictions[commit_mask].to(grid_predictions.dtype)
        elif self.config.diffusion_inference_bacd:
            if current_grid_tokens is None:
                raise ValueError("BACD requires the current discrete grid")
            if decoder_state is None:
                raise ValueError("BACD requires persistent decoder state")
            if current_grid_tokens.shape != grid_predictions.shape:
                raise ValueError("current BACD grid must match DRM predictions")
            logits = preds["logits"]
            if logits.shape[:2] != grid_predictions.shape:
                raise ValueError("BACD logits must match DRM predictions")

            clean_logits = logits.to(torch.float32).clone()
            clean_logits[..., mask_token_id] = -torch.inf
            clean_probabilities = torch.softmax(clean_logits, dim=-1)
            confidences, clean_predictions = clean_probabilities.max(dim=-1)
            still_masked = current_grid_tokens == mask_token_id
            batch_size = grid_predictions.shape[0]
            confidence_sum = decoder_state.setdefault(
                "bacd_confidence_sum",
                torch.zeros(batch_size, device=device, dtype=torch.float32),
            )
            confidence_count = decoder_state.setdefault(
                "bacd_confidence_count",
                torch.zeros(batch_size, device=device, dtype=torch.long),
            )
            if confidence_sum.shape != (batch_size,) or confidence_count.shape != (batch_size,):
                raise ValueError("BACD decoder state batch shape changed")

            if timestep == 0:
                commit_mask = still_masked
            else:
                from models.drm_rl import bacd_commit_mask

                commit_mask, thresholds = bacd_commit_mask(
                    confidences,
                    still_masked,
                    confidence_sum,
                    confidence_count,
                    lower_threshold=(self.config.diffusion_inference_bacd_lower_threshold),
                    upper_threshold=(self.config.diffusion_inference_bacd_upper_threshold),
                )
                decoder_state["bacd_last_threshold"] = thresholds
                decoder_state["bacd_confidence_sum"] = confidence_sum + (
                    confidences * commit_mask.to(confidences.dtype)
                ).sum(dim=1)
                decoder_state["bacd_confidence_count"] = confidence_count + (commit_mask.sum(dim=1))
            grid_predictions = current_grid_tokens.clone()
            grid_predictions[commit_mask] = clean_predictions[commit_mask].to(grid_predictions.dtype)
        elif self.config.diffusion_inference_tau_budget:
            if current_grid_tokens is None:
                raise ValueError("tau-budget decoding requires the current discrete grid")
            if current_grid_tokens.shape != grid_predictions.shape:
                raise ValueError("current tau-budget grid must match DRM predictions")
            logits = preds["logits"]
            if logits.shape[:2] != grid_predictions.shape:
                raise ValueError("tau-budget logits must match DRM predictions")

            # MASK is a latent state, not a valid committed output token.
            clean_logits = logits.to(torch.float32).clone()
            clean_logits[..., mask_token_id] = -torch.inf
            clean_probabilities = torch.softmax(clean_logits, dim=-1)
            confidences, clean_predictions = clean_probabilities.max(dim=-1)
            still_masked = current_grid_tokens == mask_token_id

            if timestep == 0:
                # DRM evaluation has a fixed horizon, whereas SLIM-RL loops
                # until all positions are committed.  The terminal boundary
                # must therefore be clean and cannot retain latent MASKs.
                commit_mask = still_masked
            else:
                from models.drm_rl import tau_budget_commit_mask

                minimum_commit_count: int | torch.Tensor = 0
                if self.config.diffusion_inference_tau_progress_floor:
                    total_positions = still_masked.shape[1]
                    scheduled_total = round((1.0 - float(timestep) / scheduler.num_train_timesteps) * total_positions)
                    already_committed = (~still_masked).sum(dim=1)
                    minimum_commit_count = (scheduled_total - already_committed).clamp_min(0)
                    minimum_commit_count = torch.minimum(
                        minimum_commit_count,
                        still_masked.sum(dim=1),
                    )
                commit_mask = tau_budget_commit_mask(
                    confidences,
                    still_masked,
                    threshold=self.config.diffusion_inference_tau_threshold,
                    budget_multiplier=(self.config.diffusion_inference_tau_budget_multiplier),
                    minimum_commit_count=minimum_commit_count,
                )
            grid_predictions = current_grid_tokens.clone()
            grid_predictions[commit_mask] = clean_predictions[commit_mask].to(grid_predictions.dtype)
        elif self.config.diffusion_inference_iddm:
            if current_grid_tokens is None:
                raise ValueError("IDDM decoding requires the current discrete grid")
            if decoder_state is None:
                raise ValueError("IDDM decoding requires persistent decoder state")
            if current_grid_tokens.shape != grid_predictions.shape:
                raise ValueError("current IDDM grid must match DRM predictions")

            # For absorbing-MASK diffusion, gamma is clean-state mass and
            # (1-gamma) is the scheduler's mask ratio.  The first latent is the
            # all-MASK prior, so its previous mask mass is one.  Subsequent
            # calls must move monotonically toward the clean endpoint.
            mask_ratio = float(scheduler.get_mask_ratios(torch.tensor(float(timestep), device=device)).item())
            previous_mask_ratio = float(decoder_state.get("iddm_previous_mask_ratio", 1.0))
            if mask_ratio > previous_mask_ratio + 1e-7:
                raise ValueError("IDDM timesteps must have nonincreasing mask ratio")
            conditional_stay = mask_ratio / previous_mask_ratio if previous_mask_ratio > 0 else 0.0
            forgetting = float(self.config.diffusion_inference_iddm_lambda)
            stay_weight = (1.0 - forgetting) * conditional_stay
            prior_weight = forgetting * mask_ratio
            flip_weight = 1.0 - stay_weight - prior_weight
            if min(stay_weight, prior_weight, flip_weight) < -1e-6:
                raise RuntimeError("IDDM transition produced a negative weight")
            stay_weight = max(0.0, min(1.0, stay_weight))
            prior_weight = max(0.0, min(1.0 - stay_weight, prior_weight))

            action_uniform = scheduler.get_noise(grid_predictions, device=device)
            stay = action_uniform < stay_weight
            resample_prior = (action_uniform >= stay_weight) & (action_uniform < stay_weight + prior_weight)
            grid_predictions = torch.where(
                stay,
                current_grid_tokens,
                grid_predictions,
            )
            grid_predictions = torch.where(
                resample_prior,
                torch.full_like(grid_predictions, mask_token_id),
                grid_predictions,
            )
            decoder_state["iddm_previous_mask_ratio"] = mask_ratio
            decoder_state["iddm_last_stay_weight"] = stay_weight
            decoder_state["iddm_last_prior_weight"] = prior_weight
            decoder_state["iddm_last_flip_weight"] = max(0.0, flip_weight)
        elif scheduler.confidence_masking:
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

        if xflow_state is None:
            full_y_embedding = self.core._embed_labels(
                grid_predictions,
                carry.task_prefix,
            )
            previous_y_embedding = full_y_embedding[:, self.core.puzzle_emb_len :, :]
        else:
            previous_y_embedding = xflow_state
        if self_conditioning_weight > 0:
            logits = preds["logits"]
            if logits.shape[:2] != grid_predictions.shape:
                raise ValueError("self-conditioning logits must match prediction batch/tokens")
            embedding_weight = self.core.embed_tokens_labels.embedding_weight
            if logits.shape[-1] != embedding_weight.shape[0]:
                raise ValueError("self-conditioning logits vocabulary does not match embeddings")
            probabilities = torch.softmax(
                logits.to(torch.float32) / self_conditioning_temperature,
                dim=-1,
            )
            expected_embedding = probabilities.to(embedding_weight.dtype).matmul(embedding_weight)
            mask_embedding = embedding_weight[mask_token_id].view(1, 1, -1)
            belief_residual = self.core.embed_scale * (expected_embedding - mask_embedding)
            remained_masked = grid_predictions == mask_token_id
            previous_y_embedding = previous_y_embedding + (
                remained_masked.unsqueeze(-1).to(belief_residual.dtype) * self_conditioning_weight * belief_residual
            ).to(previous_y_embedding.dtype)
        decode_latent = torch.cat([puzzle_prefix, previous_y_embedding], dim=1)
        new_state = RecurrentState(
            decode_latent=decode_latent,
            scratchpad_latent=carry.recurrent_state.scratchpad_latent,
            outer_timestep=torch.full(
                (decode_latent.shape[0],),
                float(timestep) / max(scheduler.num_train_timesteps - 1, 1),
                device=decode_latent.device,
                dtype=torch.float32,
            ),
            mask_fraction=(
                grid_predictions == mask_token_id
            ).to(torch.float32).mean(dim=-1),
            memory_code=carry.recurrent_state.memory_code,
        )
        updated_carry = ACTLoopState(
            recurrent_state=new_state,
            step_count=carry.step_count,
            is_halted=carry.is_halted,
            active_batch=carry.active_batch,
            task_prefix=carry.task_prefix,
        )
        if return_grid_tokens:
            return updated_carry, grid_predictions
        return updated_carry

    def initial_carry(self, batch: Dict[str, torch.Tensor]):
        batch_size = batch["inputs"].shape[0]
        task_prefix = self.core.encode_task(batch)

        if self.training:
            recurrent_state = self.core.diffusion_state(batch, task_prefix)
        else:
            recurrent_state = self.core.inference_state(batch, task_prefix)

        return ACTLoopState(
            recurrent_state=recurrent_state,
            step_count=torch.zeros((batch_size,), dtype=torch.int32),
            is_halted=torch.zeros((batch_size,), dtype=torch.bool),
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

    def _maybe_add_scratchpad_noise(
        self,
        recurrent_state: RecurrentState,
    ) -> RecurrentState:
        """Perturb only the scratchpad supplied to this core call.

        The returned state becomes the input to the deep recurrence and the
        core's resulting state is subsequently carried forward. Keeping this
        immediately beside the core invocation makes the noise semantics match
        one independent perturbation per outer/ACT recursion, rather than one
        perturbation per batch initialization. Separate train/eval scales make
        clean evaluation of noise-trained checkpoints explicit.
        """
        noise_std = (
            self.config.training_scratchpad_noise_std if self.training else self.config.inference_scratchpad_noise_std
        )
        if noise_std == 0:
            return recurrent_state
        return RecurrentState(
            decode_latent=recurrent_state.decode_latent,
            scratchpad_latent=(
                recurrent_state.scratchpad_latent + torch.randn_like(recurrent_state.scratchpad_latent) * noise_std
            ),
            outer_timestep=recurrent_state.outer_timestep,
            mask_fraction=recurrent_state.mask_fraction,
            memory_code=recurrent_state.memory_code,
        )

    def _merge_active_batch(self, carry: ACTLoopState, new_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        pretrain.py streams new batches every step. For any item that has not halted,
        keep its previous data so the recursion continues on the same example.
        Stateless controller and adversarial-assistant controls are
        per-optimizer-step noise/clock data, not example data, so they must
        always be refreshed.
        """
        halted = carry.is_halted
        return {
            k: (
                new_batch[k]
                if k
                in {
                    "routed_loop_controller_uniforms",
                    "adversarial_assistant_attack_uniforms",
                    "adversarial_assistant_train_step",
                    "training_recurrent_weight_noise_step",
                    "focal_loss_train_step",
                    "coherent_recurrent_weight_noise_relative_std",
                    "coherent_recurrent_weight_noise_seed",
                    "coherent_recurrent_weight_noise_scope",
                    "elastic_recurrence_depth",
                    "elastic_recurrence_train_step",
                    "learnability_random_scores",
                }
                else torch.where(
                    halted.view((-1,) + (1,) * (new_batch[k].ndim - 1)),
                    new_batch[k],
                    v,
                )
            )
            for k, v in carry.active_batch.items()
        }

    def forward(
        self, carry: ACTLoopState, batch: Dict[str, torch.Tensor]
    ) -> Tuple[ACTLoopState, Dict[str, torch.Tensor]]:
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

        effective_task_prefix = new_task_prefix
        taps_amplitude = None
        if not self.training and bool(
            getattr(
                self.config,
                "diffusion_inference_time_annealed_perturbation",
                False,
            )
        ):
            if new_task_prefix is None:
                raise RuntimeError("TAPS requires an encoded task prefix")
            from models.drm_rl import time_annealed_conditioning_perturbation

            # The historical scheduler emits its first integer boundary at
            # ``num_train_timesteps`` while the carried clock is divided by
            # ``num_train_timesteps - 1``.  Preserve that legacy state for all
            # existing policies, but present TAPS with its required normalized
            # reverse-time coordinate.
            taps_remaining_fraction = new_recurrent_state.outer_timestep.clamp(0.0, 1.0)
            taps_active = (taps_remaining_fraction <= self.config.diffusion_inference_taps_start_remaining_fraction) & (
                taps_remaining_fraction > self.config.diffusion_inference_taps_end_remaining_fraction
            )
            if (
                self.config.diffusion_inference_taps_maximum_scale > 0
                and self.config.diffusion_inference_taps_mixing_coefficient > 0
                and bool(taps_active.any())
            ):
                taps_noise = torch.randn_like(new_task_prefix)
            else:
                # The scale-zero arm is an exact causal/RNG control.
                taps_noise = torch.zeros_like(new_task_prefix)
            effective_task_prefix, taps_amplitude = time_annealed_conditioning_perturbation(
                new_task_prefix,
                taps_noise,
                taps_remaining_fraction,
                maximum_scale=(self.config.diffusion_inference_taps_maximum_scale),
                mixing_coefficient=(self.config.diffusion_inference_taps_mixing_coefficient),
                start_remaining_fraction=(self.config.diffusion_inference_taps_start_remaining_fraction),
                end_remaining_fraction=(self.config.diffusion_inference_taps_end_remaining_fraction),
                schedule=self.config.diffusion_inference_taps_schedule,
            )

        (
            new_recurrent_state,
            logits,
            (q_halt_logits, q_continue_logits),
            routing_outputs,
        ) = self.core(
            self._maybe_add_scratchpad_noise(new_recurrent_state),
            new_active_batch,
            task_prefix=effective_task_prefix,
            state_noise_scheduler=self.state_noise_scheduler,
        )

        outputs = {"logits": logits, "q_halt_logits": q_halt_logits, "q_continue_logits": q_continue_logits}
        if taps_amplitude is not None:
            outputs["taps_conditioning_amplitude"] = taps_amplitude
        prism_quality_head = getattr(self, "prism_quality_head", None)
        if prism_quality_head is not None:
            quality_hidden = new_recurrent_state.decode_latent[:, self.core.puzzle_emb_len :]
            outputs["prism_quality_logits"] = prism_quality_head(quality_hidden)
        revocable_scheduler = getattr(self, "revocable_scheduler", None)
        if revocable_scheduler is not None and getattr(revocable_scheduler, "feature_mode", "summary") == "latent_upm":
            outputs["revocable_scheduler_hidden_states"] = new_recurrent_state.decode_latent[
                :, self.core.puzzle_emb_len :
            ].detach()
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
            outputs["basic_structure_predictions"] = self.core.basic_structure_predictor(
                new_active_batch["inputs"],
                feature_task_vector,
            )
        context_consistency_weight = float(
            getattr(
                self.config,
                "input_denoising_context_consistency_weight",
                0.0,
            )
        )
        if self.training and context_consistency_weight > 0:
            if not hasattr(self.core, "support_encoder"):
                raise ValueError("support context consistency requires the support encoder")
            required_clean = (
                "clean_support_inputs",
                "clean_support_labels",
                "clean_support_mask",
            )
            missing_clean = [key for key in required_clean if key not in new_active_batch]
            if missing_clean:
                raise KeyError("support context consistency requires " + ", ".join(missing_clean))
            if new_task_prefix is None:
                raise RuntimeError("support context consistency requires a task prefix")
            # Noisy context is the live task vector used by the recurrence.
            noisy_context = new_task_prefix[:, 0]
            clean_query = new_active_batch.get("clean_inputs", new_active_batch["inputs"])
            clean_context = self.core.support_encoder(
                new_active_batch["clean_support_inputs"],
                new_active_batch["clean_support_labels"],
                new_active_batch["clean_support_mask"],
                query_inputs=clean_query,
            )
            active = new_active_batch["clean_support_mask"].to(torch.bool).any(dim=1)
            per_example, diagnostics = support_context_consistency_loss(
                clean_context,
                noisy_context,
                example_mask=active,
            )
            weight = context_consistency_weight
            outputs["support_context_consistency_loss_per_example"] = per_example * weight
            for name, value in diagnostics.items():
                outputs[f"support_{name}"] = value
            outputs["support_context_consistency_weight"] = torch.tensor(
                weight,
                device=noisy_context.device,
                dtype=torch.float32,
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

                min_halt_steps = (
                    torch.rand_like(q_halt_logits) < self.config.halt_exploration_prob
                ) * torch.randint_like(new_steps, low=2, high=self.config.halt_max_steps + 1)
                halted = halted & (new_steps >= min_halt_steps)

        return ACTLoopState(new_recurrent_state, new_steps, halted, new_active_batch, new_task_prefix), outputs
