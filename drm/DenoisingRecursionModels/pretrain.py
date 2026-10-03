from typing import Optional, Any, Sequence, List, Dict, Literal
from dataclasses import dataclass, field
import os
import math
import yaml
import shutil
import copy
import types
import contextlib
import inspect
import json
import re

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader

import tqdm
import wandb
import coolname
import hydra
import pydantic
from omegaconf import DictConfig, OmegaConf
try:
    from adam_atan2 import AdamATan2
except (ImportError, OSError):
    from models.adam_atan2_fallback import AdamATan2Fallback as AdamATan2
from scipy.optimize import linear_sum_assignment

from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig, PuzzleDatasetMetadata
from drm_optimizers import make_dense_optimizer

# Backward-compatible experiment metadata flag. Adam-atan2 now has a portable
# implementation, so an unavailable native extension no longer substitutes
# AdamW.
ADAM_ATAN2_FALLBACK = False
from utils.functions import load_model_class, get_model_source_path
from models.sparse_embedding import CastedSparseEmbeddingSignSGD_Distributed
from models.ema import EMAHelper
from models.support_auxiliary import (
    sparse_memory_router_regularization,
    spectral_effective_rank_loss,
    mean_representations_by_identifier,
    task_prototype_bank_representations,
    gradient_agreement_statistics,
    orthogonal_project_gradient,
    supervised_contrastive_support_loss,
    vicreg_support_loss,
)
from models.losses import (
    IGNORE_LABEL_ID,
    arc_grid_shape_match,
    padding_reconstruction_loss,
    routed_layer_supervision,
    weighted_token_loss,
)
try:
    from models.recursive_reasoning.rm import elastic_recurrence_depth_for_step
except ImportError:
    # Checkpoints created before elastic recurrence was introduced snapshot an
    # older rm.py.  Full-weight TTT for those non-elastic architectures still
    # imports this orchestration module, although the helper is never reached.
    # Keep the checkpointed model byte-identical and provide the tiny scheduler
    # here so current evaluators can load that historical source contract.
    def elastic_recurrence_depth_for_step(
        depths: tuple[int, ...] | list[int],
        optimizer_step: int,
    ) -> int:
        if optimizer_step <= 0:
            raise ValueError("elastic recurrence optimizer step must be positive")
        if not depths:
            raise ValueError("elastic recurrence schedule requires at least one depth")
        return int(depths[(optimizer_step - 1) % len(depths)])
from models.drm_rl import (
    categorical_temporal_consistency_loss,
    x_prediction_alignment_loss,
)
from models.puma_curriculum import ProgressiveUnmaskingBuffer
from models.inference_weight_noise_schedule import (
    CleanTailWeightNoiseSchedule,
    scheduled_inference_model_call,
)


class _FallbackDDPMScheduler:
    """Minimal DDPM scheduler used when diffusers is not installed."""
    def __init__(
        self,
        num_train_timesteps: int,
        beta_start: float,
        beta_end: float,
    ):
        self.config = types.SimpleNamespace(num_train_timesteps=num_train_timesteps)
        betas = torch.linspace(beta_start, beta_end, num_train_timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)

    def add_noise(
        self, original_samples: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        alphas_cumprod = self.alphas_cumprod.to(
            device=original_samples.device, dtype=original_samples.dtype
        )
        alpha_t = alphas_cumprod[timesteps].view(-1, *([1] * (original_samples.ndim - 1)))
        return alpha_t.sqrt() * original_samples + (1.0 - alpha_t).sqrt() * noise


def _create_state_noise_scheduler():
    try:
        from diffusers import DDPMScheduler
    except ImportError:
        return _FallbackDDPMScheduler(
            num_train_timesteps=1000,
            beta_start=0.0001,
            beta_end=0.02,
        )

    return DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="linear",
        prediction_type="sample",
    )


class LossConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra='allow')
    name: str


class ArchConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra='allow')
    name: str
    loss: LossConfig


class EvaluatorConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="allow")
    name: str


class PretrainConfig(pydantic.BaseModel):
    # Config
    arch: ArchConfig
    # Data
    data_paths: List[str]
    data_paths_test: List[str] = []
    data_sampling_weights: Optional[List[float]] = None
    data_sampling_weight_unit: Literal["family", "example"] = "family"
    data_seed_offset: int = 0
    # Evaluators
    evaluators: List[EvaluatorConfig] = []

    # Hyperparams
    global_batch_size: int
    epochs: int

    lr: float
    lr_min_ratio: float
    lr_warmup_steps: int
    lr_schedule: Literal["cosine", "linear", "constant"] = "cosine"
    # Optional continuation-local schedule. Defaults preserve the historical
    # global-step schedule exactly.
    lr_schedule_offset_step: int = 0
    lr_warmup_start_ratio: float = 0.0

    weight_decay: float
    beta1: float
    beta2: float
    optimizer: str = "adam_atan2"
    muon_lr: float = 0.02
    muon_momentum: float = 0.95

    # Puzzle embedding
    puzzle_emb_lr: float
    puzzle_emb_weight_decay: float

    # Names
    project_name: Optional[str] = None
    run_name: Optional[str] = None
    wandb_log_interval_steps: int = 1
    load_checkpoint: Optional[str] = None
    # True resumes an interrupted run, including its step and optimizer state.
    # False is a fresh fine-tuning stage: load weights (and resize/mean-init the
    # target puzzle table) but start new optimizers and a step-zero schedule.
    resume_checkpoint_state: bool = True
    # Permit a checkpoint-compatible continuation to append newly
    # zero-initialized parameters while preserving optimizer state for every
    # existing parameter. Disabled by default so ordinary architecture
    # mismatches still fail closed.
    resume_optimizer_allow_appended_params: bool = False
    checkpoint_path: Optional[str] = None
    max_steps: Optional[int] = None
    # Step-budgeted dynamic-online TTT stream. Unlike ``epochs``, this does
    # not materialize or replay a fixed augmented dataset: the iterable draws
    # a new augmentation every time a complete ARC support group is visited.
    online_train_steps: Optional[int] = None
    support_complete_puzzles: bool = False
    # End this invocation at an intermediate resumable milestone while keeping
    # the optimizer/LR schedule defined by max_steps.
    stop_after_steps: Optional[int] = None
    checkpoint_interval_steps: Optional[int] = None
    checkpoint_keep: int = 4
    save_optimizer_state: bool = True

    # Extras
    seed: int = 0
    checkpoint_every_eval: bool = False
    eval_interval: Optional[int] = None
    min_eval_interval: Optional[int] = 0 # when to start eval
    eval_save_outputs: List[str] = []
    eval_trajectory_mode: str = "off"
    # Diagnostic-only support ablations for checkpoint evaluation. ``none``
    # preserves tensor shapes but forces the learned no-support vector;
    # ``shuffle`` assigns each real query another query's complete support set.
    eval_support_mode: str = "normal"
    # Keep checkpoint comparisons on the same stochastic DRM inference path.
    # When unset, preserve the historical step-dependent seed.
    eval_seed: Optional[int] = None
    # Optional product-of-experts readout over the final DRM denoising steps.
    # This retains dense evidence that would otherwise be discarded when each
    # outer step is reduced to an argmax grid. A zero weight is the historical
    # path exactly. ``feedback`` additionally uses the accumulated prediction
    # for the next remasking step; the safer default changes only the readout.
    eval_drm_evidence_weight: float = 0.0
    eval_drm_evidence_decay: float = 1.0
    eval_drm_evidence_last_steps: int = 0
    eval_drm_evidence_feedback: bool = False
    # Preserve the previous clean-token distribution at cells that remain
    # masked by injecting its expected token embedding into the next DRM call.
    # Zero is exactly the historical discrete-remasking path.
    eval_drm_self_conditioning_weight: float = 0.0
    eval_drm_self_conditioning_temperature: float = 1.0
    # Persistent mask-anchored x-prediction flow.  The initial fixed
    # confidence policy is a mechanism control for a later learned GRPO
    # step-size head; it is disabled for historical checkpoints by default.
    eval_drm_xflow: bool = False
    eval_drm_xflow_minimum_step_fraction: float = 1.0 / 256.0
    eval_drm_xflow_reedit_margin: float = 0.1
    eval_drm_xflow_interpolation: str = "linear"
    # Optional same-model draft/refine pass.  Each refinement pass starts from
    # the completed draft at a lower noise level instead of discarding it and
    # restarting from the fully masked prior.  Set arch inference steps to N
    # and passes=1 for an N-draft + N-refine compute-matched experiment.
    eval_drm_refinement_passes: int = 0
    # Diagnostic bridge for cross-model candidate refinement.  The evaluation
    # dataset must contain candidate grids rather than hidden ground truth;
    # evaluate() rejects challenge-only datasets when this is enabled.
    eval_drm_refinement_external_draft_from_labels: bool = False
    eval_drm_refinement_initial_mask_fraction: float = 0.25
    eval_drm_refinement_mask_mode: str = "random"
    # Run a separate frozen-model quality pass on the completed draft before
    # selecting refinement cells. This is the key NAVIRA decoupling step: the
    # logits that choose corrections see the complete draft, while replacement
    # logits are recomputed only after those cells have been removed.
    eval_drm_refinement_score_pass: bool = False
    # Temperature for NAVIRA-inspired sampling without replacement from the
    # low-confidence tail.  It is used only by ``stochastic_confidence``;
    # deterministic random/confidence refinement remains bit-for-bit unchanged.
    eval_drm_refinement_sampling_temperature: float = 0.1
    # Coherent recurrent-matrix perturbation over DRM diffusion/refinement
    # calls. A positive relative std requires an explicit full-noise hold and/or
    # cosine-anneal window; all later calls are exactly clean. The seed defaults
    # to the matched evaluation seed, and one direction is reused at every
    # nonzero scale.
    eval_drm_recurrent_weight_noise_relative_std: float = 0.0
    eval_drm_recurrent_weight_noise_seed: Optional[int] = None
    eval_drm_recurrent_weight_noise_scope: str = "all"
    eval_drm_recurrent_weight_noise_hold_calls: int = 0
    eval_drm_recurrent_weight_noise_anneal_calls: int = 0
    max_tasks_per_set: Optional[int] = None
    # Benchmark/debug cap that leaves the complete dataset metadata (and thus
    # the production puzzle-embedding table shape) intact.
    max_eval_batches: Optional[int] = None
    augment_train: bool = False
    augment_dihedral: bool = True
    augment_color: bool = True
    augment_color_include_black: bool = False
    augment_color_balanced: bool = False
    augment_translate: bool = True
    support_context: bool = False
    support_max_examples: int = 8
    support_aux_loss: str = "none"
    support_aux_weight: float = 0.0
    support_aux_warmup_steps: int = 0
    support_aux_start_step: int = 0
    support_aux_temperature: float = 0.1
    support_aux_invariance_weight: float = 1.0
    support_aux_variance_weight: float = 1.0
    support_aux_covariance_weight: float = 0.01
    support_aux_max_examples: int = 4
    # Optional categorical cross-timestep consistency regularizer. This uses
    # nested forward masks and a same-step stop-gradient teacher. Zero retains
    # the historical one-forward denoising objective exactly.
    temporal_consistency_weight: float = 0.0
    temporal_consistency_stride_steps: int = 1
    temporal_consistency_temperature: float = 1.0
    # Expected-embedding clean-state alignment used before x-flow decoding.
    # Zero preserves the ordinary masked-token training objective exactly.
    x_prediction_alignment_weight: float = 0.0
    # Optional PUMA-inspired streaming output-state curriculum.  This remains
    # disabled unless explicitly selected and currently supports only the
    # isolated output-denoising objective; conjoint and auxiliary crossings
    # require separate, named follow-ups.
    progressive_unmasking: bool = False
    # Fraction of optimizer updates that consume progressive-chain states.
    # Remaining updates retain the ordinary independent random-mask path.
    # A deterministic accumulator gives exact long-run dose without RNG drift.
    progressive_unmasking_fraction: float = 1.0
    progressive_unmasking_reveals_per_step: int = 0
    progressive_unmasking_confidence_threshold: Optional[float] = None
    # Explicitly permit an optimizer-bearing ordinary DRM checkpoint to seed
    # the first progressive stage.  Interrupted progressive checkpoints still
    # carry and restore their buffer state.
    progressive_unmasking_initialize_from_ordinary_step: Optional[int] = None
    # By default the two-view loss acts on the support encoder state.  The
    # refinement-memory option projects both views through the compact code
    # initializer so the objective trains addressing without changing atom
    # values or the read path.
    support_aux_representation: str = "task_state"
    support_aux_router_entropy_floor: float = 0.0
    support_aux_router_entropy_weight: float = 0.0
    support_aux_router_load_balance_weight: float = 0.0
    support_aux_full_code_whitening_weight: float = 0.0
    support_aux_full_code_covariance_weight: float = 0.01
    support_aux_full_code_spectral_weight: float = 0.0
    support_aux_full_code_spectral_unique_tasks: bool = False
    support_aux_full_code_spectral_prototype_bank: bool = False
    support_aux_full_code_spectral_prototype_decay: float = 0.9
    support_aux_gradient_agreement: bool = False
    support_aux_bloop_rho: float = 0.0
    support_aux_full_router_spectral_weight: float = 0.0
    routed_tournament_interval: int = 0
    routed_tournament_warmup_steps: int = 0
    routed_tournament_batch_size: int = 8
    routed_tournament_temperature: float = 0.25
    routed_tournament_target_mode: str = "softmax"
    routed_tournament_label_smoothing: float = 0.1
    routed_tournament_margin_weighting: bool = False
    # Cheap head-only optimizer repeats on detached router inputs from a
    # tournament-labelled forward. This improves selector sample efficiency
    # without re-running the transformer or changing inference compute.
    routed_router_replay_steps: int = 0
    change_map_aux_weight: float = 0.0
    change_map_aux_warmup_steps: int = 0
    basic_structure_aux_weight: float = 0.0
    basic_structure_aux_warmup_steps: int = 0
    # Optional frozen critic heads evaluated around one shared generator pass.
    structure_critic_checkpoints: List[str] = []
    # Optional long-run compile tuning.  CUDA-graph modes are intentionally
    # unsupported because DRM carries compiled outputs across iterations.
    compile_mode: Optional[str] = None
    disable_compile: bool = False

    ema: bool = False # use Exponential-Moving-Average
    ema_rate: float = 0.999 # EMA-rate
    freeze_weights: bool = False # If True, freeze weights and only learn the embeddings
    # Optional fresh-stage parameter isolation.  Each non-empty fragment must
    # match at least one named parameter; only matching parameters remain
    # trainable.  This is intentionally incompatible with sparse puzzle
    # embeddings and checkpoint-state resume so a verifier-only pilot cannot
    # silently update the source generator or inherit a mismatched optimizer.
    trainable_parameter_fragments: List[str] = []

@dataclass
class TrainState:
    model: nn.Module
    optimizers: Sequence[torch.optim.Optimizer]
    optimizer_lrs: Sequence[float]
    carry: Any

    step: int
    total_steps: int
    progressive_unmasking_buffer: Optional[ProgressiveUnmaskingBuffer] = None
    support_aux_task_prototypes: dict[int, torch.Tensor] = field(
        default_factory=dict
    )
    support_aux_primary_gradient_ema: list[torch.Tensor | None] = field(
        default_factory=list
    )


def create_dataloader(config: PretrainConfig, split: str, rank: int, world_size: int, **kwargs):
    support_encoder_type = str(
        getattr(config.arch, "support_encoder_type", "conv")
    )
    if (
        support_encoder_type in {"codet5", "conv_codet5"}
        and config.support_aux_loss != "none"
    ):
        raise ValueError(
            "CodeT5 support encoder does not yet support support_aux_loss"
        )
    dataset = PuzzleDataset(PuzzleDatasetConfig(
        seed=config.seed,
        dataset_paths=config.data_paths_test if len(config.data_paths_test)>0 and split=="test" else config.data_paths,
        max_tasks_per_set=config.max_tasks_per_set,
        augment_train=config.augment_train and split == "train",
        augment_dihedral=config.augment_dihedral,
        augment_color=config.augment_color,
        augment_color_include_black=config.augment_color_include_black,
        augment_color_balanced=config.augment_color_balanced,
        augment_translate=config.augment_translate,
        support_context=config.support_context,
        support_max_examples=config.support_max_examples,
        support_text_context=(
            support_encoder_type in {"codet5", "conv_codet5"}
        ),
        support_text_model_path=getattr(
            config.arch, "support_codet5_model_path", None
        ),
        support_text_max_length=int(
            getattr(config.arch, "support_codet5_max_length", 3200)
        ),
        support_text_prompt_format=str(
            getattr(config.arch, "support_codet5_prompt_format", "legacy")
        ),
        support_text_truncation_side=str(
            getattr(config.arch, "support_codet5_truncation_side", "right")
        ),
        support_aux_views=(config.support_aux_loss != "none" and split == "train"),
        support_aux_max_examples=config.support_aux_max_examples,
        data_sampling_weights=config.data_sampling_weights,
        data_sampling_weight_unit=config.data_sampling_weight_unit,
        data_seed_offset=config.data_seed_offset,
        online_train_steps=config.online_train_steps,
        support_complete_puzzles=config.support_complete_puzzles,
        rank=rank,
        num_replicas=world_size,
        **kwargs
    ), split=split)
    dataloader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=1,
        prefetch_factor=8,
        pin_memory=True,
        persistent_workers=True
    )
    return dataloader, dataset.metadata


def query_labels_available_for_data_paths(data_paths: Sequence[str]) -> bool:
    """Read the query-label contract for one homogeneous evaluation suite."""

    availability: List[bool] = []
    for data_path in data_paths:
        manifest_path = os.path.join(
            os.fspath(data_path), "submission_dataset_manifest.json"
        )
        if not os.path.isfile(manifest_path):
            availability.append(True)
            continue
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if not isinstance(manifest, dict):
            raise ValueError(f"dataset manifest must be an object: {manifest_path}")
        if (
            manifest.get("kind") == "drm-arc-challenge-only"
            and "query_labels_available" not in manifest
        ):
            raise ValueError(
                "challenge-only dataset manifest omits query_labels_available: "
                f"{manifest_path}"
            )
        flag = manifest.get("query_labels_available", True)
        if not isinstance(flag, bool):
            raise ValueError(
                "query_labels_available must be boolean in "
                f"{manifest_path}"
            )
        availability.append(flag)

    if len(set(availability)) > 1:
        raise ValueError(
            "evaluation data paths mix labeled and challenge-only query contracts"
        )
    return availability[0] if availability else True


def _format_set_list(set_names: Sequence[str], max_items: int = 4) -> str:
    if len(set_names) <= max_items:
        return ", ".join(set_names)
    visible = ", ".join(set_names[:max_items])
    return f"{visible}, ... ({len(set_names)} sets total)"


def _resolve_model_vocab_and_mask_token_id(
    config: PretrainConfig,
    metadata: PuzzleDatasetMetadata,
    *,
    rank: int,
) -> tuple[int, int]:
    vocab_size = metadata.vocab_size
    mask_token_id = metadata.mask_token_id
    use_drm = bool(config.arch.__pydantic_extra__.get("discrete_diffusion_init", False))  # type: ignore[union-attr]

    if mask_token_id is None:
        if use_drm:
            mask_token_id = vocab_size
            vocab_size = vocab_size + 1
            if rank == 0:
                print(
                    "[warning] dataset mask_token_id is missing for DRM; "
                    f"assuming legacy ARC metadata and reserving mask token id {mask_token_id} "
                    f"(vocab_size {metadata.vocab_size}->{vocab_size})."
                )
        else:
            mask_token_id = metadata.pad_id
            if rank == 0:
                print(f"[warning] dataset mask_token_id is missing; defaulting to pad_id={mask_token_id}")

    if mask_token_id >= vocab_size:
        old_vocab_size = vocab_size
        vocab_size = mask_token_id + 1
        if rank == 0:
            print(
                f"[warning] Expanding vocab_size from {old_vocab_size} to {vocab_size} "
                f"to include mask_token_id={mask_token_id}."
            )

    return vocab_size, mask_token_id


def create_model(config: PretrainConfig, train_metadata: PuzzleDatasetMetadata, rank: int, world_size: int):
    vocab_size, mask_token_id = _resolve_model_vocab_and_mask_token_id(
        config,
        train_metadata,
        rank=rank,
    )

    model_cfg = dict(
        **config.arch.__pydantic_extra__,  # type: ignore
        batch_size=config.global_batch_size // world_size,
        vocab_size=vocab_size,
        seq_len=train_metadata.seq_len,
        num_puzzle_identifiers=train_metadata.num_puzzle_identifiers,
        mask_token_id=mask_token_id,
        causal=False  # Non-autoregressive
    )

    # Instantiate model with loss head
    model_cls = load_model_class(config.arch.name)
    loss_head_cls = load_model_class(config.arch.loss.name)

    with torch.device("cuda"):
        model: nn.Module = model_cls(model_cfg)
        if hasattr(model, "set_state_noise_scheduler"):
            model.set_state_noise_scheduler(_create_state_noise_scheduler())
        elif hasattr(model, "set_scheduler"):
            model.set_scheduler(_create_state_noise_scheduler())
        print(model)
        model = loss_head_cls(model, **config.arch.loss.__pydantic_extra__)  # type: ignore
        if "DISABLE_COMPILE" not in os.environ and not config.disable_compile:
            compile_mode = os.environ.get("TORCH_COMPILE_MODE", config.compile_mode)
            if compile_mode in {"", "default"}:
                compile_mode = None
            if compile_mode not in {None, "max-autotune-no-cudagraphs"}:
                raise ValueError(
                    "compile_mode must be null/default or "
                    "'max-autotune-no-cudagraphs'; CUDA-graph modes overwrite "
                    "the live recurrent carry"
                )
            model = torch.compile(model, mode=compile_mode)  # type: ignore

        # Load checkpoint
        checkpoint_payload = None
        if rank == 0:
            checkpoint_payload = load_checkpoint(model, config)

        # Broadcast parameters from rank 0
        if world_size > 1:
            with torch.no_grad():
                for param in list(model.parameters()) + list(model.buffers()):
                    dist.broadcast(param, src=0)

    _apply_trainable_parameter_filter(model, config, rank=rank)

    # Optimizers and lr
    if config.arch.puzzle_emb_ndim == 0:
        optimizers = [
            make_dense_optimizer(
                model,
                optimizer_name=config.optimizer,
                lr=config.lr,
                betas=(config.beta1, config.beta2),
                weight_decay=config.weight_decay,
                muon_lr=config.muon_lr,
                muon_momentum=config.muon_momentum,
            )
        ]
        optimizer_lrs = [
            config.lr
        ]
    elif config.freeze_weights:
        optimizers = [
            CastedSparseEmbeddingSignSGD_Distributed(
                model.model.puzzle_emb.buffers(),  # type: ignore
                lr=0,  # Needs to be set by scheduler
                weight_decay=config.puzzle_emb_weight_decay,
                world_size=world_size
            )
        ]
        optimizer_lrs = [
            config.puzzle_emb_lr
        ]
    else:
        optimizers = [
            CastedSparseEmbeddingSignSGD_Distributed(
                model.model.puzzle_emb.buffers(),  # type: ignore
                lr=0,  # Needs to be set by scheduler
                weight_decay=config.puzzle_emb_weight_decay,
                world_size=world_size
            ),
            make_dense_optimizer(
                model,
                optimizer_name=config.optimizer,
                lr=config.lr,
                betas=(config.beta1, config.beta2),
                weight_decay=config.weight_decay,
                muon_lr=config.muon_lr,
                muon_momentum=config.muon_momentum,
            )
        ]
        optimizer_lrs = [
            config.puzzle_emb_lr,
            config.lr
        ]

    return model, optimizers, optimizer_lrs, checkpoint_payload


def _apply_trainable_parameter_filter(
    model: nn.Module,
    config: PretrainConfig,
    *,
    rank: int,
) -> tuple[str, ...]:
    """Freeze every parameter except an explicitly named fresh-stage subset."""

    fragments = tuple(
        fragment.strip()
        for fragment in config.trainable_parameter_fragments
        if fragment.strip()
    )
    if not fragments:
        return ()
    if len(fragments) != len(config.trainable_parameter_fragments):
        raise ValueError("trainable_parameter_fragments cannot contain empty entries")
    if config.resume_checkpoint_state:
        raise ValueError(
            "trainable_parameter_fragments requires resume_checkpoint_state=false"
        )
    if config.freeze_weights:
        raise ValueError(
            "trainable_parameter_fragments and freeze_weights are mutually exclusive"
        )
    if int(config.arch.puzzle_emb_ndim) != 0:
        raise ValueError(
            "trainable_parameter_fragments currently requires puzzle_emb_ndim=0"
        )

    matched_by_fragment = {fragment: 0 for fragment in fragments}
    selected: list[str] = []
    for name, parameter in model.named_parameters():
        matching = tuple(fragment for fragment in fragments if fragment in name)
        parameter.requires_grad_(bool(matching))
        if matching:
            selected.append(name)
            for fragment in matching:
                matched_by_fragment[fragment] += 1

    missing = [
        fragment for fragment, count in matched_by_fragment.items() if count == 0
    ]
    if missing:
        raise ValueError(
            "trainable_parameter_fragments matched no parameters: "
            + ", ".join(missing)
        )
    if not selected:
        raise ValueError("parameter filter selected no trainable parameters")
    if rank == 0:
        trainable_count = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        total_count = sum(parameter.numel() for parameter in model.parameters())
        print(
            "Fresh-stage trainable parameter filter: "
            f"fragments={fragments}, tensors={len(selected)}, "
            f"parameters={trainable_count:,}/{total_count:,}"
        )
    return tuple(selected)

def mix_weights_direct(device, alpha, net, nets):
    sd = []
    for i in range(len(nets)):
        sd += [nets[i].state_dict()]
    sd_alpha = {}
    for k in sd[0].keys():
        comb_net = alpha[0]*sd[0][k].to(device)
        for i in range(1,len(nets)):
            comb_net += alpha[i]*sd[i][k].to(device)
        sd_alpha[k] =  comb_net
    net.load_state_dict(sd_alpha)
    return net

def cosine_schedule_with_warmup_lr_lambda(
    current_step: int, *, base_lr: float, num_warmup_steps: int,
    num_training_steps: int, min_ratio: float = 0.0,
    warmup_start_ratio: float = 0.0, num_cycles: float = 0.5
):
    if current_step < num_warmup_steps:
        progress = float(current_step) / float(max(1, num_warmup_steps))
        return base_lr * (
            warmup_start_ratio + (1.0 - warmup_start_ratio) * progress
        )

    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    return base_lr * (min_ratio + max(0.0, (1 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))))


def linear_schedule_with_warmup_lr_lambda(
    current_step: int,
    *,
    base_lr: float,
    num_warmup_steps: int,
    num_training_steps: int,
    min_ratio: float = 0.0,
    warmup_start_ratio: float = 0.0,
):
    if current_step < num_warmup_steps:
        progress = float(current_step) / float(max(1, num_warmup_steps))
        return base_lr * (
            warmup_start_ratio + (1.0 - warmup_start_ratio) * progress
        )
    progress = float(current_step - num_warmup_steps) / float(
        max(1, num_training_steps - num_warmup_steps)
    )
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * (1.0 - (1.0 - min_ratio) * progress)


def init_train_state(config: PretrainConfig, train_metadata: PuzzleDatasetMetadata, rank: int, world_size: int):
    # Estimated total training steps
    total_steps = int(config.epochs * train_metadata.total_groups * train_metadata.mean_puzzle_examples / config.global_batch_size)
    if config.max_steps is not None:
        total_steps = min(total_steps, int(config.max_steps))

    # Model
    model, optimizers, optimizer_lrs, checkpoint_payload = create_model(
        config, train_metadata, rank=rank, world_size=world_size
    )
    initial_step = 0
    if checkpoint_payload is not None and config.resume_checkpoint_state:
        initial_step = int(checkpoint_payload.get("step", 0))
        optimizer_states = checkpoint_payload.get("optimizer_state_dicts")
        if optimizer_states:
            if len(optimizer_states) != len(optimizers):
                raise ValueError(
                    "checkpoint optimizer count does not match the configured optimizers"
                )
            for optimizer, state_dict in zip(optimizers, optimizer_states):
                _load_optimizer_state(
                    optimizer,
                    state_dict,
                    allow_appended_params=config.resume_optimizer_allow_appended_params,
                )
            print(f"Restored {len(optimizers)} optimizer state(s) at step {initial_step}.")
    elif checkpoint_payload is not None:
        print(
            "Loaded checkpoint weights for a fresh training stage; "
            "source step and optimizer state were intentionally ignored."
        )

    progressive_buffer = None
    progressive_state = (
        checkpoint_payload.get("progressive_unmasking_buffer")
        if checkpoint_payload is not None
        else None
    )
    progressive_enabled = bool(getattr(config, "progressive_unmasking", False))
    if progressive_enabled:
        if world_size != 1:
            raise ValueError(
                "progressive-unmasking buffer resume currently requires one rank"
            )
        if not bool(getattr(config.arch, "discrete_diffusion_init", False)):
            raise ValueError("progressive unmasking requires DRM diffusion training")
        if config.progressive_unmasking_reveals_per_step <= 0:
            raise ValueError(
                "progressive unmasking reveals per step must be positive"
            )
        if (
            not math.isfinite(config.progressive_unmasking_fraction)
            or not 0.0 < config.progressive_unmasking_fraction <= 1.0
        ):
            raise ValueError(
                "progressive unmasking fraction must be in (0, 1]"
            )
        if config.temporal_consistency_weight != 0:
            raise ValueError(
                "progressive unmasking and temporal consistency must be isolated"
            )
        if config.x_prediction_alignment_weight != 0:
            raise ValueError(
                "progressive unmasking and x-prediction alignment must be isolated"
            )
        if bool(getattr(config.arch, "self_generated_error_training", False)):
            raise ValueError(
                "progressive unmasking and self-generated-error training must be isolated"
            )
        if bool(getattr(config.arch, "input_denoising", False)):
            raise ValueError(
                "first progressive-unmasking control requires output-only training"
            )
        base_model = _get_base_model(model)
        core = getattr(base_model, "core", None)
        if core is None or not hasattr(core, "config"):
            raise ValueError("progressive unmasking requires the DRM core")
        progressive_buffer = ProgressiveUnmaskingBuffer(
            mask_token_id=int(core.config.mask_token_id),
            reveals_per_step=config.progressive_unmasking_reveals_per_step,
            confidence_threshold=(
                config.progressive_unmasking_confidence_threshold
            ),
        )
        if checkpoint_payload is not None and config.resume_checkpoint_state:
            if progressive_state is None:
                allowed_source_step = (
                    config.progressive_unmasking_initialize_from_ordinary_step
                )
                payload_step = int(checkpoint_payload.get("step", -1))
                if allowed_source_step is None or payload_step != int(
                    allowed_source_step
                ):
                    raise ValueError(
                        "resumed progressive-unmasking checkpoint has no buffer "
                        f"state at step {payload_step}; only the declared ordinary "
                        f"source step {allowed_source_step} may initialize one"
                    )
            if progressive_state is not None:
                progressive_buffer.load_state_dict(
                    progressive_state,
                    device=next(model.parameters()).device,
                )
    elif (
        progressive_state is not None
        and checkpoint_payload is not None
        and config.resume_checkpoint_state
    ):
        raise ValueError(
            "checkpoint contains progressive-unmasking state but the feature is disabled"
        )

    return TrainState(
        step=initial_step,
        total_steps=total_steps,

        model=model,
        optimizers=optimizers,
        optimizer_lrs=optimizer_lrs,
        carry=None,
        progressive_unmasking_buffer=progressive_buffer,
    )


def _load_optimizer_state(
    optimizer: torch.optim.Optimizer,
    saved_state: Dict[str, Any],
    *,
    allow_appended_params: bool,
) -> None:
    """Restore an optimizer, optionally extending groups by appended params.

    PyTorch rejects an optimizer state when a current parameter group is
    longer than the saved group. A checkpoint-compatible zero-start module is
    nevertheless safe when every old parameter remains an identical prefix of
    its group: retain all saved buffers and let the newly appended parameters
    lazily create empty optimizer state on their first gradient. Shape checks
    make parameter reordering fail closed.
    """

    current_state = optimizer.state_dict()
    saved_groups = saved_state.get("param_groups")
    current_groups = current_state.get("param_groups")
    if not isinstance(saved_groups, list) or not isinstance(current_groups, list):
        raise ValueError("optimizer state is missing parameter groups")
    if len(saved_groups) != len(current_groups):
        raise ValueError("checkpoint optimizer parameter-group count changed")

    appended = 0
    upgraded = dict(saved_state)
    upgraded_groups: list[dict[str, Any]] = []
    saved_buffers = saved_state.get("state", {})
    for group_index, (saved_group, current_group) in enumerate(
        zip(saved_groups, current_groups)
    ):
        saved_ids = list(saved_group.get("params", ()))
        current_ids = list(current_group.get("params", ()))
        if len(saved_ids) > len(current_ids):
            raise ValueError(
                f"optimizer group {group_index} lost parameters on resume"
            )
        if len(saved_ids) != len(current_ids) and not allow_appended_params:
            raise ValueError(
                f"optimizer group {group_index} parameter count changed; "
                "set resume_optimizer_allow_appended_params only for an "
                "audited zero-start append"
            )

        live_parameters = optimizer.param_groups[group_index]["params"]
        for offset, saved_id in enumerate(saved_ids):
            parameter = live_parameters[offset]
            state_entry = saved_buffers.get(saved_id, {})
            for buffer_name, value in state_entry.items():
                if not isinstance(value, torch.Tensor) or value.ndim == 0:
                    continue
                if tuple(value.shape) != tuple(parameter.shape):
                    raise ValueError(
                        "optimizer parameter order/shape mismatch at "
                        f"group={group_index} offset={offset} "
                        f"buffer={buffer_name}: saved={tuple(value.shape)} "
                        f"current={tuple(parameter.shape)}"
                    )

        group_copy = dict(saved_group)
        group_copy["params"] = current_ids
        upgraded_groups.append(group_copy)
        appended += len(current_ids) - len(saved_ids)

    upgraded["param_groups"] = upgraded_groups
    optimizer.load_state_dict(upgraded)
    if appended:
        print(
            "Extended restored optimizer state with "
            f"{appended} appended zero-start parameter(s)."
        )


def save_train_state(config: PretrainConfig, train_state: TrainState):
    """Atomically save a resumable model/optimizer checkpoint on rank zero."""
    if config.checkpoint_path is None:
        return

    os.makedirs(config.checkpoint_path, exist_ok=True)
    checkpoint_name = f"step_{train_state.step}"
    checkpoint_path = os.path.join(config.checkpoint_path, checkpoint_name)
    temporary_path = checkpoint_path + f".tmp-{os.getpid()}"
    payload = {
        "format_version": 2,
        "step": train_state.step,
        "total_steps": train_state.total_steps,
        "model_state_dict": train_state.model.state_dict(),
    }
    if train_state.progressive_unmasking_buffer is not None:
        payload["progressive_unmasking_buffer"] = (
            train_state.progressive_unmasking_buffer.state_dict()
        )
    if config.save_optimizer_state:
        payload["optimizer_state_dicts"] = [
            optimizer.state_dict() for optimizer in train_state.optimizers
        ]
    torch.save(payload, temporary_path)
    os.replace(temporary_path, checkpoint_path)

    latest_path = os.path.join(config.checkpoint_path, "latest_checkpoint.json")
    latest_temporary_path = latest_path + f".tmp-{os.getpid()}"
    with open(latest_temporary_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "checkpoint": checkpoint_name,
                "step": train_state.step,
                "total_steps": train_state.total_steps,
            },
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    os.replace(latest_temporary_path, latest_path)

    keep = max(1, int(config.checkpoint_keep))
    checkpoints = []
    for name in os.listdir(config.checkpoint_path):
        match = re.fullmatch(r"step_(\d+)", name)
        if match and os.path.isfile(os.path.join(config.checkpoint_path, name)):
            checkpoints.append((int(match.group(1)), name))
    for _, stale_name in sorted(checkpoints)[:-keep]:
        os.remove(os.path.join(config.checkpoint_path, stale_name))
    print(f"Saved resumable checkpoint: {checkpoint_path}")


def _get_results_experiment_name(config: PretrainConfig) -> str:
    if config.run_name is not None and len(config.run_name.strip()):
        return config.run_name.strip()

    if config.checkpoint_path is not None:
        checkpoint_name = os.path.basename(os.path.normpath(config.checkpoint_path))
        if checkpoint_name:
            return checkpoint_name

    if config.load_checkpoint is not None:
        checkpoint_name = os.path.basename(os.path.normpath(config.load_checkpoint))
        if checkpoint_name:
            return checkpoint_name

    return "unnamed_experiment"


def _get_results_root(config: PretrainConfig) -> str:
    return os.path.join("results", _get_results_experiment_name(config))


def _append_training_metrics_jsonl(
    metrics: Dict[str, Any],
    *,
    step: int,
) -> None:
    """Optionally persist rank-zero training metrics for detached dashboards."""

    output_path = os.environ.get("DRM_TRAIN_METRICS_JSONL", "").strip()
    if not output_path:
        return
    output = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    payload: Dict[str, Any] = {"step": int(step)}
    for name, value in metrics.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            if value.numel() != 1:
                continue
            value = value.item()
        elif hasattr(value, "item"):
            value = value.item()
        if isinstance(value, (bool, int, float, str)) or value is None:
            payload[name] = value
    with open(output, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _get_step_results_dir(config: PretrainConfig, step: int) -> str:
    return os.path.join(_get_results_root(config), f"step_{step}")


def _get_step_predictions_dir(config: PretrainConfig, step: int) -> str:
    return os.path.join(_get_step_results_dir(config, step), "predictions")


def _get_step_trajectories_dir(config: PretrainConfig, step: int) -> str:
    return os.path.join(_get_step_results_dir(config, step), "trajectories")


def _get_step_trajectory_spool_dir(config: PretrainConfig, step: int) -> str:
    return os.path.join(_get_step_trajectories_dir(config, step), ".spool")


def _get_step_evaluators_dir(config: PretrainConfig, step: int) -> str:
    return os.path.join(_get_step_results_dir(config, step), "evaluators")


def _normalize_eval_trajectory_mode(mode: str) -> str:
    normalized = mode.strip().lower().replace("-", " ").replace("_", " ")
    aliases = {
        "off": "off",
        "none": "off",
        "no": "off",
        "disabled": "off",
        "selected": "selected",
        "chosen": "selected",
        "voted": "selected",
        "selected by voting": "selected",
        "selected trajectory": "selected",
        "selected trajectories": "selected",
        "all": "all",
        "everything": "all",
        "all examples": "all",
        "save all trajectories": "all",
        "debug": "debug",
    }
    if normalized not in aliases:
        raise ValueError(
            "eval_trajectory_mode must be one of: "
            "'off', 'selected', 'all', or 'debug'."
        )
    return aliases[normalized]


def _init_eval_trajectory_items(batch: Dict[str, torch.Tensor]) -> List[Dict[str, Any]]:
    batch_size = batch["inputs"].shape[0]
    items: List[Dict[str, Any]] = []
    for batch_idx in range(batch_size):
        item: Dict[str, Any] = {
            "inputs": batch["inputs"][batch_idx].detach().to(torch.uint8).cpu(),
            "labels": batch["labels"][batch_idx].detach().to(torch.int16).cpu(),
            "puzzle_identifier": batch["puzzle_identifiers"][batch_idx].detach().cpu(),
            "predictions": [],
            "q_halt_probs": [],
            "q_halt_logits": [],
            # Step-GRPO's dynamic truncation criterion is the mean log
            # probability of the induced answer.  Preserve its categorical
            # DRM analogue alongside the historical q_halt correctness head.
            # The model's own emitted ARC-color cells determine answer extent;
            # no target token or target-shape value enters either statistic.
            "mean_selected_token_log_probs": [],
            "geometric_mean_selected_token_probs": [],
            "timesteps": [],
        }
        if "puzzle_indices" in batch:
            item["puzzle_index"] = batch["puzzle_indices"][batch_idx].detach().cpu()
        if "group_indices" in batch:
            item["group_index"] = batch["group_indices"][batch_idx].detach().cpu()
        items.append(item)
    return items


def _to_json_compatible(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.ndim == 0:
            return value.item()
        return value.tolist()
    if isinstance(value, dict):
        return {k: _to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_json_compatible(v) for v in value]
    return value


def _record_eval_trajectory_step(
    trajectory_items: List[Dict[str, Any]],
    preds: Dict[str, torch.Tensor],
    inference_step: int,
    timestep: Optional[int] = None,
) -> None:
    q_logits = preds.get("q_halt_logits")
    q_probs = None
    if q_logits is not None:
        q_probs = q_logits.detach().to(torch.float32).sigmoid().cpu()
        q_logits = q_logits.detach().to(torch.float32).cpu()

    selected_log_probabilities = None
    geometric_mean_probabilities = None
    logits = preds.get("logits")
    if logits is not None:
        logits_float = logits.detach().to(torch.float32)
        selected = torch.log_softmax(logits_float, dim=-1).gather(
            -1, preds["preds"].detach().unsqueeze(-1)
        ).squeeze(-1)
        means = []
        for batch_idx, _item in enumerate(trajectory_items):
            predicted_tokens = preds["preds"][batch_idx].detach()
            emitted_content = (predicted_tokens >= 2) & (predicted_tokens <= 11)
            if bool(emitted_content.any()):
                means.append(selected[batch_idx][emitted_content].mean())
            else:
                means.append(torch.tensor(float("nan"), device=selected.device))
        selected_log_probabilities = torch.stack(means).cpu()
        geometric_mean_probabilities = selected_log_probabilities.exp()

    for batch_idx, item in enumerate(trajectory_items):
        pred_cpu = preds["preds"][batch_idx].detach().to(torch.uint8).cpu()
        item["predictions"].append(pred_cpu)

        if q_probs is not None and q_logits is not None:
            q_prob_cpu = float(q_probs[batch_idx].item())
            q_logit_cpu = float(q_logits[batch_idx].item())
            item["q_halt_probs"].append(q_prob_cpu)
            item["q_halt_logits"].append(q_logit_cpu)

        if (
            selected_log_probabilities is not None
            and geometric_mean_probabilities is not None
        ):
            item["mean_selected_token_log_probs"].append(
                float(selected_log_probabilities[batch_idx].item())
            )
            item["geometric_mean_selected_token_probs"].append(
                float(geometric_mean_probabilities[batch_idx].item())
            )

        item["timesteps"].append(timestep)


def _finalize_eval_trajectory_item(
    item: Dict[str, Any],
    *,
    set_name: str,
    batch_index: int,
    batch_item_index: int,
) -> Dict[str, Any]:
    labels = item["labels"]
    valid_mask = labels != -100

    final_pred = item["predictions"][-1] if len(item["predictions"]) else None
    is_final_correct = False
    is_any_step_correct = False
    correct_steps: List[int] = []
    if valid_mask.any() and final_pred is not None:
        final_pred_for_compare = final_pred.to(labels.dtype)
        is_final_correct = bool(torch.equal(final_pred_for_compare[valid_mask], labels[valid_mask]))
        correct_steps = [
            step_id
            for step_id, pred in enumerate(item["predictions"], start=1)
            if torch.equal(pred.to(labels.dtype)[valid_mask], labels[valid_mask])
        ]
        is_any_step_correct = len(correct_steps) > 0

    item["set_name"] = set_name
    item["batch_index"] = batch_index
    item["batch_item_index"] = batch_item_index
    item["num_inference_steps"] = len(item["predictions"])
    item["is_final_correct"] = is_final_correct
    item["is_any_step_correct"] = is_any_step_correct
    item["correct_steps"] = correct_steps
    item["first_correct_step"] = correct_steps[0] if len(correct_steps) else None
    if len(item["predictions"]):
        item["predictions"] = torch.stack(item["predictions"], dim=0)
    return item


def _scrub_query_label_trajectory_fields(
    trajectory: Dict[str, Any],
) -> Dict[str, Any]:
    """Remove correctness fields derived from challenge-only dummy targets."""

    scrubbed = dict(trajectory)
    for key in (
        "labels",
        "is_final_correct",
        "is_any_step_correct",
        "correct_steps",
        "first_correct_step",
    ):
        scrubbed.pop(key, None)
    scrubbed["query_labels_available"] = False
    return scrubbed


def _save_eval_trajectories(
    config: PretrainConfig,
    train_state: TrainState,
    trajectories: List[Dict[str, Any]],
    *,
    use_drm_eval: bool,
    save_mode: str,
) -> None:
    if config.checkpoint_path is None or not len(trajectories):
        return

    trajectories_dir = _get_step_trajectories_dir(config, train_state.step)
    os.makedirs(trajectories_dir, exist_ok=True)
    payload = {
        "step": train_state.step,
        "mode": "drm" if use_drm_eval else "trm",
        "save_mode": save_mode,
        "trajectories": trajectories,
    }
    with open(os.path.join(trajectories_dir, f"{save_mode}.json"), "w", encoding="utf-8") as handle:
        json.dump(_to_json_compatible(payload), handle)


def _get_base_model(model: nn.Module) -> nn.Module:
    # Unwrap torch.compile and loss head wrappers.
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod  # type: ignore[attr-defined]
    return getattr(model, "model", model)


def _get_model_state_prefix(model: nn.Module) -> str:
    """
    Infer the wrapper prefix used by the current model state_dict, e.g.
    "_orig_mod.model.", "model.", or "".
    """
    candidate_prefixes = ("_orig_mod.model.", "model.", "_orig_mod.", "")
    state_keys = list(model.state_dict().keys())

    for prefix in candidate_prefixes:
        for key in state_keys:
            if key.startswith(prefix) and key[len(prefix):].startswith("core."):
                return prefix

    return ""


def _upgrade_legacy_checkpoint_keys(state_dict: dict, model: nn.Module) -> dict:
    """
    Translate legacy TRM/SPRM/DRM checkpoint keys to the refactored naming scheme.
    This keeps compatibility localized to checkpoint loading rather than adding
    aliases throughout the refactored model code.
    """
    candidate_prefixes = ("_orig_mod.model.", "model.", "_orig_mod.", "")
    target_prefix = _get_model_state_prefix(model)

    def split_prefix(key: str) -> tuple[str, str]:
        for prefix in candidate_prefixes:
            if key.startswith(prefix):
                return prefix, key[len(prefix):]
        return "", key

    def translate_body(body: str) -> str:
        if body.startswith("inner."):
            body = "core." + body[len("inner."):]

        body = body.replace("L_level.", "recurrent_block.")
        body = body.replace("H_init", "decode_init")
        body = body.replace("L_init", "scratchpad_init")
        body = body.replace("diffusion_scheduler.", "masking_scheduler.")
        return body

    upgraded_state_dict = {}
    migrated_key_count = 0
    saw_legacy_keys = False
    saw_embed_tokens_labels = False
    saw_unsupported_layout = False
    embed_tokens_source_key = None

    for key, value in state_dict.items():
        source_prefix, body = split_prefix(key)
        if body.startswith(("inner.", "L_level.", "H_init", "L_init", "diffusion_scheduler.")):
            saw_legacy_keys = True
        if "L_level_list." in body:
            saw_unsupported_layout = True

        new_body = translate_body(body)
        new_key = f"{target_prefix}{new_body}"
        if new_key != key:
            migrated_key_count += 1

        if new_body == "core.embed_tokens.weight":
            embed_tokens_source_key = new_key
        if new_body == "core.embed_tokens_labels.weight":
            saw_embed_tokens_labels = True

        upgraded_state_dict[new_key] = value

    if saw_unsupported_layout:
        raise ValueError(
            "This checkpoint appears to come from a legacy architecture with untied inner "
            "recurrence blocks (`L_level_list`), which the refactored rm.py does not match. "
            "Use the legacy codepath for that checkpoint or add a dedicated migration."
        )

    if saw_legacy_keys and (not saw_embed_tokens_labels) and (embed_tokens_source_key is not None):
        upgraded_state_dict[f"{target_prefix}core.embed_tokens_labels.weight"] = upgraded_state_dict[
            embed_tokens_source_key
        ].clone()
        print("Copied legacy embed_tokens weights into embed_tokens_labels for compatibility.")

    if migrated_key_count > 0:
        print(f"Remapped {migrated_key_count} checkpoint parameter name(s) to the refactored model.")

    return upgraded_state_dict


def _upgrade_dense_checkpoint_depth(
    state_dict: dict[str, torch.Tensor],
    model: nn.Module,
) -> dict[str, torch.Tensor]:
    """Cyclically clone a shallower dense stack into a deeper target stack.

    This migration is intentionally narrow: both source and target must expose
    one contiguous ordinary ``recurrent_block.layers`` stack and every target
    tensor must have an exact source suffix match. Grouped recurrence normally
    requires the target depth to be an integer multiple of the source depth.
    The three-layer permutative schedule is the one explicit exception: it
    expands a two-layer source to three layers by cloning layer 0 into layer 2.
    Strict loading remains responsible for rejecting every partial or
    incompatible layout.
    """

    base_model = _get_base_model(model)
    core = getattr(base_model, "core", None)
    config = getattr(core, "config", None)
    target_schedule = getattr(config, "recurrent_layer_schedule", "all")
    if target_schedule not in {
        "alternating_pairs",
        "cyclic_single",
        "permutative_pairs",
    }:
        return state_dict

    marker = "recurrent_block.layers."

    def split_layer_key(key: str) -> tuple[str, int, str] | None:
        if marker not in key:
            return None
        prefix, remainder = key.split(marker, 1)
        index_text, separator, suffix = remainder.partition(".")
        if not separator or not index_text.isdigit():
            return None
        return f"{prefix}{marker}", int(index_text), f".{suffix}"

    source_parts = {
        key: parts
        for key in state_dict
        if (parts := split_layer_key(key)) is not None
    }
    target_state = model.state_dict()
    target_parts = {
        key: parts
        for key in target_state
        if (parts := split_layer_key(key)) is not None
    }
    if not source_parts or not target_parts:
        return state_dict

    source_prefixes = {parts[0] for parts in source_parts.values()}
    target_prefixes = {parts[0] for parts in target_parts.values()}
    if len(source_prefixes) != 1 or len(target_prefixes) != 1:
        return state_dict
    source_prefix = source_prefixes.pop()
    target_prefix = target_prefixes.pop()
    source_indices = sorted({parts[1] for parts in source_parts.values()})
    target_indices = sorted({parts[1] for parts in target_parts.values()})
    if source_indices == target_indices:
        return state_dict
    is_permutative_two_to_three = (
        target_schedule == "permutative_pairs"
        and len(source_indices) == 2
        and len(target_indices) == 3
    )
    if (
        source_indices != list(range(len(source_indices)))
        or target_indices != list(range(len(target_indices)))
        or len(target_indices) <= len(source_indices)
        or (
            len(target_indices) % len(source_indices) != 0
            and not is_permutative_two_to_three
        )
    ):
        return state_dict

    upgraded = dict(state_dict)
    cloned = 0
    for target_key, (_prefix, target_index, suffix) in target_parts.items():
        if target_key in upgraded:
            continue
        source_index = target_index % len(source_indices)
        source_key = f"{source_prefix}{source_index}{suffix}"
        source_value = state_dict.get(source_key)
        if source_value is None:
            raise ValueError(
                "dense depth expansion has no source tensor for "
                f"target={target_key} expected_source={source_key}"
            )
        expected_value = target_state[target_key]
        if source_value.shape != expected_value.shape:
            raise ValueError(
                "dense depth expansion shape mismatch for "
                f"target={target_key}: source={tuple(source_value.shape)} "
                f"target={tuple(expected_value.shape)}"
            )
        upgraded[target_key] = source_value.clone()
        cloned += 1

    print(
        "Expanded dense recurrent depth by cyclic layer cloning: "
        f"source_layers={len(source_indices)}, "
        f"target_layers={len(target_indices)}, cloned_tensors={cloned}"
    )
    return upgraded


def _resize_puzzle_embedding_if_needed(state_dict: dict, model: nn.Module) -> None:
    base_model = _get_base_model(model)
    if not hasattr(base_model, "puzzle_emb"):
        return
    expected_shape: torch.Size = base_model.puzzle_emb.weights.shape  # type: ignore
    for key in list(state_dict.keys()):
        if key.endswith(".puzzle_emb.weights"):
            puzzle_emb = state_dict[key]
            if puzzle_emb.shape != expected_shape:
                print(
                    "Resetting puzzle embedding as shape is different. "
                    f"Found {puzzle_emb.shape}, Expected {expected_shape}"
                )
                # Row zero is the blank/padding identifier in the ARC datasets.
                # Initialize unseen real tasks from the mean of real pretrained
                # tasks, while keeping padding neutral.
                source_rows = puzzle_emb[1:] if puzzle_emb.shape[0] > 1 else puzzle_emb
                resized = torch.mean(source_rows, dim=0, keepdim=True).expand(expected_shape).clone()
                if resized.shape[0] > 0:
                    resized[0].zero_()
                state_dict[key] = resized.contiguous()


def _upgrade_dense_checkpoint_to_routed(state_dict: dict, model: nn.Module) -> dict:
    """Initialize a two-block routed model from an ordinary two-layer block.

    The anchor receives dense layer zero and every optional expert receives an
    identical copy of dense layer one. Route-only tensors retain their target
    model initialization, so both a shared-expert adapter bank and a
    full-expert bank preserve the pretrained function before route
    specialization begins.
    """
    model_state = model.state_dict()
    anchor_marker = ".core.recurrent_block.anchor."
    target_anchor_key = next(
        (key for key in model_state if anchor_marker in key),
        None,
    )
    if target_anchor_key is None:
        return state_dict
    target_prefix = target_anchor_key.split(anchor_marker, 1)[0]
    core_prefix = f"{target_prefix}.core."
    block_prefix = f"{core_prefix}recurrent_block."
    dense_prefix = f"{block_prefix}layers."
    if not any(key.startswith(f"{dense_prefix}0.") for key in state_dict):
        return state_dict
    if not any(key.startswith(f"{dense_prefix}1.") for key in state_dict):
        raise ValueError("dense-to-routed conversion requires exactly two source layers")

    upgraded = {
        key: value
        for key, value in state_dict.items()
        if not key.startswith(dense_prefix)
    }
    mapped = 0
    for key, value in state_dict.items():
        if key.startswith(f"{dense_prefix}0."):
            suffix = key[len(f"{dense_prefix}0."):]
            upgraded[f"{block_prefix}anchor.{suffix}"] = value
            mapped += 1
        elif key.startswith(f"{dense_prefix}1."):
            suffix = key[len(f"{dense_prefix}1."):]
            expert_keys = [
                target_key
                for target_key in model_state
                if target_key.startswith(f"{block_prefix}experts.")
                and target_key.endswith(f".{suffix}")
            ]
            if not expert_keys:
                raise ValueError(
                    f"routed target has no optional expert parameter for {suffix}"
                )
            for expert_key in expert_keys:
                upgraded[expert_key] = value.clone()
                mapped += 1

    route_only_prefixes = (
        f"{block_prefix}route_embeddings",
        f"{block_prefix}adapters.",
        f"{block_prefix}route_expert_pairs",
        f"{block_prefix}adapter_gate_logits",
        f"{core_prefix}layer_router.",
        f"{core_prefix}router_training_calls",
        f"{core_prefix}router_load_bias",
        f"{core_prefix}router_step_embeddings",
        f"{core_prefix}router_mode_embeddings",
    )
    initialized = 0
    for key, value in model_state.items():
        if key not in upgraded and key.startswith(route_only_prefixes):
            upgraded[key] = value.clone()
            initialized += 1
    print(
        "Converted dense two-layer checkpoint to routed anchor/expert "
        f"layout: mapped={mapped}, initialized_route_tensors={initialized}"
    )
    return upgraded


def _upgrade_dense_checkpoint_to_route_loop(
    state_dict: dict,
    model: nn.Module,
) -> dict:
    """Wrap every dense FFN as a shared path plus zero RouteLoop deltas."""
    model_state = model.state_dict()
    shared_marker = ".mlp.shared."
    target_shared_keys = [
        key for key in model_state if shared_marker in key
    ]
    if not target_shared_keys:
        return state_dict

    upgraded = dict(state_dict)
    mapped_source_keys: set[str] = set()
    mapped = 0
    for target_key in target_shared_keys:
        source_key = target_key.replace(shared_marker, ".mlp.", 1)
        source_value = state_dict.get(source_key)
        if source_value is None:
            # Already-converted RouteLoop checkpoints load without remapping.
            if target_key in state_dict:
                continue
            raise ValueError(
                f"dense-to-RouteLoop conversion is missing source tensor {source_key}"
            )
        upgraded[target_key] = source_value
        mapped_source_keys.add(source_key)
        mapped += 1
    for source_key in mapped_source_keys:
        upgraded.pop(source_key, None)

    initialized = 0
    route_markers = (
        ".mlp.experts.",
        ".mlp.local_router.",
        ".mlp.global_router.",
        ".mlp.clock_router.",
        ".mlp.iter_modulation.",
    )
    for key, value in model_state.items():
        if key not in upgraded and any(marker in key for marker in route_markers):
            upgraded[key] = value.clone()
            initialized += 1
    print(
        "Converted dense FFNs to RouteLoop shared paths: "
        f"mapped={mapped}, initialized_route_tensors={initialized}"
    )
    return upgraded


def _upgrade_dense_checkpoint_to_routed_loop_controller(
    state_dict: dict,
    model: nn.Module,
) -> dict:
    """Add only a target controller's freshly initialized parameters.

    The controller's option operators have zero output projections, so this
    preserves the dense checkpoint's function exactly.  A compatible
    OptionLoop checkpoint may also gain only the zero-initialized ClockFiLM
    tensors.  Every other partial, stale, or incompatible controller remains
    untouched so strict loading catches it instead of silently mixing states.
    """
    model_state = model.state_dict()
    controller_keys = [
        key for key in model_state if "routed_loop_controller." in key
    ]
    if not controller_keys:
        return state_dict
    present_controller_keys = {
        key for key in controller_keys if key in state_dict
    }
    if present_controller_keys:
        missing_controller_keys = (
            set(controller_keys) - present_controller_keys
        )
        if missing_controller_keys and all(
            ".clock_film." in key for key in missing_controller_keys
        ):
            upgraded = dict(state_dict)
            for key in sorted(missing_controller_keys):
                upgraded[key] = model_state[key].clone()
            print(
                "Added zero-initialized ClockFiLM tensors to a compatible "
                "routed loop controller checkpoint: "
                f"initialized_controller_tensors={len(missing_controller_keys)}"
            )
            return upgraded
        return state_dict

    upgraded = dict(state_dict)
    for key in controller_keys:
        upgraded[key] = model_state[key].clone()
    print(
        "Initialized routed loop controller from target state without "
        f"changing dense tensors: initialized_controller_tensors={len(controller_keys)}"
    )
    return upgraded


def _upgrade_checkpoint_to_factorized_workspace(
    state_dict: dict,
    model: nn.Module,
) -> dict:
    """Replace only a coupled workspace with a registered factorized wrapper."""
    model_state = model.state_dict()
    marker = ".active_token_workspace.factorized_core."
    target_keys = [key for key in model_state if marker in key]
    if not target_keys or all(key in state_dict for key in target_keys):
        return state_dict
    workspace_marker = ".active_token_workspace."
    upgraded = {
        key: value
        for key, value in state_dict.items()
        if workspace_marker not in key
    }
    wrapper_keys = [key for key in model_state if workspace_marker in key]
    for key in wrapper_keys:
        upgraded[key] = model_state[key].clone()
    print(
        "Replaced coupled active-token workspace with frozen factorized core "
        f"and zero-start ARC adapters: initialized_tensors={len(wrapper_keys)}"
    )
    return upgraded


def _upgrade_checkpoint_to_loop_residuals(
    state_dict: dict,
    model: nn.Module,
) -> dict:
    """Attach complete zero-start loop residual modules to a checkpoint.

    Each family is initialized only when none of its target tensors is
    present.  A partially present family is deliberately left untouched so
    the subsequent strict load exposes stale or corrupt checkpoints.
    """

    model_state = model.state_dict()
    upgraded = state_dict
    families = (
        ("refinement_memory_atoms.", "refinement-memory atoms"),
        ("loop_attention_residual.", "LoopAttnRes"),
        ("predictive_coding_residual.", "predictive-coding residual"),
    )
    for marker, label in families:
        target_keys = [
            key for key in model_state if marker in key
        ]
        if not target_keys:
            continue
        present_keys = [
            key for key in target_keys if key in state_dict
        ]
        if present_keys:
            continue
        if upgraded is state_dict:
            upgraded = dict(state_dict)
        for key in target_keys:
            upgraded[key] = model_state[key].clone()
        print(
            f"Initialized {label} from target state without changing "
            f"checkpoint tensors: initialized_tensors={len(target_keys)}"
        )
    return upgraded


def _upgrade_checkpoint_to_dense_priors(
    state_dict: dict,
    model: nn.Module,
) -> dict:
    """Attach complete zero-start dense-prior families to a checkpoint.

    A family is initialized from the target model only when none of that
    family's tensors are present in the checkpoint.  If even one tensor is
    present, the state is left alone so strict loading rejects partial or stale
    checkpoints instead of silently mixing two initializations.
    """

    model_state = model.state_dict()
    upgraded = state_dict
    families = (
        ("support_edit_logit_prior.", "support edit-logit prior"),
        ("support_role_terminal_prior.", "support role terminal prior"),
        ("dense_source_fusion.", "dense source-fusion residual"),
        ("dense_local_contrast.", "dense local-contrast residual"),
        ("dense_input_shape_prior.", "dense input-shape logit prior"),
        (".self_attn.grid_rope_gate", "dense 2-D RoPE gates"),
    )
    for marker, label in families:
        target_keys = [key for key in model_state if marker in key]
        if not target_keys:
            continue
        if any(key in state_dict for key in target_keys):
            continue
        if upgraded is state_dict:
            upgraded = dict(state_dict)
        for key in target_keys:
            upgraded[key] = model_state[key].clone()
        print(
            f"Initialized {label} from target state without changing "
            f"checkpoint tensors: initialized_tensors={len(target_keys)}"
        )
    return upgraded


def _upgrade_checkpoint_to_recurrence_assistants(
    state_dict: dict,
    model: nn.Module,
) -> dict:
    """Attach complete zero-start recurrence assistant families.

    Old optimizer-bearing checkpoints have no assistant tensors.  Initializing
    an entirely absent family from the target model preserves the dense
    trajectory exactly; partial families deliberately remain untouched so the
    strict load below rejects corrupt or stale state.
    """

    model_state = model.state_dict()
    upgraded = state_dict
    families = (
        ("adversarial_assistant.", "adversarial-assistant recurrence"),
        ("observed_innovation_assistant.", "observed innovation assistant"),
        ("input_denoiser.", "CJ-DRM-lite input denoising adapter"),
    )
    for marker, label in families:
        target_keys = [key for key in model_state if marker in key]
        if not target_keys or any(key in state_dict for key in target_keys):
            continue
        if upgraded is state_dict:
            upgraded = dict(state_dict)
        for key in target_keys:
            upgraded[key] = model_state[key].clone()
        print(
            f"Initialized {label} from target state without changing "
            f"checkpoint tensors: initialized_tensors={len(target_keys)}"
        )
    return upgraded


def _compact_fixed_routed_expert_to_dense(
    state_dict: dict[str, torch.Tensor],
    *,
    expert_index: int,
) -> dict[str, torch.Tensor]:
    """Remove a router bank while exactly preserving one fixed expert path.

    The routed anchor becomes dense layer zero, the selected full-rank expert
    becomes dense layer one, and its additive route embedding becomes the
    dense block's optional inter-layer bias.  Router tensors and unused
    experts are omitted.
    """
    if expert_index < 0:
        raise ValueError("expert_index must be nonnegative")
    anchor_marker = ".core.recurrent_block.anchor."
    anchor_keys = [key for key in state_dict if anchor_marker in key]
    if not anchor_keys:
        raise ValueError("checkpoint has no routed anchor")
    prefixes = {key.split(anchor_marker, 1)[0] for key in anchor_keys}
    if len(prefixes) != 1:
        raise ValueError("checkpoint has ambiguous routed model prefixes")
    prefix = prefixes.pop()
    core_prefix = f"{prefix}.core."
    block_prefix = f"{core_prefix}recurrent_block."
    expert_prefix = f"{block_prefix}experts.{expert_index}."
    if not any(key.startswith(expert_prefix) for key in state_dict):
        raise ValueError(f"checkpoint has no routed expert {expert_index}")
    route_embeddings_key = f"{block_prefix}route_embeddings"
    route_embeddings = state_dict.get(route_embeddings_key)
    if route_embeddings is None:
        raise ValueError("checkpoint has no route embeddings")
    if expert_index >= route_embeddings.shape[0]:
        raise ValueError("expert_index is outside the route embedding bank")

    compacted: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key.startswith(f"{block_prefix}anchor."):
            suffix = key[len(f"{block_prefix}anchor."):]
            compacted[f"{block_prefix}layers.0.{suffix}"] = value
        elif key.startswith(expert_prefix):
            suffix = key[len(expert_prefix):]
            compacted[f"{block_prefix}layers.1.{suffix}"] = value
        elif key.startswith(f"{block_prefix}experts."):
            continue
        elif key.startswith(f"{block_prefix}route_"):
            continue
        elif key.startswith(f"{block_prefix}adapters."):
            continue
        elif key == f"{block_prefix}adapter_gate_logits":
            continue
        elif key.startswith(f"{core_prefix}layer_router."):
            continue
        elif key.startswith(f"{core_prefix}router_"):
            continue
        else:
            compacted[key] = value
    compacted[f"{block_prefix}interlayer_bias"] = (
        route_embeddings[expert_index].detach().clone().unsqueeze(0)
    )
    return compacted


def _reconcile_checkpoint_shapes(state_dict: dict, model: nn.Module) -> dict:
    model_state = model.state_dict()
    reconciled_state = dict(state_dict)

    initialized_missing_keys = []
    for key, expected_value in model_state.items():
        if key not in reconciled_state and key.endswith(".router_load_bias"):
            reconciled_state[key] = expected_value.clone()
            initialized_missing_keys.append(key)
    if initialized_missing_keys:
        print(
            "Initialized load-balancing state absent from an older checkpoint: "
            + ", ".join(initialized_missing_keys)
        )

    ignored_unexpected_keys = []
    for key in list(reconciled_state.keys()):
        if key not in model_state:
            if key.endswith(".puzzle_emb_proj.weight") or key.endswith(".puzzle_emb_proj.bias"):
                ignored_unexpected_keys.append(key)
                del reconciled_state[key]

    if ignored_unexpected_keys:
        print(
            "Ignoring legacy checkpoint parameter(s) not used by the refactored model: "
            + ", ".join(sorted(ignored_unexpected_keys))
        )

    vocab_matrix_suffixes = (
        ".core.embed_tokens.embedding_weight",
        ".core.embed_tokens_labels.embedding_weight",
        ".core.lm_head.weight",
    )

    resized_keys = []
    for key, expected_value in model_state.items():
        if key not in reconciled_state:
            continue

        checkpoint_value = reconciled_state[key]
        if checkpoint_value.shape == expected_value.shape:
            continue

        if (
            key.endswith(vocab_matrix_suffixes)
            and checkpoint_value.ndim == 2
            and expected_value.ndim == 2
            and checkpoint_value.shape[1] == expected_value.shape[1]
        ):
            old_vocab_size, hidden_size = checkpoint_value.shape
            new_vocab_size = expected_value.shape[0]
            if old_vocab_size > new_vocab_size:
                reconciled_state[key] = checkpoint_value[:new_vocab_size].contiguous()
                resized_keys.append(f"{key}: truncated vocab rows {old_vocab_size}->{new_vocab_size}")
            else:
                pad_rows = new_vocab_size - old_vocab_size
                pad_value = checkpoint_value.mean(dim=0, keepdim=True).expand(pad_rows, hidden_size)
                reconciled_state[key] = torch.cat([checkpoint_value, pad_value], dim=0).contiguous()
                resized_keys.append(f"{key}: padded vocab rows {old_vocab_size}->{new_vocab_size}")

    if resized_keys:
        print("Adjusted checkpoint tensor shapes for compatibility:")
        for msg in resized_keys:
            print(f"  {msg}")

    return reconciled_state


def load_checkpoint(model: nn.Module, config: PretrainConfig) -> Optional[Dict[str, Any]]:
    if config.load_checkpoint is not None:
        print(f"Loading checkpoint {config.load_checkpoint}")

        # Checkpoints are produced by this repository and may embed Hydra
        # containers in their run metadata. PyTorch 2.6 defaults to the
        # tensor-only unpickler, which rejects those trusted local objects.
        loaded = torch.load(
            config.load_checkpoint,
            map_location="cuda",
            weights_only=False,
        )
        checkpoint_payload = None
        if isinstance(loaded, dict) and "model_state_dict" in loaded:
            checkpoint_payload = loaded
            state_dict = loaded["model_state_dict"]
        else:
            state_dict = loaded
        state_dict = _upgrade_legacy_checkpoint_keys(state_dict, model)
        state_dict = _upgrade_dense_checkpoint_depth(state_dict, model)
        state_dict = _upgrade_dense_checkpoint_to_routed(state_dict, model)
        state_dict = _upgrade_dense_checkpoint_to_route_loop(state_dict, model)
        state_dict = _upgrade_dense_checkpoint_to_routed_loop_controller(
            state_dict,
            model,
        )
        state_dict = _upgrade_checkpoint_to_factorized_workspace(
            state_dict,
            model,
        )
        state_dict = _upgrade_checkpoint_to_loop_residuals(
            state_dict,
            model,
        )
        state_dict = _upgrade_checkpoint_to_dense_priors(
            state_dict,
            model,
        )
        state_dict = _upgrade_checkpoint_to_recurrence_assistants(
            state_dict,
            model,
        )
        _resize_puzzle_embedding_if_needed(state_dict, model)
        state_dict = _reconcile_checkpoint_shapes(state_dict, model)
        model.load_state_dict(state_dict, assign=True)
        return checkpoint_payload
    return None


def _canonical_checkpoint_key(key: str) -> str:
    for prefix in ("_orig_mod.model.", "model.", "_orig_mod."):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def load_structure_critic_predictors(
    base_model: nn.Module,
    checkpoint_paths: Sequence[str],
) -> List[nn.Module]:
    """Load several frozen critic heads while verifying one shared generator."""
    if not checkpoint_paths:
        return []
    core = getattr(base_model, "core", None)
    template = getattr(core, "basic_structure_predictor", None)
    if template is None:
        raise RuntimeError(
            "structure critic checkpoints require arch.basic_structure_aux=true"
        )

    marker = "basic_structure_predictor."
    current_frozen = {
        _canonical_checkpoint_key(name): value.detach().cpu()
        for name, value in base_model.state_dict().items()
        if marker not in name
    }
    predictors: List[nn.Module] = []
    for checkpoint_path in checkpoint_paths:
        loaded = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        state_dict = (
            loaded["model_state_dict"]
            if isinstance(loaded, dict) and "model_state_dict" in loaded
            else loaded
        )
        critic_state = {}
        checkpoint_frozen = {}
        for name, value in state_dict.items():
            canonical_name = _canonical_checkpoint_key(name)
            if marker in canonical_name:
                critic_state[canonical_name.split(marker, 1)[1]] = value
            else:
                checkpoint_frozen[canonical_name] = value

        if set(critic_state) != set(template.state_dict()):
            missing = sorted(set(template.state_dict()) - set(critic_state))
            unexpected = sorted(set(critic_state) - set(template.state_dict()))
            raise ValueError(
                f"critic checkpoint {checkpoint_path} does not match the configured head; "
                f"missing={missing[:3]} unexpected={unexpected[:3]}"
            )
        if set(checkpoint_frozen) != set(current_frozen):
            raise ValueError(
                f"critic checkpoint {checkpoint_path} does not match the shared generator keys"
            )
        changed = [
            name
            for name, value in checkpoint_frozen.items()
            if not torch.equal(value.detach().cpu(), current_frozen[name])
        ]
        if changed:
            raise ValueError(
                f"critic checkpoint {checkpoint_path} changes frozen generator tensors: "
                f"{changed[:3]}"
            )

        predictor = copy.deepcopy(template)
        predictor.load_state_dict(critic_state, strict=True)
        predictor.requires_grad_(False)
        predictor.eval()
        predictors.append(predictor)
        del loaded, state_dict, checkpoint_frozen, critic_state

    print(
        f"Loaded {len(predictors)} frozen structure critics for shared-generator evaluation.",
        flush=True,
    )
    return predictors


def compute_lr(base_lr: float, config: PretrainConfig, train_state: TrainState):
    schedule_offset = int(config.lr_schedule_offset_step)
    # Keep lightweight legacy test/config namespaces compatible with the
    # historical cosine default introduced before ``lr_schedule`` existed.
    schedule = getattr(config, "lr_schedule", "cosine")
    if schedule == "constant":
        return base_lr
    schedule_fn = (
        cosine_schedule_with_warmup_lr_lambda
        if schedule == "cosine"
        else linear_schedule_with_warmup_lr_lambda
    )
    return schedule_fn(
        current_step=max(0, train_state.step - schedule_offset),
        base_lr=base_lr,
        num_warmup_steps=round(config.lr_warmup_steps),
        num_training_steps=max(1, train_state.total_steps - schedule_offset),
        min_ratio=config.lr_min_ratio,
        warmup_start_ratio=config.lr_warmup_start_ratio,
    )


def support_aux_warmup_fraction(
    step: int, *, start_step: int, warmup_steps: int
) -> float:
    if step < start_step:
        return 0.0
    if warmup_steps <= 0:
        return 1.0
    return min(1.0, max(0, step - start_step) / warmup_steps)



def create_evaluators(config: PretrainConfig, eval_metadata: PuzzleDatasetMetadata) -> List[Any]:
    data_paths =config.data_paths_test if len(config.data_paths_test)>0 else config.data_paths
    # Initialize evaluators
    evaluators = []
    for cfg in config.evaluators:
        for data_path in data_paths:
            cls = load_model_class(cfg.name, "evaluators.")(
                data_path=data_path, eval_metadata=eval_metadata, **cfg.__pydantic_extra__
            )  # type: ignore
            evaluators.append(cls)

    return evaluators


@torch.no_grad()
def _routed_tournament_targets(
    losses: torch.Tensor,
    config: PretrainConfig,
    *,
    phase: int = 0,
) -> torch.Tensor:
    mode = getattr(config, "routed_tournament_target_mode", "softmax")
    if mode == "softmax":
        return torch.softmax(
            -losses / config.routed_tournament_temperature,
            dim=-1,
        )
    if mode not in {
        "winner_smoothed",
        "centered_winner_smoothed",
        "balanced_centered_winner_smoothed",
    }:
        raise ValueError(
            "routed_tournament_target_mode must be 'softmax', "
            "'winner_smoothed', 'centered_winner_smoothed', or "
            "'balanced_centered_winner_smoothed'"
        )
    smoothing = getattr(config, "routed_tournament_label_smoothing", 0.1)
    if not 0 <= smoothing < 1:
        raise ValueError(
            "routed_tournament_label_smoothing must be in [0, 1)"
        )
    route_count = losses.shape[-1]
    if route_count < 2:
        raise ValueError("winner-smoothed tournaments require at least two routes")
    off_target = smoothing / (route_count - 1)
    if mode == "balanced_centered_winner_smoothed":
        flat_losses = losses.reshape(-1, route_count)
        comparison_losses = flat_losses - flat_losses.mean(dim=0, keepdim=True)
        decision_count = flat_losses.shape[0]
        base_capacity, extra_capacity = divmod(decision_count, route_count)
        route_order = [
            (route_index + int(phase)) % route_count
            for route_index in range(route_count)
        ]
        route_slots = []
        for order_index, route_index in enumerate(route_order):
            capacity = base_capacity + int(order_index < extra_capacity)
            route_slots.extend([route_index] * capacity)
        slot_routes = torch.as_tensor(
            route_slots,
            device=losses.device,
            dtype=torch.long,
        )
        # The balanced assignment is a very small linear-sum problem (normally
        # 40 decisions).  Solving it jointly avoids the route-order bias of a
        # sequential quota fill while retaining the lowest-loss conditional
        # labels possible under the exact capacity constraint.
        assignment_cost = comparison_losses.index_select(1, slot_routes)
        row_indices, column_indices = linear_sum_assignment(
            assignment_cost.detach().float().cpu().numpy()
        )
        assignments = torch.empty(
            decision_count,
            device=losses.device,
            dtype=torch.long,
        )
        assignments[
            torch.as_tensor(row_indices, device=losses.device)
        ] = slot_routes[torch.as_tensor(column_indices, device=losses.device)]
        targets = torch.full_like(flat_losses, off_target)
        targets.scatter_(1, assignments.unsqueeze(1), 1.0 - smoothing)
        return targets.reshape_as(losses)
    targets = torch.full_like(losses, off_target)
    winner_losses = losses
    if mode == "centered_winner_smoothed":
        # Learn conditional comparative advantage rather than the globally
        # strongest route's intercept.  This is the training counterpart of
        # centered-learned inference and is invariant to per-route offsets.
        winner_losses = losses - losses.mean(dim=0, keepdim=True)
    winners = winner_losses.argmin(dim=-1, keepdim=True)
    return targets.scatter(-1, winners, 1.0 - smoothing)


@torch.no_grad()
def _routed_tournament_assigned_margins(
    losses: torch.Tensor,
    targets: torch.Tensor,
    config: PretrainConfig,
) -> torch.Tensor:
    """Return assigned-route advantage over its best alternative."""
    comparison_losses = losses
    target_mode = getattr(config, "routed_tournament_target_mode", "softmax")
    if target_mode == "balanced_centered_winner_smoothed":
        flat_losses = losses.reshape(-1, losses.shape[-1])
        comparison_losses = (
            flat_losses - flat_losses.mean(dim=0, keepdim=True)
        ).reshape_as(losses)
    elif target_mode == "centered_winner_smoothed":
        comparison_losses = losses - losses.mean(dim=0, keepdim=True)
    assigned_routes = targets.argmax(dim=-1, keepdim=True)
    assigned_losses = comparison_losses.gather(-1, assigned_routes).squeeze(-1)
    alternatives = comparison_losses.scatter(
        -1,
        assigned_routes,
        torch.inf,
    )
    return alternatives.min(dim=-1).values - assigned_losses


@torch.no_grad()
def _routed_tournament_margin_weights(
    losses: torch.Tensor,
    targets: torch.Tensor,
    config: PretrainConfig,
) -> torch.Tensor:
    """Weight confident assigned winners without changing mean scale."""
    margins = _routed_tournament_assigned_margins(
        losses,
        targets,
        config,
    ).clamp_min(0)
    relative = margins / margins.mean().clamp_min(1e-8)
    # Preserve a small learning signal for near-ties, cap outliers, then
    # renormalize so the supervision coefficient keeps its original meaning.
    relative = relative.clamp(min=0.05, max=4.0)
    # Confidence itself can have a route-wide intercept, recreating the exact
    # majority shortcut that balanced targets are intended to remove.  Keep
    # equal mean weight within each assigned class while retaining confidence
    # ranking among examples assigned to that route.
    assigned_routes = targets.argmax(dim=-1)
    for route_index in range(targets.shape[-1]):
        route_mask = assigned_routes == route_index
        if bool(route_mask.any().item()):
            relative[route_mask] = (
                relative[route_mask]
                / relative[route_mask].mean().clamp_min(1e-8)
            )
    return relative / relative.mean().clamp_min(1e-8)


def attach_routed_tournament_targets(
    config: PretrainConfig,
    train_state: TrainState,
    batch: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Periodically label the router by evaluating every optional expert."""
    interval = config.routed_tournament_interval
    if (
        interval <= 0
        or train_state.step < config.routed_tournament_warmup_steps
        or train_state.step % interval != 0
    ):
        return {}
    if config.routed_tournament_batch_size <= 0:
        raise ValueError("routed_tournament_batch_size must be positive")
    if config.routed_tournament_temperature <= 0:
        raise ValueError("routed_tournament_temperature must be positive")
    if getattr(config, "routed_tournament_target_mode", "softmax") not in {
        "softmax",
        "winner_smoothed",
        "centered_winner_smoothed",
        "balanced_centered_winner_smoothed",
    }:
        raise ValueError(
            "routed_tournament_target_mode must be 'softmax', "
            "'winner_smoothed', 'centered_winner_smoothed', or "
            "'balanced_centered_winner_smoothed'"
        )

    base_model = _get_base_model(train_state.model)
    model_config = getattr(base_model, "config", None)
    num_experts = int(getattr(model_config, "routed_num_experts", 0))
    if num_experts < 2:
        raise ValueError("routed tournaments require at least two experts")
    num_routes = (
        int(base_model.get_routed_choice_count())
        if hasattr(base_model, "get_routed_choice_count")
        else num_experts
    )

    full_batch_size = batch["inputs"].shape[0]
    probe_batch_size = min(
        full_batch_size,
        config.routed_tournament_batch_size,
    )
    probe_batch = {
        key: (
            value[:probe_batch_size]
            if value.ndim > 0 and value.shape[0] == full_batch_size
            else value
        )
        for key, value in batch.items()
    }

    if bool(getattr(model_config, "routed_step_routing", False)):
        core = getattr(base_model, "core", None)
        if core is None:
            raise ValueError("step-routed tournaments require a recursive core")
        recurrent_calls = int(model_config.H_cycles) * (
            int(model_config.L_cycles) + 1
        )
        gradient_start = (int(model_config.H_cycles) - 1) * (
            int(model_config.L_cycles) + 1
        )
        gradient_steps = range(gradient_start, recurrent_calls)

        cpu_rng_state = torch.random.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state() if batch["inputs"].is_cuda else None
        )
        with torch.device(batch["inputs"].device):
            task_prefix = core.encode_task(probe_batch)
            shared_state = core.diffusion_state(probe_batch, task_prefix)
        post_probe_cpu_state = torch.random.get_rng_state()
        post_probe_cuda_state = (
            torch.cuda.get_rng_state() if cuda_rng_state is not None else None
        )
        probe_batch["routed_decode_latent_override"] = (
            shared_state.decode_latent
        )
        probe_batch["routed_scratchpad_latent_override"] = (
            shared_state.scratchpad_latent
        )

        router_call_counter = getattr(core, "router_training_calls", None)
        saved_router_calls = (
            router_call_counter.clone()
            if router_call_counter is not None
            else None
        )
        with torch.device(batch["inputs"].device):
            baseline_carry = train_state.model.initial_carry(probe_batch)  # type: ignore
        _carry, _loss, _metrics, baseline_outputs, _done = train_state.model(
            carry=baseline_carry,
            batch=probe_batch,
            return_keys=("route_indices",),
        )
        if baseline_outputs is None or "route_indices" not in baseline_outputs:
            raise RuntimeError("step-routed tournament did not return a route schedule")
        baseline_schedule = baseline_outputs["route_indices"].to(torch.long)
        if baseline_schedule.shape != (probe_batch_size, recurrent_calls):
            raise RuntimeError(
                "step-routed tournament received an invalid route schedule"
            )
        if router_call_counter is not None and saved_router_calls is not None:
            router_call_counter.copy_(saved_router_calls)

        targets = torch.full(
            (probe_batch_size, recurrent_calls, num_routes),
            1.0 / num_routes,
            device=batch["inputs"].device,
            dtype=torch.float32,
        )
        tournament_losses = []
        route_arange = torch.arange(
            num_routes,
            device=batch["inputs"].device,
            dtype=torch.long,
        ).repeat(probe_batch_size)
        for route_step in gradient_steps:
            expanded_batch = {
                key: (
                    value.repeat_interleave(num_routes, dim=0)
                    if value.ndim > 0 and value.shape[0] == probe_batch_size
                    else value
                )
                for key, value in probe_batch.items()
            }
            candidate_schedule = baseline_schedule.repeat_interleave(
                num_routes, dim=0
            )
            candidate_schedule[:, route_step] = route_arange
            expanded_batch["routed_layer_indices"] = candidate_schedule
            with torch.device(batch["inputs"].device):
                candidate_carry = train_state.model.initial_carry(expanded_batch)  # type: ignore
            _carry, _loss, _metrics, outputs, _done = train_state.model(
                carry=candidate_carry,
                batch=expanded_batch,
                return_keys=("per_example_lm_loss",),
            )
            if outputs is None or "per_example_lm_loss" not in outputs:
                raise RuntimeError(
                    "step-routed tournament did not return per-example loss"
                )
            losses = outputs["per_example_lm_loss"].reshape(
                probe_batch_size, num_routes
            )
            tournament_losses.append(losses)
            targets[:, route_step] = _routed_tournament_targets(losses, config)

        if router_call_counter is not None and saved_router_calls is not None:
            router_call_counter.copy_(saved_router_calls)
        torch.random.set_rng_state(post_probe_cpu_state)
        if post_probe_cuda_state is not None:
            torch.cuda.set_rng_state(post_probe_cuda_state)

        batch["routed_router_targets"] = torch.full(
            (full_batch_size, recurrent_calls, num_routes),
            1.0 / num_routes,
            device=targets.device,
            dtype=targets.dtype,
        )
        batch["routed_router_targets"][:probe_batch_size] = targets
        batch["routed_router_target_mask"] = torch.arange(
            full_batch_size,
            device=targets.device,
        ) < probe_batch_size
        batch["routed_router_step_target_mask"] = torch.arange(
            recurrent_calls,
            device=targets.device,
        ) >= gradient_start

        stacked_losses = torch.stack(tournament_losses, dim=1)
        if (
            getattr(config, "routed_tournament_target_mode", "softmax")
            == "balanced_centered_winner_smoothed"
        ):
            targets[:, gradient_start:] = _routed_tournament_targets(
                stacked_losses,
                config,
                phase=train_state.step,
            )
            batch["routed_router_targets"][
                :probe_batch_size,
                gradient_start:,
            ] = targets[:, gradient_start:]
        if getattr(config, "routed_tournament_margin_weighting", False):
            target_weights = torch.zeros(
                full_batch_size,
                recurrent_calls,
                device=targets.device,
                dtype=torch.float32,
            )
            target_weights[:probe_batch_size, gradient_start:] = (
                _routed_tournament_margin_weights(
                    stacked_losses,
                    targets[:, gradient_start:],
                    config,
                )
            )
            batch["routed_router_target_weights"] = target_weights
            gradient_target_weights = target_weights[
                :probe_batch_size,
                gradient_start:,
            ]
        else:
            gradient_target_weights = torch.ones_like(
                targets[:, gradient_start:, 0]
            )
        oracle_loss = stacked_losses.min(dim=-1).values
        mean_loss = stacked_losses.mean(dim=-1)
        gradient_targets = targets[:, gradient_start:]
        assigned_margins = _routed_tournament_assigned_margins(
            stacked_losses,
            gradient_targets,
            config,
        )
        metrics = {
            "router_tournament_count": torch.as_tensor(
                probe_batch_size * len(tuple(gradient_steps)),
                device=targets.device,
            ),
            "router_tournament_oracle_lm_loss": oracle_loss.sum(),
            "router_tournament_mean_lm_loss": mean_loss.sum(),
            "router_tournament_oracle_gap": (mean_loss - oracle_loss).sum(),
            "router_tournament_target_entropy": -(
                gradient_targets
                * torch.log(gradient_targets.clamp_min(1e-9))
            ).sum(),
            "router_tournament_assigned_margin": assigned_margins.sum(),
            "router_tournament_positive_margin_count": (
                assigned_margins > 0
            ).sum(),
        }
        winners = gradient_targets.argmax(dim=-1)
        for route_index in range(num_routes):
            metrics[f"router_tournament_route_{route_index}_wins"] = (
                winners == route_index
            ).sum()
            metrics[f"router_tournament_route_{route_index}_weight"] = (
                gradient_target_weights[winners == route_index].sum()
            )
        for local_step, route_step in enumerate(gradient_steps):
            for route_index in range(num_routes):
                step_winners = winners[:, local_step] == route_index
                metrics[
                    f"router_tournament_step_{route_step}_route_{route_index}_wins"
                ] = step_winners.sum()
                metrics[
                    f"router_tournament_step_{route_step}_route_{route_index}_weight"
                ] = gradient_target_weights[:, local_step][
                    step_winners
                ].sum()
        return metrics

    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = (
        torch.cuda.get_rng_state() if batch["inputs"].is_cuda else None
    )
    post_probe_cpu_state = None
    post_probe_cuda_state = None
    expert_losses = []
    for expert_index in range(num_routes):
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state)
        candidate_batch = dict(probe_batch)
        candidate_batch["routed_layer_indices"] = torch.full(
            (probe_batch_size,),
            expert_index,
            device=batch["inputs"].device,
            dtype=torch.long,
        )
        # ``initial_carry`` creates scalar ACT bookkeeping tensors without an
        # explicit device.  The normal training path supplies a CUDA default
        # device; tournament probes must do the same or the loss head mixes
        # CPU halt flags with CUDA label masks.
        with torch.device(batch["inputs"].device):
            candidate_carry = train_state.model.initial_carry(candidate_batch)  # type: ignore
        _carry, _loss, _metrics, outputs, _done = train_state.model(
            carry=candidate_carry,
            batch=candidate_batch,
            return_keys=("per_example_lm_loss",),
        )
        if outputs is None or "per_example_lm_loss" not in outputs:
            raise RuntimeError("routed tournament did not return per-example loss")
        expert_losses.append(outputs["per_example_lm_loss"])
        if expert_index == 0:
            post_probe_cpu_state = torch.random.get_rng_state()
            post_probe_cuda_state = (
                torch.cuda.get_rng_state() if cuda_rng_state is not None else None
            )

    if post_probe_cpu_state is not None:
        torch.random.set_rng_state(post_probe_cpu_state)
        if post_probe_cuda_state is not None:
            torch.cuda.set_rng_state(post_probe_cuda_state)
    losses = torch.stack(expert_losses, dim=-1)
    targets = _routed_tournament_targets(
        losses,
        config,
        phase=train_state.step,
    )
    batch["routed_router_targets"] = torch.full(
        (full_batch_size, num_routes),
        1.0 / num_routes,
        device=targets.device,
        dtype=targets.dtype,
    )
    batch["routed_router_targets"][:probe_batch_size] = targets
    batch["routed_router_target_mask"] = torch.arange(
        full_batch_size,
        device=targets.device,
    ) < probe_batch_size
    if getattr(config, "routed_tournament_margin_weighting", False):
        target_weights = torch.zeros(
            full_batch_size,
            device=targets.device,
            dtype=torch.float32,
        )
        target_weights[:probe_batch_size] = _routed_tournament_margin_weights(
            losses,
            targets,
            config,
        )
        batch["routed_router_target_weights"] = target_weights
        probe_target_weights = target_weights[:probe_batch_size]
    else:
        probe_target_weights = torch.ones(
            probe_batch_size,
            device=targets.device,
            dtype=targets.dtype,
        )
    oracle_loss = losses.min(dim=-1).values
    mean_loss = losses.mean(dim=-1)
    assigned_margins = _routed_tournament_assigned_margins(
        losses,
        targets,
        config,
    )
    metrics = {
        "router_tournament_count": torch.as_tensor(
            probe_batch_size,
            device=targets.device,
        ),
        "router_tournament_oracle_lm_loss": oracle_loss.sum(),
        "router_tournament_mean_lm_loss": mean_loss.sum(),
        "router_tournament_oracle_gap": (mean_loss - oracle_loss).sum(),
        "router_tournament_target_entropy": -(
            targets * torch.log(targets.clamp_min(1e-9))
        ).sum(),
        "router_tournament_assigned_margin": assigned_margins.sum(),
        "router_tournament_positive_margin_count": (
            assigned_margins > 0
        ).sum(),
    }
    winners = targets.argmax(dim=-1)
    for route_index in range(num_routes):
        metrics[f"router_tournament_route_{route_index}_wins"] = (
            winners == route_index
        ).sum()
        metrics[f"router_tournament_route_{route_index}_weight"] = (
            probe_target_weights[winners == route_index].sum()
        )
    return metrics


def replay_routed_router_head(
    *,
    layer_router: nn.Module,
    router_inputs: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    model_config: Any,
    optimizers: Sequence[torch.optim.Optimizer],
    global_batch_size: int,
    replay_steps: int,
) -> Dict[str, torch.Tensor]:
    """Run cheap selector-only updates on one counterfactual-labelled batch."""
    if replay_steps <= 0:
        return {}
    if global_batch_size <= 0:
        raise ValueError("router replay requires a positive global batch size")
    replay_metrics: Dict[str, torch.Tensor] = {}
    for _ in range(replay_steps):
        replay_logits = layer_router(router_inputs).to(torch.float32)
        replay_loss, replay_metrics = routed_layer_supervision(
            {"router_logits": replay_logits},
            batch,
            model_config,
        )
        if not isinstance(replay_loss, torch.Tensor):
            raise RuntimeError("router replay requires tournament targets")
        (replay_loss / global_batch_size).backward()
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad()
    return {
        "router_replay_loss": replay_metrics["router_supervision_loss"],
        "router_replay_count": replay_metrics["router_supervision_count"],
        "router_replay_correct": replay_metrics["router_supervision_correct"],
        "router_replay_weight_sum": replay_metrics[
            "router_supervision_weight_sum"
        ],
        "router_replay_weighted_correct": replay_metrics[
            "router_supervision_weighted_correct"
        ],
    }


def _attach_routed_loop_policy_uniforms(
    config: PretrainConfig,
    train_state: TrainState,
    batch: Dict[str, torch.Tensor],
    *,
    rank: int,
) -> None:
    """Attach stateless controller samples without advancing the DRM RNG."""
    arch = config.arch
    if not getattr(
        arch,
        "routed_loop_controller_stochastic_policy",
        False,
    ):
        return
    controller_calls = int(arch.H_cycles) * (int(arch.L_cycles) + 1)
    microsteps = int(arch.routed_loop_controller_microsteps)
    if controller_calls <= 0 or microsteps <= 0:
        raise ValueError("stochastic routed loop policy has no decisions")

    # Each optimizer step/rank receives an independent deterministic stream.
    # A dedicated generator keeps route exploration from shifting diffusion,
    # remasking, augmentation, or evaluation randomness.
    modulus = (1 << 63) - 1
    seed = (
        int(config.seed)
        + 0x1E35A7BD * int(train_state.step)
        + 0x9E3779B1 * int(rank)
    ) % modulus
    generator = torch.Generator(device=batch["inputs"].device)
    generator.manual_seed(seed)
    batch["routed_loop_controller_uniforms"] = torch.rand(
        (
            batch["inputs"].shape[0],
            controller_calls,
            microsteps,
            2,
        ),
        device=batch["inputs"].device,
        dtype=torch.float32,
        generator=generator,
    )


def _input_denoising_anneal_scale(
    *,
    step: int,
    total_steps: int,
    start_fraction: float,
    end_fraction: float = 1.0,
) -> float:
    """Return a stage-local scale with an optional exact-clean tail."""

    if not math.isfinite(start_fraction) or not 0.0 <= start_fraction <= 1.0:
        raise ValueError(
            "input_denoising_anneal_start_fraction must be finite and in [0, 1]"
        )
    if not math.isfinite(end_fraction) or not 0.0 <= end_fraction <= 1.0:
        raise ValueError(
            "input_denoising_anneal_end_fraction must be finite and in [0, 1]"
        )
    if start_fraction > end_fraction:
        raise ValueError(
            "input_denoising_anneal_start_fraction must not exceed "
            "input_denoising_anneal_end_fraction"
        )
    if start_fraction == end_fraction == 1.0:
        return 1.0
    if total_steps <= 0:
        raise ValueError("input-denoising annealing requires positive total_steps")
    clamped_step = min(max(int(step), 0), int(total_steps))
    start_step = float(total_steps) * start_fraction
    end_step = float(total_steps) * end_fraction
    if clamped_step <= start_step:
        return 1.0
    if clamped_step >= end_step:
        return 0.0
    return max(
        0.0,
        (end_step - clamped_step) / (end_step - start_step),
    )


def _attach_input_denoising_controls(
    config: PretrainConfig,
    train_state: TrainState,
    batch: Dict[str, torch.Tensor],
    *,
    rank: int,
) -> None:
    """Corrupt query inputs with a dedicated deterministic generator.

    Corruption is applied only during training.  Evaluation never calls this
    helper, so inputs remain clean and permanently clamped at inference.
    The generator is seeded from the config seed, optimizer step, and rank so
    ``rm.py`` never consumes uncontrolled RNG for input masks.
    """

    if not bool(getattr(config.arch, "input_denoising", False)):
        return
    if "inputs" not in batch:
        raise KeyError("input denoising requires batch['inputs']")

    mask_token_id = None
    model = getattr(train_state, "model", None)
    base = model
    while base is not None and hasattr(base, "model"):
        nested = getattr(base, "model", None)
        if nested is None or nested is base:
            break
        base = nested
    core = getattr(base, "core", None) if base is not None else None
    if core is not None and hasattr(core, "config"):
        mask_token_id = int(core.config.mask_token_id)
    elif hasattr(config.arch, "mask_token_id") and config.arch.mask_token_id is not None:
        mask_token_id = int(config.arch.mask_token_id)  # type: ignore[arg-type]
    elif "mask_token_id" in batch:
        mask_token_id = int(batch["mask_token_id"].reshape(-1)[0].item())
    else:
        # Unit tests may stub train_state without a full model.  ARC DRM uses
        # mask id 12 when colors occupy [2, 12).
        mask_token_id = 12

    from models.input_denoising_adapter import sample_input_corruption

    base_clean_probability = float(
        getattr(config.arch, "input_denoising_clean_probability", 0.50)
    )
    anneal_start_fraction = float(
        getattr(
            config.arch,
            "input_denoising_anneal_start_fraction",
            1.0,
        )
    )
    anneal_end_fraction = float(
        getattr(
            config.arch,
            "input_denoising_anneal_end_fraction",
            1.0,
        )
    )
    anneal_scale = _input_denoising_anneal_scale(
        step=int(train_state.step),
        total_steps=int(getattr(train_state, "total_steps", train_state.step)),
        start_fraction=anneal_start_fraction,
        end_fraction=anneal_end_fraction,
    )
    clean_probability = 1.0 - (
        (1.0 - base_clean_probability) * anneal_scale
    )
    mask_rates = tuple(
        float(rate)
        for rate in getattr(
            config.arch,
            "input_denoising_mask_rates",
            (0.10, 0.25),
        )
    )
    modulus = (1 << 63) - 1
    seed = (
        int(config.seed)
        + 0xC0FFEE * int(train_state.step)
        + 0xDEADBEEF * int(rank)
        + 0xA5A5A5A5
    ) % modulus
    generator = torch.Generator(device=batch["inputs"].device)
    generator.manual_seed(seed)
    clean_inputs = batch["inputs"].clone()
    corrupted_inputs, corruption_mask, input_timesteps = sample_input_corruption(
        clean_inputs,
        mask_token_id=mask_token_id,
        clean_probability=clean_probability,
        mask_rates=mask_rates,
        generator=generator,
    )
    batch["clean_inputs"] = clean_inputs
    batch["input_corruption_mask"] = corruption_mask
    batch["input_timesteps"] = input_timesteps
    batch["input_denoising_aux_scale"] = torch.full(
        (clean_inputs.shape[0],),
        anneal_scale,
        device=clean_inputs.device,
        dtype=torch.float32,
    )
    batch["input_denoising_effective_clean_probability"] = torch.full(
        (clean_inputs.shape[0],),
        clean_probability,
        device=clean_inputs.device,
        dtype=torch.float32,
    )
    batch["inputs"] = corrupted_inputs
    if bool(getattr(config.arch, "input_denoising_candidate_conditioning", False)):
        if "labels" not in batch:
            raise KeyError("candidate-conditioned conjoint denoising requires batch['labels']")
        clean_outputs = batch["labels"].clone()
        (
            corrupted_outputs,
            output_corruption_mask,
            output_timesteps,
        ) = sample_input_corruption(
            clean_outputs,
            mask_token_id=mask_token_id,
            clean_probability=clean_probability,
            mask_rates=mask_rates,
            generator=generator,
        )
        batch["candidate_clean_outputs"] = clean_outputs
        batch["candidate_corrupted_outputs"] = corrupted_outputs
        batch["candidate_corruption_mask"] = output_corruption_mask
        batch["candidate_timesteps"] = output_timesteps


def _attach_support_context_consistency_controls(
    config: PretrainConfig,
    train_state: TrainState,
    batch: Dict[str, torch.Tensor],
    *,
    rank: int,
) -> None:
    """Corrupt support demonstrations for context-consistency training.

    Stores clean support tensors and replaces ``support_inputs`` /
    ``support_labels`` with a mildly masked view.  At least one valid pair
    stays fully clean.  Evaluation never calls this helper.
    """

    weight = float(
        getattr(config.arch, "input_denoising_context_consistency_weight", 0.0)
    )
    if weight <= 0:
        return
    if not bool(getattr(config.arch, "input_denoising", False)):
        raise ValueError(
            "support context consistency requires input_denoising=true "
            "(CJ-DRM-lite stack)"
        )
    for key in ("support_inputs", "support_labels", "support_mask"):
        if key not in batch:
            raise KeyError(
                f"support context consistency requires batch['{key}']"
            )

    mask_token_id = None
    model = getattr(train_state, "model", None)
    base = model
    while base is not None and hasattr(base, "model"):
        nested = getattr(base, "model", None)
        if nested is None or nested is base:
            break
        base = nested
    core = getattr(base, "core", None) if base is not None else None
    if core is not None and hasattr(core, "config"):
        mask_token_id = int(core.config.mask_token_id)
    elif "mask_token_id" in batch:
        mask_token_id = int(batch["mask_token_id"].reshape(-1)[0].item())
    else:
        mask_token_id = 12

    from models.input_denoising_adapter import sample_support_corruption

    mask_rates = tuple(
        float(rate)
        for rate in getattr(
            config.arch,
            "input_denoising_support_mask_rates",
            (0.10, 0.25),
        )
    )
    corrupt_inputs = bool(
        getattr(config.arch, "input_denoising_support_corrupt_inputs", True)
    )
    corrupt_labels = bool(
        getattr(config.arch, "input_denoising_support_corrupt_labels", True)
    )
    modulus = (1 << 63) - 1
    seed = (
        int(config.seed)
        + 0xBEEFCAFE * int(train_state.step)
        + 0x1234567 * int(rank)
        + 0xC0C0A
    ) % modulus
    generator = torch.Generator(device=batch["support_inputs"].device)
    generator.manual_seed(seed)

    clean_inputs = batch["support_inputs"].clone()
    clean_labels = batch["support_labels"].clone()
    clean_mask = batch["support_mask"].clone()
    corrupted_inputs, corrupted_labels, _, _ = sample_support_corruption(
        clean_inputs,
        clean_labels,
        clean_mask,
        mask_token_id=mask_token_id,
        mask_rates=mask_rates,
        generator=generator,
        corrupt_inputs=corrupt_inputs,
        corrupt_labels=corrupt_labels,
    )
    batch["clean_support_inputs"] = clean_inputs
    batch["clean_support_labels"] = clean_labels
    batch["clean_support_mask"] = clean_mask
    batch["support_inputs"] = corrupted_inputs
    batch["support_labels"] = corrupted_labels


def _attach_adversarial_assistant_controls(
    config: PretrainConfig,
    train_state: TrainState,
    batch: Dict[str, torch.Tensor],
    *,
    rank: int,
) -> None:
    """Attach deterministic AAR Bernoulli uniforms without shifting DRM RNG."""

    mode = getattr(config.arch, "adversarial_assistant_mode", "none")
    if mode not in {"attack_only", "aar"}:
        return
    elastic_depth = batch.get("elastic_recurrence_depth")
    if elastic_depth is None:
        grad_cycles = int(config.arch.L_cycles)
    else:
        unique_depths = torch.unique(elastic_depth.detach())
        if unique_depths.numel() != 1:
            raise ValueError(
                "adversarial assistant requires one batch-coherent elastic depth"
            )
        grad_cycles = int(unique_depths.item())
    if grad_cycles <= 0:
        raise ValueError("adversarial assistant has no gradient THINK calls")
    modulus = (1 << 63) - 1
    seed = (
        int(config.seed)
        + 0x6A09E667 * int(train_state.step)
        + 0xBB67AE85 * int(rank)
    ) % modulus
    generator = torch.Generator(device=batch["inputs"].device)
    generator.manual_seed(seed)
    batch["adversarial_assistant_attack_uniforms"] = torch.rand(
        (batch["inputs"].shape[0], grad_cycles),
        device=batch["inputs"].device,
        dtype=torch.float32,
        generator=generator,
    )
    batch["adversarial_assistant_train_step"] = torch.full(
        (batch["inputs"].shape[0],),
        int(train_state.step),
        device=batch["inputs"].device,
        dtype=torch.long,
    )


def _attach_training_weight_noise_controls(
    config: PretrainConfig,
    train_state: TrainState,
    batch: Dict[str, torch.Tensor],
) -> None:
    """Attach the optimizer step used to seed coherent recurrent weight noise."""
    if float(
        getattr(
            config.arch,
            "training_recurrent_weight_noise_relative_std",
            0.0,
        )
    ) == 0:
        return
    batch["training_recurrent_weight_noise_step"] = torch.full(
        (batch["inputs"].shape[0],),
        int(train_state.step),
        device=batch["inputs"].device,
        dtype=torch.long,
    )


def _attach_focal_loss_controls(
    config: PretrainConfig,
    train_state: TrainState,
    batch: Dict[str, torch.Tensor],
) -> None:
    """Attach an exact-resume optimizer clock for scheduled focal loss."""
    if float(getattr(config.arch, "focal_loss_gamma", 0.0)) == 0:
        return
    batch["focal_loss_train_step"] = torch.full(
        (batch["inputs"].shape[0],),
        int(train_state.step),
        device=batch["inputs"].device,
        dtype=torch.long,
    )


def _attach_learnability_controls(
    config: PretrainConfig,
    train_state: TrainState,
    batch: Dict[str, torch.Tensor],
    *,
    rank: int,
) -> None:
    """Attach exact-resume random ranks for matched sparse cell selection."""

    mode = str(
        getattr(config.arch, "learnability_loss_mode", "none")
    ).strip().lower()
    if mode == "none":
        return
    allowed = {"random_matched", "lift2", "lift3"}
    if mode not in allowed:
        raise ValueError(
            "learnability_loss_mode must be one of "
            f"{sorted(allowed)} or 'none', got {mode!r}"
        )
    coefficient = float(
        getattr(config.arch, "learnability_vanilla_coefficient", 3.0)
    )
    if not math.isfinite(coefficient) or coefficient <= 0:
        raise ValueError("learnability_vanilla_coefficient must be positive")
    if "labels" not in batch:
        raise KeyError("learnability loss requires batch['labels']")

    modulus = (1 << 63) - 1
    seed = (
        int(config.seed)
        + 0x4C494654 * int(train_state.step)
        + 0x9E3779B1 * int(rank)
    ) % modulus
    generator = torch.Generator(device=batch["labels"].device)
    generator.manual_seed(seed)
    batch["learnability_random_scores"] = torch.rand(
        batch["labels"].shape,
        device=batch["labels"].device,
        dtype=torch.float32,
        generator=generator,
    )


def _attach_self_generated_error_controls(
    config: PretrainConfig,
    train_state: TrainState,
    batch: Dict[str, torch.Tensor],
    *,
    rank: int,
) -> tuple[Dict[str, torch.Tensor], torch.Tensor | None]:
    """Replace a random MASK corruption with the model's own draft tokens.

    ``draft`` keeps the historical no-gradient partial-draft experiment.
    ``proseco`` is the stronger self-correction analogue: the first masked
    denoising pass retains its ordinary supervised loss, its stop-gradient
    argmax over *all* valid cells becomes a fully visible second-pass input,
    and that correction pass is supervised against the same support target.
    ``dual_denoise_control`` retains the same two loss-bearing forwards but
    gives the second pass the original masked state.  Query labels never enter
    the TTT training loader.
    """
    enabled = bool(
        getattr(config.arch, "self_generated_error_training", False)
    )
    if not enabled:
        return {}, None
    if not bool(getattr(config.arch, "discrete_diffusion_init", False)):
        raise ValueError("self-generated error training requires DRM")
    probability = float(
        getattr(config.arch, "self_generated_error_probability", 1.0)
    )
    minimum_ratio = float(
        getattr(config.arch, "self_generated_error_min_mask_ratio", 0.15)
    )
    maximum_ratio = float(
        getattr(config.arch, "self_generated_error_max_mask_ratio", 0.75)
    )
    mode = str(
        getattr(config.arch, "self_generated_error_mode", "draft")
    ).strip().lower()
    if not 0.0 <= probability <= 1.0:
        raise ValueError("self-generated error probability must be in [0, 1]")
    if not 0.0 < minimum_ratio <= maximum_ratio < 1.0:
        raise ValueError(
            "self-generated error mask ratios must satisfy 0 < min <= max < 1"
        )
    allowed_modes = {
        "draft",
        "compute_control",
        "proseco",
        "dual_denoise_control",
    }
    if mode not in allowed_modes:
        raise ValueError(
            "self-generated error mode must be one of "
            f"{sorted(allowed_modes)}"
        )
    if "labels" not in batch:
        raise KeyError("self-generated error training requires batch labels")

    base_model = _get_base_model(train_state.model)
    core = getattr(base_model, "core", None)
    if core is None or not hasattr(core, "masking_scheduler"):
        raise ValueError("self-generated error training requires a DRM core")
    scheduler = core.masking_scheduler
    if scheduler.noise_type != "uniform":
        raise ValueError(
            "self-generated error training currently requires uniform noise"
        )
    mask_token_id = int(base_model.config.mask_token_id)
    labels = batch["labels"]
    batch_size = labels.shape[0]
    modulus = (1 << 63) - 1
    activity_generator = torch.Generator(device=labels.device)
    activity_generator.manual_seed(
        (
            int(config.seed)
            + 0xA5A5A5A5 * int(train_state.step)
        )
        % modulus
    )
    active = bool(
        torch.rand(
            (),
            device=labels.device,
            generator=activity_generator,
        ).item()
        < probability
    )
    zero = torch.zeros((), device=labels.device, dtype=torch.float32)
    if not active:
        return {
            "self_generated_error_active": zero,
            "self_generated_error_applied": zero,
            "self_generated_error_mask_fraction": zero,
            "self_generated_error_rate": zero,
            "self_generated_error_draft_masked_accuracy": zero,
            "self_generated_error_draft_valid_accuracy": zero,
            "self_generated_error_visible_error_rate": zero,
            "self_generated_error_full_draft_fraction": zero,
            "self_generated_error_denoising_loss": zero,
        }, None

    seed = (
        int(config.seed)
        + 0x53474554 * int(train_state.step)
        + 0x9E3779B1 * int(rank)
    ) % modulus
    generator = torch.Generator(device=labels.device)
    generator.manual_seed(seed)

    safe_labels = labels.clone()
    safe_labels[safe_labels == IGNORE_LABEL_ID] = 0
    minimum_timestep = max(
        1,
        math.ceil(minimum_ratio * scheduler.num_train_timesteps),
    )
    maximum_timestep = min(
        scheduler.num_train_timesteps - 1,
        math.floor(maximum_ratio * scheduler.num_train_timesteps),
    )
    timesteps = torch.randint(
        minimum_timestep,
        maximum_timestep + 1,
        (batch_size,),
        device=labels.device,
        generator=generator,
    )
    mask_ratios = scheduler.get_mask_ratios(timesteps).unsqueeze(-1)
    initial_mask = torch.rand(
        safe_labels.shape,
        device=labels.device,
        dtype=torch.float32,
        generator=generator,
    ) < mask_ratios
    # Ignored cells are padding, not supervised editable content.
    initial_mask &= labels != IGNORE_LABEL_ID
    masked_tokens = torch.where(
        initial_mask,
        torch.full_like(safe_labels, mask_token_id),
        safe_labels,
    )
    batch["drm_training_initial_tokens"] = masked_tokens
    batch["drm_training_initial_timesteps"] = timesteps
    batch["drm_training_initial_mask"] = initial_mask

    draft_carry = train_state.model.initial_carry(batch)
    loss_bearing_draft = mode in {"proseco", "dual_denoise_control"}
    context = contextlib.nullcontext() if loss_bearing_draft else torch.no_grad()
    with context:
        _carry, draft_loss, _metrics, draft_outputs, _done = train_state.model(
            carry=draft_carry,
            batch=batch,
            return_keys=["logits"],
        )
    if draft_outputs is None or "logits" not in draft_outputs:
        raise RuntimeError("self-generated draft pass did not return logits")
    draft_logits = draft_outputs["logits"].detach().to(torch.float32).clone()
    if draft_logits.shape[:2] != safe_labels.shape:
        raise RuntimeError("self-generated draft logit shape changed")
    draft_logits[..., mask_token_id] = -torch.inf
    draft_predictions = draft_logits.argmax(dim=-1)
    if draft_predictions.shape != safe_labels.shape:
        raise RuntimeError("self-generated draft shape changed")
    partial_draft_tokens = torch.where(
        initial_mask,
        draft_predictions,
        safe_labels,
    )
    valid_mask = labels != IGNORE_LABEL_ID
    full_draft_tokens = torch.where(
        valid_mask,
        draft_predictions,
        safe_labels,
    )
    if mode == "draft":
        batch["drm_training_initial_tokens"] = partial_draft_tokens
    elif mode == "proseco":
        batch["drm_training_initial_tokens"] = full_draft_tokens
        # ProSeCo's corrector consumes a fully decoded y_t while retaining the
        # original timestep conditioning.  No MASK remains in the valid grid.
        batch["drm_training_initial_mask"] = torch.zeros_like(initial_mask)
    else:
        batch["drm_training_initial_tokens"] = masked_tokens
    batch["self_generated_error_mask"] = initial_mask
    batch["self_generated_error_draft_tokens"] = draft_predictions

    masked_count = initial_mask.sum().clamp_min(1)
    valid_count = valid_mask.sum().clamp_min(1)
    visible_mask = valid_mask & ~initial_mask
    visible_count = visible_mask.sum().clamp_min(1)
    draft_correct = draft_predictions == safe_labels
    true_error = initial_mask & ~draft_correct
    visible_error = visible_mask & ~draft_correct
    auxiliary_loss = draft_loss if loss_bearing_draft else None
    return {
        "self_generated_error_active": torch.as_tensor(
            float(batch_size), device=labels.device
        ),
        "self_generated_error_applied": torch.as_tensor(
            float(batch_size if mode in {"draft", "proseco"} else 0),
            device=labels.device,
        ),
        "self_generated_error_mask_fraction": (
            initial_mask.to(torch.float32).mean(dim=-1).sum()
        ),
        "self_generated_error_rate": (
            true_error.sum().to(torch.float32)
            / masked_count.to(torch.float32)
            * batch_size
        ),
        "self_generated_error_draft_masked_accuracy": (
            (initial_mask & draft_correct).sum().to(torch.float32)
            / masked_count.to(torch.float32)
            * batch_size
        ),
        "self_generated_error_draft_valid_accuracy": (
            (valid_mask & draft_correct).sum().to(torch.float32)
            / valid_count.to(torch.float32)
            * batch_size
        ),
        "self_generated_error_visible_error_rate": (
            visible_error.sum().to(torch.float32)
            / visible_count.to(torch.float32)
            * batch_size
        ),
        "self_generated_error_full_draft_fraction": torch.as_tensor(
            float(batch_size if mode == "proseco" else 0),
            device=labels.device,
        ),
        "self_generated_error_denoising_loss": (
            draft_loss.detach() if loss_bearing_draft else zero
        ),
    }, auxiliary_loss


def refinement_memory_prefix_dropout_probability(
    *,
    target_probability: float,
    warmup_steps: int,
    optimizer_step: int,
) -> float:
    """Return the exact-resume linear carrier-forcing schedule."""

    if not 0 <= target_probability <= 1:
        raise ValueError("target_probability must be in [0, 1]")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be nonnegative")
    if optimizer_step < 0:
        raise ValueError("optimizer_step must be nonnegative")
    if warmup_steps == 0:
        return float(target_probability)
    return float(target_probability) * min(
        1.0,
        float(optimizer_step) / warmup_steps,
    )


def _attach_refinement_memory_controls(
    config: PretrainConfig,
    train_state: TrainState,
    batch: Dict[str, torch.Tensor],
    *,
    rank: int,
) -> None:
    """Attach deterministic post-c0 support-prefix dropout controls."""

    target_probability = float(
        getattr(
            config.arch,
            "refinement_memory_support_prefix_dropout",
            0.0,
        )
    )
    if target_probability <= 0:
        return
    if not bool(getattr(config.arch, "refinement_memory_atoms", False)):
        raise ValueError(
            "refinement-memory prefix dropout requires memory atoms"
        )
    probability = refinement_memory_prefix_dropout_probability(
        target_probability=target_probability,
        warmup_steps=int(
            getattr(
                config.arch,
                "refinement_memory_support_prefix_dropout_warmup_steps",
                0,
            )
        ),
        optimizer_step=int(train_state.step),
    )
    modulus = (1 << 63) - 1
    seed = (
        int(config.seed)
        + int(
            getattr(
                config.arch,
                "refinement_memory_support_prefix_dropout_seed",
                0,
            )
        )
        + 0x510E527F * int(train_state.step)
        + 0x9B05688C * int(rank)
    ) % modulus
    generator = torch.Generator(device=batch["inputs"].device)
    generator.manual_seed(seed)
    uniforms = torch.rand(
        (batch["inputs"].shape[0],),
        device=batch["inputs"].device,
        dtype=torch.float32,
        generator=generator,
    )
    batch["refinement_memory_support_prefix_keep"] = (
        uniforms >= probability
    )
    batch["refinement_memory_support_prefix_dropout_probability"] = (
        torch.full_like(uniforms, probability)
    )


def _attach_elastic_recurrence_controls(
    config: PretrainConfig,
    train_state: TrainState,
    batch: Dict[str, torch.Tensor],
) -> None:
    """Attach exact-resume elastic depth and ILSD clock controls."""
    configured_depths = tuple(
        int(depth)
        for depth in getattr(config.arch, "elastic_recurrence_depths", ())
    )
    configured_schedule = tuple(
        int(depth)
        for depth in getattr(config.arch, "elastic_recurrence_schedule", ())
    )
    auxiliary_enabled = (
        float(getattr(config.arch, "elastic_intermediate_loss_weight", 0.0)) > 0
        or float(getattr(config.arch, "elastic_ilsd_weight", 0.0)) > 0
    )
    if not configured_depths and not auxiliary_enabled:
        return
    schedule_depths = (
        configured_schedule
        or configured_depths
        or (int(config.arch.L_cycles),)
    )
    selected_depth = elastic_recurrence_depth_for_step(
        schedule_depths,
        int(train_state.step),
    )
    control_shape = (batch["inputs"].shape[0],)
    batch["elastic_recurrence_depth"] = torch.full(
        control_shape,
        selected_depth,
        device=batch["inputs"].device,
        dtype=torch.long,
    )
    batch["elastic_recurrence_train_step"] = torch.full(
        control_shape,
        int(train_state.step),
        device=batch["inputs"].device,
        dtype=torch.long,
    )


def _build_temporal_consistency_states(
    labels: torch.Tensor,
    scheduler: Any,
    *,
    mask_token_id: int,
    stride_steps: int,
) -> Dict[str, torch.Tensor]:
    """Construct nested noisier/cleaner categorical states from shared noise."""

    if labels.ndim != 2:
        raise ValueError("temporal consistency labels must be [batch, cells]")
    total_steps = int(scheduler.num_train_timesteps)
    if stride_steps <= 0 or stride_steps >= total_steps:
        raise ValueError(
            "temporal consistency stride must be in [1, num_train_timesteps)"
        )
    safe_labels = labels.clone()
    valid = safe_labels != IGNORE_LABEL_ID
    safe_labels[~valid] = 0
    noise = scheduler.get_noise(safe_labels, safe_labels.device)
    timesteps = torch.randint(
        stride_steps,
        total_steps,
        (labels.shape[0],),
        device=labels.device,
    ).long()
    cleaner_timesteps = timesteps - stride_steps
    noisier_mask = noise < scheduler.get_mask_ratios(timesteps).unsqueeze(-1)
    cleaner_mask = noise < scheduler.get_mask_ratios(
        cleaner_timesteps
    ).unsqueeze(-1)
    noisier_mask &= valid
    cleaner_mask &= valid
    if bool((cleaner_mask & ~noisier_mask).any()):
        raise RuntimeError("shared-noise temporal masks are not nested")
    return {
        "noisier_tokens": torch.where(
            noisier_mask, mask_token_id, safe_labels
        ),
        "cleaner_tokens": torch.where(
            cleaner_mask, mask_token_id, safe_labels
        ),
        "noisier_mask": noisier_mask,
        "cleaner_mask": cleaner_mask,
        "noisier_timesteps": timesteps,
        "cleaner_timesteps": cleaner_timesteps,
        "valid_cell_mask": valid,
    }


def progressive_unmasking_active_for_step(step: int, fraction: float) -> bool:
    """Return a deterministic exact-dose progressive-update schedule."""

    if step <= 0:
        raise ValueError("progressive-unmasking step must be positive")
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("progressive-unmasking fraction must be in (0, 1]")
    # The small epsilon avoids a binary representation such as 0.3 producing
    # an off-by-one at an integer boundary.  It does not alter non-boundaries.
    epsilon = 1e-12
    completed_now = math.floor(step * fraction + epsilon)
    completed_before = math.floor((step - 1) * fraction + epsilon)
    return completed_now > completed_before


def train_batch(config: PretrainConfig, train_state: TrainState, batch: Any, global_batch_size: int, rank: int, world_size: int):
    train_state.step += 1
    if train_state.step > train_state.total_steps:  # At most train_total_steps
        return

    # To device
    batch = {k: v.cuda() for k, v in batch.items()}
    progressive_buffer = train_state.progressive_unmasking_buffer
    progressive_active = False
    if config.progressive_unmasking:
        if progressive_buffer is None:
            raise RuntimeError("progressive unmasking has no streaming buffer")
        progressive_active = progressive_unmasking_active_for_step(
            train_state.step,
            config.progressive_unmasking_fraction,
        )
        if progressive_active:
            base_model = _get_base_model(train_state.model)
            core = getattr(base_model, "core", None)
            if core is None or not hasattr(core, "masking_scheduler"):
                raise ValueError("progressive unmasking requires a masking scheduler")
            scheduler = core.masking_scheduler
            scheduler_timesteps = torch.arange(
                scheduler.num_train_timesteps,
                device=batch["labels"].device,
                dtype=torch.long,
            )
            batch = progressive_buffer.prepare_batch(
                batch,
                schedule_mask_ratios=scheduler.get_mask_ratios(
                    scheduler_timesteps
                ),
            )
    elif progressive_buffer is not None:
        raise RuntimeError(
            "progressive-unmasking buffer exists while the feature is disabled"
        )
    _attach_routed_loop_policy_uniforms(
        config,
        train_state,
        batch,
        rank=rank,
    )
    # Elastic depth is batch-coherent and an exact function of optimizer step.
    # Attach it first so recurrence-dependent controls use the selected number
    # of THINK calls rather than the fixed inference depth.
    _attach_elastic_recurrence_controls(
        config,
        train_state,
        batch,
    )
    _attach_adversarial_assistant_controls(
        config,
        train_state,
        batch,
        rank=rank,
    )
    _attach_training_weight_noise_controls(
        config,
        train_state,
        batch,
    )
    _attach_focal_loss_controls(
        config,
        train_state,
        batch,
    )
    _attach_learnability_controls(
        config,
        train_state,
        batch,
        rank=rank,
    )
    # Input corruption must run after the batch is on device and before the
    # model sees ``inputs``.  Evaluation never enters train_batch, so inference
    # always receives clean, permanently clamped query inputs.
    _attach_input_denoising_controls(
        config,
        train_state,
        batch,
        rank=rank,
    )
    # Support corruption for context consistency also training-only.  It
    # stores clean_support_* teachers and replaces support_* with the noisy
    # view used by encode_task.
    _attach_support_context_consistency_controls(
        config,
        train_state,
        batch,
        rank=rank,
    )
    _attach_refinement_memory_controls(
        config,
        train_state,
        batch,
        rank=rank,
    )

    # A leave-one-out loop ensemble uses a deterministic balanced mask cycle.
    # Pinning the omission in the batch keeps a fold fixed across ACT/DRM
    # iterations and makes resume behavior depend only on optimizer step.
    if getattr(config.arch, "routed_execution_mode", "single") == "leave_one_out":
        num_experts = int(getattr(config.arch, "routed_num_experts", 0))
        if num_experts < 2:
            raise ValueError("leave-one-out routing requires at least two experts")
        omitted_expert = (train_state.step - 1) % num_experts
        batch["routed_layer_indices"] = torch.full(
            (batch["inputs"].shape[0],),
            omitted_expert,
            device=batch["inputs"].device,
            dtype=torch.long,
        )

    # Init carry if it is None
    if getattr(config.arch, "change_map_aux", False):
        if config.change_map_aux_weight <= 0:
            raise ValueError(
                "change_map_aux architecture requires change_map_aux_weight > 0"
            )
        warmup_fraction = (
            min(1.0, train_state.step / config.change_map_aux_warmup_steps)
            if config.change_map_aux_warmup_steps > 0
            else 1.0
        )
        batch["change_map_aux_weight"] = torch.full(
            (batch["inputs"].shape[0],),
            config.change_map_aux_weight * warmup_fraction,
            device=batch["inputs"].device,
            dtype=torch.float32,
        )
    if getattr(config.arch, "basic_structure_aux", False):
        if config.basic_structure_aux_weight <= 0:
            raise ValueError(
                "basic_structure_aux architecture requires "
                "basic_structure_aux_weight > 0"
            )
        warmup_fraction = (
            min(
                1.0,
                train_state.step / config.basic_structure_aux_warmup_steps,
            )
            if config.basic_structure_aux_warmup_steps > 0
            else 1.0
        )
        batch["basic_structure_aux_weight"] = torch.full(
            (batch["inputs"].shape[0],),
            config.basic_structure_aux_weight * warmup_fraction,
            device=batch["inputs"].device,
            dtype=torch.float32,
        )

    x_prediction_alignment_enabled = config.x_prediction_alignment_weight != 0
    if x_prediction_alignment_enabled:
        if (
            not math.isfinite(config.x_prediction_alignment_weight)
            or config.x_prediction_alignment_weight < 0
        ):
            raise ValueError(
                "x_prediction_alignment_weight must be finite and nonnegative"
            )
        if not bool(getattr(config.arch, "discrete_diffusion_init", False)):
            raise ValueError("x-prediction alignment requires DRM diffusion training")

    temporal_states = None
    temporal_teacher_batch = None
    if config.temporal_consistency_weight != 0:
        if not math.isfinite(config.temporal_consistency_weight) or (
            config.temporal_consistency_weight < 0
        ):
            raise ValueError(
                "temporal_consistency_weight must be finite and nonnegative"
            )
        if not bool(getattr(config.arch, "discrete_diffusion_init", False)):
            raise ValueError("temporal consistency requires DRM diffusion training")
        if not math.isfinite(config.temporal_consistency_temperature) or (
            config.temporal_consistency_temperature <= 0
        ):
            raise ValueError(
                "temporal_consistency_temperature must be finite and positive"
            )
        base_model = _get_base_model(train_state.model)
        core = getattr(base_model, "core", None)
        if core is None or not hasattr(core, "masking_scheduler"):
            raise ValueError("temporal consistency requires a masking scheduler")
        temporal_states = _build_temporal_consistency_states(
            batch["labels"],
            core.masking_scheduler,
            mask_token_id=int(core.config.mask_token_id),
            stride_steps=config.temporal_consistency_stride_steps,
        )
        # Make the normal supervised forward the noisier student rather than
        # adding a third model call. The cleaner copy is used only by the
        # stop-gradient teacher below.
        batch["drm_training_initial_tokens"] = temporal_states["noisier_tokens"]
        batch["drm_training_initial_mask"] = temporal_states["noisier_mask"]
        batch["drm_training_initial_timesteps"] = temporal_states[
            "noisier_timesteps"
        ]
        temporal_teacher_batch = dict(batch)
        temporal_teacher_batch["drm_training_initial_tokens"] = temporal_states[
            "cleaner_tokens"
        ]
        temporal_teacher_batch["drm_training_initial_mask"] = temporal_states[
            "cleaner_mask"
        ]
        temporal_teacher_batch["drm_training_initial_timesteps"] = temporal_states[
            "cleaner_timesteps"
        ]

    if train_state.carry is None:
        with torch.device("cuda"):
            train_state.carry = train_state.model.initial_carry(batch)  # type: ignore

    auxiliary_loss_sum = None
    auxiliary_metrics: Dict[str, torch.Tensor] = {}
    auxiliary_mode = config.support_aux_loss.strip().lower()
    if auxiliary_mode != "none":
        if auxiliary_mode not in {"vicreg", "infonce"}:
            raise ValueError(f"unsupported support_aux_loss: {config.support_aux_loss}")
        required_keys = {
            "support_aux_a_inputs",
            "support_aux_a_labels",
            "support_aux_a_mask",
            "support_aux_b_inputs",
            "support_aux_b_labels",
            "support_aux_b_mask",
        }
        missing_keys = required_keys.difference(batch)
        if missing_keys:
            raise KeyError(f"support auxiliary views are missing: {sorted(missing_keys)}")

        valid_auxiliary = batch["support_aux_a_mask"].any(dim=1) & batch[
            "support_aux_b_mask"
        ].any(dim=1)
        valid_count = valid_auxiliary.sum()
        base_model = _get_base_model(train_state.model)
        core = getattr(base_model, "core", None)
        if core is None or not hasattr(core, "support_encoder"):
            raise ValueError("support auxiliary loss requires the ID-free support encoder")
        # The two support views have identical shapes and share an encoder.
        # Encode them in one larger call to reduce Python and CUDA launch
        # overhead without changing the representations or objective.
        auxiliary_batch_size = batch["support_aux_a_inputs"].shape[0]
        auxiliary_states = core.support_encoder(
            torch.cat(
                (
                    batch["support_aux_a_inputs"],
                    batch["support_aux_b_inputs"],
                ),
                dim=0,
            ),
            torch.cat(
                (
                    batch["support_aux_a_labels"],
                    batch["support_aux_b_labels"],
                ),
                dim=0,
            ),
            torch.cat(
                (
                    batch["support_aux_a_mask"],
                    batch["support_aux_b_mask"],
                ),
                dim=0,
            ),
        )
        auxiliary_representation = config.support_aux_representation.strip().lower()
        if auxiliary_representation not in {
            "task_state",
            "refinement_memory_code",
        }:
            raise ValueError(
                "support_aux_representation must be 'task_state' or "
                "'refinement_memory_code'"
            )
        memory_router = None
        if auxiliary_representation == "refinement_memory_code":
            memory_router = getattr(core, "refinement_memory_atoms", None)
            if memory_router is None:
                raise ValueError(
                    "refinement-memory support auxiliary loss requires the "
                    "memory atom module"
                )
            auxiliary_states = memory_router.initialize_code(auxiliary_states)
        elif (
            config.support_aux_router_entropy_weight > 0
            or config.support_aux_router_load_balance_weight > 0
            or config.support_aux_router_entropy_floor > 0
        ):
            raise ValueError(
                "memory-router regularization requires "
                "support_aux_representation=refinement_memory_code"
            )

        first_state, second_state = auxiliary_states.split(auxiliary_batch_size, dim=0)
        first_state = first_state[valid_auxiliary]
        second_state = second_state[valid_auxiliary]

        if auxiliary_mode == "vicreg":
            auxiliary_loss, diagnostics = vicreg_support_loss(
                first_state,
                second_state,
                invariance_weight=config.support_aux_invariance_weight,
                variance_weight=config.support_aux_variance_weight,
                covariance_weight=config.support_aux_covariance_weight,
            )
        else:
            auxiliary_loss, diagnostics = supervised_contrastive_support_loss(
                first_state,
                second_state,
                batch["puzzle_identifiers"][valid_auxiliary],
                temperature=config.support_aux_temperature,
            )

        if memory_router is not None:
            router_loss, router_diagnostics = (
                sparse_memory_router_regularization(
                    first_state,
                    second_state,
                    active_atoms=int(memory_router.active_atoms),
                    temperature=float(memory_router.temperature),
                    entropy_floor=config.support_aux_router_entropy_floor,
                    entropy_weight=config.support_aux_router_entropy_weight,
                    load_balance_weight=(
                        config.support_aux_router_load_balance_weight
                    ),
                )
            )
            auxiliary_loss = auxiliary_loss + router_loss
            diagnostics.update(
                {
                    f"router_{name}": value
                    for name, value in router_diagnostics.items()
                }
            )

            # Apply an optional rank/whitening objective to the exact complete
            # support code used by the model at inference.  Compute this path
            # even at zero weight so a matched control has identical encoder
            # and initializer work.
            full_task_prefix = core.encode_task(batch)
            if full_task_prefix is None or full_task_prefix.shape[1] == 0:
                raise RuntimeError(
                    "full-support code whitening requires a task prefix"
                )
            full_codes = memory_router.initialize_code(full_task_prefix[:, 0])
            full_valid = batch["support_mask"].any(dim=1)
            full_whitening_loss, full_whitening_diagnostics = (
                vicreg_support_loss(
                    full_codes[full_valid],
                    full_codes[full_valid],
                    invariance_weight=0.0,
                    variance_weight=1.0,
                    covariance_weight=(
                        config.support_aux_full_code_covariance_weight
                    ),
                )
            )
            auxiliary_loss = auxiliary_loss + (
                config.support_aux_full_code_whitening_weight
                * full_whitening_loss
            )
            full_spectral_codes = full_codes[full_valid]
            full_spectral_identifiers = batch["base_task_identifiers"][full_valid]
            if config.support_aux_full_code_spectral_unique_tasks:
                (
                    full_spectral_codes,
                    full_spectral_identifiers,
                ) = mean_representations_by_identifier(
                    full_spectral_codes,
                    full_spectral_identifiers,
                )
            current_spectral_task_count = full_spectral_codes.shape[0]
            if config.support_aux_full_code_spectral_prototype_bank:
                if not config.support_aux_full_code_spectral_unique_tasks:
                    raise ValueError(
                        "the spectral prototype bank requires unique-task means"
                    )
                if world_size != 1:
                    raise ValueError(
                        "the spectral prototype bank currently requires one rank"
                    )
                (
                    full_spectral_codes,
                    full_spectral_identifiers,
                ) = task_prototype_bank_representations(
                    full_spectral_codes,
                    full_spectral_identifiers,
                    train_state.support_aux_task_prototypes,
                    decay=(
                        config.support_aux_full_code_spectral_prototype_decay
                    ),
                )
            full_spectral_loss, full_spectral_diagnostics = (
                spectral_effective_rank_loss(full_spectral_codes)
            )
            auxiliary_loss = auxiliary_loss + (
                config.support_aux_full_code_spectral_weight
                * full_spectral_loss
            )
            full_router_probabilities = torch.softmax(
                full_spectral_codes.to(torch.float32)
                / float(memory_router.temperature),
                dim=-1,
            )
            full_router_spectral_loss, full_router_spectral_diagnostics = (
                spectral_effective_rank_loss(full_router_probabilities)
            )
            auxiliary_loss = auxiliary_loss + (
                config.support_aux_full_router_spectral_weight
                * full_router_spectral_loss
            )
            diagnostics.update(
                {
                    f"full_code_{name}": value
                    for name, value in full_whitening_diagnostics.items()
                }
            )
            diagnostics.update(
                {
                    f"full_router_spectral_{name}": value
                    for name, value in full_router_spectral_diagnostics.items()
                }
            )
            diagnostics["full_code_spectral_unique_tasks"] = torch.as_tensor(
                current_spectral_task_count,
                device=full_codes.device,
                dtype=torch.float32,
            ).detach()
            diagnostics["full_code_spectral_prototype_bank_tasks"] = (
                torch.as_tensor(
                    full_spectral_codes.shape[0],
                    device=full_codes.device,
                    dtype=torch.float32,
                ).detach()
            )
            diagnostics.update(
                {
                    f"full_code_spectral_{name}": value
                    for name, value in full_spectral_diagnostics.items()
                }
            )

        warmup_fraction = support_aux_warmup_fraction(
            train_state.step,
            start_step=config.support_aux_start_step,
            warmup_steps=config.support_aux_warmup_steps,
        )
        auxiliary_weight = config.support_aux_weight * warmup_fraction
        auxiliary_loss_sum = auxiliary_loss * valid_count * auxiliary_weight
        local_batch_size = batch["inputs"].shape[0]
        auxiliary_metrics = {
            "support_aux_loss": auxiliary_loss.detach() * valid_count,
            "support_aux_valid_fraction": valid_count.detach(),
            "support_aux_weight": torch.as_tensor(
                auxiliary_weight * local_batch_size,
                device=batch["inputs"].device,
            ),
        }
        auxiliary_metrics.update(
            {
                f"support_aux_{name}": value * valid_count
                for name, value in diagnostics.items()
            }
        )

    tournament_metrics = attach_routed_tournament_targets(
        config,
        train_state,
        batch,
    )
    (
        self_generated_error_metrics,
        self_generated_error_auxiliary_loss,
    ) = _attach_self_generated_error_controls(
        config,
        train_state,
        batch,
        rank=rank,
    )

    # Forward
    replay_steps = int(getattr(config, "routed_router_replay_steps", 0))
    if replay_steps < 0:
        raise ValueError("routed_router_replay_steps must be nonnegative")
    router_inputs: list[torch.Tensor] = []
    router_hook = None
    replay_router = None
    replay_model_config = None
    if replay_steps > 0 and "routed_router_targets" in batch:
        base_model = _get_base_model(train_state.model)
        core = getattr(base_model, "core", None)
        replay_router = getattr(core, "layer_router", None)
        replay_model_config = getattr(base_model, "config", None)
        if replay_router is None or replay_model_config is None:
            raise ValueError("router replay requires a routed recursive core")

        def capture_router_input(
            _module: nn.Module,
            inputs: tuple[torch.Tensor, ...],
        ) -> None:
            router_inputs.append(inputs[0].detach())

        router_hook = replay_router.register_forward_pre_hook(
            capture_router_input
        )
    rng_state = None
    cuda_rng_state = None
    if temporal_teacher_batch is not None:
        rng_state = torch.get_rng_state()
        if torch.cuda.is_available():
            cuda_rng_state = torch.cuda.get_rng_state()
    try:
        train_state.carry, loss, metrics, model_outputs, _ = train_state.model(
            carry=train_state.carry,
            batch=batch,
            return_keys=["_training_logits"]
            if (
                temporal_teacher_batch is not None
                or x_prediction_alignment_enabled
                or progressive_active
            )
            else [],
        )
    finally:
        if router_hook is not None:
            router_hook.remove()
    metrics.update(tournament_metrics)
    metrics.update(self_generated_error_metrics)

    if progressive_buffer is not None:
        local_batch_size = batch["inputs"].shape[0]
        metrics.update(
            {
                "progressive_unmasking_active": torch.as_tensor(
                    float(progressive_active) * local_batch_size,
                    device=batch["inputs"].device,
                ),
                "progressive_unmasking_configured_fraction": torch.as_tensor(
                    config.progressive_unmasking_fraction * local_batch_size,
                    device=batch["inputs"].device,
                ),
            }
        )
    if progressive_active:
        assert progressive_buffer is not None
        if model_outputs is None or "_training_logits" not in model_outputs:
            raise RuntimeError("progressive unmasking requires training logits")
        transition = progressive_buffer.advance(
            model_outputs["_training_logits"].detach()
        )
        metrics.update(
            {
                "progressive_unmasking_revealed_cells": (
                    transition.revealed.sum()
                ),
                "progressive_unmasking_remaining_mask_fraction": (
                    transition.remaining_mask_fraction.sum()
                ),
                "progressive_unmasking_chain_stage": (
                    progressive_buffer.stage.to(torch.float32).sum()
                ),
                "progressive_unmasking_refreshed_fraction": (
                    progressive_buffer.last_refreshed.to(torch.float32).sum()
                ),
            }
        )

    if self_generated_error_auxiliary_loss is not None:
        loss = loss + self_generated_error_auxiliary_loss

    use_bloop = config.support_aux_bloop_rho > 0
    if config.support_aux_gradient_agreement or use_bloop:
        if world_size != 1:
            raise ValueError("gradient-agreement measurement requires one rank")
        if auxiliary_loss_sum is None:
            raise ValueError("gradient-agreement measurement requires an auxiliary loss")
        measured_parameters = [
            parameter
            for parameter in train_state.model.parameters()
            if parameter.requires_grad
        ]
        if any(parameter.grad is not None for parameter in measured_parameters):
            raise RuntimeError("gradient measurement requires empty parameter gradients")
        primary_gradients = torch.autograd.grad(
            loss / global_batch_size,
            measured_parameters,
            retain_graph=True,
            allow_unused=True,
        )
        auxiliary_gradients = torch.autograd.grad(
            auxiliary_loss_sum / global_batch_size,
            measured_parameters,
            retain_graph=True,
            allow_unused=True,
        )
        agreement = gradient_agreement_statistics(
            primary_gradients, auxiliary_gradients
        )
        metrics.update(
            {
                f"support_aux_gradient_{name}": value * local_batch_size
                for name, value in agreement.items()
            }
        )

        if use_bloop:
            rho = float(config.support_aux_bloop_rho)
            if not 0 < rho <= 1:
                raise ValueError("support_aux_bloop_rho must be in (0, 1]")
            if train_state.support_aux_primary_gradient_ema:
                projection_direction = train_state.support_aux_primary_gradient_ema
            else:
                projection_direction = [
                    torch.zeros_like(gradient) if gradient is not None else None
                    for gradient in primary_gradients
                ]
            projected_auxiliary = orthogonal_project_gradient(
                auxiliary_gradients, projection_direction
            )
            projected_agreement = gradient_agreement_statistics(
                projected_auxiliary, primary_gradients
            )
            metrics.update(
                {
                    f"support_aux_bloop_projected_{name}": (
                        value * local_batch_size
                    )
                    for name, value in projected_agreement.items()
                }
            )
            for parameter, primary_gradient, auxiliary_gradient in zip(
                measured_parameters, primary_gradients, projected_auxiliary
            ):
                if primary_gradient is None and auxiliary_gradient is None:
                    continue
                parameter.grad = (
                    (primary_gradient if primary_gradient is not None else 0)
                    + (auxiliary_gradient if auxiliary_gradient is not None else 0)
                ).detach()
            if train_state.support_aux_primary_gradient_ema:
                train_state.support_aux_primary_gradient_ema = [
                    (
                        (1 - rho) * previous + rho * current.detach()
                        if previous is not None and current is not None
                        else current.detach().clone() if current is not None else previous
                    )
                    for previous, current in zip(
                        train_state.support_aux_primary_gradient_ema,
                        primary_gradients,
                    )
                ]
            else:
                train_state.support_aux_primary_gradient_ema = [
                    gradient.detach().mul(rho).clone()
                    if gradient is not None
                    else None
                    for gradient in primary_gradients
                ]

    if auxiliary_loss_sum is not None:
        loss = loss + auxiliary_loss_sum
        metrics.update(auxiliary_metrics)

    if x_prediction_alignment_enabled:
        if model_outputs is None or "_training_logits" not in model_outputs:
            raise RuntimeError("x-prediction alignment requires training logits")
        base_model = _get_base_model(train_state.model)
        core = getattr(base_model, "core", None)
        if core is None or not hasattr(core, "embed_tokens_labels"):
            raise ValueError("x-prediction alignment requires DRM label embeddings")
        alignment_loss, alignment_metrics = x_prediction_alignment_loss(
            model_outputs["_training_logits"],
            batch["labels"],
            core.embed_tokens_labels.embedding_weight,
            ignore_label_id=IGNORE_LABEL_ID,
            excluded_token_ids=(0, int(core.config.mask_token_id)),
        )
        active_rows = (batch["labels"] != IGNORE_LABEL_ID).any(dim=1).sum()
        loss = loss + (
            config.x_prediction_alignment_weight
            * alignment_loss
            * active_rows
        )
        local_batch_size = batch["inputs"].shape[0]
        metrics.update(
            {
                "x_prediction_alignment_mse": (
                    alignment_metrics["x_prediction_alignment_mse"]
                    * active_rows
                ),
                "x_prediction_alignment_valid_fraction": (
                    alignment_metrics["x_prediction_alignment_valid_fraction"]
                    * local_batch_size
                ),
                "x_prediction_alignment_weight": torch.as_tensor(
                    config.x_prediction_alignment_weight * local_batch_size,
                    device=batch["inputs"].device,
                ),
            }
        )

    if temporal_teacher_batch is not None and temporal_states is not None:
        teacher_devices = (
            [torch.cuda.current_device()] if torch.cuda.is_available() else []
        )
        with torch.random.fork_rng(devices=teacher_devices):
            assert rng_state is not None
            torch.set_rng_state(rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state)
            with torch.no_grad(), torch.device(batch["inputs"].device):
                teacher_carry = train_state.model.initial_carry(  # type: ignore
                    temporal_teacher_batch
                )
                _, _, _, teacher_outputs, _ = train_state.model(
                    carry=teacher_carry,
                    batch=temporal_teacher_batch,
                    return_keys=["logits"],
                )
        student_logits = model_outputs["_training_logits"]
        teacher_logits = teacher_outputs["logits"]
        valid_token_mask = torch.ones(
            student_logits.shape[-1],
            device=student_logits.device,
            dtype=torch.bool,
        )
        valid_token_mask[0] = False
        mask_token_id = int(_get_base_model(train_state.model).core.config.mask_token_id)
        valid_token_mask[mask_token_id] = False
        temporal_loss, temporal_metrics = categorical_temporal_consistency_loss(
            student_logits,
            teacher_logits,
            temporal_states["noisier_mask"],
            temporal_states["cleaner_mask"],
            temporal_states["valid_cell_mask"],
            valid_token_mask,
            temperature=config.temporal_consistency_temperature,
        )
        active_rows = (
            temporal_states["cleaner_mask"]
            & temporal_states["valid_cell_mask"]
        ).any(dim=1).sum()
        loss = loss + (
            config.temporal_consistency_weight * temporal_loss * active_rows
        )
        local_batch_size = batch["inputs"].shape[0]
        metrics.update(
            {
                "temporal_consistency_kl": (
                    temporal_metrics["temporal_consistency_kl"] * active_rows
                ),
                "temporal_consistency_active_cell_fraction": (
                    temporal_metrics[
                        "temporal_consistency_active_cell_fraction"
                    ]
                    * local_batch_size
                ),
                "temporal_consistency_active_row_fraction": (
                    temporal_metrics[
                        "temporal_consistency_active_row_fraction"
                    ]
                    * local_batch_size
                ),
                "temporal_consistency_teacher_entropy": (
                    temporal_metrics["temporal_consistency_teacher_entropy"]
                    * active_rows
                ),
                "temporal_consistency_weight": torch.as_tensor(
                    config.temporal_consistency_weight * local_batch_size,
                    device=batch["inputs"].device,
                ),
            }
        )

    if not use_bloop:
        ((1 / global_batch_size) * loss).backward()

    # Allreduce
    if world_size > 1:
        for param in train_state.model.parameters():
            if param.grad is not None:
                dist.all_reduce(param.grad)

    # Apply optimizer
    lr_this_step = None
    for optim, base_lr in zip(train_state.optimizers, train_state.optimizer_lrs):
        lr_this_step = compute_lr(base_lr, config, train_state)

        for param_group in optim.param_groups:
            param_group['lr'] = (
                lr_this_step * float(param_group.get("_drm_lr_scale", 1.0))
            )
        optim.step()
        optim.zero_grad()

    if replay_router is not None and replay_model_config is not None:
        if not router_inputs:
            raise RuntimeError("router replay did not capture router inputs")
        stacked_router_inputs = torch.stack(router_inputs, dim=1)
        target_shape = batch["routed_router_targets"].shape
        if stacked_router_inputs.shape[:2] != target_shape[:2]:
            raise RuntimeError(
                "captured router replay inputs do not match tournament targets"
            )
        metrics.update(
            replay_routed_router_head(
                layer_router=replay_router,
                router_inputs=stacked_router_inputs,
                batch=batch,
                model_config=replay_model_config,
                optimizers=train_state.optimizers,
                global_batch_size=global_batch_size,
                replay_steps=replay_steps,
            )
        )

    # Reduce metrics
    if len(metrics):
        assert not any(v.requires_grad for v in metrics.values())

        metric_keys = list(sorted(metrics.keys()))  # Sort keys to guarantee all processes use the same order.
        # Reduce and reconstruct
        metric_values = torch.stack([metrics[k] for k in metric_keys])
        if world_size > 1:
            dist.reduce(metric_values, dst=0)

        if rank == 0:
            metric_values = metric_values.cpu().numpy()
            reduced_metrics = {k: metric_values[i] for i, k in enumerate(metric_keys)}

            # Postprocess
            count = max(reduced_metrics["count"], 1)  # Avoid NaNs
            reduced_metrics = {f"train/{k}": v / (global_batch_size if k.endswith("loss") else count) for k, v in reduced_metrics.items()}

            reduced_metrics["train/lr"] = lr_this_step
            base_model = _get_base_model(train_state.model)
            core = getattr(base_model, "core", None)
            router_load_bias = getattr(core, "router_load_bias", None)
            if router_load_bias is not None and router_load_bias.numel() > 0:
                load_bias = router_load_bias.detach().to(
                    device="cpu", dtype=torch.float32
                )
                reduced_metrics["train/router_load_bias_span"] = float(
                    load_bias.max() - load_bias.min()
                )
                for route_index, value in enumerate(load_bias.tolist()):
                    reduced_metrics[
                        f"train/router_load_bias_{route_index}"
                    ] = value
            router_training_calls = getattr(core, "router_training_calls", None)
            if router_training_calls is not None:
                reduced_metrics["train/router_training_calls"] = int(
                    router_training_calls.detach().cpu().item()
                )
            return reduced_metrics

def _apply_eval_support_mode(
    batch: Dict[str, torch.Tensor],
    mode: str,
) -> None:
    """Apply a deterministic, evaluation-only support-context ablation."""
    if mode == "normal":
        return
    if mode not in {"none", "shuffle"}:
        raise ValueError(
            "eval_support_mode must be one of: normal, none, shuffle"
        )
    required = {"support_inputs", "support_labels", "support_mask"}
    missing = required.difference(batch)
    if missing:
        raise KeyError(
            "eval support ablation requires batch fields: "
            + ", ".join(sorted(missing))
        )
    if mode == "none":
        batch["support_mask"].zero_()
        return

    valid_rows = torch.where(batch["support_mask"].any(dim=1))[0]
    if valid_rows.numel() < 2:
        return
    source_rows = valid_rows.roll(1)
    for key in sorted(required):
        shuffled = batch[key].index_select(0, source_rows).clone()
        batch[key].index_copy_(0, valid_rows, shuffled)


def _update_drm_logit_evidence(
    logits: torch.Tensor,
    evidence_sum: torch.Tensor | None,
    evidence_mass: float,
    *,
    decay: float,
    weight: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Accumulate normalized log-probability evidence across DRM steps.

    Averaging log probabilities is a product-of-experts consensus: a color
    must remain plausible across denoising steps instead of winning only the
    final overwrite. Centering the evidence over vocabulary makes the
    correction invariant to the log-softmax normalizer.
    """
    if logits.ndim < 2:
        raise ValueError("DRM evidence logits must include a vocabulary axis")
    if not 0 <= decay <= 1:
        raise ValueError("DRM evidence decay must be between zero and one")
    if weight < 0:
        raise ValueError("DRM evidence weight must be nonnegative")
    log_probabilities = torch.log_softmax(logits.to(torch.float32), dim=-1)
    if evidence_sum is None:
        updated_sum = log_probabilities
        updated_mass = 1.0
    else:
        if evidence_sum.shape != logits.shape:
            raise ValueError("DRM evidence shape does not match current logits")
        updated_sum = decay * evidence_sum + log_probabilities
        updated_mass = decay * evidence_mass + 1.0
    mean_evidence = updated_sum / max(updated_mass, 1e-8)
    centered_evidence = mean_evidence - mean_evidence.mean(
        dim=-1,
        keepdim=True,
    )
    combined = logits.to(torch.float32) + weight * centered_evidence
    return combined.to(logits.dtype), updated_sum, updated_mass


def _select_drm_refinement_mask(
    draft_tokens: torch.Tensor,
    draft_logits: torch.Tensor,
    *,
    mask_token_id: int,
    fraction: float,
    mode: str,
    sampling_temperature: float = 0.1,
    quality_scores: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select a label-free subset of a completed draft to make editable.

    The complete 30x30 prediction canvas is eligible, including token zero.
    That remains label-free and is essential: freezing predicted padding would
    make an undersized draft shape impossible to repair. ``random`` exposes
    every cell symmetrically; ``confidence`` exposes the least confident cells.
    ``stochastic_confidence`` is a single-correction-pass adaptation of NAVIRA:
    it samples without replacement with probability proportional to
    ``exp(-confidence / temperature)``.  The second refinement forward then
    regenerates from the cleaned, remasked context rather than the logits that
    selected those positions.
    """
    if draft_tokens.ndim != 2:
        raise ValueError("draft tokens must have shape [batch, sequence]")
    if draft_logits.shape[:2] != draft_tokens.shape:
        raise ValueError("draft logits must match draft token batch and sequence")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("refinement mask fraction must be in (0, 1]")
    normalized_mode = mode.strip().lower()
    allowed_modes = {
        "random",
        "confidence",
        "stochastic_confidence",
        "prism_quality",
        "stochastic_prism_quality",
    }
    if normalized_mode not in allowed_modes:
        raise ValueError(
            f"refinement mask mode must be one of {sorted(allowed_modes)}"
        )
    if not math.isfinite(sampling_temperature) or sampling_temperature <= 0:
        raise ValueError("refinement sampling temperature must be finite and positive")

    eligible = draft_tokens != mask_token_id
    selected = torch.zeros_like(eligible)
    confidence = None
    if normalized_mode in {"confidence", "stochastic_confidence"}:
        clean_logits = draft_logits.to(torch.float32).clone()
        clean_logits[..., mask_token_id] = -torch.inf
        confidence = torch.softmax(clean_logits, dim=-1).amax(dim=-1)
    learned_quality = normalized_mode in {
        "prism_quality",
        "stochastic_prism_quality",
    }
    if learned_quality:
        if quality_scores is None or quality_scores.shape != draft_tokens.shape:
            raise ValueError(
                "PRISM refinement requires quality scores matching draft tokens"
            )
        if not bool(torch.isfinite(quality_scores).all()):
            raise ValueError("PRISM refinement quality scores must be finite")
        quality_scores = torch.sigmoid(quality_scores.to(torch.float32))

    for row in range(draft_tokens.shape[0]):
        positions = torch.where(eligible[row])[0]
        if positions.numel() == 0:
            continue
        count = max(1, math.ceil(float(fraction) * positions.numel()))
        count = min(count, positions.numel())
        if normalized_mode == "random":
            chosen = positions[
                torch.randperm(positions.numel(), device=positions.device)[:count]
            ]
        elif normalized_mode in {"confidence", "prism_quality"}:
            selection_quality = quality_scores if learned_quality else confidence
            assert selection_quality is not None
            chosen = positions[
                torch.topk(
                    selection_quality[row, positions],
                    k=count,
                    largest=False,
                    sorted=False,
                ).indices
            ]
        else:
            selection_quality = quality_scores if learned_quality else confidence
            assert selection_quality is not None
            selection_logits = (
                -selection_quality[row, positions] / float(sampling_temperature)
            )
            probabilities = torch.softmax(selection_logits, dim=0)
            chosen = positions[
                torch.multinomial(probabilities, count, replacement=False)
            ]
        selected[row, chosen] = True
    return selected


def _external_refinement_draft_from_labels(labels: torch.Tensor) -> torch.Tensor:
    """Convert candidate-dataset labels back into embeddable draft tokens."""
    draft = labels.clone()
    draft[draft == IGNORE_LABEL_ID] = 0
    return draft


def _scale_drm_refinement_timesteps(
    timesteps: Sequence[int],
    *,
    fraction: float,
    num_train_timesteps: int,
) -> List[int]:
    """Start refinement at the draft's partial-noise level, not full noise."""
    if not timesteps:
        raise ValueError("refinement requires at least one DRM timestep")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("refinement mask fraction must be in (0, 1]")
    if num_train_timesteps <= 0:
        raise ValueError("number of training timesteps must be positive")
    return [
        max(1, min(num_train_timesteps, round(int(step) * float(fraction))))
        for step in timesteps
    ]


@torch.no_grad()
def _recompute_drm_readout_metrics(
    metrics: Dict[str, torch.Tensor],
    predictions: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    *,
    loss_fn,
    eos_loss_weight: float,
    pad_loss_weight: float,
) -> tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Make final DRM metrics agree with an evidence-modified readout."""

    if "logits" not in predictions:
        raise KeyError("DRM readout metrics require logits")
    if "labels" not in batch:
        raise KeyError("DRM readout metrics require labels")
    logits = predictions["logits"]
    labels = batch["labels"]
    if logits.shape[:-1] != labels.shape:
        raise ValueError("DRM readout logits and labels have incompatible shapes")

    updated_predictions = dict(predictions)
    decoded = logits.argmax(dim=-1)
    updated_predictions["preds"] = decoded
    valid = labels != IGNORE_LABEL_ID
    loss_counts = valid.sum(dim=-1)
    loss_divisor = loss_counts.clamp_min(1)
    valid_examples = loss_counts > 0
    is_correct = valid & (decoded == labels)
    sequence_correct = is_correct.sum(dim=-1) == loss_counts
    shape_correct = arc_grid_shape_match(decoded, labels)

    per_example_lm_loss, _ = weighted_token_loss(
        loss_fn,
        logits,
        labels,
        valid,
        eos_loss_weight=eos_loss_weight,
    )
    if "per_example_lm_loss" in updated_predictions:
        updated_predictions["pre_evidence_per_example_lm_loss"] = (
            updated_predictions["per_example_lm_loss"]
        )
    updated_predictions["per_example_lm_loss"] = per_example_lm_loss

    updated_metrics = dict(metrics)
    prediction_metric_names = (
        "accuracy",
        "exact_accuracy",
        "shape_accuracy",
        "lm_loss",
        "pad_lm_loss",
        "q_halt_accuracy",
    )
    for name in prediction_metric_names:
        if name in metrics:
            updated_metrics[f"pre_evidence_{name}"] = metrics[name]
    updated_metrics.update(
        {
            "count": valid_examples.sum(),
            "accuracy": torch.where(
                valid_examples,
                is_correct.to(torch.float32).sum(dim=-1) / loss_divisor,
                0,
            ).sum(),
            "exact_accuracy": (valid_examples & sequence_correct).sum(),
            "shape_accuracy": (valid_examples & shape_correct).sum(),
            "lm_loss": per_example_lm_loss.sum().detach(),
        }
    )
    if "pad_lm_loss" in updated_metrics:
        per_example_pad_loss = padding_reconstruction_loss(
            loss_fn,
            logits,
            batch.get("label_padding_mask"),
        )
        updated_metrics["pad_lm_loss"] = (
            per_example_pad_loss.sum() * pad_loss_weight
        ).detach()
    if (
        "q_halt_accuracy" in updated_metrics
        and "q_halt_logits" in updated_predictions
    ):
        updated_metrics["q_halt_accuracy"] = (
            valid_examples
            & (
                (updated_predictions["q_halt_logits"] >= 0)
                == sequence_correct
            )
        ).sum()
    for name in prediction_metric_names:
        if name in updated_metrics:
            updated_metrics[f"evidence_{name}"] = updated_metrics[name]
    return updated_metrics, updated_predictions


def _replace_drm_discrete_readout_metrics(
    metrics: Dict[str, torch.Tensor],
    predictions: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    discrete_predictions: torch.Tensor,
) -> tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Make prediction metrics describe a stateful decoder's deployed grid.

    Stateful reverse policies can retain tokens emitted by earlier model calls,
    so the final call's argmax need not equal the actual boundary grid. Dense
    logit losses remain useful model diagnostics and are intentionally left
    unchanged; discrete cell, exact, shape, and halt-accuracy metrics are
    recomputed against the grid delivered to evaluators.
    """
    labels = batch["labels"]
    if discrete_predictions.shape != labels.shape:
        raise ValueError("deployed DRM grid and labels have incompatible shapes")

    updated_predictions = dict(predictions)
    updated_predictions["preds"] = discrete_predictions
    valid = labels != IGNORE_LABEL_ID
    loss_counts = valid.sum(dim=-1)
    loss_divisor = loss_counts.clamp_min(1)
    valid_examples = loss_counts > 0
    is_correct = valid & (discrete_predictions == labels)
    sequence_correct = is_correct.sum(dim=-1) == loss_counts
    shape_correct = arc_grid_shape_match(discrete_predictions, labels)

    updated_metrics = dict(metrics)
    for name in ("accuracy", "exact_accuracy", "shape_accuracy", "q_halt_accuracy"):
        if name in updated_metrics:
            updated_metrics[f"pre_boundary_{name}"] = updated_metrics[name]
    updated_metrics["count"] = valid_examples.sum()
    updated_metrics["accuracy"] = torch.where(
        valid_examples,
        is_correct.to(torch.float32).sum(dim=-1) / loss_divisor,
        0,
    ).sum()
    updated_metrics["exact_accuracy"] = (valid_examples & sequence_correct).sum()
    updated_metrics["shape_accuracy"] = (valid_examples & shape_correct).sum()
    if "q_halt_accuracy" in updated_metrics and "q_halt_logits" in predictions:
        updated_metrics["q_halt_accuracy"] = (
            valid_examples
            & ((predictions["q_halt_logits"] >= 0) == sequence_correct)
        ).sum()
    return updated_metrics, updated_predictions


def _update_drm_eval_carry_compat(
    updater: Any,
    kwargs: Dict[str, Any],
    current_grid_tokens: torch.Tensor,
) -> tuple[Any, torch.Tensor]:
    """Call checkpoint-era or current DRM boundary-update APIs safely."""
    parameters = inspect.signature(updater).parameters
    supported_kwargs = {
        key: value for key, value in kwargs.items() if key in parameters
    }
    updated = updater(**supported_kwargs)
    if "return_grid_tokens" not in parameters:
        return updated, current_grid_tokens
    if not isinstance(updated, tuple) or len(updated) != 2:
        raise TypeError(
            "DRM update advertising return_grid_tokens must return "
            "(carry, grid_tokens)"
        )
    return updated


def _build_eval_weight_noise_schedule(
    config: PretrainConfig,
    *,
    use_drm_eval: bool,
    total_calls: int,
    default_seed: int,
) -> Optional[CleanTailWeightNoiseSchedule]:
    relative_std = float(config.eval_drm_recurrent_weight_noise_relative_std)
    hold_calls = int(config.eval_drm_recurrent_weight_noise_hold_calls)
    anneal_calls = int(config.eval_drm_recurrent_weight_noise_anneal_calls)
    scope = str(config.eval_drm_recurrent_weight_noise_scope)
    configured_seed = config.eval_drm_recurrent_weight_noise_seed

    if not math.isfinite(relative_std) or relative_std < 0:
        raise ValueError(
            "eval_drm_recurrent_weight_noise_relative_std must be finite and nonnegative"
        )
    if relative_std == 0:
        if hold_calls != 0 or anneal_calls != 0 or configured_seed is not None:
            raise ValueError(
                "disabled inference weight noise cannot specify schedule calls or a seed"
            )
        if scope != "all":
            raise ValueError("disabled inference weight noise must retain scope='all'")
        return None
    if not use_drm_eval:
        raise ValueError("inference weight-noise scheduling requires DRM evaluation")
    if hold_calls + anneal_calls == 0:
        raise ValueError(
            "positive inference weight noise requires hold_calls or anneal_calls"
        )
    seed = default_seed if configured_seed is None else int(configured_seed)
    return CleanTailWeightNoiseSchedule(
        relative_std=relative_std,
        seed=seed,
        hold_calls=hold_calls,
        anneal_calls=anneal_calls,
        total_calls=total_calls,
        scope=scope,
    )


def evaluate(
    config: PretrainConfig,
    train_state: TrainState,
    eval_loader: torch.utils.data.DataLoader,
    eval_metadata: PuzzleDatasetMetadata,
    evaluators: List[Any],
    rank: int,
    world_size: int,
    cpu_group: Optional[dist.ProcessGroup],
    query_labels_available: bool = True,
):
    if not isinstance(query_labels_available, bool):
        raise TypeError("query_labels_available must be boolean")
    if not query_labels_available and "labels" in config.eval_save_outputs:
        raise ValueError(
            "challenge-only evaluation cannot persist placeholder query labels"
        )
    reduced_metrics = None
    trajectory_mode = _normalize_eval_trajectory_mode(config.eval_trajectory_mode)
    supports_curated_trajectories = any(hasattr(evaluator, "update_trajectory_batch") for evaluator in evaluators)
    evaluator_requires_trajectories = any(
        bool(getattr(evaluator, "requires_trajectories", False))
        for evaluator in evaluators
    )
    save_all_trajectories = trajectory_mode == "all"
    collect_trajectories = (
        save_all_trajectories
        or evaluator_requires_trajectories
        or (
            trajectory_mode in {"selected", "debug"}
            and supports_curated_trajectories
        )
    )
    if rank == 0 and save_all_trajectories:
        print("[warning] eval_trajectory_mode=all can use significant disk space.")
    if rank == 0 and trajectory_mode in {"selected", "debug"}:
        if not supports_curated_trajectories:
            print(
                f"[warning] eval_trajectory_mode={trajectory_mode} requires an evaluator "
                "that supports trajectory curation; no curated trajectory file may be written."
            )
    base_model = _get_base_model(train_state.model)
    use_drm_eval = hasattr(base_model, "uses_drm_inference") and base_model.uses_drm_inference()
    drm_timesteps = base_model.get_drm_inference_timesteps() if use_drm_eval else []
    drm_update_supports_boundary_state = bool(
        use_drm_eval
        and "return_grid_tokens"
        in inspect.signature(base_model.update_drm_eval_carry).parameters
    )
    _eval_vocab_size, drm_mask_token_id = _resolve_model_vocab_and_mask_token_id(
        config,
        eval_metadata,
        rank=rank,
    )
    if use_drm_eval and len(drm_timesteps) == 0:
        raise ValueError("DRM inference is enabled but produced zero timesteps.")
    if not 0 <= config.eval_drm_evidence_decay <= 1:
        raise ValueError("eval_drm_evidence_decay must be between zero and one")
    if config.eval_drm_evidence_weight < 0:
        raise ValueError("eval_drm_evidence_weight must be nonnegative")
    if config.eval_drm_evidence_last_steps < 0:
        raise ValueError("eval_drm_evidence_last_steps must be nonnegative")
    if (
        config.eval_drm_evidence_weight > 0
        and config.eval_drm_evidence_last_steps == 0
    ):
        raise ValueError(
            "positive DRM evidence weight requires "
            "eval_drm_evidence_last_steps > 0"
        )
    if config.eval_drm_evidence_feedback and (
        config.eval_drm_evidence_weight == 0
        or config.eval_drm_evidence_last_steps == 0
    ):
        raise ValueError(
            "DRM evidence feedback requires an enabled evidence accumulator"
        )
    evidence_enabled = (
        use_drm_eval
        and config.eval_drm_evidence_weight > 0
        and config.eval_drm_evidence_last_steps > 0
    )
    if not 0 <= config.eval_drm_self_conditioning_weight <= 1:
        raise ValueError(
            "eval_drm_self_conditioning_weight must be between zero and one"
        )
    if config.eval_drm_self_conditioning_temperature <= 0:
        raise ValueError(
            "eval_drm_self_conditioning_temperature must be positive"
        )
    if not 0 < config.eval_drm_xflow_minimum_step_fraction <= 1:
        raise ValueError(
            "eval_drm_xflow_minimum_step_fraction must be in (0, 1]"
        )
    if (
        not math.isfinite(config.eval_drm_xflow_reedit_margin)
        or config.eval_drm_xflow_reedit_margin < 0
    ):
        raise ValueError(
            "eval_drm_xflow_reedit_margin must be finite and nonnegative"
        )
    if config.eval_drm_xflow_interpolation not in {"linear", "spherical"}:
        raise ValueError(
            "eval_drm_xflow_interpolation must be linear or spherical"
        )
    if config.eval_drm_xflow:
        if config.eval_drm_self_conditioning_weight > 0:
            raise ValueError("x-flow and historical self-conditioning are exclusive")
        if evidence_enabled:
            raise ValueError("x-flow must first be screened without evidence feedback")
        if any(
            (
                getattr(base_model.config, "diffusion_inference_entropy_budget", False),
                getattr(base_model.config, "diffusion_inference_bacd", False),
                getattr(base_model.config, "diffusion_inference_tau_budget", False),
                getattr(base_model.config, "diffusion_inference_confidence_masking", False),
                getattr(
                    base_model.config,
                    "diffusion_inference_running_confidence_remasking",
                    False,
                ),
                getattr(base_model.config, "diffusion_inference_spatial_frontier", False),
                getattr(
                    base_model.config,
                    "diffusion_inference_stability_weighted_decoding",
                    False,
                ),
                getattr(base_model.config, "diffusion_inference_iddm", False),
            )
        ):
            raise ValueError("x-flow must be isolated from other remasking policies")
    if config.eval_drm_refinement_passes not in {0, 1}:
        raise ValueError("eval_drm_refinement_passes currently supports only 0 or 1")
    if not 0.0 < config.eval_drm_refinement_initial_mask_fraction <= 1.0:
        raise ValueError(
            "eval_drm_refinement_initial_mask_fraction must be in (0, 1]"
        )
    refinement_mode = config.eval_drm_refinement_mask_mode.strip().lower()
    allowed_refinement_modes = {
        "random",
        "confidence",
        "stochastic_confidence",
        "prism_quality",
        "stochastic_prism_quality",
    }
    if refinement_mode not in allowed_refinement_modes:
        raise ValueError(
            "eval_drm_refinement_mask_mode must be one of "
            f"{sorted(allowed_refinement_modes)}"
        )
    if (
        not math.isfinite(config.eval_drm_refinement_sampling_temperature)
        or config.eval_drm_refinement_sampling_temperature <= 0
    ):
        raise ValueError(
            "eval_drm_refinement_sampling_temperature must be finite and positive"
        )
    refinement_enabled = config.eval_drm_refinement_passes == 1
    if config.eval_drm_refinement_external_draft_from_labels:
        if not refinement_enabled:
            raise ValueError(
                "external DRM drafts require eval_drm_refinement_passes=1"
            )
        if not query_labels_available:
            raise ValueError(
                "external DRM drafts require an explicitly labeled candidate dataset"
            )
    scheduled_noise_total_calls = (
        len(drm_timesteps) * (1 + int(config.eval_drm_refinement_passes))
        + int(config.eval_drm_refinement_score_pass)
        if use_drm_eval
        else 0
    )
    scheduled_noise_default_seed = int(
        config.eval_seed
        if config.eval_seed is not None
        else config.seed + train_state.step
    )
    inference_weight_noise_schedule = _build_eval_weight_noise_schedule(
        config,
        use_drm_eval=use_drm_eval,
        total_calls=scheduled_noise_total_calls,
        default_seed=scheduled_noise_default_seed,
    )
    # Older checkpoints predate the optional IDDM inference flag.  Treat its
    # absence as the historical behavior (disabled) so evaluation remains
    # backward compatible without weakening any enabled-IDDM checks.
    iddm_enabled = bool(
        getattr(base_model.config, "diffusion_inference_iddm", False)
    )
    if iddm_enabled and (
        evidence_enabled
        or config.eval_drm_self_conditioning_weight > 0
        or config.eval_drm_xflow
        or refinement_enabled
    ):
        raise ValueError(
            "IDDM must first be screened without evidence, self-conditioning, "
            "x-flow, or draft/refine"
        )
    rcr_enabled = bool(
        getattr(
            base_model.config,
            "diffusion_inference_running_confidence_remasking",
            False,
        )
    )
    if rcr_enabled and (
        evidence_enabled
        or config.eval_drm_self_conditioning_weight > 0
        or config.eval_drm_xflow
        or refinement_enabled
    ):
        raise ValueError(
            "running-confidence remasking must first be screened without evidence, "
            "self-conditioning, x-flow, or draft/refine"
        )
    spatial_frontier_enabled = bool(
        getattr(base_model.config, "diffusion_inference_spatial_frontier", False)
    )
    if spatial_frontier_enabled and (
        evidence_enabled
        or config.eval_drm_self_conditioning_weight > 0
        or config.eval_drm_xflow
        or refinement_enabled
    ):
        raise ValueError(
            "spatial-frontier decoding must first be screened without evidence, "
            "self-conditioning, x-flow, or draft/refine"
        )
    swd_enabled = bool(
        getattr(
            base_model.config,
            "diffusion_inference_stability_weighted_decoding",
            False,
        )
    )
    if swd_enabled and (
        evidence_enabled
        or config.eval_drm_self_conditioning_weight > 0
        or config.eval_drm_xflow
        or refinement_enabled
    ):
        raise ValueError(
            "SWD must first be screened without evidence, self-conditioning, "
            "x-flow, or draft/refine"
        )
    stateful_boundary_readout = rcr_enabled or swd_enabled
    if use_drm_eval and not drm_update_supports_boundary_state and (
        config.eval_drm_self_conditioning_weight > 0
        or config.eval_drm_xflow
        or stateful_boundary_readout
        or spatial_frontier_enabled
        or iddm_enabled
        or refinement_enabled
    ):
        raise ValueError(
            "checkpoint-era DRM boundary update supports only historical "
            "random/confidence remasking"
        )
    if config.eval_drm_refinement_score_pass and not refinement_enabled:
        raise ValueError(
            "a refinement score pass requires eval_drm_refinement_passes=1"
        )
    if refinement_mode in {"prism_quality", "stochastic_prism_quality"} and not (
        refinement_enabled and config.eval_drm_refinement_score_pass
    ):
        raise ValueError(
            "PRISM quality refinement requires an explicit completed-draft score pass"
        )
    if refinement_enabled and not use_drm_eval:
        raise ValueError("draft/refine inference requires DRM evaluation")
    if refinement_enabled and evidence_enabled:
        raise ValueError(
            "draft/refine must first be screened without cross-step evidence"
        )
    requires_basic_structure = any(
        "basic_structure_predictions" in evaluator.required_outputs
        for evaluator in evaluators
    )
    structure_critic_predictors: List[nn.Module] = []
    if config.structure_critic_checkpoints:
        if not requires_basic_structure:
            raise ValueError(
                "structure_critic_checkpoints were provided but no evaluator "
                "requested basic_structure_predictions"
            )
        structure_critic_predictors = load_structure_critic_predictors(
            base_model,
            config.structure_critic_checkpoints,
        )

    # DRM inference uses random masking/noise during the timestep loop.
    # Scope and seed RNG here so checkpoint-loaded eval is reproducible for a given step.
    fork_devices = [torch.cuda.current_device()] if (use_drm_eval and torch.cuda.is_available()) else []
    with torch.random.fork_rng(devices=fork_devices, enabled=use_drm_eval):
        if use_drm_eval:
            eval_seed_base = config.eval_seed if config.eval_seed is not None else config.seed + train_state.step
            eval_seed = int(eval_seed_base + rank * 100003)
            torch.manual_seed(eval_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(eval_seed)

        with torch.inference_mode():
            return_keys = set(config.eval_save_outputs)
            if use_drm_eval:
                # DRM eval updates carry from the decoded grid each timestep;
                # keep both tensors even when custom evaluators are disabled
                # for an inference-capacity benchmark.
                return_keys.update({"logits", "preds"})
                if refinement_mode in {
                    "prism_quality",
                    "stochastic_prism_quality",
                }:
                    return_keys.add("prism_quality_logits")
            if collect_trajectories:
                return_keys.update({"preds", "q_halt_logits"})
            for evaluator in evaluators:
                if hasattr(evaluator, "set_trajectory_spool_dir"):
                    spool_dir = None
                    # In curated modes we do not know the voted winner until ARC aggregation
                    # finishes, so stream compact per-candidate trajectory representatives to
                    # disk and load only the chosen examples at the end.
                    if collect_trajectories and trajectory_mode in {"selected", "debug"} and config.checkpoint_path is not None:
                        spool_dir = _get_step_trajectory_spool_dir(config, train_state.step)
                    evaluator.set_trajectory_spool_dir(spool_dir, rank)
                evaluator.begin_eval()
                return_keys.update(evaluator.required_outputs)

            # Run evaluation
            set_ids = {k: idx for idx, k in enumerate(eval_metadata.sets)}

            save_preds = {}
            saved_trajectories: List[Dict[str, Any]] = []

            metric_keys = []
            metric_values = None

            carry = None
            processed_batches = 0
            processed_examples = 0
            planned_examples = round(
                eval_metadata.total_puzzles * eval_metadata.mean_puzzle_examples
            )
            planned_batches = math.ceil(planned_examples / config.global_batch_size)
            if config.max_eval_batches is not None:
                planned_batches = min(planned_batches, config.max_eval_batches)
                planned_examples = min(
                    planned_examples,
                    planned_batches * config.global_batch_size,
                )
            if rank == 0:
                print(
                    "[eval] plan "
                    f"batches={planned_batches} views={planned_examples} "
                    f"batch_size={config.global_batch_size}",
                    flush=True,
                )

            for set_name, batch, global_batch_size in eval_loader:
                if (
                    config.max_eval_batches is not None
                    and processed_batches >= config.max_eval_batches
                ):
                    break
                processed_batches += 1
                if rank == 0:
                    print(
                        "[eval] "
                        f"processing test batch {processed_batches} | "
                        f"set={set_name} | effective_global_batch={global_batch_size}"
                    )

                # To device
                batch = {k: v.cuda() for k, v in batch.items()}
                _apply_eval_support_mode(batch, config.eval_support_mode)
                with torch.device("cuda"):
                    carry = train_state.model.initial_carry(batch)  # type: ignore
                basic_structure_predictions = None
                if requires_basic_structure:
                    if not hasattr(base_model, "predict_basic_structure"):
                        raise RuntimeError(
                            "the evaluator requested basic-structure predictions, "
                            "but the model does not expose a structure critic"
                        )
                    if structure_critic_predictors:
                        basic_structure_predictions = [
                            base_model.predict_basic_structure(
                                batch,
                                carry.task_prefix,
                                predictor=predictor,
                            )
                            for predictor in structure_critic_predictors
                        ]
                    else:
                        basic_structure_predictions = base_model.predict_basic_structure(
                            batch,
                            carry.task_prefix,
                        )

                # Forward
                inference_steps = 0
                all_finish = False
                trajectory_items: Optional[List[Dict[str, Any]]] = None
                should_collect_trajectories = collect_trajectories
                if should_collect_trajectories:
                    trajectory_items = _init_eval_trajectory_items(batch)

                if use_drm_eval:
                    scheduled_noise_call_index = 0

                    def drm_model_call(current_carry: Any):
                        nonlocal scheduled_noise_call_index
                        result = scheduled_inference_model_call(
                            train_state.model,
                            carry=current_carry,
                            batch=batch,
                            return_keys=return_keys,
                            schedule=inference_weight_noise_schedule,
                            call_index=scheduled_noise_call_index,
                        )
                        scheduled_noise_call_index += 1
                        return result

                    drm_puzzle_prefix = base_model.get_drm_eval_puzzle_prefix(carry)
                    # Retain the exact discrete boundary state so an optional
                    # external remasking policy sees mask state without
                    # reverse-engineering token embeddings. Historical random
                    # and confidence schedulers ignore this extra state.
                    drm_grid_tokens = torch.full_like(
                        batch["inputs"],
                        drm_mask_token_id,
                    )
                    # Stateful inference policies such as BACD retain only
                    # label-free statistics collected at earlier boundaries.
                    drm_decoder_state: Dict[str, torch.Tensor] = {}
                    swd_correct_kl_sum = torch.zeros((), device=batch["labels"].device)
                    swd_correct_cell_count = torch.zeros((), device=batch["labels"].device)
                    swd_incorrect_kl_sum = torch.zeros((), device=batch["labels"].device)
                    swd_incorrect_cell_count = torch.zeros((), device=batch["labels"].device)
                    evidence_sum = None
                    evidence_mass = 0.0
                    evidence_start = max(
                        len(drm_timesteps)
                        - config.eval_drm_evidence_last_steps,
                        0,
                    )
                    for drm_step_index, timestep in enumerate(drm_timesteps):
                        carry, loss, metrics, preds, all_finish = drm_model_call(carry)
                        carry_predictions = preds
                        if evidence_enabled and drm_step_index >= evidence_start:
                            (
                                combined_logits,
                                evidence_sum,
                                evidence_mass,
                            ) = _update_drm_logit_evidence(
                                preds["logits"],
                                evidence_sum,
                                evidence_mass,
                                decay=config.eval_drm_evidence_decay,
                                weight=config.eval_drm_evidence_weight,
                            )
                            evidence_predictions = dict(preds)
                            evidence_predictions["logits"] = combined_logits
                            evidence_predictions["preds"] = combined_logits.argmax(
                                dim=-1
                            )
                            if config.eval_drm_evidence_feedback:
                                carry_predictions = evidence_predictions
                            preds = evidence_predictions
                        carry, drm_grid_tokens = _update_drm_eval_carry_compat(
                            base_model.update_drm_eval_carry,
                            {
                                "carry": carry,
                                "preds": carry_predictions,
                                "timestep": timestep,
                                "mask_token_id": drm_mask_token_id,
                                "puzzle_prefix": drm_puzzle_prefix,
                                "self_conditioning_weight": (
                                    config.eval_drm_self_conditioning_weight
                                ),
                                "self_conditioning_temperature": (
                                    config.eval_drm_self_conditioning_temperature
                                ),
                                "xflow_enabled": config.eval_drm_xflow,
                                "xflow_minimum_step_fraction": (
                                    config.eval_drm_xflow_minimum_step_fraction
                                ),
                                "xflow_reedit_margin": (
                                    config.eval_drm_xflow_reedit_margin
                                ),
                                "xflow_interpolation": (
                                    config.eval_drm_xflow_interpolation
                                ),
                                "current_grid_tokens": drm_grid_tokens,
                                "decoder_state": drm_decoder_state,
                                "return_grid_tokens": True,
                            },
                            drm_grid_tokens,
                        )
                        if swd_enabled:
                            committed = drm_decoder_state[
                                "swd_last_newly_committed"
                            ]
                            valid = batch["labels"] != IGNORE_LABEL_ID
                            predicted = drm_decoder_state["swd_last_predictions"]
                            instability = drm_decoder_state[
                                "swd_last_instability"
                            ]
                            correct = committed & valid & (
                                predicted == batch["labels"]
                            )
                            incorrect = committed & valid & ~correct
                            swd_correct_kl_sum += instability[correct].sum()
                            swd_correct_cell_count += correct.sum()
                            swd_incorrect_kl_sum += instability[incorrect].sum()
                            swd_incorrect_cell_count += incorrect.sum()
                        if stateful_boundary_readout:
                            # Stateful policies may deploy a masked/retained
                            # boundary grid that differs from this call's raw
                            # argmax. Metrics and trajectory recording must
                            # consume the actual deployed grid.
                            preds = dict(preds)
                            preds["preds"] = drm_grid_tokens
                        inference_steps += 1
                        if trajectory_items is not None:
                            _record_eval_trajectory_step(
                                trajectory_items,
                                preds,
                                inference_step=inference_steps,
                                timestep=int(timestep),
                            )
                    if stateful_boundary_readout:
                        metrics, preds = _replace_drm_discrete_readout_metrics(
                            metrics,
                            preds,
                            batch,
                            drm_grid_tokens,
                        )
                    if swd_enabled:
                        metrics["swd_correct_commit_kl_sum"] = swd_correct_kl_sum
                        metrics["swd_correct_commit_cell_count"] = (
                            swd_correct_cell_count
                        )
                        metrics["swd_incorrect_commit_kl_sum"] = (
                            swd_incorrect_kl_sum
                        )
                        metrics["swd_incorrect_commit_cell_count"] = (
                            swd_incorrect_cell_count
                        )
                    if refinement_enabled:
                        draft_predictions = (
                            _external_refinement_draft_from_labels(batch["labels"])
                            if config.eval_drm_refinement_external_draft_from_labels
                            else preds["preds"].clone()
                        )
                        refinement_score_logits = preds["logits"]
                        refinement_quality_scores = preds.get(
                            "prism_quality_logits"
                        )
                        if config.eval_drm_refinement_score_pass:
                            score_carry = base_model.initialize_drm_refinement_carry(
                                carry,
                                draft_predictions,
                                initial_timestep=1,
                                mask_token_id=drm_mask_token_id,
                            )
                            (
                                _score_carry,
                                _score_loss,
                                _score_metrics,
                                score_predictions,
                                _score_finish,
                            ) = drm_model_call(score_carry)
                            refinement_score_logits = score_predictions["logits"]
                            refinement_quality_scores = score_predictions.get(
                                "prism_quality_logits"
                            )
                            inference_steps += 1
                        refinement_mask = _select_drm_refinement_mask(
                            draft_predictions,
                            refinement_score_logits,
                            mask_token_id=drm_mask_token_id,
                            fraction=(
                                config.eval_drm_refinement_initial_mask_fraction
                            ),
                            mode=refinement_mode,
                            sampling_temperature=(
                                config.eval_drm_refinement_sampling_temperature
                            ),
                            quality_scores=refinement_quality_scores,
                        )
                        drm_grid_tokens = torch.where(
                            refinement_mask,
                            torch.full_like(
                                draft_predictions,
                                drm_mask_token_id,
                            ),
                            draft_predictions,
                        )
                        refinement_timesteps = _scale_drm_refinement_timesteps(
                            drm_timesteps,
                            fraction=(
                                config.eval_drm_refinement_initial_mask_fraction
                            ),
                            num_train_timesteps=(
                                base_model.core.masking_scheduler.num_train_timesteps
                            ),
                        )
                        carry = base_model.initialize_drm_refinement_carry(
                            carry,
                            drm_grid_tokens,
                            initial_timestep=refinement_timesteps[0],
                            mask_token_id=drm_mask_token_id,
                        )
                        drm_decoder_state = {}
                        for timestep in refinement_timesteps:
                            carry, loss, metrics, preds, all_finish = drm_model_call(carry)
                            carry, drm_grid_tokens = base_model.update_drm_eval_carry(
                                carry=carry,
                                preds=preds,
                                timestep=timestep,
                                mask_token_id=drm_mask_token_id,
                                puzzle_prefix=drm_puzzle_prefix,
                                self_conditioning_weight=(
                                    config.eval_drm_self_conditioning_weight
                                ),
                                self_conditioning_temperature=(
                                    config.eval_drm_self_conditioning_temperature
                                ),
                                xflow_enabled=config.eval_drm_xflow,
                                xflow_minimum_step_fraction=(
                                    config.eval_drm_xflow_minimum_step_fraction
                                ),
                                xflow_reedit_margin=(
                                    config.eval_drm_xflow_reedit_margin
                                ),
                                xflow_interpolation=(
                                    config.eval_drm_xflow_interpolation
                                ),
                                current_grid_tokens=drm_grid_tokens,
                                decoder_state=drm_decoder_state,
                                return_grid_tokens=True,
                            )
                            inference_steps += 1
                            if trajectory_items is not None:
                                _record_eval_trajectory_step(
                                    trajectory_items,
                                    preds,
                                    inference_step=inference_steps,
                                    timestep=int(timestep),
                                )

                        valid_cells = batch["labels"] != IGNORE_LABEL_ID
                        final_predictions = preds["preds"]
                        edited = valid_cells & (
                            final_predictions != draft_predictions
                        )
                        draft_correct = draft_predictions == batch["labels"]
                        final_correct = final_predictions == batch["labels"]
                        metrics["refinement_edited_cells"] = edited.sum()
                        metrics["refinement_corrected_cells"] = (
                            edited & ~draft_correct & final_correct
                        ).sum()
                        metrics["refinement_damaged_cells"] = (
                            edited & draft_correct & ~final_correct
                        ).sum()
                    if scheduled_noise_call_index != scheduled_noise_total_calls:
                        raise RuntimeError(
                            "inference weight-noise schedule call count drifted: "
                            f"expected {scheduled_noise_total_calls}, observed "
                            f"{scheduled_noise_call_index}"
                        )
                    if evidence_enabled:
                        loss_head = getattr(
                            train_state.model,
                            "_orig_mod",
                            train_state.model,
                        )
                        if not hasattr(loss_head, "loss_fn"):
                            raise RuntimeError(
                                "DRM evidence metrics require the loss head"
                            )
                        metrics, preds = _recompute_drm_readout_metrics(
                            metrics,
                            preds,
                            batch,
                            loss_fn=loss_head.loss_fn,
                            eos_loss_weight=float(
                                base_model.config.eos_loss_weight
                            ),
                            pad_loss_weight=float(
                                base_model.config.pad_loss_weight
                            ),
                        )
                else:
                    while True:
                        carry, loss, metrics, preds, all_finish = train_state.model(
                            carry=carry, batch=batch, return_keys=return_keys
                        )
                        inference_steps += 1
                        if trajectory_items is not None:
                            _record_eval_trajectory_step(
                                trajectory_items,
                                preds,
                                inference_step=inference_steps,
                            )

                        if all_finish:
                            break

                if rank == 0:
                    print(f"[eval]   completed model inference in {inference_steps} step(s)")

                if basic_structure_predictions is not None:
                    preds["basic_structure_predictions"] = (
                        basic_structure_predictions
                    )

                for collection in (batch, preds):
                    for k, v in collection.items():
                        if k in config.eval_save_outputs:
                            save_preds.setdefault(k, [])
                            save_preds[k].append(v.cpu())  # Move to CPU for saving GPU memory

                for evaluator in evaluators:
                    evaluator.update_batch(batch, preds)

                if trajectory_items is not None:
                    finalized_trajectories = []
                    for batch_item_index, item in enumerate(trajectory_items):
                        finalized = _finalize_eval_trajectory_item(
                            item,
                            set_name=set_name,
                            batch_index=processed_batches,
                            batch_item_index=batch_item_index,
                        )
                        if not query_labels_available:
                            finalized = _scrub_query_label_trajectory_fields(
                                finalized
                            )
                        finalized_trajectories.append(finalized)

                    for evaluator in evaluators:
                        if hasattr(evaluator, "update_trajectory_batch"):
                            evaluator.update_trajectory_batch(finalized_trajectories)

                    if save_all_trajectories:
                        saved_trajectories.extend(finalized_trajectories)
                    del finalized_trajectories
                    del trajectory_items

                del carry, loss, preds, batch, all_finish

                # Aggregate metrics
                set_id = set_ids[set_name]

                if metric_values is None:
                    metric_keys = list(
                        sorted(metrics.keys())
                    )  # Sort keys to guarantee all processes use the same order.
                    metric_values = torch.zeros(
                        (len(set_ids), len(metrics.values())), dtype=torch.float32, device="cuda"
                    )

                metric_values[set_id] += torch.stack([metrics[k] for k in metric_keys])

                del metrics
                processed_examples += global_batch_size
                if rank == 0:
                    print(
                        "[eval] completed test batch "
                        f"{processed_batches}/{planned_batches} | "
                        f"views={processed_examples}/{planned_examples}",
                        flush=True,
                    )
                    if world_size == 1 and config.checkpoint_path is not None:
                        evaluators_dir = _get_step_evaluators_dir(config, train_state.step)
                        for evaluator in evaluators:
                            writer = getattr(evaluator, "write_partial_submission", None)
                            if writer is None:
                                continue
                            snapshot_dir = os.path.join(
                                evaluators_dir,
                                evaluator.__class__.__name__,
                            )
                            os.makedirs(snapshot_dir, exist_ok=True)
                            written = writer(snapshot_dir)
                            if written:
                                print(
                                    f"[eval] snapshot {evaluator.__class__.__name__} "
                                    f"queries={written}",
                                    flush=True,
                                )

            # concatenate save preds
            save_preds = {k: torch.cat(v, dim=0) for k, v in save_preds.items()}

            # Save preds
            if config.checkpoint_path is not None and len(save_preds):
                if world_size > 1:
                    gathered_save_preds = [None for _ in range(world_size)] if rank == 0 else None
                    dist.gather_object(save_preds, gathered_save_preds, dst=0)
                else:
                    gathered_save_preds = [save_preds]

                if rank == 0:
                    combined_save_preds: Dict[str, List[torch.Tensor]] = {}
                    for rank_preds in gathered_save_preds:  # type: ignore[union-attr]
                        if rank_preds is None:
                            continue
                        for key, value in rank_preds.items():
                            combined_save_preds.setdefault(key, [])
                            combined_save_preds[key].append(value)

                    merged_save_preds = {
                        key: torch.cat(values, dim=0) for key, values in combined_save_preds.items()
                    }

                    predictions_dir = _get_step_predictions_dir(config, train_state.step)
                    os.makedirs(predictions_dir, exist_ok=True)
                    torch.save(
                        merged_save_preds,
                        os.path.join(predictions_dir, "all_preds.pt"),
                    )

            del save_preds

            if save_all_trajectories:
                if world_size > 1:
                    gathered_trajectories = [None for _ in range(world_size)] if rank == 0 else None
                    dist.gather_object(saved_trajectories, gathered_trajectories, dst=0)
                else:
                    gathered_trajectories = [saved_trajectories]

                if rank == 0:
                    merged_trajectories: List[Dict[str, Any]] = []
                    for rank_trajectories in gathered_trajectories:  # type: ignore[union-attr]
                        if rank_trajectories is not None:
                            merged_trajectories.extend(rank_trajectories)

                    _save_eval_trajectories(
                        config,
                        train_state,
                        merged_trajectories,
                        use_drm_eval=use_drm_eval,
                        save_mode="all",
                    )

            # Reduce to rank 0
            if metric_values is not None:
                if world_size > 1:
                    dist.reduce(metric_values, dst=0)

                if rank == 0:
                    reduced_metrics = metric_values.cpu().numpy()
                    reduced_metrics = {
                        set_name: {
                            metric_name: reduced_metrics[set_id, metric_id]
                            for metric_id, metric_name in enumerate(metric_keys)
                        }
                        for set_id, set_name in enumerate(set_ids)
                    }

                    # Postprocess
                    for set_name, m in reduced_metrics.items():
                        count = m.pop("count")
                        reduced_metrics[set_name] = {k: v / count for k, v in m.items()}

            if rank == 0 and not query_labels_available:
                if reduced_metrics:
                    print(
                        "[eval] suppressing label-derived metrics for "
                        "challenge-only query rows",
                        flush=True,
                    )
                reduced_metrics = {}

            # Run evaluators
            if rank == 0:
                print(f"\n[eval] Running {len(evaluators)} evaluator(s) on aggregated outputs...")

            for i, evaluator in enumerate(evaluators):
                if rank == 0:
                    print(f"[eval] Running evaluator {i+1}/{len(evaluators)}: {evaluator.__class__.__name__}")

                # Path for saving
                evaluator_save_path = None
                if config.checkpoint_path is not None:
                    evaluators_dir = _get_step_evaluators_dir(config, train_state.step)
                    evaluator_save_path = os.path.join(
                        evaluators_dir,
                        evaluator.__class__.__name__,
                    )
                    os.makedirs(evaluator_save_path, exist_ok=True)

                # Run and log
                metrics = evaluator.result(
                    evaluator_save_path,
                    rank=rank,
                    world_size=world_size,
                    group=cpu_group,
                    trajectory_mode=trajectory_mode,
                )
                if rank == 0 and metrics is not None:
                    if reduced_metrics is None:
                        reduced_metrics = {}

                    reduced_metrics.update(metrics)
                    print(f"[eval]   completed {evaluator.__class__.__name__}")

            if rank == 0 and not query_labels_available:
                # Fail closed even if an evaluator that predates the explicit
                # query-label contract emits target-derived metrics.
                reduced_metrics = {}

            if rank == 0:
                print("[eval] All evaluators completed.")

            # Curated trajectory saving uses a shared on-disk spool directory.
            # Nonzero ranks return early from evaluator.result(), so keep all ranks
            # synchronized here before any rank can start the next eval/training
            # phase and reuse or delete the same spool path.
            if (
                world_size > 1
                and collect_trajectories
                and trajectory_mode in {"selected", "debug"}
                and config.checkpoint_path is not None
            ):
                dist.barrier(group=cpu_group)

    return reduced_metrics

def save_code_and_config(config: PretrainConfig):
    if config.checkpoint_path is None or wandb.run is None:
        return

    os.makedirs(config.checkpoint_path, exist_ok=True)

    # Copy code
    code_list = [
        get_model_source_path(config.arch.name),
        get_model_source_path(config.arch.loss.name)
    ]
    for code_file in code_list:
        if code_file is not None:
            code_name = os.path.basename(code_file)

            shutil.copy(code_file, os.path.join(config.checkpoint_path, code_name))

    # Dump config as yaml
    config_file = os.path.join(config.checkpoint_path, "all_config.yaml")
    with open(config_file, "wt") as f:
        # Pydantic's Python-mode dump can retain typed tuples and OmegaConf
        # containers which PyYAML attempts to pickle.  Normalize the complete
        # payload into plain containers before writing the source snapshot.
        plain_config = OmegaConf.to_container(
            OmegaConf.create(config.model_dump()),
            resolve=True,
        )
        yaml.safe_dump(plain_config, f, sort_keys=False)

    # Log code
    wandb.run.log_code(config.checkpoint_path)


def load_synced_config(hydra_config: DictConfig, rank: int, world_size: int) -> PretrainConfig:
    objects = [None]
    if rank == 0:
        config = PretrainConfig(**hydra_config)  # type: ignore

        # Naming
        if config.project_name is None:
            config.project_name = f"{os.path.basename(config.data_paths[0]).capitalize()}-ACT-torch"
        if config.run_name is None:
            config.run_name = f"{config.arch.name.split('@')[-1]} {coolname.generate_slug(2)}"
        if config.checkpoint_path is None:
            config.checkpoint_path = os.path.join("checkpoints", config.project_name, config.run_name)

        objects = [config]

    if world_size > 1:
        dist.broadcast_object_list(objects, src=0)

    return objects[0]  # type: ignore


@hydra.main(config_path="configs", config_name="cfg_pretrain", version_base=None)
def launch(hydra_config: DictConfig):
    RANK = 0
    WORLD_SIZE = 1
    CPU_PROCESS_GROUP = None

    # Initialize distributed training if in distributed environment (e.g. torchrun)
    if "LOCAL_RANK" in os.environ:
        # Initialize distributed, default device and dtype
        dist.init_process_group(backend="nccl")

        RANK = dist.get_rank()
        WORLD_SIZE = dist.get_world_size()

        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

        # CPU GLOO process group
        CPU_PROCESS_GROUP = dist.new_group(backend="gloo")
        assert (
            dist.get_rank(CPU_PROCESS_GROUP) == RANK and dist.get_world_size(CPU_PROCESS_GROUP) == WORLD_SIZE
        )

    # Load sync'ed config
    config = load_synced_config(hydra_config, rank=RANK, world_size=WORLD_SIZE)
    torch.cuda.reset_peak_memory_stats()

    # Seed RNGs to ensure consistency
    torch.random.manual_seed(config.seed + RANK)

    # Dataset
    train_epochs_per_iter = config.eval_interval if config.eval_interval is not None else config.epochs
    total_iters = config.epochs // train_epochs_per_iter

    assert config.epochs % train_epochs_per_iter == 0, "Eval interval must be a divisor of total epochs."

    train_loader, train_metadata = create_dataloader(config, "train", test_set_mode=False, epochs_per_iter=train_epochs_per_iter, global_batch_size=config.global_batch_size, rank=RANK, world_size=WORLD_SIZE)
    try:
        eval_loader,  eval_metadata  = create_dataloader(config, "test", test_set_mode=True, epochs_per_iter=1, global_batch_size=config.global_batch_size, rank=RANK, world_size=WORLD_SIZE)
    except:
        print("NO EVAL DATA FOUND")
        eval_loader = eval_metadata = None

    try:
        evaluators = create_evaluators(config, eval_metadata)
    except:
        print("No evaluator found")
        evaluators = []

    # Train state
    train_state = init_train_state(config, train_metadata, rank=RANK, world_size=WORLD_SIZE)

    # Progress bar and logger
    progress_bar = None
    ema_helper = None
    if RANK == 0:
        progress_bar = tqdm.tqdm(
            total=train_state.total_steps,
            initial=train_state.step,
        )
        wandb_init_kwargs: Dict[str, Any] = {
            "project": config.project_name,
            "name": config.run_name,
            "config": config.model_dump(),
            "settings": wandb.Settings(_disable_stats=True),
        }
        if os.environ.get("WANDB_RUN_ID"):
            wandb_init_kwargs["id"] = os.environ["WANDB_RUN_ID"]
            wandb_init_kwargs["resume"] = os.environ.get("WANDB_RESUME", "allow")
        if os.environ.get("WANDB_RUN_GROUP"):
            wandb_init_kwargs["group"] = os.environ["WANDB_RUN_GROUP"]
        wandb.init(**wandb_init_kwargs)  # type: ignore[arg-type]
        wandb.log(
            {"num_params": sum(x.numel() for x in train_state.model.parameters())},
            step=train_state.step,
        )
        save_code_and_config(config)
    if config.ema:
        print('Setup EMA')
        ema_helper = EMAHelper(mu=config.ema_rate)
        ema_helper.register(train_state.model)

    invocation_stop_step = min(
        train_state.total_steps,
        config.stop_after_steps
        if config.stop_after_steps is not None
        else train_state.total_steps,
    )
    if invocation_stop_step < train_state.step:
        raise ValueError(
            f"stop_after_steps={invocation_stop_step} precedes resumed step "
            f"{train_state.step}"
        )

    # Training Loop
    for _iter_id in range(total_iters):
        if train_state.step >= invocation_stop_step:
            break
        print (f"[Rank {RANK}, World Size {WORLD_SIZE}]: Epoch {_iter_id * train_epochs_per_iter}")

        ############ Train Iter
        if RANK == 0:
            print(
                "[train] Starting streamed training batches "
                f"for epoch chunk {_iter_id + 1}/{total_iters}; "
                f"current optimizer step={train_state.step}/{train_state.total_steps}."
            )
        train_state.model.train()
        train_batches_processed = 0
        for set_name, batch, global_batch_size in train_loader:
            if train_state.step >= invocation_stop_step:
                break
            train_batches_processed += 1
            if RANK == 0 and (train_batches_processed == 1 or train_batches_processed % 100 == 0):
                print(
                    "[train] "
                    f"processing batch {train_batches_processed} in this epoch chunk | "
                    f"set={set_name} | effective_global_batch={global_batch_size} | "
                    f"completed_optimizer_steps={train_state.step}/{train_state.total_steps}"
                )
            metrics = train_batch(config, train_state, batch, global_batch_size, rank=RANK, world_size=WORLD_SIZE)

            if RANK == 0 and metrics is not None:
                log_interval = max(1, int(config.wandb_log_interval_steps))
                if (
                    train_state.step <= 1
                    or train_state.step % log_interval == 0
                    or train_state.step >= invocation_stop_step
                ):
                    wandb.log(metrics, step=train_state.step)
                    _append_training_metrics_jsonl(
                        metrics,
                        step=train_state.step,
                    )
                progress_bar.update(train_state.step - progress_bar.n)  # type: ignore
            if config.ema:
                ema_helper.update(train_state.model)
            if (
                RANK == 0
                and config.checkpoint_interval_steps is not None
                and config.checkpoint_interval_steps > 0
                and train_state.step % config.checkpoint_interval_steps == 0
            ):
                save_train_state(config, train_state)

        if (
            _iter_id >= config.min_eval_interval
            and eval_loader is not None
            and eval_metadata is not None
        ):
            ############ Evaluation
            if RANK == 0:
                print(
                    "[eval] Starting full evaluation sweep over test batches "
                    f"for set(s): {_format_set_list(eval_metadata.sets)}."
                )
            if config.ema:
                print("SWITCH TO EMA")
                train_state_eval = copy.deepcopy(train_state)
                train_state_eval.model = ema_helper.ema_copy(train_state_eval.model)
            else:
                train_state_eval = train_state
            train_state_eval.model.eval()
            metrics = evaluate(config,
                train_state_eval,
                eval_loader,
                eval_metadata,
                evaluators,
                rank=RANK,
                world_size=WORLD_SIZE,
                cpu_group=CPU_PROCESS_GROUP)

            if RANK == 0 and metrics is not None:
                wandb.log(metrics, step=train_state.step)

            ############ Checkpointing
            if RANK == 0:
                print("SAVE CHECKPOINT")
            if RANK == 0 and (config.checkpoint_every_eval or (_iter_id == total_iters - 1)):
                save_train_state(config, train_state_eval)

            if config.ema:
                del train_state_eval

    if RANK == 0:
        save_train_state(config, train_state)
        print(
            "CUDA peak memory: "
            f"allocated={torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GiB, "
            f"reserved={torch.cuda.max_memory_reserved() / (1024 ** 3):.2f} GiB"
        )

    # finalize
    if dist.is_initialized():
        dist.destroy_process_group()
    wandb.finish()


if __name__ == "__main__":
    launch()
