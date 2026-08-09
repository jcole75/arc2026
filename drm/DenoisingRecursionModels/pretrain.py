from typing import Optional, Any, Sequence, List, Dict
from dataclasses import dataclass
import os
import math
import yaml
import shutil
import copy
import types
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
from models.recursive_reasoning.rm import elastic_recurrence_depth_for_step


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
    data_seed_offset: int = 0
    # Evaluators
    evaluators: List[EvaluatorConfig] = []

    # Hyperparams
    global_batch_size: int
    epochs: int

    lr: float
    lr_min_ratio: float
    lr_warmup_steps: int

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
    max_tasks_per_set: Optional[int] = None
    # Benchmark/debug cap that leaves the complete dataset metadata (and thus
    # the production puzzle-embedding table shape) intact.
    max_eval_batches: Optional[int] = None
    augment_train: bool = False
    augment_dihedral: bool = True
    augment_color: bool = True
    augment_translate: bool = True
    support_context: bool = False
    support_max_examples: int = 8
    support_aux_loss: str = "none"
    support_aux_weight: float = 0.0
    support_aux_warmup_steps: int = 0
    support_aux_start_step: int = 0
    support_aux_temperature: float = 0.1
    support_aux_variance_weight: float = 1.0
    support_aux_covariance_weight: float = 0.01
    support_aux_max_examples: int = 4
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

@dataclass
class TrainState:
    model: nn.Module
    optimizers: Sequence[torch.optim.Optimizer]
    optimizer_lrs: Sequence[float]
    carry: Any

    step: int
    total_steps: int


def create_dataloader(config: PretrainConfig, split: str, rank: int, world_size: int, **kwargs):
    dataset = PuzzleDataset(PuzzleDatasetConfig(
        seed=config.seed,
        dataset_paths=config.data_paths_test if len(config.data_paths_test)>0 and split=="test" else config.data_paths,
        max_tasks_per_set=config.max_tasks_per_set,
        augment_train=config.augment_train and split == "train",
        augment_dihedral=config.augment_dihedral,
        augment_color=config.augment_color,
        augment_translate=config.augment_translate,
        support_context=config.support_context,
        support_max_examples=config.support_max_examples,
        support_aux_views=(config.support_aux_loss != "none" and split == "train"),
        support_aux_max_examples=config.support_aux_max_examples,
        data_sampling_weights=config.data_sampling_weights,
        data_seed_offset=config.data_seed_offset,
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
    current_step: int, *, base_lr: float, num_warmup_steps: int, num_training_steps: int, min_ratio: float = 0.0, num_cycles: float = 0.5
):
    if current_step < num_warmup_steps:
        return base_lr * float(current_step) / float(max(1, num_warmup_steps))

    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    return base_lr * (min_ratio + max(0.0, (1 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))))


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

    return TrainState(
        step=initial_step,
        total_steps=total_steps,

        model=model,
        optimizers=optimizers,
        optimizer_lrs=optimizer_lrs,
        carry=None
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

    for batch_idx, item in enumerate(trajectory_items):
        pred_cpu = preds["preds"][batch_idx].detach().to(torch.uint8).cpu()
        item["predictions"].append(pred_cpu)

        if q_probs is not None and q_logits is not None:
            q_prob_cpu = float(q_probs[batch_idx].item())
            q_logit_cpu = float(q_logits[batch_idx].item())
            item["q_halt_probs"].append(q_prob_cpu)
            item["q_halt_logits"].append(q_logit_cpu)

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
    return cosine_schedule_with_warmup_lr_lambda(
        current_step=train_state.step,
        base_lr=base_lr,
        num_warmup_steps=round(config.lr_warmup_steps),
        num_training_steps=train_state.total_steps,
        min_ratio=config.lr_min_ratio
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

    clean_probability = float(
        getattr(config.arch, "input_denoising_clean_probability", 0.50)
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
    batch["inputs"] = corrupted_inputs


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


def train_batch(config: PretrainConfig, train_state: TrainState, batch: Any, global_batch_size: int, rank: int, world_size: int):
    train_state.step += 1
    if train_state.step > train_state.total_steps:  # At most train_total_steps
        return

    # To device
    batch = {k: v.cuda() for k, v in batch.items()}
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
        first_state, second_state = auxiliary_states.split(auxiliary_batch_size, dim=0)
        first_state = first_state[valid_auxiliary]
        second_state = second_state[valid_auxiliary]

        if auxiliary_mode == "vicreg":
            auxiliary_loss, diagnostics = vicreg_support_loss(
                first_state,
                second_state,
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
    try:
        train_state.carry, loss, metrics, _, _ = train_state.model(
            carry=train_state.carry,
            batch=batch,
            return_keys=[],
        )
    finally:
        if router_hook is not None:
            router_hook.remove()
    metrics.update(tournament_metrics)

    if auxiliary_loss_sum is not None:
        loss = loss + auxiliary_loss_sum
        metrics.update(auxiliary_metrics)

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


def evaluate(
    config: PretrainConfig,
    train_state: TrainState,
    eval_loader: torch.utils.data.DataLoader,
    eval_metadata: PuzzleDatasetMetadata,
    evaluators: List[Any],
    rank: int,
    world_size: int,
    cpu_group: Optional[dist.ProcessGroup],
):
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
    if not 0 <= config.eval_drm_self_conditioning_weight <= 1:
        raise ValueError(
            "eval_drm_self_conditioning_weight must be between zero and one"
        )
    if config.eval_drm_self_conditioning_temperature <= 0:
        raise ValueError(
            "eval_drm_self_conditioning_temperature must be positive"
        )
    evidence_enabled = (
        use_drm_eval
        and config.eval_drm_evidence_weight > 0
        and config.eval_drm_evidence_last_steps > 0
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
                    drm_puzzle_prefix = base_model.get_drm_eval_puzzle_prefix(carry)
                    evidence_sum = None
                    evidence_mass = 0.0
                    evidence_start = max(
                        len(drm_timesteps)
                        - config.eval_drm_evidence_last_steps,
                        0,
                    )
                    for drm_step_index, timestep in enumerate(drm_timesteps):
                        carry, loss, metrics, preds, all_finish = train_state.model(
                            carry=carry, batch=batch, return_keys=return_keys
                        )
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
                        carry = base_model.update_drm_eval_carry(
                            carry=carry,
                            preds=carry_predictions,
                            timestep=timestep,
                            mask_token_id=drm_mask_token_id,
                            puzzle_prefix=drm_puzzle_prefix,
                            self_conditioning_weight=(
                                config.eval_drm_self_conditioning_weight
                            ),
                            self_conditioning_temperature=(
                                config.eval_drm_self_conditioning_temperature
                            ),
                        )
                        inference_steps += 1
                        if trajectory_items is not None:
                            _record_eval_trajectory_step(
                                trajectory_items,
                                preds,
                                inference_step=inference_steps,
                                timestep=int(timestep),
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
