# File: ./src/modules/training_worker.py

#!/usr/bin/env python3
"""Improved training worker script for distributed training with best practices."""

from __future__ import annotations

import os
import sys
import warnings
import torch
import argparse
import signal
import time
import traceback
import logging
from typing import Iterable, Optional, Sequence, Set
from contextlib import nullcontext

# Disable output buffering for real-time logs
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
# Suppress PyTorch meta parameter warnings for from_flax model loading
warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*assign=True.*", category=UserWarning)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logs

from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    Seq2SeqTrainingArguments,
    TrainingArguments,
    Seq2SeqTrainer,
    Trainer,
    DataCollatorForSeq2Seq,
    DataCollatorForLanguageModeling,
    get_linear_schedule_with_warmup,
)
from transformers.optimization import Adafactor
from transformers.modeling_flax_pytorch_utils import load_flax_weights_in_pytorch_model
from torch.optim import AdamW
import torch.nn as nn
from transformers.trainer_callback import TrainerCallback

try:
    from . import config
    from .refine_utils import compute_refine_flags, prepare_causal_prompt_with_target
    from .config import env as config_env
except ImportError:
    # Handle case when script is run directly (not as module)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import config
    from refine_utils import compute_refine_flags, prepare_causal_prompt_with_target
    from config import env as config_env

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


_ENV_FILE_OVERRIDES: dict[str, str] = {}
try:
    if hasattr(config_env, '_ENV') and isinstance(config_env._ENV, dict):
        _ENV_FILE_OVERRIDES = {str(k): str(v) if not isinstance(v, bool) else v for k, v in config_env._ENV.items()}
except Exception:
    _ENV_FILE_OVERRIDES = {}


_MUON_DEFAULT_EXCLUDE_KEYWORDS: Set[str] = {
    'bias',
    'layernorm',
    'norm',
    'embedding',
    'embeddings',
    'lm_head',
}


def _normalize_muon_exclusions(exclude: Optional[Iterable[str] | str]) -> Set[str]:
    """Convert exclude list/string into a lowercase keyword set with sensible defaults."""
    if exclude is None:
        return set(_MUON_DEFAULT_EXCLUDE_KEYWORDS)
    if isinstance(exclude, str):
        tokens = [tok.strip().lower() for tok in exclude.replace(';', ',').split(',') if tok.strip()]
    else:
        tokens = [str(tok).strip().lower() for tok in exclude if str(tok).strip()]
    if 'none' in tokens:
        # Allow users to explicitly drop defaults by supplying "none" and additional tokens
        tokens = [tok for tok in tokens if tok != 'none']
        return set(tokens)
    return set(_MUON_DEFAULT_EXCLUDE_KEYWORDS).union(tokens)


def _env_str(name: str, default: Optional[str] = None) -> Optional[str]:
    raw = os.environ.get(name, _ENV_FILE_OVERRIDES.get(name))
    if raw is None:
        return default
    raw = raw.strip()
    return raw if raw else default


def _env_float(name: str) -> Optional[float]:
    raw = os.environ.get(name, _ENV_FILE_OVERRIDES.get(name))
    if raw is None or str(raw).strip() == '':
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        logger.warning("Invalid float value '%s' for environment variable %s; ignoring.", raw, name)
        return None


def _is_muon_parameter(param_name: str, param: torch.nn.Parameter, exclude_keywords: Set[str]) -> bool:
    """Heuristic to decide if a parameter should be optimized with Muon."""
    if param is None or not param.requires_grad:
        return False
    if param.ndim < 2:
        return False
    if param.shape[-1] <= 1 or param.shape[-2] <= 1:
        return False
    lowered = param_name.lower()
    return not any(keyword in lowered for keyword in exclude_keywords)


def _group_parameters_for_optimizer(
    trainer,
    use_muon: bool,
    exclude_keywords: Set[str],
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Split parameters into (muon, adam_decay, adam_no_decay) groups."""
    decay_parameters = trainer.get_decay_parameter_names(trainer.model)
    muon_params: list[torch.nn.Parameter] = []
    adam_decay: list[torch.nn.Parameter] = []
    adam_no_decay: list[torch.nn.Parameter] = []
    for name, param in trainer.model.named_parameters():
        if not param.requires_grad:
            continue
        if use_muon and _is_muon_parameter(name, param, exclude_keywords):
            muon_params.append(param)
            continue
        if name in decay_parameters:
            adam_decay.append(param)
        else:
            adam_no_decay.append(param)
    return muon_params, adam_decay, adam_no_decay


def _create_adamw_optimizer(
    trainer,
    adam_decay: Sequence[torch.nn.Parameter],
    adam_no_decay: Sequence[torch.nn.Parameter],
):
    """Instantiate an AdamW optimizer with standard betas."""
    optimizer_grouped_parameters = []
    if adam_decay:
        optimizer_grouped_parameters.append({
            "params": list(adam_decay),
            "weight_decay": trainer.args.weight_decay,
        })
    if adam_no_decay:
        optimizer_grouped_parameters.append({
            "params": list(adam_no_decay),
            "weight_decay": 0.0,
        })
    if not optimizer_grouped_parameters:
        optimizer_grouped_parameters.append({
            "params": [p for p in trainer.model.parameters() if p.requires_grad],
            "weight_decay": trainer.args.weight_decay,
        })
    optimizer = AdamW(
        optimizer_grouped_parameters,
        lr=trainer.args.learning_rate,
        betas=(0.9, 0.999),
        eps=trainer.args.adam_epsilon,
        weight_decay=trainer.args.weight_decay,
    )
    logger.info(
        "Using AdamW optimizer with %d decay and %d no-decay parameter groups.",
        1 if adam_decay else 0,
        1 if adam_no_decay else 0,
    )
    return optimizer


def _create_adafactor_optimizer(
    trainer,
    adam_decay: Sequence[torch.nn.Parameter],
    adam_no_decay: Sequence[torch.nn.Parameter],
):
    """Instantiate an Adafactor optimizer with optional decoupled weight decay groups."""
    optimizer_grouped_parameters = []
    if adam_decay:
        optimizer_grouped_parameters.append({
            "params": list(adam_decay),
            "weight_decay": trainer.args.weight_decay,
        })
    if adam_no_decay:
        optimizer_grouped_parameters.append({
            "params": list(adam_no_decay),
            "weight_decay": 0.0,
        })
    if not optimizer_grouped_parameters:
        optimizer_grouped_parameters.append({
            "params": [p for p in trainer.model.parameters() if p.requires_grad],
            "weight_decay": trainer.args.weight_decay,
        })
    optimizer = Adafactor(
        optimizer_grouped_parameters,
        lr=trainer.args.learning_rate,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    )
    logger.info(
        "Using Adafactor optimizer with %d decay and %d no-decay parameter groups.",
        1 if adam_decay else 0,
        1 if adam_no_decay else 0,
    )
    return optimizer


def _create_muon_optimizer(
    trainer,
    muon_params: Sequence[torch.nn.Parameter],
    adam_decay: Sequence[torch.nn.Parameter],
    adam_no_decay: Sequence[torch.nn.Parameter],
    muon_lr: float,
    muon_momentum: float,
):
    """Instantiate Muon optimizer (single-device or distributed variant) with auxiliary Adam groups."""
    if not muon_params:
        raise ValueError("Muon optimizer selected but no eligible parameters were found.")
    try:
        from muon import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam
    except ImportError as exc:
        raise ImportError(
            "Muon optimizer requested but the 'muon-optimizer' package is not installed. "
            "Install it with `pip install muon-optimizer`."
        ) from exc

    betas = (0.9, 0.999)
    param_groups: list[dict] = []
    if adam_decay:
        param_groups.append({
            "params": list(adam_decay),
            "lr": trainer.args.learning_rate,
            "betas": betas,
            "eps": trainer.args.adam_epsilon,
            "weight_decay": trainer.args.weight_decay,
            "use_muon": False,
        })
    if adam_no_decay:
        param_groups.append({
            "params": list(adam_no_decay),
            "lr": trainer.args.learning_rate,
            "betas": betas,
            "eps": trainer.args.adam_epsilon,
            "weight_decay": 0.0,
            "use_muon": False,
        })
    param_groups.append({
        "params": list(muon_params),
        "lr": float(muon_lr),
        "momentum": float(muon_momentum),
        "weight_decay": trainer.args.weight_decay,
        "use_muon": True,
    })

    use_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    optimizer_cls = MuonWithAuxAdam if use_distributed else SingleDeviceMuonWithAuxAdam
    optimizer = optimizer_cls(param_groups)
    logger.info(
        "Using Muon optimizer (distributed=%s) with %d muon params, %d adam decay params, %d adam no-decay params.",
        use_distributed,
        len(muon_params),
        len(adam_decay),
        len(adam_no_decay),
    )
    if use_distributed is False and getattr(trainer.args, "world_size", 1) > 1:
        logger.warning(
            "Muon optimizer initialized with single-device variant before torch.distributed was fully initialised. "
            "If you intended to run distributed training, ensure the process group is initialized prior to optimizer creation."
        )
    return optimizer


def _log_refine_dataset_stats(dataset, split_name: str, sample_limit: int = 3) -> None:
    """Print a quick summary of refine prompts present in the dataset split."""
    try:
        if dataset is None:
            return
        if not hasattr(dataset, 'column_names') or 'prompt' not in dataset.column_names:
            logger.info(f"[Refine] {split_name} split missing 'prompt' column; skipping refine stats.")
            return
        total = len(dataset)
        if total == 0:
            logger.info(f"[Refine] {split_name} split empty; no refine stats available.")
            return
        prompts = dataset['prompt']
        refine_flags = compute_refine_flags(prompts)
        refine_count = sum(refine_flags)
        frac = (refine_count / total) if total else 0.0
        if refine_count == 0:
            print(f" 🔧 Refine prompts in {split_name}: none detected out of {total} examples.", flush=True)
            return
        samples = []
        for prompt, flag in zip(prompts, refine_flags):
            if flag and len(samples) < sample_limit:
                snippet = prompt.strip().replace('\n', ' ')
                if len(snippet) > 120:
                    snippet = snippet[:117] + '...'
                samples.append(snippet)
        sample_text = ' | '.join(samples) if samples else 'n/a'
        print(
            f" 🔧 Refine prompts in {split_name}: {refine_count}/{total} ({frac*100:.1f}%)."
            f" Example snippets: {sample_text}",
            flush=True,
        )
    except Exception as exc:
        logger.warning(f"[Refine] Failed to compute {split_name} refine stats: {exc}")

def timeout_handler(signum, frame):
    rank = os.getenv('LOCAL_RANK', 'N/A')
    print(f"[Rank {rank}] Training timeout reached, exiting...")
    sys.exit(1)

def setup_timeout(timeout_seconds):
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(int(timeout_seconds))

def _compute_tokenwise_weights(labels, tokenizer, eos_weight: float = 1.0,
                               pos_scheme: str = 'none', pos_max: float = 1.0) -> torch.Tensor:
    """Build per-token weights (same shape as labels) for weighting CE loss.
    - labels: tensor [B, T] with -100 for ignored tokens
    - eos_weight: multiply tokens == eos_id by this weight
    - pos_scheme: 'none' | 'linear' | 'exp' — later positions weighted higher
    - pos_max: maximum weight at the last valid label position
    Returns weights with zeros at ignored positions.
    """
    with torch.no_grad():
        device = labels.device
        B, T = labels.shape
        weights = torch.ones((B, T), device=device)
        # Mask ignored positions
        ignore_mask = labels.eq(-100)
        weights = weights.masked_fill(ignore_mask, 0.0)

        # Position-based schedule per sequence length (counting valid tokens)
        if pos_scheme and pos_scheme != 'none' and pos_max and pos_max > 1.0:
            # Compute per-row valid lengths
            valid_mask = labels.ne(-100)
            lengths = valid_mask.sum(dim=1).clamp(min=1)
            # Build normalized positions 0..1 for valid tokens in each row
            # Use arange then divide by (len-1) for each row
            pos_idx = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
            # Map -100 to last index to avoid divide-by-zero; will be masked anyway
            norm = (lengths - 1).clamp(min=1).unsqueeze(1).expand_as(pos_idx)
            pos_frac = (pos_idx / norm).clamp(0, 1)
            if pos_scheme == 'linear':
                w_pos = 1.0 + (pos_max - 1.0) * pos_frac
            elif pos_scheme == 'exp':
                # Exponential growth from 1 -> pos_max roughly
                w_pos = (pos_max) ** pos_frac
            else:
                w_pos = torch.ones_like(weights)
            weights = torch.where(valid_mask, weights * w_pos, weights)

        # EOS emphasis
        if eos_weight and eos_weight != 1.0 and tokenizer is not None and getattr(tokenizer, 'eos_token_id', None) is not None:
            eos_id = tokenizer.eos_token_id
            eos_mask = labels.eq(eos_id)
            weights = torch.where(eos_mask, weights * float(eos_weight), weights)

        return weights


def _token_ce_loss(logits, labels, label_smoothing: float = 0.0,
                   reduction: str = 'none') -> torch.Tensor:
    """Standard token CE (optionally smoothed), masked with -100 labels.
    Returns per-token loss of shape [B, T].
    """
    vocab = logits.size(-1)
    loss_fct = nn.CrossEntropyLoss(ignore_index=-100, reduction='none', label_smoothing=label_smoothing)
    # Flatten to [B*T] then reshape back
    loss_flat = loss_fct(logits.view(-1, vocab), labels.view(-1))
    return loss_flat.view_as(labels)


def _token_focal_loss(logits, labels, gamma: float = 2.0, alpha: float | None = 0.25) -> torch.Tensor:
    """Compute focal loss per token for true class at each step; ignores -100 labels.
    Returns per-token loss [B, T].
    """
    B, T, V = logits.shape
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    # Gather log prob of true class
    labels_clamped = labels.clamp(min=0)
    lp = log_probs.view(-1, V).gather(1, labels_clamped.view(-1, 1)).view(B, T)
    # Mask ignored
    ignore = labels.eq(-100)
    lp = lp.masked_fill(ignore, 0.0)
    p = lp.exp().clamp(min=1e-8, max=1.0)
    mod = (1.0 - p) ** float(gamma)
    if alpha is not None:
        mod = mod * float(alpha)
    loss = -mod * lp
    loss = loss.masked_fill(ignore, 0.0)
    return loss


class EnhancedSeq2SeqTrainer(Seq2SeqTrainer):
    """Enhanced trainer with improved loss computation and optimization."""

    def __init__(self, label_smoothing: float = 0.1, max_grad_norm: float = 1.0,
                 add_gradient_noise: bool = False, gradient_noise_scale: float = 0.001,
                 loss_variant: str = 'standard', focal_gamma: float = 2.0,
                 focal_alpha: Optional[float] = 0.25, eos_weight: float = 1.0,
                 position_weight_scheme: str = 'none', position_weight_max: float = 1.0,
                 optimizer_choice: str = 'adamw', muon_learning_rate: Optional[float] = None,
                 muon_momentum: float = 0.95, muon_exclude_keywords: Optional[Iterable[str] | str] = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.label_smoothing = label_smoothing
        self.max_grad_norm = max_grad_norm
        self.add_gradient_noise = add_gradient_noise
        self.gradient_noise_scale = gradient_noise_scale
        self.loss_variant = (loss_variant or 'standard').lower()
        self.focal_gamma = float(focal_gamma)
        self.focal_alpha = float(focal_alpha) if focal_alpha is not None else None
        self.eos_weight = float(eos_weight)
        self.position_weight_scheme = (position_weight_scheme or 'none').lower()
        self.position_weight_max = float(position_weight_max)
        self.optimizer_choice = (optimizer_choice or 'adamw').lower()
        self.muon_learning_rate = muon_learning_rate
        self.muon_momentum = float(muon_momentum)
        self.muon_exclude_keywords = _normalize_muon_exclusions(muon_exclude_keywords)
        self._reset_refine_tracker()

    def _reset_refine_tracker(self) -> None:
        self._refine_tracker = {
            'refine_loss_sum': 0.0,
            'refine_count': 0.0,
            'base_loss_sum': 0.0,
            'base_count': 0.0,
            'total_examples': 0.0,
        }

    def _accumulate_refine_metrics(self, inputs: dict, weights: torch.Tensor, weighted: torch.Tensor) -> None:
        if inputs is None or not isinstance(inputs, dict):
            return
        refine_mask = inputs.get('is_refine')
        if refine_mask is None:
            return
        if not isinstance(refine_mask, torch.Tensor):
            try:
                refine_mask = torch.tensor(refine_mask, device=weights.device)
            except Exception:
                return
        refine_mask = refine_mask.to(device=weights.device, dtype=torch.float32)
        if refine_mask.ndim > 1:
            refine_mask = refine_mask.view(-1)
        batch_size = weights.size(0)
        if refine_mask.numel() != batch_size:
            return
        refine_mask = refine_mask.clamp(0.0, 1.0)
        base_mask = 1.0 - refine_mask

        per_example_weighted = weighted.detach().sum(dim=1)
        per_example_weight_totals = weights.detach().sum(dim=1).clamp(min=1e-8)
        per_example_loss = per_example_weighted / per_example_weight_totals

        tracker = self._refine_tracker
        tracker['refine_loss_sum'] += float((per_example_loss * refine_mask).sum().item())
        tracker['base_loss_sum'] += float((per_example_loss * base_mask).sum().item())
        tracker['refine_count'] += float(refine_mask.sum().item())
        tracker['base_count'] += float(base_mask.sum().item())
        tracker['total_examples'] += float(batch_size)

    def compute_loss(self, model, inputs, return_outputs=False, *args, **kwargs):
        # Clean inputs of any non-standard keys
        cleaned_inputs = {k: v for k, v in inputs.items()
                          if k in ['input_ids', 'attention_mask', 'labels', 'decoder_input_ids']}

        # Forward pass (without labels for manual loss) to obtain logits
        outputs = model(**{k: v for k, v in cleaned_inputs.items() if k != 'labels'})
        logits = outputs.logits  # [B, T, V]
        labels = cleaned_inputs.get('labels')
        if labels is None:
            return super().compute_loss(model, cleaned_inputs, return_outputs, *args, **kwargs)

        # Compute base per-token loss variant
        if self.loss_variant == 'focal':
            per_token = _token_focal_loss(logits, labels, gamma=self.focal_gamma, alpha=self.focal_alpha)
        else:
            # standard CE with optional smoothing
            per_token = _token_ce_loss(logits, labels, label_smoothing=self.label_smoothing)

        # Build weights
        # Prefer processing_class (HF >= 4.42); fall back to tokenizer attribute
        proc = getattr(self, 'processing_class', None)
        if proc is None:
            proc = getattr(self, 'tokenizer', None)
        weights = _compute_tokenwise_weights(labels, proc,
                                             eos_weight=self.eos_weight,
                                             pos_scheme=self.position_weight_scheme,
                                             pos_max=self.position_weight_max)
        # Apply weights and normalize by sum of weights (avoid division by zero)
        weighted = per_token * weights
        denom = torch.clamp(weights.sum(), min=1.0)
        loss = weighted.sum() / denom

        if model.training:
            try:
                self._accumulate_refine_metrics(inputs, weights, weighted)
            except Exception as tracking_exc:
                logger.debug(f"[Refine] Metric accumulation failed: {tracking_exc}")

        if return_outputs:
            outputs.loss = loss
            return (loss, outputs)
        return loss

    def log(self, logs: dict, *args, **kwargs) -> None:  # type: ignore[override]
        logs_copy = logs.copy() if logs is not None else {}
        tracker = getattr(self, '_refine_tracker', None)
        if tracker and tracker.get('total_examples', 0.0) > 0:
            total = tracker.get('total_examples', 0.0)
            refine_count = tracker.get('refine_count', 0.0)
            base_count = tracker.get('base_count', 0.0)
            if refine_count > 0:
                logs_copy['refine_loss'] = tracker.get('refine_loss_sum', 0.0) / max(refine_count, 1e-8)
            else:
                logs_copy['refine_loss'] = 0.0
            if base_count > 0:
                logs_copy['base_loss'] = tracker.get('base_loss_sum', 0.0) / max(base_count, 1e-8)
            else:
                logs_copy['base_loss'] = 0.0
            logs_copy['refine_frac'] = refine_count / max(total, 1e-8)
            logs_copy['refine_examples'] = int(round(refine_count))
            logs_copy['base_examples'] = int(round(base_count))
            self._reset_refine_tracker()
        super().log(logs_copy, *args, **kwargs)

    def create_optimizer(self):
        """Create optimizer (AdamW or Muon) based on configuration."""
        if self.optimizer is None:
            use_muon = self.optimizer_choice in ('muon', 'adamuon')
            muon_params, adam_decay, adam_no_decay = _group_parameters_for_optimizer(
                self,
                use_muon=use_muon,
                exclude_keywords=self.muon_exclude_keywords,
            )

            if use_muon:
                muon_lr = self.muon_learning_rate if self.muon_learning_rate is not None else self.args.learning_rate
                self.optimizer = _create_muon_optimizer(
                    self,
                    muon_params=muon_params,
                    adam_decay=adam_decay,
                    adam_no_decay=adam_no_decay,
                    muon_lr=muon_lr,
                    muon_momentum=self.muon_momentum,
                )
            elif self.optimizer_choice == 'adafactor':
                self.optimizer = _create_adafactor_optimizer(
                    self,
                    adam_decay=adam_decay,
                    adam_no_decay=adam_no_decay,
                )
            else:
                self.optimizer = _create_adamw_optimizer(
                    self,
                    adam_decay=adam_decay,
                    adam_no_decay=adam_no_decay,
                )
        return self.optimizer
        
    def create_scheduler(self, num_training_steps: int, optimizer: torch.optim.Optimizer = None):
        """Create learning rate scheduler with warmup."""
        if self.lr_scheduler is None:
            warmup_steps = int(num_training_steps * self.args.warmup_ratio)
            self.lr_scheduler = get_linear_schedule_with_warmup(
                optimizer if optimizer is not None else self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=num_training_steps,
            )
        return self.lr_scheduler
        
    def training_step(self, model, inputs, num_items_in_batch=None):
        """Training step with gradient clipping."""
        model.train()
        inputs = self._prepare_inputs(inputs)
        
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
            
        if self.args.n_gpu > 1:
            loss = loss.mean()  # mean() to average on multi-gpu parallel training
            
        if self.args.gradient_accumulation_steps > 1 and not self.deepspeed:
            loss = loss / self.args.gradient_accumulation_steps
            
        if hasattr(self, 'use_apex') and self.use_apex:
            # Handle apex mixed precision if available
            try:
                from apex import amp
                with amp.scale_loss(loss, self.optimizer) as scaled_loss:
                    scaled_loss.backward()
            except ImportError:
                self.accelerator.backward(loss)
        else:
            self.accelerator.backward(loss)
            
        # Add gradient noise if enabled
        if self.add_gradient_noise and self.gradient_noise_scale > 0:
            for param in model.parameters():
                if param.grad is not None:
                    noise = torch.randn_like(param.grad) * self.gradient_noise_scale
                    param.grad.add_(noise)
        
        # Apply gradient clipping
        if self.max_grad_norm > 0:
            if hasattr(self.accelerator, 'clip_grad_norm_'):
                self.accelerator.clip_grad_norm_(model.parameters(), self.max_grad_norm)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
                
        return loss.detach() / self.args.gradient_accumulation_steps

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--train_data_path', required=True)
    parser.add_argument('--reload_path', required=True)
    parser.add_argument('--timeout', type=int, default=3600)
    parser.add_argument('--num_train_epochs', type=float, default=3.0)
    parser.add_argument('--per_device_train_batch_size', type=int, default=1)
    parser.add_argument('--per_device_eval_batch_size', type=int, default=3)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    env_optimizer = _env_str('ARC_TORCH_OPTIMIZER') or _env_str('ARC_OPTIMIZER')
    if env_optimizer:
        lowered = env_optimizer.lower()
        if lowered in ('adamw', 'muon', 'adamuon', 'adafactor'):
            env_optimizer = lowered
        else:
            logger.warning("Unrecognized ARC_TORCH_OPTIMIZER '%s'; falling back to adamw.", env_optimizer)
            env_optimizer = None
    parser.add_argument('--optimizer', type=str, default=env_optimizer or 'adamw',
                        choices=['adamw', 'muon', 'adamuon', 'adafactor'],
                        help="Which optimizer to use for PyTorch training")

    env_muon_lr = _env_float('ARC_TORCH_MUON_LR')
    parser.add_argument('--muon_learning_rate', type=float, default=env_muon_lr,
                        help="Optional override for Muon parameter group learning rate")

    env_muon_momentum = _env_float('ARC_TORCH_MUON_MOMENTUM')
    parser.add_argument('--muon_momentum', type=float,
                        default=env_muon_momentum if env_muon_momentum is not None else 0.95,
                        help="Momentum hyperparameter for Muon optimizer")

    env_muon_exclude = _env_str('ARC_TORCH_MUON_EXCLUDE',
                                'bias,layernorm,norm,embedding,embeddings,lm_head')
    parser.add_argument('--muon_exclude_keywords', type=str,
                        default=env_muon_exclude,
                        help="Comma-separated substrings of parameter names to exclude from Muon; include 'none' to drop defaults")
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--save_steps', type=int, default=500)
    parser.add_argument('--logging_steps', type=int, default=100)
    parser.add_argument('--max_input_length', type=int, default=2048)
    parser.add_argument('--max_target_length', type=int, default=600)
    parser.add_argument('--enable_token_filtering', action='store_true', help="Enable token filtering (either early or during training)")
    parser.add_argument('--filter_tokens_early', action='store_true', help="When True, sequences were already filtered during dataset generation. When False, filter them here during training.")
    parser.add_argument('--use_mixed_precision', action='store_true')
    parser.add_argument('--use_gradient_checkpointing', action='store_true')
    parser.add_argument('--tokenizer_dropout_enabled', action='store_true', help="Enable tokenizer BPE dropout.")
    parser.add_argument('--tokenizer_dropout_rate', type=float, default=0.1, help="Rate for tokenizer BPE dropout.")
    parser.add_argument('--flash_attention_enabled', action='store_true', help="Enable Flash Attention for memory efficiency.")
    parser.add_argument('--flash_attention_require_fp16_bf16', action='store_true', default=True, help="Require fp16/bf16 for Flash Attention.")
    parser.add_argument('--flash_attention_fallback_on_error', action='store_true', default=True, help="Fall back to standard attention on Flash Attention errors.")
    parser.add_argument('--dataloader_num_workers', type=int, default=0)
    parser.add_argument('--use_bf16', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--label_smoothing', type=float, default=0.1, help="Label smoothing factor (standard CE)")
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help="Maximum gradient norm for clipping")
    parser.add_argument('--eval_strategy', type=str, default='no', choices=['steps', 'epoch', 'no'])
    parser.add_argument('--eval_steps', type=int, default=500, help="Evaluation frequency")
    parser.add_argument('--save_strategy', type=str, default='no', choices=['steps', 'epoch', 'no'])
    parser.add_argument('--max_steps', type=int, default=-1, help="Override total training steps (HF TrainingArguments max_steps)")
    parser.add_argument('--log_dir', type=str, default=None, help="Directory to write CSV logs for training")
    parser.add_argument('--run_id', type=str, default=None, help="Optional run identifier for log filenames")
    
    # Causal LM specific arguments
    parser.add_argument('--is_causal_lm', action='store_true', help="Whether model is causal LM (decoder-only)")
    parser.add_argument('--model_type', type=str, default='seq2seq', choices=['seq2seq', 'causal_lm'], help="Model type")
    parser.add_argument('--max_length', type=int, default=4096, help="Max length for causal LM models")
    parser.add_argument('--add_gradient_noise', action='store_true', help="Add gradient noise during training")
    parser.add_argument('--gradient_noise_scale', type=float, default=0.001, help="Scale of gradient noise")

    # Loss variants for high-precision outputs
    parser.add_argument('--loss_variant', type=str, default='standard', choices=['standard', 'focal'], help="Loss variant: standard (CE) or focal")
    parser.add_argument('--focal_gamma', type=float, default=2.0, help="Gamma for focal loss")
    parser.add_argument('--focal_alpha', type=float, default=0.25, help="Alpha for focal loss (None to disable)")
    parser.add_argument('--eos_weight', type=float, default=1.0, help="Extra weight for EOS tokens in labels")
    parser.add_argument('--position_weight_scheme', type=str, default='none', choices=['none','linear','exp'], help="Position-based token weighting scheme")
    parser.add_argument('--position_weight_max', type=float, default=1.0, help="Max weight at last token when using positional weighting")

    # Optional: 4-bit quantization controls (training is disabled by default)
    parser.add_argument('--allow_4bit_training', action='store_true', help="Allow loading model in 4-bit for training (advanced; may require LoRA/PEFT)")
    parser.add_argument('--install_bitsandbytes_if_missing', action='store_true', help="Attempt to auto-install bitsandbytes if not available")
    
    
    args = parser.parse_args()
    
    setup_timeout(args.timeout)
    
    try:
        print(f"LOSS_SETTINGS: variant={args.loss_variant} label_smoothing={args.label_smoothing} focal_gamma={args.focal_gamma} focal_alpha={args.focal_alpha} eos_weight={args.eos_weight} pos_scheme={args.position_weight_scheme} pos_max={args.position_weight_max}", flush=True)
        print(f"Loading model from {args.model_path}...", flush=True)
        print(f"Model type: {args.model_type}, Is causal LM: {args.is_causal_lm}", flush=True)
        
        # Get attention implementation setting from config
        attn_implementation = None
        try:
            model_settings = getattr(config, 'MODEL_SETTINGS', {}).get(args.model_path, {})
            attn_implementation = model_settings.get('general', {}).get('attn_implementation')
            if attn_implementation:
                print(f"Using attention implementation: {attn_implementation}", flush=True)
        except Exception as e:
            print(f"Could not retrieve attn_implementation from config: {e}", flush=True)
        
        # Prepare model loading kwargs
        model_kwargs = {}
        if attn_implementation:
            model_kwargs['attn_implementation'] = attn_implementation
        # Allow loading repositories with custom code implementations (e.g., Nemotron)
        model_kwargs['trust_remote_code'] = True

        # Per-model bitsandbytes config
        bnb_applied = False
        try:
            _ms = getattr(config, 'MODEL_SETTINGS', {}).get(args.model_path, {})
            _bb = (_ms.get('general', {}) or {}).get('bitsandbytes', {}) or {}
            want_4bit = bool(_bb.get('enabled') or _bb.get('load_in_4bit'))
            allow_install = bool(_bb.get('install_if_missing')) or bool(os.getenv('ARC_AUTO_INSTALL_BNB', '0') in ('1', 'true', 'True')) or bool(args.install_bitsandbytes_if_missing)
            allow_train_4bit = bool(_bb.get('allow_training')) or bool(args.allow_4bit_training)

            # Global runtime kill-switch via environment
            if os.getenv('ARC_DISABLE_BNB', '0').strip().lower() in ('1','true','yes','on'):
                want_4bit = False
                print("ARC_DISABLE_BNB set; skipping bitsandbytes for training.", flush=True)

            if want_4bit:
                # Require CUDA for bitsandbytes
                if not torch.cuda.is_available() or not getattr(torch.version, 'cuda', None):
                    print("bitsandbytes 4-bit requested but CUDA is unavailable; continuing without 4-bit.", flush=True)
                    want_4bit = False
            if want_4bit:
                if not allow_train_4bit:
                    print("bitsandbytes 4-bit requested in config, but disabled during training. Proceeding without 4-bit.", flush=True)
                else:
                    # Attempt to import/install BitsAndBytesConfig
                    def _ensure_bnb(allow_install_flag: bool) -> bool:
                        try:
                            from transformers import BitsAndBytesConfig  # noqa: F401
                            return True
                        except Exception:
                            if not allow_install_flag:
                                return False
                            try:
                                import subprocess
                                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=False)
                                from transformers import BitsAndBytesConfig  # noqa: F401
                                return True
                            except Exception:
                                return False

                    if _ensure_bnb(allow_install):
                        try:
                            from transformers import BitsAndBytesConfig
                            compute = str(_bb.get('compute_dtype', 'bfloat16')).lower()
                            dtype = torch.bfloat16 if compute in ('bfloat16', 'bf16') else torch.float16
                            quant_type = str(_bb.get('quant_type', 'nf4')).lower()
                            use_double = bool(_bb.get('use_double_quant', True))
                            dm = _bb.get('device_map', None)
                            if dm == 'auto':
                                device_map = {"": f"cuda:{os.getenv('LOCAL_RANK','0')}"} if torch.cuda.is_available() else None
                            elif isinstance(dm, dict):
                                device_map = dm
                            else:
                                device_map = {"": f"cuda:{os.getenv('LOCAL_RANK','0')}"} if torch.cuda.is_available() else None
                            qconf = BitsAndBytesConfig(
                                load_in_4bit=True,
                                bnb_4bit_compute_dtype=dtype,
                                bnb_4bit_quant_type=quant_type,
                                bnb_4bit_use_double_quant=use_double,
                            )
                            model_kwargs.update({
                                'quantization_config': qconf,
                                'device_map': device_map,
                                'torch_dtype': dtype,
                            })
                            bnb_applied = True
                            print(f"bitsandbytes 4-bit ENABLED for training load (dtype={dtype}, quant_type={quant_type}). Note: full training requires PEFT/LoRA.", flush=True)
                        except Exception as e:
                            print(f"bitsandbytes 4-bit configuration failed; continuing without it. Error: {e}", flush=True)
                    else:
                        print("bitsandbytes not available and/or installation failed; continuing without 4-bit.", flush=True)
        except Exception as e:
            print(f"bitsandbytes configuration lookup failed: {e}", flush=True)
        
        initial_model_type = args.model_type
        initial_is_causal = bool(args.is_causal_lm or args.model_type == 'causal_lm')
        base_config = None
        try:
            base_config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
            model_kwargs.setdefault('config', base_config)
            is_encoder_decoder = bool(getattr(base_config, "is_encoder_decoder", False))
            inferred_model_type = 'seq2seq' if is_encoder_decoder else 'causal_lm'
            if (not is_encoder_decoder) and not initial_is_causal:
                print("AutoConfig indicates decoder-only architecture; overriding model_type='causal_lm'", flush=True)
                args.model_type = 'causal_lm'
                args.is_causal_lm = True
            elif is_encoder_decoder and initial_is_causal:
                print("AutoConfig indicates encoder-decoder architecture; overriding model_type='seq2seq'", flush=True)
                args.model_type = 'seq2seq'
                args.is_causal_lm = False
            else:
                args.model_type = inferred_model_type
                args.is_causal_lm = not is_encoder_decoder
        except Exception as cfg_err:
            print(f"AutoConfig load failed for {args.model_path}: {cfg_err}", flush=True)

        def _retie_embeddings(mdl):
            try:
                if hasattr(mdl, 'tie_weights'):
                    mdl.tie_weights()
                    shared = getattr(mdl, 'shared', None)
                    enc = getattr(getattr(mdl, 'encoder', None), 'embed_tokens', None)
                    dec = getattr(getattr(mdl, 'decoder', None), 'embed_tokens', None)
                    for emb in (enc, dec):
                        if emb is None:
                            continue
                        weight = getattr(emb, 'weight', None)
                        if weight is None or getattr(weight, 'is_meta', False):
                            continue
                        if shared is not None and getattr(shared.weight, 'is_meta', False):
                            continue
                        if shared is not None and weight.data_ptr() != shared.weight.data_ptr():
                            setattr(emb, 'weight', shared.weight)
            except Exception as e:
                print(f"Warning: failed to retie embeddings: {e}", flush=True)

        def _resolve_config_for(model_id: str):
            if model_kwargs.get('config') is not None and model_id == args.model_path:
                return model_kwargs['config']
            try:
                return AutoConfig.from_pretrained(model_id, trust_remote_code=True)
            except Exception as e:
                print(f"Warning: AutoConfig load failed for {model_id}: {e}", flush=True)
                return base_config

        def _try_load(model_id: str):
            # Hint from_flax when local dir has only Flax weights
            def _should_from_flax(path: str) -> bool:
                try:
                    if os.path.isdir(path):
                        torch_files = (
                            'pytorch_model.bin', 'model.safetensors', 'pytorch_model.safetensors', 'model.bin'
                        )
                        has_torch = any(os.path.exists(os.path.join(path, f)) for f in torch_files)
                        has_flax = os.path.exists(os.path.join(path, 'flax_model.msgpack'))
                        return (not has_torch) and has_flax
                except Exception:
                    return False
                return False

            if _should_from_flax(model_id):
                model_kwargs['from_flax'] = True
                model_kwargs.setdefault('low_cpu_mem_usage', False)
                print("No PyTorch weights detected; attempting from_flax=True", flush=True)

            need_weight_retie = bool(model_kwargs.get('from_flax'))
            torch_weight_files = (
                'pytorch_model.bin',
                'model.safetensors',
                'pytorch_model.safetensors',
                'model.bin',
            )
            has_torch_weights = any(os.path.exists(os.path.join(model_id, f)) for f in torch_weight_files)

            if args.is_causal_lm or args.model_type == 'causal_lm':
                manual_flax = bool(model_kwargs.get('from_flax')) and not has_torch_weights
                if manual_flax:
                    try:
                        from transformers import FlaxAutoModelForCausalLM

                        flax_model = FlaxAutoModelForCausalLM.from_pretrained(model_id)
                        cfg = _resolve_config_for(model_id) or AutoConfig.from_pretrained(model_id, trust_remote_code=True)
                        mdl = AutoModelForCausalLM.from_config(cfg)
                        load_flax_weights_in_pytorch_model(mdl, flax_model.params)
                        del flax_model
                        _retie_embeddings(mdl)
                        print("Loaded causal LM via manual Flax→PyTorch conversion", flush=True)
                    except Exception as e:
                        print(f"Manual Flax→PyTorch causal load failed: {e}", flush=True)
                        raise
                else:
                    try:
                        mdl = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
                    except Exception as e:
                        if not model_kwargs.get('from_flax'):
                            print(f"Causal LM load failed, retrying with from_flax=True: {e}", flush=True)
                            mdl = AutoModelForCausalLM.from_pretrained(model_id, from_flax=True, **model_kwargs)
                        else:
                            raise
                    if need_weight_retie:
                        _retie_embeddings(mdl)
                print("Loaded causal LM (decoder-only) model", flush=True)
            else:
                manual_flax = bool(model_kwargs.get('from_flax')) and not has_torch_weights
                if manual_flax:
                    try:
                        from transformers import FlaxAutoModelForSeq2SeqLM

                        flax_model = FlaxAutoModelForSeq2SeqLM.from_pretrained(model_id)
                        cfg = _resolve_config_for(model_id) or AutoConfig.from_pretrained(model_id, trust_remote_code=True)
                        mdl = AutoModelForSeq2SeqLM.from_config(cfg)
                        load_flax_weights_in_pytorch_model(mdl, flax_model.params)
                        del flax_model
                        _retie_embeddings(mdl)
                        print("Loaded seq2seq model via manual Flax→PyTorch conversion", flush=True)
                    except Exception as e:
                        print(f"Manual Flax→PyTorch seq2seq load failed: {e}", flush=True)
                        raise
                else:
                    try:
                        mdl = AutoModelForSeq2SeqLM.from_pretrained(model_id, **model_kwargs)
                    except Exception as e:
                        if not model_kwargs.get('from_flax'):
                            print(f"Seq2Seq load failed, retrying with from_flax=True: {e}", flush=True)
                            mdl = AutoModelForSeq2SeqLM.from_pretrained(model_id, from_flax=True, **model_kwargs)
                        else:
                            raise
                    if need_weight_retie:
                        _retie_embeddings(mdl)
                print("Loaded seq2seq (encoder-decoder) model", flush=True)

            sp_kwargs = {}
            if args.tokenizer_dropout_enabled and args.tokenizer_dropout_rate > 0.0:
                sp_kwargs = {"enable_sampling": True, "alpha": args.tokenizer_dropout_rate}
                print(f"Tokenizer BPE dropout enabled with rate (alpha): {args.tokenizer_dropout_rate}. Passing sp_model_kwargs: {sp_kwargs}")
            tok = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True,
                **(sp_kwargs if sp_kwargs else {})
            )
            return mdl, tok

        model = None
        tokenizer = None
        label_tokenizer = None
        target_model_id = args.model_path
        try:
            model, tokenizer = _try_load(target_model_id)
        except Exception as e:
            emsg = str(e)
            needs_fallback = (
                'Repository Not Found' in emsg or
                'Unauthorized' in emsg or
                'is not a valid model identifier' in emsg
            )
            is_tiny_t5 = isinstance(target_model_id, str) and 'sshleifer/tiny-t5' in target_model_id
            if needs_fallback and is_tiny_t5:
                fb = os.getenv('ARC_FALLBACK_MODEL_ID', 't5-small')
                print(f"Model load failed for {target_model_id} due to hub access (\"{emsg.splitlines()[0]}\"). Falling back to '{fb}'.", flush=True)
                try:
                    model, tokenizer = _try_load(fb)
                    target_model_id = fb
                except Exception:
                    # Re-raise original to preserve context
                    raise
            else:
                raise

        # When tokenizer dropout is enabled we keep a deterministic copy for labels/targets.
        label_tokenizer = tokenizer
        dropout_active = (
            args.tokenizer_dropout_enabled
            and args.tokenizer_dropout_rate > 0.0
            and not (args.is_causal_lm or args.model_type == 'causal_lm')
        )
        if dropout_active:
            try:
                label_tokenizer = AutoTokenizer.from_pretrained(
                    target_model_id,
                    trust_remote_code=True,
                    use_fast=getattr(tokenizer, 'is_fast', False)
                )
                # Mirror padding configuration so label padding stays consistent.
                try:
                    label_tokenizer.padding_side = getattr(tokenizer, 'padding_side', label_tokenizer.padding_side)
                except Exception:
                    pass
                if getattr(tokenizer, 'pad_token', None) is not None and getattr(label_tokenizer, 'pad_token', None) is None:
                    label_tokenizer.pad_token = tokenizer.pad_token
                print("Tokenizer dropout enabled; using deterministic tokenizer for targets.", flush=True)
            except Exception as e:
                print(f"Warning: failed to create dropout-free tokenizer for targets ({e}). Falling back to shared tokenizer.", flush=True)
                label_tokenizer = tokenizer

        # Fix padding token for causal LM models
        if args.is_causal_lm or args.model_type == 'causal_lm':
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                print(f"Set pad_token to eos_token for causal LM: {tokenizer.pad_token}")
            tokenizer.padding_side = 'left'
            print(f"Set padding_side to 'left' for decoder-only model")
        
        print(f"Tokenizer pad token ID: {tokenizer.pad_token_id}")
        print(f"Tokenizer EOS token ID: {tokenizer.eos_token_id}")
        
        if not (args.is_causal_lm or args.model_type == 'causal_lm'):
            print(f"Model decoder start token ID: {model.config.decoder_start_token_id}")        
        
        # Apply Flash Attention if enabled and supported
        flash_enabled = hasattr(args, 'flash_attention_enabled') and args.flash_attention_enabled
        
        if flash_enabled:
            print(f"Attempting to enable Flash Attention...", flush=True)
            try:
                # Import the enable function with multiple fallback strategies
                enable_flash_attention_for_model = None
                
                # Strategy 1: Direct module import
                try:
                    from modules.flash_attention_patch import enable_flash_attention_for_model
                    print("✓ Flash Attention module imported successfully (modules.flash_attention_patch)", flush=True)
                except ImportError as e1:
                    print(f"Import attempt 1 failed: {e1}", flush=True)
                    
                    # Strategy 2: src.modules import
                    try:
                        from src.modules.flash_attention_patch import enable_flash_attention_for_model
                        print("✓ Flash Attention module imported successfully (src.modules.flash_attention_patch)", flush=True)
                    except ImportError as e2:
                        print(f"Import attempt 2 failed: {e2}", flush=True)
                        
                        # Strategy 3: Path manipulation and direct import
                        try:
                            # Try to add various possible paths for Kaggle environment
                            possible_paths = [
                                '/kaggle/working/src/modules',
                                os.path.join(os.path.dirname(os.path.dirname(__file__)), 'modules'),
                                os.path.dirname(__file__),  # Same directory as training_worker
                                '/kaggle/working/src',
                            ]
                            
                            for src_path in possible_paths:
                                if os.path.exists(src_path) and src_path not in sys.path:
                                    sys.path.insert(0, src_path)
                                    print(f"Added to sys.path: {src_path}", flush=True)
                            
                            print(f"Current working directory: {os.getcwd()}", flush=True)
                            print(f"__file__ location: {__file__}", flush=True)
                            
                            # Try the import again
                            from flash_attention_patch import enable_flash_attention_for_model
                            print("✓ Flash Attention module imported successfully (flash_attention_patch)", flush=True)
                        except ImportError as e3:
                            print(f"⚠ All Flash Attention import strategies failed. Final error: {e3}", flush=True)
                            print("Flash Attention will be disabled for this training session", flush=True)
                            enable_flash_attention_for_model = None
                
                # If we successfully imported the function, try to apply it
                if enable_flash_attention_for_model is not None:
                    optimized_config = {
                        'flash_attention': {
                            'enabled': flash_enabled,
                            'require_fp16_bf16': getattr(args, 'flash_attention_require_fp16_bf16', True),
                            'fallback_on_error': getattr(args, 'flash_attention_fallback_on_error', True),
                        },
                        'model_type': args.model_type
                    }
                    success = enable_flash_attention_for_model(model, optimized_config)
                    if success:
                        print("✓ Optimized attention ENABLED for training - will use best available backend", flush=True)
                    else:
                        print("⚠ Optimized attention could NOT be enabled - using standard attention", flush=True)
                else:
                    print("⚠ Optimized attention module could not be imported - using standard attention", flush=True)
                    
            except Exception as e:
                print(f"⚠ Flash Attention setup failed with unexpected error: {e}", flush=True)
                print("Using standard attention as fallback", flush=True)
        else:
            print("Optimized attention disabled in configuration - using standard attention", flush=True)
        
        # If 4-bit quantization was applied with device_map, avoid redundant to(device)
        if not bnb_applied or ('device_map' not in model_kwargs or model_kwargs.get('device_map') is None):
            if torch.cuda.is_available():
                device = f"cuda:{os.getenv('LOCAL_RANK','0')}"
                # Handle meta tensors properly when moving to device
                try:
                    model.to(device)
                except NotImplementedError as e:
                    if "Cannot copy out of meta tensor" in str(e):
                        print(f"Model has meta tensors, using to_empty() instead of to()", flush=True)
                        model = model.to_empty(device=device)
                    else:
                        raise

        # Trainer will handle enabling gradient checkpointing on the model based on TrainingArguments
        # Manual enabling here can sometimes conflict if not perfectly aligned.
        if args.use_gradient_checkpointing:
            if hasattr(model, 'gradient_checkpointing_enable'):
                model.gradient_checkpointing_enable()
                print("Enabled model.gradient_checkpointing_enable()", flush=True)
            if hasattr(model, 'encoder') and hasattr(model.encoder, 'gradient_checkpointing'):
                model.encoder.gradient_checkpointing = True
            if hasattr(model, 'decoder') and hasattr(model.decoder, 'gradient_checkpointing'):
                model.decoder.gradient_checkpointing = True
        
        print(f"Loading dataset from {args.train_data_path}...", flush=True)
        # Import load_from_disk locally to avoid JAX initialization at module level
        from datasets import load_from_disk
        full_dataset = load_from_disk(args.train_data_path)
        
        if 'train' in full_dataset:
            train_dataset = full_dataset['train']
            eval_dataset = full_dataset.get('test', None)
        else:
            train_dataset = full_dataset
            eval_dataset = None
            
        # Create proper validation split if needed (only if eval_strategy != 'no')
        if args.eval_strategy != 'no' and (eval_dataset is None or len(eval_dataset) == 0):
            # Use 5-10% of training data for validation, minimum 50 samples
            eval_size = max(50, min(int(0.1 * len(train_dataset)), 500))
            eval_indices = list(range(min(eval_size, len(train_dataset))))
            eval_dataset = train_dataset.select(eval_indices)
            # Remove eval samples from training set to prevent data leakage
            train_indices = list(range(len(eval_indices), len(train_dataset)))
            train_dataset = train_dataset.select(train_indices)
        elif args.eval_strategy == 'no':
            eval_dataset = None
        
        # Default log_dir if not provided: ARC_TRAINING_LOG_DIR or ARC_LOG_DIR/training_logs or ./training_logs
        if not args.log_dir:
            args.log_dir = os.environ.get('ARC_TRAINING_LOG_DIR') or (
                os.environ.get('ARC_LOG_DIR') and os.path.join(os.environ.get('ARC_LOG_DIR'), 'training_logs')
            ) or 'training_logs'

        print(f"Train dataset size: {len(train_dataset)}", flush=True)
        if eval_dataset is not None:
            print(f"Eval dataset size: {len(eval_dataset)} {'(minimal for TTT)' if len(eval_dataset) <= 10 else ''}", flush=True)
        else:
            print("Eval dataset: None (evaluation disabled)", flush=True)
        _log_refine_dataset_stats(train_dataset, "train")
        if eval_dataset is not None:
            _log_refine_dataset_stats(eval_dataset, "eval")

        def preprocess_function_seq2seq(examples):
            """Preprocess function for seq2seq models with proper tokenization and optional filtering."""
            inputs = examples["prompt"]
            targets = examples["correct_answer"]
            
            try:
                # If token filtering is enabled and early filtering is disabled, check lengths before tokenization to filter out
                if args.enable_token_filtering and not args.filter_tokens_early:
                    # First tokenize without truncation to get actual lengths
                    test_inputs = tokenizer(inputs, truncation=False, padding=False)
                    test_targets = label_tokenizer(targets, truncation=False, padding=False)
                    
                    # Create masks for sequences that fit within limits
                    input_lengths = [len(inp) for inp in test_inputs["input_ids"]]
                    target_lengths = [len(tgt) for tgt in test_targets["input_ids"]]
                    
                    valid_mask = [
                        inp_len <= args.max_input_length and tgt_len <= args.max_target_length
                        for inp_len, tgt_len in zip(input_lengths, target_lengths)
                    ]
                    
                    # Filter to only valid sequences
                    if not any(valid_mask):
                        # All sequences are too long, return empty batch
                        return {"input_ids": [], "attention_mask": [], "labels": [], "is_refine": []}
                    
                    # Filter inputs and targets
                    inputs = [inp for inp, valid in zip(inputs, valid_mask) if valid]
                    targets = [tgt for tgt, valid in zip(targets, valid_mask) if valid]
                    
                    if len(inputs) < len(examples["prompt"]):
                        filtered_count = len(examples["prompt"]) - len(inputs)
                        print(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Filtered {filtered_count} sequences exceeding token limits", flush=True)

                # Tokenize inputs (with truncation as fallback)
                model_inputs = tokenizer(
                    inputs,
                    max_length=args.max_input_length,
                    truncation=True,
                    padding=False
                )
                refine_flags = compute_refine_flags(inputs)

                # Tokenize targets properly - use the targets directly, not text_target
                # text_target is for models with separate encoder/decoder vocabularies
                target_ctx = (
                    label_tokenizer.as_target_tokenizer()
                    if hasattr(label_tokenizer, 'as_target_tokenizer')
                    else nullcontext()
                )
                with target_ctx:
                    labels_batch = label_tokenizer(
                        targets,
                        max_length=args.max_target_length,
                        truncation=True,
                        padding=False
                    )["input_ids"]

                # Replace padding token id's in labels with -100 for proper loss computation
                pad_id = label_tokenizer.pad_token_id if label_tokenizer.pad_token_id is not None else tokenizer.pad_token_id
                labels = [[(l if pad_id is None or l != pad_id else -100) for l in label] for label in labels_batch]
                model_inputs["labels"] = labels
                model_inputs["is_refine"] = refine_flags
                return model_inputs
                
            except Exception as e:
                logger.error(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Error during tokenization: {e}")
                if inputs:
                    logger.error(f"Input sample: {inputs[0][:500]}")
                if targets:
                    logger.error(f"Target sample: {targets[0][:500]}")
                raise

        def preprocess_function_causal_lm(examples):
            """Preprocess function for causal LM models."""
            inputs = examples["prompt"]
            targets = examples["correct_answer"]
            
            try:
                # For causal LM, combine input and target into single sequence
                # Default format: "<prompt> Output: <target>"
                # Special case for Refiner prompts: if input already ends with
                # "... |||  refine: <<<DRAFT>>> ... <<<END_DRAFT>>> final:",
                # then append target directly to preserve exact pretraining tokens.
                combined_texts = []
                prompt_lengths = []
                refine_flags = []

                for inp, tgt in zip(inputs, targets):
                    # Shared helper keeps refine formatting aligned with seq2seq logic
                    combined_text, prompt_with_template, is_refine = prepare_causal_prompt_with_target(inp, tgt)

                    combined_texts.append(combined_text)
                    prompt_tokens = tokenizer(prompt_with_template, add_special_tokens=False)["input_ids"]
                    prompt_lengths.append(len(prompt_tokens))
                    refine_flags.append(1 if is_refine else 0)
                
                # Tokenize combined sequences with padding=False (will be handled by data collator)
                model_inputs = tokenizer(
                    combined_texts,
                    max_length=args.max_length,
                    truncation=True,
                    padding=False,
                    return_tensors=None  # Keep as lists for now
                )
                
                # Create labels with proper masking
                labels = []
                for i, (input_ids, prompt_length) in enumerate(zip(model_inputs["input_ids"], prompt_lengths)):
                    # Copy input_ids to create labels
                    label = input_ids.copy()
                    
                    # Mask prompt tokens (set to -100 to ignore in loss)
                    for j in range(min(prompt_length, len(label))):
                        label[j] = -100
                    
                    labels.append(label)
                
                model_inputs["labels"] = labels
                model_inputs["is_refine"] = refine_flags
                return model_inputs
                
            except Exception as e:
                logger.error(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Error during causal LM tokenization: {e}")
                if inputs:
                    logger.error(f"Input sample: {inputs[0][:500]}")
                if targets:
                    logger.error(f"Target sample: {targets[0][:500]}")
                raise
        
        # Choose appropriate preprocessing function
        if args.is_causal_lm or args.model_type == 'causal_lm':
            preprocess_function = preprocess_function_causal_lm
        else:
            preprocess_function = preprocess_function_seq2seq
        
        print("Preprocessing datasets...", flush=True)
        train_remove_cols = [col for col in ["prompt", "correct_answer"] if col in train_dataset.column_names]
        
        tokenized_train = train_dataset.map(
            preprocess_function, 
            batched=True,
            remove_columns=train_remove_cols,
            desc="Preprocessing Train Data"
        )
        
        if eval_dataset is not None:
            eval_remove_cols = [col for col in ["prompt", "correct_answer"] if col in eval_dataset.column_names]
            tokenized_eval = eval_dataset.map(
                preprocess_function, 
                batched=True,
                remove_columns=eval_remove_cols,
                desc="Preprocessing Eval Data"
            )
        else:
            tokenized_eval = None
        
        actual_fp16_enabled = args.use_mixed_precision and not args.use_bf16 and not torch.cuda.is_bf16_supported()
        actual_bf16_enabled = args.use_bf16 or (args.use_mixed_precision and torch.cuda.is_bf16_supported())

        # Choose appropriate data collator
        if args.is_causal_lm or args.model_type == 'causal_lm':
            # Use a custom data collator that handles labels properly for causal LM
            from dataclasses import dataclass
            from typing import Any, Dict, List, Union
            
            @dataclass
            class DataCollatorForCausalLM:
                tokenizer: Any
                pad_to_multiple_of: Optional[int] = None
                return_tensors: str = "pt"
                
                def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
                    # Extract input_ids and labels
                    input_ids = [feature["input_ids"] for feature in features]
                    labels = [feature["labels"] for feature in features]
                    refine_flags = [feature.get("is_refine", 0) for feature in features]
                    
                    # Pad input_ids and labels to the same length
                    batch = self.tokenizer.pad(
                        {"input_ids": input_ids},
                        padding=True,
                        pad_to_multiple_of=self.pad_to_multiple_of,
                        return_tensors=self.return_tensors
                    )
                    
                    # Pad labels separately to match input_ids length
                    max_length = batch["input_ids"].shape[1]
                    padded_labels = []
                    for label in labels:
                        padded_label = label + [-100] * (max_length - len(label))
                        padded_labels.append(padded_label)
                    
                    batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)
                    batch["is_refine"] = torch.tensor(refine_flags, dtype=torch.float32)
                    return batch
            
            data_collator = DataCollatorForCausalLM(
                tokenizer=tokenizer,
                pad_to_multiple_of=8 if actual_bf16_enabled or actual_fp16_enabled else None,
                return_tensors="pt"
            )
        else:
            data_collator = DataCollatorForSeq2Seq(
                tokenizer=tokenizer,
                model=model,
                label_pad_token_id=-100,  # Use -100 for proper loss computation
                pad_to_multiple_of=8 if actual_bf16_enabled or actual_fp16_enabled else None,
                return_tensors="pt"
            )
        
        # Training Arguments matching the working notebook structure
        use_gc = args.use_gradient_checkpointing
        use_bf16 = actual_bf16_enabled
        use_fp16 = actual_fp16_enabled

        gc_kwargs = {}
        if use_gc:
            # DDP requires non-reentrant gradient checkpointing
            gc_kwargs['use_reentrant'] = False
            print(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Enabling non-reentrant gradient checkpointing.", flush=True)

        training_args_dict = {
            "output_dir": args.reload_path,
            "num_train_epochs": args.num_train_epochs,
            "max_steps": args.max_steps if (args.max_steps is not None and args.max_steps > 0) else -1,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "per_device_eval_batch_size": args.per_device_eval_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "gradient_checkpointing": use_gc,
            "fp16": use_fp16,
            "bf16": use_bf16,
#            "ddp_find_unused_parameters": False if use_gc else None,
            "ddp_find_unused_parameters": True if use_gc else None,
            "logging_strategy": "steps",
            "logging_steps": args.logging_steps,
            "eval_strategy": args.eval_strategy,
            "eval_steps": args.eval_steps if args.eval_strategy == 'steps' else None,
            "save_strategy": args.save_strategy,
            "save_steps": args.save_steps if args.save_strategy == 'steps' else None,
            "save_total_limit": 2 if args.save_strategy != 'no' else 0,
            "load_best_model_at_end": args.eval_strategy != 'no' and args.save_strategy != 'no',
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "report_to": "none",
            "seed": args.seed,
            "data_seed": args.seed,
            "dataloader_num_workers": args.dataloader_num_workers,
            "dataloader_pin_memory": True,
            "remove_unused_columns": False,
            "prediction_loss_only": True,  # Only compute loss during evaluation
        }
        
        if use_gc:
            training_args_dict["gradient_checkpointing_kwargs"] = gc_kwargs
        
        # Print final settings for these critical args
        print(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Final TrainingArguments settings:", flush=True)
        # print(f"  gradient_checkpointing: {training_args_dict['gradient_checkpointing']}", flush=True)
        # print(f"  ddp_find_unused_parameters: {training_args_dict['ddp_find_unused_parameters']}", flush=True)

        # Use appropriate training arguments and trainer based on model type
        if args.is_causal_lm or args.model_type == 'causal_lm':
            training_args = TrainingArguments(**training_args_dict)
            
            # Create a causal LM trainer (extended from base Trainer)
            class EnhancedCausalLMTrainer(Trainer):
                def __init__(self, max_grad_norm=1.0, add_gradient_noise=False, gradient_noise_scale=0.001,
                             loss_variant: str = 'standard', label_smoothing: float = 0.0,
                             focal_gamma: float = 2.0, focal_alpha: Optional[float] = 0.25,
                             eos_weight: float = 1.0, position_weight_scheme: str = 'none', position_weight_max: float = 1.0,
                             optimizer_choice: str = 'adamw', muon_learning_rate: Optional[float] = None,
                             muon_momentum: float = 0.95, muon_exclude_keywords: Optional[Iterable[str] | str] = None,
                             **kwargs):
                    super().__init__(**kwargs)
                    self.max_grad_norm = max_grad_norm
                    self.add_gradient_noise = add_gradient_noise
                    self.gradient_noise_scale = gradient_noise_scale
                    self.loss_variant = (loss_variant or 'standard').lower()
                    self.label_smoothing = float(label_smoothing)
                    self.focal_gamma = float(focal_gamma)
                    self.focal_alpha = float(focal_alpha) if focal_alpha is not None else None
                    self.eos_weight = float(eos_weight)
                    self.position_weight_scheme = (position_weight_scheme or 'none').lower()
                    self.position_weight_max = float(position_weight_max)
                    self.optimizer_choice = (optimizer_choice or 'adamw').lower()
                    self.muon_learning_rate = muon_learning_rate
                    self.muon_momentum = float(muon_momentum)
                    self.muon_exclude_keywords = _normalize_muon_exclusions(muon_exclude_keywords)

                def create_optimizer(self):
                    if self.optimizer is None:
                        use_muon = self.optimizer_choice == 'muon'
                        muon_params, adam_decay, adam_no_decay = _group_parameters_for_optimizer(
                            self,
                            use_muon=use_muon,
                            exclude_keywords=self.muon_exclude_keywords,
                        )
                        if use_muon:
                            muon_lr = self.muon_learning_rate if self.muon_learning_rate is not None else self.args.learning_rate
                            self.optimizer = _create_muon_optimizer(
                                self,
                                muon_params=muon_params,
                                adam_decay=adam_decay,
                                adam_no_decay=adam_no_decay,
                                muon_lr=muon_lr,
                                muon_momentum=self.muon_momentum,
                            )
                        else:
                            self.optimizer = _create_adamw_optimizer(
                                self,
                                adam_decay=adam_decay,
                                adam_no_decay=adam_no_decay,
                            )
                    return self.optimizer

                def compute_loss(self, model, inputs, return_outputs=False):
                    inputs = self._prepare_inputs(inputs)
                    outputs = model(**{k: v for k, v in inputs.items() if k != 'labels'})
                    logits = outputs.logits
                    labels = inputs.get('labels')
                    if labels is None:
                        return super().compute_loss(model, inputs, return_outputs)

                    if self.loss_variant == 'focal':
                        per_token = _token_focal_loss(logits, labels, gamma=self.focal_gamma, alpha=self.focal_alpha)
                    else:
                        per_token = _token_ce_loss(logits, labels, label_smoothing=self.label_smoothing)
                    proc = getattr(self, 'processing_class', None)
                    if proc is None:
                        proc = getattr(self, 'tokenizer', None)
                    weights = _compute_tokenwise_weights(labels, proc,
                                                         eos_weight=self.eos_weight,
                                                         pos_scheme=self.position_weight_scheme,
                                                         pos_max=self.position_weight_max)
                    weighted = per_token * weights
                    denom = torch.clamp(weights.sum(), min=1.0)
                    loss = weighted.sum() / denom
                    if return_outputs:
                        outputs.loss = loss
                        return (loss, outputs)
                    return loss
                
                def training_step(self, model, inputs, num_items_in_batch=None):
                    """Training step with gradient clipping for causal LM."""
                    model.train()
                    inputs = self._prepare_inputs(inputs)
                    
                    with self.compute_loss_context_manager():
                        loss = self.compute_loss(model, inputs)
                        
                    if self.args.n_gpu > 1:
                        loss = loss.mean()
                        
                    if self.args.gradient_accumulation_steps > 1 and not self.deepspeed:
                        loss = loss / self.args.gradient_accumulation_steps
                        
                    self.accelerator.backward(loss)
                    
                    # Add gradient noise if enabled
                    if self.add_gradient_noise and self.gradient_noise_scale > 0:
                        for param in model.parameters():
                            if param.grad is not None:
                                noise = torch.randn_like(param.grad) * self.gradient_noise_scale
                                param.grad.add_(noise)
                        
                    # Apply gradient clipping
                    if self.max_grad_norm > 0:
                        if hasattr(self.accelerator, 'clip_grad_norm_'):
                            self.accelerator.clip_grad_norm_(model.parameters(), self.max_grad_norm)
                        else:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
                            
                    return loss.detach() / self.args.gradient_accumulation_steps
            
            # Build common kwargs
            _trainer_common = dict(
                model=model,
                args=training_args,
                train_dataset=tokenized_train,
                eval_dataset=tokenized_eval,
                data_collator=data_collator,
                max_grad_norm=args.max_grad_norm,
                add_gradient_noise=args.add_gradient_noise,
                gradient_noise_scale=args.gradient_noise_scale,
                loss_variant=args.loss_variant,
                label_smoothing=args.label_smoothing,
                focal_gamma=args.focal_gamma,
                focal_alpha=(None if args.focal_alpha is None else args.focal_alpha),
                eos_weight=args.eos_weight,
                position_weight_scheme=args.position_weight_scheme,
                position_weight_max=args.position_weight_max,
                optimizer_choice=args.optimizer,
                muon_learning_rate=args.muon_learning_rate,
                muon_momentum=args.muon_momentum,
                muon_exclude_keywords=args.muon_exclude_keywords,
            )
            # Prefer new HF API: processing_class over tokenizer
            try:
                trainer = EnhancedCausalLMTrainer(processing_class=tokenizer, **_trainer_common)
            except TypeError as e:
                if 'processing_class' in str(e):
                    # Older HF: create without tokenizer arg to avoid deprecation warnings
                    trainer = EnhancedCausalLMTrainer(**_trainer_common)
                    # Attach processor/tokenizer post-init
                    if hasattr(trainer, 'processing_class'):
                        setattr(trainer, 'processing_class', tokenizer)
                    elif hasattr(trainer, 'tokenizer'):
                        setattr(trainer, 'tokenizer', tokenizer)
                else:
                    raise
        else:
            training_args = Seq2SeqTrainingArguments(**training_args_dict)
            
            _trainer_common = dict(
                model=model,
                args=training_args,
                train_dataset=tokenized_train,
                eval_dataset=tokenized_eval,  # Will be None if eval_strategy is 'no'
                data_collator=data_collator,
                label_smoothing=args.label_smoothing,
                max_grad_norm=args.max_grad_norm,
                add_gradient_noise=args.add_gradient_noise,
                gradient_noise_scale=args.gradient_noise_scale,
                loss_variant=args.loss_variant,
                focal_gamma=args.focal_gamma,
                focal_alpha=(None if args.focal_alpha is None else args.focal_alpha),
                eos_weight=args.eos_weight,
                position_weight_scheme=args.position_weight_scheme,
                position_weight_max=args.position_weight_max,
                optimizer_choice=args.optimizer,
                muon_learning_rate=args.muon_learning_rate,
                muon_momentum=args.muon_momentum,
                muon_exclude_keywords=args.muon_exclude_keywords,
            )
            try:
                trainer = EnhancedSeq2SeqTrainer(processing_class=tokenizer, **_trainer_common)
            except TypeError as e:
                if 'processing_class' in str(e):
                    # Older HF: create without tokenizer arg to avoid deprecation warnings
                    trainer = EnhancedSeq2SeqTrainer(**_trainer_common)
                    if hasattr(trainer, 'processing_class'):
                        setattr(trainer, 'processing_class', tokenizer)
                    elif hasattr(trainer, 'tokenizer'):
                        setattr(trainer, 'tokenizer', tokenizer)
                else:
                    raise
        
        logger.info("Starting training...")
        
        # Set random seeds for reproducibility
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
            
        # Attach CSV logging callback if requested
        class CSVLoggingCallback(TrainerCallback):
            def __init__(self, out_dir: Optional[str], model_name: str, lr: float, context_size: int, run_id: Optional[str]):
                self.enabled = bool(out_dir)
                if not self.enabled:
                    return
                os.makedirs(out_dir, exist_ok=True)
                ts = time.strftime('%Y%m%d_%H%M%S')
                safe_model = model_name.replace('/', '_')
                self.step_log_path = os.path.join(out_dir, f"training_steps_{run_id or ts}_{safe_model}.csv")
                self.overall_path = os.path.join(out_dir, "training_overall.csv")
                self.header_written = os.path.exists(self.step_log_path)
                self.meta = {
                    'model_name': model_name,
                    'learning_rate': lr,
                    'context_size': context_size,
                    'run_id': run_id or ts,
                }

            def on_log(self, args, state, control, logs=None, **kwargs):
                if not self.enabled or not logs:
                    return
                row = {
                    'timestamp': time.time(),
                    'step': state.global_step,
                    'loss': logs.get('loss', logs.get('train_loss')),
                    'learning_rate': logs.get('learning_rate'),
                    'epoch': logs.get('epoch'),
                    **self.meta
                }
                try:
                    import csv
                    write_header = not os.path.exists(self.step_log_path)
                    with open(self.step_log_path, 'a', newline='') as f:
                        w = csv.DictWriter(f, fieldnames=list(row.keys()))
                        if write_header:
                            w.writeheader()
                        w.writerow(row)
                except Exception as e:
                    print(f"Warning: failed writing step CSV log: {e}", flush=True)

        # Prepare callback
        context_size = args.max_length if (args.is_causal_lm or args.model_type == 'causal_lm') else args.max_input_length
        cb = CSVLoggingCallback(args.log_dir, os.path.basename(args.model_path), float(args.learning_rate), int(context_size), args.run_id)
        if getattr(cb, 'enabled', False):
            trainer.add_callback(cb)

        try:
            train_result = trainer.train()
            logger.info("Training completed successfully")
            
            # Log training metrics
            if hasattr(train_result, 'metrics'):
                for key, value in train_result.metrics.items():
                    logger.info(f"{key}: {value}")
                    
        except Exception as e:
            logger.error(f"Training failed: {e}")
            traceback.print_exc()
            raise
        
        # Save Final Model (Trainer handles saving only on rank 0 in DDP)
        print(f"Saving final model to {args.reload_path} (only on rank 0)...", flush=True)
        trainer.save_model()  # Saves to args.output_dir (which is args.reload_path)

        # Save tokenizer separately only on main process (rank 0)
        if hasattr(trainer, 'is_world_process_zero') and trainer.is_world_process_zero():
            print(f"Saving tokenizer to {args.reload_path} (rank 0)...", flush=True)
            tokenizer.save_pretrained(args.reload_path)
            print("Tokenizer saved (rank 0).", flush=True)
        elif not hasattr(trainer, 'is_world_process_zero'):
            # Fallback for non-distributed case
            tokenizer.save_pretrained(args.reload_path)
        
        import glob
        checkpoint_dirs = glob.glob(os.path.join(args.reload_path, "checkpoint-*"))
        if checkpoint_dirs:
            try:
                from . import config as _config_mod
            except ImportError:
                # Handle case when script is run directly (not as module)
                import config as _config_mod
            if _config_mod.PRESERVE_FINETUNED_MODEL:
                print(f"Preservation enabled; leaving {len(checkpoint_dirs)} checkpoint dirs intact in {args.reload_path}.", flush=True)
            else:
                for checkpoint_dir in checkpoint_dirs:
                    try:
                        import shutil
                        shutil.rmtree(checkpoint_dir)
                        print(f"Cleaned up checkpoint directory: {checkpoint_dir}", flush=True)
                    except Exception as e:
                        print(f"Warning: Could not clean up {checkpoint_dir}: {e}", flush=True)
        
        # Write overall CSV row if requested
        if args.log_dir:
            try:
                import csv
                os.makedirs(args.log_dir, exist_ok=True)
                overall_path = os.path.join(args.log_dir, "training_overall.csv")
                metrics = {}
                if 'train_result' in locals() and hasattr(train_result, 'metrics'):
                    metrics = dict(train_result.metrics)
                row = {
                    'timestamp': time.time(),
                    'model_name': os.path.basename(args.model_path),
                    'run_id': args.run_id or '',
                    'learning_rate': args.learning_rate,
                    'context_size': context_size,
                    'global_steps': getattr(trainer.state, 'global_step', None),
                    **{k: metrics.get(k) for k in sorted(metrics.keys())}
                }
                with open(overall_path, 'a', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(row.keys()))
                    if f.tell() == 0:
                        w.writeheader()
                    w.writerow(row)
            except Exception as e:
                print(f"Warning: failed writing overall CSV log: {e}", flush=True)

        print("Training completed successfully!", flush=True)
        
    except Exception as e:
        print(f"Training failed: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
    finally:
        signal.alarm(0)

if __name__ == "__main__":
    main()
