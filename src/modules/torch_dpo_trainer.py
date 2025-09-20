#!/usr/bin/env python3
"""torch_dpo_trainer.py

Lightweight PyTorch implementation of Direct Preference Optimization (DPO) for
seq2seq models, used in TTRL when running on GPU/CPU (non-TPU).

Key features:
- True DPO when a reference model is provided (Rafailov et al., 2023).
- Reference-free fallback (length-normalized log-probs) similar in spirit to SimPO/ORPO variants.
- Mixed precision (AMP) on CUDA, gradient accumulation, linear LR schedule, grad clipping.
- Length-normalization toggle for sequence log-probs to control length bias.

Config JSON structure (example):
{
  "model_args": {
    "model_name_or_path": "google/long-t5-tglobal-base",
    "reference_model_name_or_path": "google/long-t5-tglobal-base",  # optional
    "dtype": "bfloat16"  # one of: float32, bfloat16, float16
  },
  "data_args": {
    "train_file": "/path/to/dpo_pairs.csv",
    "max_source_length": 2300,
    "max_target_length": 550
  },
  "training_args": {
    "output_dir": "./out",
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "learning_rate": 1e-6,
    "weight_decay": 0.0,
    "num_train_epochs": 1.0,
    "warmup_steps": 0,
    "logging_steps": 50,
    "beta": 0.1,
    "reference_free": false,
    "normalize_by_length": true,
    "margin": 0.0,
    "max_grad_norm": 1.0,
    "seed": 42
  }
}
"""
from __future__ import annotations
import json, logging, math, os, sys
from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from contextlib import nullcontext
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup
)
from transformers.optimization import Adafactor

from .training_worker import (
    _env_float,
    _env_str,
    _is_muon_parameter,
    _normalize_muon_exclusions,
)

logger = logging.getLogger(__name__)


# ------------------------- Dataclasses -------------------------

@dataclass
class DPOTrainingArgs:
    output_dir: str
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-6
    weight_decay: float = 0.0
    num_train_epochs: float = 1.0
    warmup_steps: int = 0
    logging_steps: int = 50
    beta: float = 0.1
    reference_free: bool = False
    normalize_by_length: bool = True
    margin: float = 0.0         # reference-free margin (SimPO-style), 0 disables
    max_grad_norm: float = 1.0
    seed: int = 42
    optimizer: str = "adamw"
    muon_learning_rate: Optional[float] = None
    muon_momentum: float = 0.95
    muon_exclude_keywords: str = 'bias,layernorm,norm,embedding,embeddings,lm_head'


@dataclass
class DPOModelArgs:
    model_name_or_path: str
    reference_model_name_or_path: Optional[str] = None  # if given -> true DPO
    dtype: str = "float32"  # float32 | bfloat16 | float16


@dataclass
class DPODataArgs:
    train_file: str
    max_source_length: int = 1024
    max_target_length: int = 128


# ------------------------- Dataset -------------------------

class DpoPairDataset(Dataset):
    REQ_COLS = ("prompt", "correct_answer", "incorrect_answer")

    def __init__(self, df: pd.DataFrame, tokenizer: AutoTokenizer, data_args: DPODataArgs):
        missing = set(self.REQ_COLS) - set(df.columns)
        if missing:
            raise ValueError(f"DPO dataset missing columns: {missing}")
        self.df = df.reset_index(drop=True)
        self.tok = tokenizer
        self.da = data_args
        # ensure pad token
        if self.tok.pad_token_id is None:
            # safest fallback for encoder-decoder models
            self.tok.pad_token = self.tok.eos_token or self.tok.sep_token or "</s>"

    def __len__(self): return len(self.df)

    def _encode_text(self, text: str, max_len: int) -> Dict[str, torch.Tensor]:
        return self.tok(text, max_length=max_len, truncation=True,
                        padding="max_length", return_tensors="pt")

    def _shift_right(self, labels: torch.Tensor, pad_id: int) -> torch.Tensor:
        """Shift labels right by one position to build decoder_input_ids.
        Accepts either [T] or [B, T] and returns a tensor with the same rank.
        """
        if labels.dim() == 1:
            dec_in = labels.clone()
            # shift right within 1D
            dec_in = torch.roll(dec_in, shifts=1, dims=0)
            dec_in[0] = pad_id
            return dec_in
        elif labels.dim() == 2:
            dec_in = labels.clone()
            dec_in[:, 1:] = labels[:, :-1]
            dec_in[:, 0] = pad_id
            return dec_in
        else:
            # Fallback: flatten last dim semantics
            view = labels.view(-1, labels.size(-1))
            shifted = self._shift_right(view, pad_id)
            return shifted.view_as(labels)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        
        # Ensure all text fields are strings and handle any remaining data type issues
        prompt = str(r["prompt"]) if not pd.isna(r["prompt"]) else ""
        correct_answer = str(r["correct_answer"]) if not pd.isna(r["correct_answer"]) else ""
        incorrect_answer = str(r["incorrect_answer"]) if not pd.isna(r["incorrect_answer"]) else ""
        
        enc = self._encode_text(prompt, self.da.max_source_length)
        pos = self._encode_text(correct_answer, self.da.max_target_length)
        neg = self._encode_text(incorrect_answer, self.da.max_target_length)

        # mask pads with -100 (common in HF loss conventions)
        pad_id = self.tok.pad_token_id
        pos_labels = pos["input_ids"].squeeze(0)
        neg_labels = neg["input_ids"].squeeze(0)
        pos_labels[pos_labels == pad_id] = -100
        neg_labels[neg_labels == pad_id] = -100

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "pos_labels": pos_labels,
            "neg_labels": neg_labels,
            "pos_decoder_input_ids": self._shift_right(pos_labels.masked_fill(pos_labels == -100, pad_id), pad_id),
            "neg_decoder_input_ids": self._shift_right(neg_labels.masked_fill(neg_labels == -100, pad_id), pad_id),
        }


# ------------------------- Utils -------------------------

def sequence_log_probs(model, input_ids, attention_mask, decoder_input_ids, labels, normalize: bool) -> torch.Tensor:
    """Compute (length-normalized) sequence log-probabilities of labels given inputs."""
    out = model(input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids)
    # logits: [B, T, V]
    logp = nn.functional.log_softmax(out.logits, dim=-1)
    tok_logp = logp.gather(-1, labels.unsqueeze(-1).clamp(min=0)).squeeze(-1)  # clamp for -100 handled by mask
    mask = (labels != -100)
    tok_logp = tok_logp * mask
    denom = mask.sum(-1).clamp_min(1)
    return (tok_logp.sum(-1) / denom) if normalize else tok_logp.sum(-1)


def dpo_pairwise_logits(
    pos_lp: torch.Tensor, neg_lp: torch.Tensor, beta: float,
    ref_pos_lp: Optional[torch.Tensor] = None, ref_neg_lp: Optional[torch.Tensor] = None,
    margin: float = 0.0
) -> torch.Tensor:
    """
    DPO logit:
      beta * [ (log pi_theta(y+|x) - log pi_theta(y-|x)) - (log pi_ref(y+|x) - log pi_ref(y-|x)) ]
    If reference LPs are None -> reference-free (beta * (pos - neg - margin)).
    """
    if ref_pos_lp is not None and ref_neg_lp is not None:
        return beta * ((pos_lp - neg_lp) - (ref_pos_lp - ref_neg_lp))
    return beta * ((pos_lp - neg_lp) - margin)


def dpo_loss_from_logits(logits: torch.Tensor) -> torch.Tensor:
    # -log(sigmoid(logit)) == softplus(-logit)
    return nn.functional.softplus(-logits).mean()


def set_seed(seed: int):
    import random, numpy as np
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def torch_dtype_from_str(s: str) -> torch.dtype:
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}.get(s.lower(), torch.float32)


# ------------------------- Training -------------------------

def train(model_args: DPOModelArgs, data_args: DPODataArgs, train_args: DPOTrainingArgs):
    logging.basicConfig(level=logging.INFO)
    set_seed(train_args.seed)

    # Apply environment overrides for optimizer configuration
    train_args.optimizer = (train_args.optimizer or 'adamw').lower()
    env_optimizer = _env_str('ARC_TORCH_OPTIMIZER') or _env_str('ARC_OPTIMIZER')
    if env_optimizer:
        lowered = env_optimizer.lower()
        if lowered in ('adamw', 'muon', 'adamuon', 'adafactor'):
            if lowered != train_args.optimizer:
                logger.info("Overriding DPO optimizer via environment: %s -> %s", train_args.optimizer, lowered)
            train_args.optimizer = lowered
        else:
            logger.warning("Unrecognized ARC_TORCH_OPTIMIZER '%s'; keeping %s", env_optimizer, train_args.optimizer)

    env_muon_lr = _env_float('ARC_TORCH_MUON_LR')
    if env_muon_lr is not None:
        train_args.muon_learning_rate = env_muon_lr

    env_muon_momentum = _env_float('ARC_TORCH_MUON_MOMENTUM')
    if env_muon_momentum is not None:
        train_args.muon_momentum = env_muon_momentum

    env_muon_exclude = _env_str('ARC_TORCH_MUON_EXCLUDE')
    if env_muon_exclude:
        train_args.muon_exclude_keywords = env_muon_exclude

    df = pd.read_csv(data_args.train_file)
    if df.empty:
        logger.warning("Empty DPO dataset; saving copy of base model.")
        tok = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(model_args.model_name_or_path)
        os.makedirs(train_args.output_dir, exist_ok=True)
        mdl.save_pretrained(train_args.output_dir); tok.save_pretrained(train_args.output_dir)
        return

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_args.model_name_or_path)
    ref_model = None
    if not train_args.reference_free and model_args.reference_model_name_or_path:
        ref_model = AutoModelForSeq2SeqLM.from_pretrained(model_args.reference_model_name_or_path)
        ref_model.eval()
        for p in ref_model.parameters(): p.requires_grad_(False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device); 
    if ref_model is not None: ref_model.to(device)

    ds = DpoPairDataset(df, tokenizer, data_args)
    loader = DataLoader(
        ds,
        batch_size=train_args.per_device_train_batch_size,
        shuffle=True,
        pin_memory=(device == "cuda"),
        num_workers=0  # keep simple/portable
    )

    total_steps = math.ceil(len(loader) * float(train_args.num_train_epochs) / max(1, train_args.gradient_accumulation_steps))
    logger.info(
        "DPO setup: batches/epoch=%d, epochs=%.2f, grad_accum=%d, total_optim_steps=%d, bs=%d, lr=%.2e",
        len(loader), train_args.num_train_epochs, train_args.gradient_accumulation_steps,
        total_steps, train_args.per_device_train_batch_size, train_args.learning_rate
    )
    optimizer_choice = (train_args.optimizer or "adamw").lower()
    exclude_keywords = _normalize_muon_exclusions(train_args.muon_exclude_keywords)
    if optimizer_choice in ("muon", "adamuon"):
        muon_params, adam_decay, adam_no_decay = [], [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if _is_muon_parameter(name, param, exclude_keywords):
                muon_params.append(param)
                continue
            lowered = name.lower()
            if param.ndim < 2 or lowered.endswith('bias') or 'bias' in lowered or 'norm' in lowered:
                adam_no_decay.append(param)
            else:
                adam_decay.append(param)

        if not muon_params:
            raise ValueError("Muon optimizer selected but no eligible parameters were found for Muon updates.")
        try:
            from muon import MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam
        except ImportError as exc:
            raise ImportError(
                "Muon optimizer requested but the 'muon-optimizer' package is not installed. "
                "Install it with `pip install muon-optimizer`."
            ) from exc

        betas = (0.9, 0.999)
        param_groups = []
        if adam_decay:
            param_groups.append({
                "params": adam_decay,
                "lr": train_args.learning_rate,
                "betas": betas,
                "eps": 1e-8,
                "weight_decay": train_args.weight_decay,
                "use_muon": False,
            })
        if adam_no_decay:
            param_groups.append({
                "params": adam_no_decay,
                "lr": train_args.learning_rate,
                "betas": betas,
                "eps": 1e-8,
                "weight_decay": 0.0,
                "use_muon": False,
            })
        muon_lr = train_args.muon_learning_rate if train_args.muon_learning_rate is not None else train_args.learning_rate
        param_groups.append({
            "params": muon_params,
            "lr": muon_lr,
            "momentum": float(train_args.muon_momentum),
            "weight_decay": train_args.weight_decay,
            "use_muon": True,
        })
        use_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        optimizer_cls = MuonWithAuxAdam if use_distributed else SingleDeviceMuonWithAuxAdam
        optimizer = optimizer_cls(param_groups)
        logger.info(
            "Using Muon optimizer for DPO (distributed=%s): muon_params=%d, adam_decay=%d, adam_no_decay=%d",
            use_distributed,
            len(muon_params),
            len(adam_decay),
            len(adam_no_decay),
        )
    elif optimizer_choice == "adafactor":
        decay_params, no_decay_params = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            lowered = name.lower()
            if param.ndim < 2 or lowered.endswith('bias') or 'bias' in lowered or 'norm' in lowered:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        grouped_params = []
        if decay_params:
            grouped_params.append({"params": decay_params, "weight_decay": train_args.weight_decay})
        if no_decay_params:
            grouped_params.append({"params": no_decay_params, "weight_decay": 0.0})
        optimizer = Adafactor(
            grouped_params or model.parameters(),
            lr=train_args.learning_rate,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
        logger.info("Using Adafactor optimizer for DPO")
    else:
        decay_params, no_decay_params = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            lowered = name.lower()
            if param.ndim < 2 or lowered.endswith('bias') or 'bias' in lowered or 'norm' in lowered:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        grouped_params = []
        if decay_params:
            grouped_params.append({"params": decay_params, "weight_decay": train_args.weight_decay})
        if no_decay_params:
            grouped_params.append({"params": no_decay_params, "weight_decay": 0.0})
        optimizer = torch.optim.AdamW(grouped_params or model.parameters(),
                                      lr=train_args.learning_rate,
                                      weight_decay=train_args.weight_decay)
    logger.info("Optimizer choice: %s", optimizer_choice)
    scheduler = get_linear_schedule_with_warmup(optimizer, train_args.warmup_steps, total_steps)

    amp_enabled = (device == "cuda") and (model_args.dtype.lower() in ("bfloat16", "float16"))
    amp_dtype = torch.bfloat16 if model_args.dtype.lower() == "bfloat16" else torch.float16
    # Use new torch.amp APIs to avoid deprecation warnings
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    model.train()
    global_step = 0
    import time
    wall_t0 = time.time()

    # Progress bar over optimizer steps
    pbar = tqdm(total=total_steps, desc="DPO", dynamic_ncols=True, leave=True)
    for epoch in range(int(train_args.num_train_epochs)):
        for step, batch in enumerate(loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled) if amp_enabled else nullcontext()
            with ctx:
                pos_lp = sequence_log_probs(model, batch["input_ids"], batch["attention_mask"],
                                            batch["pos_decoder_input_ids"], batch["pos_labels"],
                                            normalize=train_args.normalize_by_length)
                neg_lp = sequence_log_probs(model, batch["input_ids"], batch["attention_mask"],
                                            batch["neg_decoder_input_ids"], batch["neg_labels"],
                                            normalize=train_args.normalize_by_length)

                if ref_model is not None:
                    with torch.no_grad():
                        pos_ref_lp = sequence_log_probs(ref_model, batch["input_ids"], batch["attention_mask"],
                                                        batch["pos_decoder_input_ids"], batch["pos_labels"],
                                                        normalize=train_args.normalize_by_length)
                        neg_ref_lp = sequence_log_probs(ref_model, batch["input_ids"], batch["attention_mask"],
                                                        batch["neg_decoder_input_ids"], batch["neg_labels"],
                                                        normalize=train_args.normalize_by_length)
                else:
                    pos_ref_lp = neg_ref_lp = None

                logits = dpo_pairwise_logits(
                    pos_lp, neg_lp, beta=train_args.beta,
                    ref_pos_lp=pos_ref_lp, ref_neg_lp=neg_ref_lp,
                    margin=train_args.margin if (ref_model is None) else 0.0
                )
                loss = dpo_loss_from_logits(logits) / max(1, train_args.gradient_accumulation_steps)

            scaler.scale(loss).backward()

            if (step + 1) % train_args.gradient_accumulation_steps == 0:
                if train_args.max_grad_norm and train_args.max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), train_args.max_grad_norm)
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                # Update tqdm every optimizer step
                pbar.update(1)
                pbar.set_postfix({"loss": f"{loss.item():.4f}", "step": global_step})

                if global_step % max(1, train_args.logging_steps) == 0 or global_step == 1:
                    # progress + ETA
                    elapsed = max(1e-6, time.time() - wall_t0)
                    avg_step = elapsed / max(1, global_step)
                    remaining_steps = max(0, total_steps - global_step)
                    eta_sec = remaining_steps * avg_step
                    pct = 100.0 * global_step / max(1, total_steps)
                    logger.info(
                        "Step %d/%d (%.1f%%) | dpo_loss=%.4f | eta=%dm%02ds",
                        global_step, total_steps, pct, loss.item(), int(eta_sec//60), int(eta_sec%60)
                    )

                if global_step >= total_steps:
                    break
        if global_step >= total_steps:
            break

    pbar.close()

    os.makedirs(train_args.output_dir, exist_ok=True)
    model.save_pretrained(train_args.output_dir)
    tokenizer.save_pretrained(train_args.output_dir)
    logger.info("✅ PyTorch DPO training complete; model saved to %s", train_args.output_dir)


def main():
    if len(sys.argv) < 2:
        print("Usage: torch_dpo_trainer.py <config.json>", file=sys.stderr); sys.exit(2)
    with open(sys.argv[1], "r") as f:
        cfg = json.load(f)

    model_args = DPOModelArgs(**cfg.get("model_args", {}))
    data_args = DPODataArgs(**cfg.get("data_args", {}))
    train_args = DPOTrainingArgs(**cfg.get("training_args", {}))

    # set dtype preference (used by AMP context)
    _ = torch_dtype_from_str(model_args.dtype)
    train(model_args, data_args, train_args)


if __name__ == "__main__":
    main()
