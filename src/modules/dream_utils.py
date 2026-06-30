from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional

import torch
from torch.nn import CrossEntropyLoss
import torch.nn.functional as F

from .refine_utils import prepare_causal_prompt_with_target


def build_dream_training_features(
    prompts: Iterable[str],
    targets: Iterable[str],
    tokenizer,
    *,
    max_length: int,
    append_eos: bool = False,
    mask_full_sequence: bool = False,
) -> Dict[str, List[List[int]]]:
    """Tokenize prompts/targets for Dream diffusion SFT training.

    By default this follows the public LLaDA SFT recipe and makes only the
    response span maskable. iLLaDA SFT uses the pre-training masking scheme over
    the whole prompt-response-EOS sequence, which callers enable with
    ``mask_full_sequence``.
    """
    prompt_list = list(prompts)
    target_list = list(targets)
    combined_texts: List[str] = []
    prefix_lengths: List[int] = []
    for prompt, target in zip(prompt_list, target_list, strict=False):
        combo, prefix, _ = prepare_causal_prompt_with_target(prompt, target)
        combined_texts.append(combo)
        prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        prefix_lengths.append(len(prefix_ids))

    tokenization_max_length = max(1, int(max_length) - 1) if append_eos and tokenizer.eos_token_id is not None else max_length
    tokenized = tokenizer(
        combined_texts,
        max_length=tokenization_max_length,
        truncation=True,
        padding=False,
        return_attention_mask=False,
    )

    input_batches: List[List[int]] = []
    attention_batches: List[List[int]] = []
    position_batches: List[List[int]] = []
    loss_batches: List[List[int]] = []

    eos_id = tokenizer.eos_token_id if append_eos else None
    for ids, prefix_len in zip(tokenized["input_ids"], prefix_lengths, strict=False):
        ids = list(ids)
        if eos_id is not None and (not ids or int(ids[-1]) != int(eos_id)):
            ids.append(int(eos_id))
        if len(ids) > int(max_length):
            ids = ids[: int(max_length)]
        length = len(ids)
        keep = min(prefix_len, length)
        input_batches.append(ids)
        attention_batches.append([1] * length)
        position_batches.append(list(range(length)))
        if mask_full_sequence:
            loss_mask = [1] * length
        else:
            loss_mask = [0] * keep + [1] * (length - keep)
        loss_batches.append(loss_mask)

    return {
        "input_ids": input_batches,
        "attention_mask": attention_batches,
        "position_ids": position_batches,
        "loss_mask": loss_batches,
    }


def collate_dream_batch(
    features: List[Dict[str, Any]],
    tokenizer,
    pad_to_multiple_of: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Pad and stack Dream diffusion features for a batch."""
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
    batch_size = len(features)
    if batch_size == 0:
        return {
            "input_ids": torch.empty((0, 0), dtype=torch.long),
            "attention_mask": torch.empty((0, 0), dtype=torch.bool),
            "position_ids": torch.empty((0, 0), dtype=torch.long),
            "loss_mask": torch.empty((0, 0), dtype=torch.bool),
        }

    lengths = [len(f["input_ids"]) for f in features]
    max_len = max(lengths)
    if pad_to_multiple_of and max_len:
        multiple = int(pad_to_multiple_of)
        max_len = ((max_len + multiple - 1) // multiple) * multiple

    input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    position_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    loss_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)

    for idx, feat in enumerate(features):
        tokens = feat["input_ids"]
        attn = feat.get("attention_mask") or [1] * len(tokens)
        pos = feat.get("position_ids") or list(range(len(tokens)))
        loss = feat.get("loss_mask") or [0] * len(tokens)

        length = min(len(tokens), max_len)
        if length == 0:
            continue
        input_ids[idx, :length] = torch.tensor(tokens[:length], dtype=torch.long)
        attention_mask[idx, :length] = torch.tensor(attn[:length], dtype=torch.bool)
        position_ids[idx, :length] = torch.arange(length, dtype=torch.long)
        loss_mask[idx, :length] = torch.tensor(loss[:length], dtype=torch.bool)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "loss_mask": loss_mask,
    }


def compute_dream_loss(
    model,
    batch: Dict[str, torch.Tensor],
    *,
    tokenizer,
    settings: Optional[Dict[str, Any]] = None,
    return_outputs: bool = False,
) -> tuple[torch.Tensor, Any] | torch.Tensor:
    """Compute diffusion SFT loss for Dream-style models."""
    if settings is None:
        settings = {}
    family = str(settings.get("family") or settings.get("model_family") or "").strip().lower()
    if family in {"llada", "illada"}:
        return compute_llada_loss(
            model,
            batch,
            tokenizer=tokenizer,
            settings=settings,
            return_outputs=return_outputs,
        )

    token_reweighting = bool(settings.get("token_reweighting", False))
    alpha = float(settings.get("alpha", 0.25))
    gamma = float(settings.get("gamma", 2.0))
    time_mode = str(settings.get("time_reweighting", "original") or "original").lower()
    cart_p = float(settings.get("cart_p", 0.1))
    t_min = float(settings.get("t_min", 0.0))
    t_max = float(settings.get("t_max", 1.0))
    treat_eos_as_one = bool(settings.get("treat_eos_as_one", True))

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    position_ids = batch.get("position_ids")
    loss_mask = batch["loss_mask"].to(torch.bool)

    if position_ids is None:
        seq_len = input_ids.size(1)
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand_as(input_ids)

    mask_token_id = getattr(tokenizer, "mask_token_id", None)
    if mask_token_id is None:
        raise ValueError("Dream diffusion training requires tokenizer.mask_token_id to be set.")
    eos_token_id = tokenizer.eos_token_id if treat_eos_as_one else None

    masked_input, t, loss_mask_nonflat = q_sample(
        input_ids,
        maskable_mask=loss_mask,
        mask_token_id=mask_token_id,
        min=t_min,
        max=t_max,
        eos_token_id=eos_token_id,
    )
    loss_mask_flat = loss_mask_nonflat.reshape(-1)

    attn_bool = attention_mask.to(torch.bool)
    attn_4d = torch.logical_and(
        attn_bool.unsqueeze(1).unsqueeze(-2),
        attn_bool.unsqueeze(1).unsqueeze(-1),
    )

    model_inputs = {
        "input_ids": masked_input,
        "attention_mask": attn_4d,
        "position_ids": position_ids,
        "use_cache": False,
    }
    outputs = model(**model_inputs)
    logits = outputs.logits

    shift_logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1).contiguous()
    shift_labels = input_ids.contiguous()

    vocab_size = shift_logits.size(-1)
    loss_fct = CrossEntropyLoss(reduction="none")
    loss = loss_fct(shift_logits.view(-1, vocab_size), shift_labels.view(-1))
    loss = loss.masked_fill(~loss_mask_flat, 0.0)

    if token_reweighting:
        loss = alpha * (1 - torch.exp(-loss)) ** gamma * loss

    weights = _compute_time_weights(
        t=t,
        loss_mask=loss_mask_nonflat,
        mode=time_mode,
        cart_p=cart_p,
        target_shape=shift_labels.shape,
        device=loss.device,
    )
    loss = loss * weights.reshape(-1)

    valid_tokens = loss_mask_flat.sum().clamp(min=1)
    total_loss = loss.sum() / valid_tokens

    if return_outputs:
        return total_loss, outputs
    return total_loss


def _setting_float(settings: Dict[str, Any], *names: str, default: float) -> float:
    for name in names:
        if name not in settings:
            continue
        try:
            return float(settings.get(name))
        except Exception:
            continue
    return float(default)


def _setting_bool(settings: Dict[str, Any], name: str, default: bool) -> bool:
    value = settings.get(name)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def _resolve_mask_token_id(tokenizer, settings: Dict[str, Any]) -> int:
    raw = settings.get("mask_token_id")
    if raw not in (None, ""):
        try:
            return int(raw)
        except Exception:
            pass
    mask_token_id = getattr(tokenizer, "mask_token_id", None)
    if mask_token_id is not None:
        return int(mask_token_id)
    raise ValueError("LLaDA diffusion training requires tokenizer.mask_token_id or settings['mask_token_id'].")


def compute_llada_loss(
    model,
    batch: Dict[str, torch.Tensor],
    *,
    tokenizer,
    settings: Optional[Dict[str, Any]] = None,
    return_outputs: bool = False,
) -> tuple[torch.Tensor, Any] | torch.Tensor:
    """Compute LLaDA/iLLaDA SFT loss over configured maskable tokens.

    The batch ``loss_mask`` controls which tokens can be noised and supervised:
    public LLaDA SFT uses answer-only masking, while iLLaDA SFT uses the
    pre-training-style full prompt-response-EOS sequence mask.
    """
    if settings is None:
        settings = {}

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    position_ids = batch.get("position_ids")
    loss_mask = batch["loss_mask"].to(torch.bool)

    mask_token_id = _resolve_mask_token_id(tokenizer, settings)
    eps = _setting_float(settings, "eps", "llada_eps", default=1e-3)
    ensure_masked = _setting_bool(settings, "ensure_masked_token", True)
    normalization = str(settings.get("normalization") or "sft").strip().lower()

    batch_size, seq_len = input_ids.shape
    device = input_ids.device
    t = torch.rand((batch_size,), dtype=torch.float, device=device)
    p_mask = ((1.0 - eps) * t + eps).unsqueeze(1).expand(batch_size, seq_len)
    sampled = torch.rand((batch_size, seq_len), dtype=torch.float, device=device) < p_mask
    masked_indices = sampled & loss_mask

    if ensure_masked:
        for row_idx in range(batch_size):
            if bool(masked_indices[row_idx].any()):
                continue
            candidates = torch.nonzero(loss_mask[row_idx], as_tuple=False).flatten()
            if candidates.numel() > 0:
                selected = candidates[torch.randint(candidates.numel(), (1,), device=device)]
                masked_indices[row_idx, selected] = True

    noisy_batch = input_ids.masked_fill(masked_indices, int(mask_token_id))
    model_inputs: Dict[str, torch.Tensor | bool] = {
        "input_ids": noisy_batch,
        "attention_mask": attention_mask,
        "use_cache": False,
    }
    if position_ids is not None:
        model_inputs["position_ids"] = position_ids

    outputs = model(**model_inputs)
    logits = outputs.logits.float()

    if not bool(masked_indices.any()):
        loss = logits.sum() * 0.0
        if return_outputs:
            return loss, outputs
        return loss

    token_loss = F.cross_entropy(logits[masked_indices], input_ids[masked_indices], reduction="none")
    token_loss = token_loss / p_mask[masked_indices].clamp_min(1e-6)

    if normalization == "sft":
        answer_lengths = loss_mask.sum(dim=-1, keepdim=True).clamp_min(1).expand_as(loss_mask)
        weights = (1.0 / answer_lengths[masked_indices].float()).to(token_loss.device)
        total_loss = (token_loss * weights).sum() / max(1, int(batch_size))
    else:
        total_loss = token_loss.mean()

    if return_outputs:
        return total_loss, outputs
    return total_loss


def q_sample(
    input_ids: torch.Tensor,
    *,
    maskable_mask: torch.Tensor,
    mask_token_id: int,
    min: float = 0.0,
    max: float = 1.0,
    eos_token_id: Optional[int] = None,
    t: Optional[torch.Tensor] = None,
    t_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample timesteps and mask tokens following Dream diffusion training."""
    x0 = input_ids

    if t_mask is None:
        if t is None:
            t = torch.rand((x0.shape[0],), dtype=torch.float, device=input_ids.device)
            t = min + (max - min) * t
        u = torch.rand_like(x0, dtype=torch.float)
        t_mask = (u < t[:, None]) & maskable_mask

    xt = x0.masked_fill(t_mask, mask_token_id)

    if eos_token_id is not None:
        last_non_eos = ((input_ids != eos_token_id) | (~maskable_mask)).sum(dim=-1) - 1
        seq_len = x0.shape[1]
        for i in range(x0.shape[0]):
            idx = int(last_non_eos[i].item())
            if idx < seq_len - 1:
                eos_slice = t_mask[i, idx + 1 :]
                if eos_slice.any():
                    xt[i, idx + 1 :] = mask_token_id
                    t_mask[i, idx + 1 :] = True
                else:
                    xt[i, idx + 1 :] = eos_token_id
                    t_mask[i, idx + 1 :] = False

    return xt, t, t_mask


def _compute_time_weights(
    *,
    t: torch.Tensor,
    loss_mask: torch.Tensor,
    mode: str,
    cart_p: float,
    target_shape: torch.Size,
    device: torch.device,
) -> torch.Tensor:
    """Compute token-level weights based on timestep strategy."""
    if mode == "original":
        denom = t.clamp(min=1e-4).unsqueeze(-1).float()
        weights = (1.0 / denom).expand(target_shape)
    elif mode == "linear":
        weights = (1.0 - t.unsqueeze(-1).float()).clamp(min=0.0).expand(target_shape)
    elif mode == "cart":
        seq_len = target_shape[-1]
        weight_matrix = _context_adaptive_reweight(seq_len, cart_p=cart_p).to(device=device, dtype=torch.float)
        mask_bool = loss_mask.to(torch.bool)
        non_mask = (~mask_bool).to(weight_matrix.dtype)
        weights = non_mask.matmul(weight_matrix)
        weights = weights.masked_fill(non_mask.bool(), 0.0)
    else:
        weights = torch.ones(target_shape, device=device, dtype=torch.float)

    return weights.to(device=device, dtype=torch.float)


def _context_adaptive_reweight(seq_len: int, *, cart_p: float) -> torch.Tensor:
    """Symmetric geometric weighting used by Dream diffusion."""
    if not (0.0 < cart_p <= 1.0):
        raise ValueError("cart_p must be in (0, 1].")
    position_ids = torch.arange(seq_len, dtype=torch.float)
    distance = position_ids.unsqueeze(0) - position_ids.unsqueeze(1)
    log_p = math.log(cart_p)
    log_q = math.log(1 - cart_p) if cart_p < 1.0 else -math.inf
    res = torch.exp(log_p + (distance.abs() - 1).clamp(min=0) * log_q) * 0.5
    res = res.masked_fill(distance == 0, 0.0)
    return res


class DreamDataCollator:
    """Thin wrapper around collate_dream_batch for use with PyTorch dataloaders."""

    def __init__(self, tokenizer, pad_to_multiple_of: Optional[int] = None):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        return collate_dream_batch(features, self.tokenizer, self.pad_to_multiple_of)
