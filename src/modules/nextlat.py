"""NextLat auxiliary loss helpers.

The dynamics module is only used during fine-tuning. Normal generation still
uses the underlying HF model exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mask = mask.to(device=x.device, dtype=x.dtype)
    while mask.ndim < x.ndim:
        mask = mask.unsqueeze(-1)
    denom = mask.sum().clamp_min(eps)
    return (x * mask).sum() / denom


def detached_lm_head_logits(model: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """Apply the model output head while detaching head params for KL."""

    lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else getattr(model, "lm_head")
    if isinstance(lm_head, nn.Linear):
        weight = lm_head.weight.detach()
        bias = lm_head.bias.detach() if lm_head.bias is not None else None
        return F.linear(hidden, weight, bias)

    old_requires_grad = [param.requires_grad for param in lm_head.parameters()]
    try:
        for param in lm_head.parameters():
            param.requires_grad_(False)
        return lm_head(hidden)
    finally:
        for param, requires_grad in zip(lm_head.parameters(), old_requires_grad):
            param.requires_grad_(requires_grad)


class NextLatDynamics(nn.Module):
    """Small residual latent transition predictor."""

    def __init__(
        self,
        hidden_size: int,
        vocab_embed: nn.Module,
        *,
        mlp_hidden: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_embed", vocab_embed)
        mlp_hidden = int(mlp_hidden or (2 * hidden_size))
        self.ln = nn.LayerNorm(2 * hidden_size)
        self.net = nn.Sequential(
            nn.Linear(2 * hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(mlp_hidden, hidden_size),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, current_h: torch.Tensor, next_token_ids: torch.Tensor) -> torch.Tensor:
        next_token_ids = next_token_ids.to(device=current_h.device)
        if next_token_ids.dtype != torch.long:
            next_token_ids = next_token_ids.long()
        next_token_ids = next_token_ids.clamp_min(0)
        next_emb = self._embed(next_token_ids)
        z = torch.cat([current_h, next_emb.to(dtype=current_h.dtype)], dim=-1)
        delta = self.net(self.ln(z))
        return current_h + delta


@dataclass(frozen=True)
class NextLatLossResult:
    h_loss: torch.Tensor
    kl_loss: torch.Tensor
    valid_transitions: int


def _seq2seq_transition_mask(
    labels: torch.Tensor,
    decoder_attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if decoder_attention_mask is not None:
        dec_valid = decoder_attention_mask.bool()
    else:
        dec_valid = labels.ne(-100)
    if labels is not None:
        label_valid = labels.ne(-100)
        seq_len = min(dec_valid.size(1), label_valid.size(1))
        dec_valid = dec_valid[:, :seq_len] & label_valid[:, :seq_len]
    if dec_valid.size(1) < 2:
        return dec_valid.new_zeros((dec_valid.size(0), 0), dtype=torch.bool)
    return dec_valid[:, :-1] & dec_valid[:, 1:]


def nextlat_seq2seq_loss(
    *,
    model: nn.Module,
    dynamics: NextLatDynamics,
    outputs: Any,
    decoder_input_ids: torch.Tensor,
    labels: torch.Tensor,
    decoder_attention_mask: torch.Tensor | None = None,
    horizon: int = 1,
    use_kl: bool = False,
    kl_temperature: float = 1.0,
) -> NextLatLossResult:
    """Compute decoder-side NextLat losses from an existing seq2seq forward pass."""

    hidden_states = getattr(outputs, "decoder_hidden_states", None)
    if not hidden_states:
        raise ValueError("NextLat requires decoder_hidden_states; call the model with output_hidden_states=True.")
    hidden = hidden_states[-1]
    logits = getattr(outputs, "logits", None)
    if logits is None:
        raise ValueError("NextLat requires model logits.")

    if hidden.size(1) < 2 or decoder_input_ids.size(1) < 2:
        zero = hidden.new_tensor(0.0)
        return NextLatLossResult(h_loss=zero, kl_loss=zero, valid_transitions=0)

    transition_mask = _seq2seq_transition_mask(labels, decoder_attention_mask=decoder_attention_mask)
    if transition_mask.numel() == 0 or not transition_mask.any():
        zero = hidden.new_tensor(0.0)
        return NextLatLossResult(h_loss=zero, kl_loss=zero, valid_transitions=0)

    horizon = max(1, int(horizon or 1))
    current_h = hidden
    next_tokens = decoder_input_ids
    target_h = hidden
    target_logits = logits
    logit_supervision_mask = labels.ne(-100)

    total_h_loss = hidden.new_tensor(0.0)
    total_kl_loss = hidden.new_tensor(0.0)
    valid_steps = 0

    for step in range(horizon):
        if current_h.size(1) < 2 or next_tokens.size(1) < 2 or target_h.size(1) < 2:
            break
        current_h = current_h[:, :-1, :]
        next_tokens = next_tokens[:, 1:]
        target_h = target_h[:, 1:, :]
        target_logits = target_logits[:, 1:, :]

        pred_h = dynamics(current_h, next_tokens)
        step_mask = transition_mask[:, step:]
        step_mask = step_mask[:, : pred_h.size(1)]
        if step_mask.numel() == 0 or not step_mask.any():
            break

        h_err = F.smooth_l1_loss(pred_h.float(), target_h.detach().float(), reduction="none").mean(dim=-1)
        total_h_loss = total_h_loss + masked_mean(h_err, step_mask)

        if use_kl:
            pred_logits = detached_lm_head_logits(model, pred_h)
            kl_mask = logit_supervision_mask[:, step + 1 :]
            kl_mask = kl_mask[:, : pred_logits.size(1)] & step_mask
            if kl_mask.any():
                temp = float(kl_temperature or 1.0)
                target_probs = F.softmax(target_logits.detach().float() / temp, dim=-1)
                pred_log_probs = F.log_softmax(pred_logits.float() / temp, dim=-1)
                kl_per_tok = F.kl_div(pred_log_probs, target_probs, reduction="none").sum(dim=-1) * (temp**2)
                total_kl_loss = total_kl_loss + masked_mean(kl_per_tok, kl_mask)

        current_h = pred_h
        valid_steps += 1

    if valid_steps <= 0:
        zero = hidden.new_tensor(0.0)
        return NextLatLossResult(h_loss=zero, kl_loss=zero, valid_transitions=0)

    return NextLatLossResult(
        h_loss=total_h_loss / valid_steps,
        kl_loss=total_kl_loss / valid_steps if use_kl else hidden.new_tensor(0.0),
        valid_transitions=int(transition_mask.sum().item()),
    )
