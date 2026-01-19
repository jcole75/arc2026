"""Tiny Recursive Model (TRM) utilities.

Implements iterative latent refinement for seq2seq transformers, based on the
Tiny Recursive Model (arXiv:2510.04871) which achieves 45% on ARC-AGI-1 using
a single 2-layer network applied recursively. Our adaptation integrates this
recursive refinement concept with encoder-decoder transformers. See also
Trelis Research's TTT extension (trelis.com/arc-agi-2).

Three-state latent model:
- `x`: encoder-conditioned queries (computed once via cross-attention)
- `y`: dynamic answer representation (attention-based variant only)
- `z`: latent "thought" / memory state (refined iteratively)

Two architectural variants:
- TrmModule: Cross-attention + transformer encoder blocks for z/y updates
- TrmDecoderModule: GRU cells with encoder injection (default, simpler)

Training uses deep supervision across N_sup outer steps, computing loss at
each supervision point to force intermediate representations to be predictive.

This module is intentionally separate from HuggingFace model classes; we save
and load TRM weights alongside a standard HF seq2seq checkpoint.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import asdict, dataclass
import math
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


TRM_STATE_FILENAME = "trm_state.pt"


@dataclass
class TrmSettings:
    enabled: bool = False

    # TRM recursion
    n_sup: int = 16  # outer loop steps (deep supervision)
    n_latent: int = 6  # inner loop updates for z

    # Architecture (tiny recurrent module)
    num_heads: int = 8
    ff_mult: int = 4
    dropout: float = 0.0
    # Update scale for state updates:
    # - 1.0: fully replace state with the block output
    # - 0.0: keep previous state
    # - (0,1): interpolate (EMA-style)
    update_scale: float = 1.0

    # Length controls
    max_target_length: int = 800  # max positions for y/z and positional queries

    # Loss
    label_smoothing: float = 0.0

    # Joint training with base decoder
    joint_training: bool = False
    joint_trm_weight: float = 0.5

    # Seed TRM latent from base decoder hidden states (baseline output)
    seed_from_decoder: bool = False
    seed_from_decoder_blend: float = 1.0

    # Inference loop / halting (optional)
    max_steps: int = 32
    use_halt: bool = False
    halt_threshold: float = 0.99
    trm_only_inference: bool = False

    # Encoder freezing (only train TRM decoder)
    freeze_encoder: bool = False

    # Use decoder module (simple GRU cell with direct injection)
    use_decoder_module: bool = False


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def build_trm_settings_from_config(model_settings: dict[str, Any], *, section: str) -> TrmSettings:
    if not isinstance(model_settings, dict):
        return TrmSettings(enabled=False)
    block = model_settings.get(section, {}) if section else model_settings
    if not isinstance(block, dict):
        return TrmSettings(enabled=False)
    cfg = block.get("trm", {}) or {}
    if not isinstance(cfg, dict):
        return TrmSettings(enabled=False)

    enabled = cfg.get("enabled", False)
    if isinstance(enabled, (list, tuple)):
        enabled = enabled[0] if enabled else False

    return TrmSettings(
        enabled=_coerce_bool(enabled),
        n_sup=_coerce_int(cfg.get("n_sup", cfg.get("N_sup", 16)), 16),
        n_latent=_coerce_int(cfg.get("n_latent", 6), 6),
        num_heads=_coerce_int(cfg.get("num_heads", 8), 8),
        ff_mult=_coerce_int(cfg.get("ff_mult", 4), 4),
        dropout=_coerce_float(cfg.get("dropout", 0.0), 0.0),
        update_scale=_coerce_float(cfg.get("update_scale", 1.0), 1.0),
        max_target_length=_coerce_int(cfg.get("max_target_length", 800), 800),
        label_smoothing=_coerce_float(cfg.get("label_smoothing", 0.0), 0.0),
        max_steps=_coerce_int(cfg.get("max_steps", 32), 32),
        use_halt=_coerce_bool(cfg.get("use_halt", False)),
        halt_threshold=_coerce_float(cfg.get("halt_threshold", 0.99), 0.99),
        trm_only_inference=_coerce_bool(cfg.get("trm_only", cfg.get("trm_only_inference", False))),
        freeze_encoder=_coerce_bool(cfg.get("freeze_encoder", False)),
        use_decoder_module=_coerce_bool(cfg.get("use_decoder_module", False)),
        joint_training=_coerce_bool(cfg.get("joint_training", False)),
        joint_trm_weight=_coerce_float(cfg.get("joint_trm_weight", 0.5), 0.5),
        seed_from_decoder=_coerce_bool(cfg.get("seed_from_decoder", cfg.get("seed_from_baseline", False))),
        seed_from_decoder_blend=_coerce_float(
            cfg.get("seed_from_decoder_blend", cfg.get("seed_from_baseline_blend", 1.0)),
            1.0,
        ),
    )


class TrmModule(nn.Module):
    """TRM recurrent latent module operating over target positions."""

    def __init__(
        self,
        *,
        hidden_size: int,
        settings: TrmSettings,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.settings = settings

        max_len = max(1, int(settings.max_target_length or 1))
        n_heads = max(1, int(settings.num_heads or 1))
        ff_dim = max(4, int(self.hidden_size * int(settings.ff_mult or 4)))

        self.pos_emb = nn.Embedding(max_len, self.hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            self.hidden_size,
            n_heads,
            dropout=float(settings.dropout or 0.0),
            batch_first=True,
        )

        self.state_norm = nn.LayerNorm(self.hidden_size)
        self.in_proj = nn.Linear(self.hidden_size * 3, self.hidden_size)
        self.z_block = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=float(settings.dropout or 0.0),
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.y_block = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=float(settings.dropout or 0.0),
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.halt_head = nn.Linear(self.hidden_size, 1)

    def _positional_queries(self, *, batch_size: int, target_len: int, device: torch.device) -> torch.Tensor:
        max_len = self.pos_emb.num_embeddings
        if target_len > max_len:
            raise ValueError(
                f"TRM target_len {target_len} exceeds max_target_length {max_len}. "
                "Increase config `trm.max_target_length`."
            )
        pos_ids = torch.arange(target_len, device=device)
        q = self.pos_emb(pos_ids).unsqueeze(0).expand(batch_size, -1, -1)
        return q

    def compute_x(
        self,
        encoder_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None,
        *,
        target_len: int,
    ) -> torch.Tensor:
        bsz = int(encoder_hidden.shape[0])
        device = encoder_hidden.device
        q = self._positional_queries(batch_size=bsz, target_len=target_len, device=device).to(encoder_hidden.dtype)
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask.eq(0)
        x, _ = self.cross_attn(
            query=q,
            key=encoder_hidden,
            value=encoder_hidden,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return x

    def _mix_update(self, prev: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        scale = float(self.settings.update_scale if self.settings.update_scale is not None else 1.0)
        if scale == 1.0:
            return candidate
        if scale == 0.0:
            return prev
        # Extrapolation is allowed but can be unstable; clamp to [0, 1] for safety.
        scale = max(0.0, min(1.0, scale))
        return prev + scale * (candidate - prev)

    def update_z(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_n = self.state_norm(x)
        y_n = self.state_norm(y)
        z_n = self.state_norm(z)
        combined = torch.cat([x_n, y_n, z_n], dim=-1)
        h = self.in_proj(combined)
        candidate = self.z_block(h, src_key_padding_mask=key_padding_mask)
        return self._mix_update(z, candidate)

    def update_y(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_n = self.state_norm(x)
        y_n = self.state_norm(y)
        z_n = self.state_norm(z)
        combined = torch.cat([x_n, y_n, z_n], dim=-1)
        h = self.in_proj(combined)
        candidate = self.y_block(h, src_key_padding_mask=key_padding_mask)
        return self._mix_update(y, candidate)

    def halt_probability(self, z: torch.Tensor) -> float:
        with torch.no_grad():
            hp = torch.sigmoid(self.halt_head(z)).mean()
        try:
            return float(hp.item())
        except Exception:
            return 0.0


# ==============================================================================
# TRM Decoder Module (Simple GRU Cell with Direct Encoder Injection)
# ==============================================================================


class TrmGRUCell(nn.Module):
    """Simple GRU-based recurrent cell for TRM decoder.

    Takes current state z and encoder input, returns updated state.
    Uses residual connection for stability.
    """

    def __init__(self, hidden_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        # GRU takes input and hidden state, both of hidden_size
        self.gru = nn.GRUCell(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, z: torch.Tensor, encoder_input: torch.Tensor) -> torch.Tensor:
        """Update state z with encoder input injection.

        Args:
            z: Current state (batch, seq_len, hidden_size)
            encoder_input: Projected encoder output (batch, seq_len, hidden_size)

        Returns:
            Updated state (batch, seq_len, hidden_size)
        """
        batch, seq_len, hidden = z.shape
        # Flatten for GRUCell (which expects 2D tensors)
        z_flat = z.reshape(-1, hidden)
        enc_flat = encoder_input.reshape(-1, hidden)
        # GRU update: input is encoder, hidden is z
        z_new = self.gru(enc_flat, z_flat)
        z_new = self.dropout(self.norm(z_new))
        return z_new.view(batch, seq_len, hidden)


class TrmDecoderModule(nn.Module):
    """TRM Decoder that replaces the T5 decoder.

    Uses a simple GRU cell with direct encoder output injection at each step.
    The decoder iteratively refines the output representation through n_sup
    outer steps with n_latent inner GRU updates per step.

    Architecture:
    - Encoder output is projected and broadcast to target sequence length
    - State z is initialized from learned positional embeddings
    - Each iteration: z = z + GRUCell(z, encoder_proj) (residual)
    - Final z is projected to vocabulary via lm_head
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        settings: TrmSettings,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.settings = settings

        max_len = max(1, int(settings.max_target_length or 800))
        dropout = float(settings.dropout or 0.0)

        # Encoder projection (project encoder output for injection)
        self.encoder_proj = nn.Linear(hidden_size, hidden_size)

        # Positional embeddings for target positions
        self.pos_emb = nn.Embedding(max_len, hidden_size)

        # GRU cell for recurrent updates
        self.cell = TrmGRUCell(hidden_size, dropout)

        # Output projection
        self.output_norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # Halt head (optional early stopping)
        self.halt_head = nn.Linear(hidden_size, 1)

    def _prepare_encoder_input(
        self,
        encoder_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None,
        target_len: int,
    ) -> torch.Tensor:
        """Project encoder hidden states and broadcast to target length.

        Uses mean pooling over non-padded encoder positions, then broadcasts
        to target sequence length.

        Args:
            encoder_hidden: (batch, enc_len, hidden_size)
            attention_mask: (batch, enc_len) or None
            target_len: Target sequence length

        Returns:
            (batch, target_len, hidden_size) - encoder input for injection
        """
        # Project encoder output
        enc_proj = self.encoder_proj(encoder_hidden)

        # Mean pool over encoder positions (respecting attention mask)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()  # (batch, enc_len, 1)
            pooled = (enc_proj * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = enc_proj.mean(dim=1)  # (batch, hidden_size)

        # Broadcast to target length
        return pooled.unsqueeze(1).expand(-1, target_len, -1)

    def init_state(
        self,
        batch_size: int,
        target_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Initialize state z from positional embeddings."""
        max_len = self.pos_emb.num_embeddings
        if target_len > max_len:
            raise ValueError(
                f"TRM target_len {target_len} exceeds max_target_length {max_len}. "
                "Increase config `trm.max_target_length`."
            )
        pos_ids = torch.arange(target_len, device=device)
        z = self.pos_emb(pos_ids).unsqueeze(0).expand(batch_size, -1, -1)
        return z.to(dtype)

    def forward_step(self, z: torch.Tensor, encoder_input: torch.Tensor) -> torch.Tensor:
        """Single recurrent step with residual connection."""
        return z + self.cell(z, encoder_input)

    def halt_probability(self, z: torch.Tensor) -> float:
        """Compute halt probability from state z."""
        with torch.no_grad():
            hp = torch.sigmoid(self.halt_head(z)).mean()
        try:
            return float(hp.item())
        except Exception:
            return 0.0


TRM_DECODER_STATE_FILENAME = "trm_decoder_state.pt"


def trm_decoder_forward_train(
    *,
    base_model,
    trm_decoder: TrmDecoderModule,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward pass for TRM decoder training with deep supervision.

    Returns (loss, logits_last) where loss is averaged across all n_sup steps.
    """
    encoder = getattr(base_model, "get_encoder", None)
    if encoder is None or not callable(encoder):
        raise ValueError("TRM decoder requires a seq2seq model with get_encoder().")
    enc_out = encoder()(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
    encoder_hidden = enc_out.last_hidden_state

    bsz = int(input_ids.shape[0])
    device = encoder_hidden.device
    dtype = encoder_hidden.dtype

    # Trim target length to the max non-pad tokens in this batch
    with torch.no_grad():
        valid_per_row = labels.ne(-100).sum(dim=1)
        target_len = int(valid_per_row.max().item()) if valid_per_row.numel() else int(labels.shape[1])
    target_len = max(1, min(target_len, int(labels.shape[1])))
    labels = labels[:, :target_len]

    # Prepare encoder input (projected and broadcast)
    encoder_input = trm_decoder._prepare_encoder_input(encoder_hidden, attention_mask, target_len)

    # Initialize state from positional embeddings
    z = trm_decoder.init_state(bsz, target_len, device, dtype)
    if getattr(trm_decoder.settings, "seed_from_decoder", False):
        seed_hidden = _decoder_hidden_from_labels(
            base_model=base_model,
            labels=labels,
            device=device,
            encoder_hidden=encoder_hidden,
            encoder_attention_mask=attention_mask,
            target_len=target_len,
        )
        if seed_hidden is not None:
            z = _blend_state(z, seed_hidden.to(dtype), trm_decoder.settings.seed_from_decoder_blend)

    total_loss = torch.tensor(0.0, device=device)
    logits_last: torch.Tensor | None = None
    n_sup = max(1, int(trm_decoder.settings.n_sup or 1))
    n_latent = max(1, int(trm_decoder.settings.n_latent or 1))
    label_smoothing = float(trm_decoder.settings.label_smoothing or 0.0)

    for _t in range(n_sup):
        # Inner loop: n_latent GRU updates
        for _k in range(n_latent):
            z = trm_decoder.forward_step(z, encoder_input)

        # Compute logits at this supervision step
        logits = trm_decoder.lm_head(trm_decoder.output_norm(z))
        logits_last = logits

        # Compute loss for this step
        step_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
            label_smoothing=label_smoothing,
        )
        total_loss = total_loss + step_loss

    loss = total_loss / float(n_sup)
    if logits_last is None:
        raise RuntimeError("TRM decoder training produced no logits.")
    return loss, logits_last


def trm_decoder_generate(
    *,
    base_model,
    trm_decoder: TrmDecoderModule,
    tokenizer,
    prompts: list[str],
    device: torch.device,
    max_input_length: int,
    max_generation_length: int,
    num_return_sequences: int,
    seed_texts: list[str] | None = None,
    return_token_ids: bool = False,
) -> list[list[str]] | tuple[list[list[str]], list[list[int]]]:
    """Generate outputs with TRM decoder in a non-autoregressive fashion."""
    if not prompts:
        return []
    base_model.eval()
    trm_decoder.eval()

    encoded = tokenizer(
        prompts,
        max_length=max_input_length,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded.input_ids.to(device)
    attention_mask = encoded.attention_mask.to(device) if hasattr(encoded, "attention_mask") else None

    encoder = getattr(base_model, "get_encoder", None)
    if encoder is None or not callable(encoder):
        raise ValueError("TRM decoder requires a seq2seq model with get_encoder().")

    with torch.no_grad():
        enc_out = encoder()(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        encoder_hidden = enc_out.last_hidden_state

    bsz = int(input_ids.shape[0])
    target_len = min(int(max_generation_length), trm_decoder.pos_emb.num_embeddings)
    dtype = encoder_hidden.dtype

    seed_hidden = None
    if seed_texts and getattr(trm_decoder.settings, "seed_from_decoder", False):
        seed_hidden = _decoder_hidden_from_seed_texts(
            base_model=base_model,
            tokenizer=tokenizer,
            seed_texts=seed_texts,
            device=device,
            encoder_hidden=encoder_hidden,
            encoder_attention_mask=attention_mask,
            target_len=target_len,
        )

    # Prepare encoder input
    encoder_input = trm_decoder._prepare_encoder_input(encoder_hidden, attention_mask, target_len)

    # Initialize state
    z = trm_decoder.init_state(bsz, target_len, device, dtype)
    if seed_hidden is not None:
        z = _blend_state(z, seed_hidden.to(dtype), trm_decoder.settings.seed_from_decoder_blend)

    max_steps = max(1, int(trm_decoder.settings.max_steps or 1))
    n_latent = max(1, int(trm_decoder.settings.n_latent or 1))
    use_halt = bool(trm_decoder.settings.use_halt)
    threshold = float(trm_decoder.settings.halt_threshold or 0.99)

    tokens_last = torch.full((bsz, target_len), int(tokenizer.pad_token_id), device=device, dtype=torch.long)
    eos_id = tokenizer.eos_token_id

    with torch.no_grad():
        for _t in range(max_steps):
            # Inner loop
            for _k in range(n_latent):
                z = trm_decoder.forward_step(z, encoder_input)

            # Get predictions
            logits = trm_decoder.lm_head(trm_decoder.output_norm(z))
            tokens_last = logits.argmax(dim=-1)

            # Handle EOS
            if eos_id is not None:
                eos_mask = tokens_last.eq(int(eos_id))
                if eos_mask.any():
                    idxs = eos_mask.float().argmax(dim=1)
                    for i, stop in enumerate(idxs.tolist()):
                        if stop <= 0 and not eos_mask[i, 0].item():
                            continue
                        stop_i = int(stop)
                        if stop_i + 1 < target_len:
                            tokens_last[i, stop_i + 1:] = int(tokenizer.pad_token_id)

            # Early halt check
            if use_halt and trm_decoder.halt_probability(z) >= threshold:
                break

    token_ids = tokens_last.detach().cpu().tolist()
    decoded = tokenizer.batch_decode(tokens_last, skip_special_tokens=True)
    decoded = [d.strip() for d in decoded]
    out: list[list[str]] = []
    rep = max(1, int(num_return_sequences or 1))
    for text in decoded:
        out.append([text] * rep)
    if return_token_ids:
        return out, token_ids
    return out


def save_trm_decoder(output_dir: str, *, trm_decoder: TrmDecoderModule) -> str:
    """Save TRM decoder module state."""
    os.makedirs(output_dir, exist_ok=True)
    payload = {
        "settings": asdict(trm_decoder.settings),
        "hidden_size": trm_decoder.hidden_size,
        "vocab_size": trm_decoder.vocab_size,
        "state_dict": trm_decoder.state_dict(),
    }
    path = os.path.join(output_dir, TRM_DECODER_STATE_FILENAME)
    torch.save(payload, path)
    return path


def load_trm_decoder(
    output_dir: str,
    *,
    device: torch.device,
    hidden_size: int,
    vocab_size: int,
) -> TrmDecoderModule | None:
    """Load TRM decoder module from checkpoint."""
    path = os.path.join(output_dir, TRM_DECODER_STATE_FILENAME)
    if not os.path.exists(path):
        return None
    payload = torch.load(path, map_location="cpu")
    settings_dict = payload.get("settings") or {}
    try:
        settings = TrmSettings(**settings_dict)
    except Exception:
        settings = TrmSettings(enabled=True, use_decoder_module=True)
        for k, v in settings_dict.items():
            if hasattr(settings, k):
                setattr(settings, k, v)

    saved_hidden = payload.get("hidden_size")
    if saved_hidden is not None:
        with suppress(Exception):
            hidden_size = int(saved_hidden)

    saved_vocab = payload.get("vocab_size")
    if saved_vocab is not None:
        with suppress(Exception):
            vocab_size = int(saved_vocab)

    trm_decoder = TrmDecoderModule(hidden_size=hidden_size, vocab_size=vocab_size, settings=settings)
    state_dict = payload.get("state_dict") or {}
    trm_decoder.load_state_dict(state_dict, strict=False)
    trm_decoder.to(device)
    trm_decoder.eval()
    return trm_decoder


def _shift_right(input_ids: torch.Tensor, decoder_start_id: int, pad_id: int) -> torch.Tensor:
    shifted = input_ids.new_full(input_ids.shape, int(pad_id))
    if input_ids.numel() == 0:
        return shifted
    shifted[:, 0] = int(decoder_start_id)
    shifted[:, 1:] = input_ids[:, :-1]
    return shifted


def _blend_state(base_state: torch.Tensor, seed_state: torch.Tensor, blend: float) -> torch.Tensor:
    try:
        blend_value = float(blend)
    except Exception:
        blend_value = 1.0
    if not math.isfinite(blend_value):
        blend_value = 1.0
    blend_value = max(0.0, min(1.0, blend_value))
    if blend_value == 0.0:
        return base_state
    if blend_value == 1.0:
        return seed_state
    return base_state + blend_value * (seed_state - base_state)


def _decoder_hidden_from_labels(
    *,
    base_model,
    labels: torch.Tensor,
    device: torch.device,
    encoder_hidden: torch.Tensor,
    encoder_attention_mask: torch.Tensor | None,
    target_len: int,
) -> torch.Tensor | None:
    if labels is None or labels.numel() == 0:
        return None

    pad_id = getattr(getattr(base_model, "config", None), "pad_token_id", None)
    if pad_id is None:
        pad_id = 0
    decoder_start_id = getattr(getattr(base_model, "config", None), "decoder_start_token_id", None)
    if decoder_start_id is None:
        decoder_start_id = pad_id

    labels_clean = labels.clone()
    labels_clean = labels_clean.masked_fill(labels_clean.eq(-100), int(pad_id))
    decoder_input_ids = _shift_right(labels_clean, int(decoder_start_id), int(pad_id)).to(device)
    decoder_attention_mask = decoder_input_ids.ne(int(pad_id)).long()

    decoder = getattr(base_model, "get_decoder", None)
    decoder_module = decoder() if decoder is not None and callable(decoder) else getattr(base_model, "decoder", None)
    if decoder_module is None:
        return None

    with torch.no_grad():
        dec_out = decoder_module(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=encoder_attention_mask,
            return_dict=True,
            use_cache=False,
        )
    decoder_hidden = getattr(dec_out, "last_hidden_state", None)
    if decoder_hidden is None:
        decoder_hidden = dec_out[0]
    if decoder_hidden is None:
        return None

    seq_len = int(decoder_hidden.size(1))
    if seq_len < target_len:
        pad = torch.zeros(
            (decoder_hidden.size(0), target_len - seq_len, decoder_hidden.size(2)),
            device=decoder_hidden.device,
            dtype=decoder_hidden.dtype,
        )
        decoder_hidden = torch.cat([decoder_hidden, pad], dim=1)
    elif seq_len > target_len:
        decoder_hidden = decoder_hidden[:, :target_len, :]
    return decoder_hidden


def _decoder_hidden_from_seed_texts(
    *,
    base_model,
    tokenizer,
    seed_texts: list[str],
    device: torch.device,
    encoder_hidden: torch.Tensor,
    encoder_attention_mask: torch.Tensor | None,
    target_len: int,
) -> torch.Tensor | None:
    if not seed_texts:
        return None
    seed_texts = ["" if t is None else str(t) for t in seed_texts]
    if not any(t.strip() for t in seed_texts):
        return None

    encoded = tokenizer(
        seed_texts,
        max_length=int(target_len),
        padding=True,
        truncation=True,
        return_tensors="pt",
        add_special_tokens=False,
    )
    seed_ids = encoded.input_ids
    if seed_ids.numel() == 0:
        return None

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    decoder_start_id = getattr(getattr(base_model, "config", None), "decoder_start_token_id", None)
    if decoder_start_id is None:
        decoder_start_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else pad_id

    decoder_input_ids = _shift_right(seed_ids, int(decoder_start_id), int(pad_id)).to(device)
    decoder_attention_mask = decoder_input_ids.ne(int(pad_id)).long()

    decoder = getattr(base_model, "get_decoder", None)
    decoder_module = decoder() if decoder is not None and callable(decoder) else getattr(base_model, "decoder", None)
    if decoder_module is None:
        return None

    with torch.no_grad():
        dec_out = decoder_module(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=encoder_attention_mask,
            return_dict=True,
            use_cache=False,
        )
    decoder_hidden = getattr(dec_out, "last_hidden_state", None)
    if decoder_hidden is None:
        decoder_hidden = dec_out[0]
    if decoder_hidden is None:
        return None

    seq_len = int(decoder_hidden.size(1))
    if seq_len < target_len:
        pad = torch.zeros(
            (decoder_hidden.size(0), target_len - seq_len, decoder_hidden.size(2)),
            device=decoder_hidden.device,
            dtype=decoder_hidden.dtype,
        )
        decoder_hidden = torch.cat([decoder_hidden, pad], dim=1)
    elif seq_len > target_len:
        decoder_hidden = decoder_hidden[:, :target_len, :]
    return decoder_hidden


def _apply_t5_logits_scaling(base_model, logits: torch.Tensor) -> torch.Tensor:
    model_dim = getattr(base_model, "model_dim", None)
    if model_dim is None:
        return logits
    try:
        scale = float(model_dim) ** -0.5
    except Exception:
        return logits
    return logits * scale


def _apply_logits_bias(base_model, logits: torch.Tensor) -> torch.Tensor:
    bias = getattr(base_model, "final_logits_bias", None)
    if bias is None:
        return logits
    try:
        return logits + bias.to(logits.device)
    except Exception:
        return logits


def trm_forward_train(
    *,
    base_model,
    trm: TrmModule,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (loss, logits_last) for TRM deep-supervision training."""
    encoder = getattr(base_model, "get_encoder", None)
    if encoder is None or not callable(encoder):
        raise ValueError("TRM requires a seq2seq model with get_encoder().")
    enc_out = encoder()(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
    encoder_hidden = enc_out.last_hidden_state

    bsz = int(input_ids.shape[0])
    # Trim target length to the max non-pad tokens in this batch (reduces wasted compute).
    with torch.no_grad():
        valid_per_row = labels.ne(-100).sum(dim=1)
        target_len = int(valid_per_row.max().item()) if valid_per_row.numel() else int(labels.shape[1])
    target_len = max(1, min(target_len, int(labels.shape[1])))
    labels = labels[:, :target_len]
    target_key_padding_mask = labels.eq(-100)
    x = trm.compute_x(encoder_hidden, attention_mask, target_len=target_len)
    y = torch.zeros((bsz, target_len, trm.hidden_size), device=encoder_hidden.device, dtype=encoder_hidden.dtype)
    z = torch.zeros_like(y)
    if getattr(trm.settings, "seed_from_decoder", False):
        seed_hidden = _decoder_hidden_from_labels(
            base_model=base_model,
            labels=labels,
            device=encoder_hidden.device,
            encoder_hidden=encoder_hidden,
            encoder_attention_mask=attention_mask,
            target_len=target_len,
        )
        if seed_hidden is not None:
            z = _blend_state(z, seed_hidden.to(z.dtype), trm.settings.seed_from_decoder_blend)

    lm_head = getattr(base_model, "lm_head", None)
    if lm_head is None:
        raise ValueError("TRM requires base_model.lm_head")

    total_loss = torch.tensor(0.0, device=encoder_hidden.device)
    logits_last: torch.Tensor | None = None
    n_sup = max(1, int(trm.settings.n_sup or 1))
    n_latent = max(0, int(trm.settings.n_latent or 0))
    label_smoothing = float(trm.settings.label_smoothing or 0.0)

    for _t in range(n_sup):
        for _k in range(n_latent):
            z = trm.update_z(x, y, z, key_padding_mask=target_key_padding_mask)
        y = trm.update_y(x, y, z, key_padding_mask=target_key_padding_mask)

        logits = lm_head(y)
        logits = _apply_t5_logits_scaling(base_model, logits)
        logits = _apply_logits_bias(base_model, logits)
        logits_last = logits

        step_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
            label_smoothing=label_smoothing,
        )
        total_loss = total_loss + step_loss

    loss = total_loss / float(n_sup)
    if logits_last is None:
        raise RuntimeError("TRM training produced no logits.")
    return loss, logits_last


def trm_generate(
    *,
    base_model,
    trm: TrmModule,
    tokenizer,
    prompts: list[str],
    device: torch.device,
    max_input_length: int,
    max_generation_length: int,
    num_return_sequences: int,
    seed_texts: list[str] | None = None,
    return_token_ids: bool = False,
) -> list[list[str]] | tuple[list[list[str]], list[list[int]]]:
    """Generate outputs with TRM in a non-autoregressive, iterative fashion."""
    if not prompts:
        return []
    base_model.eval()
    encoded = tokenizer(
        prompts,
        max_length=max_input_length,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded.input_ids.to(device)
    attention_mask = encoded.attention_mask.to(device) if hasattr(encoded, "attention_mask") else None

    encoder = getattr(base_model, "get_encoder", None)
    if encoder is None or not callable(encoder):
        raise ValueError("TRM requires a seq2seq model with get_encoder().")
    with torch.no_grad():
        enc_out = encoder()(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        encoder_hidden = enc_out.last_hidden_state

    bsz = int(input_ids.shape[0])
    target_len = int(max_generation_length)
    x = trm.compute_x(encoder_hidden, attention_mask, target_len=target_len)
    y = torch.zeros((bsz, target_len, trm.hidden_size), device=device, dtype=encoder_hidden.dtype)
    z = torch.zeros_like(y)

    if seed_texts and getattr(trm.settings, "seed_from_decoder", False):
        seed_hidden = _decoder_hidden_from_seed_texts(
            base_model=base_model,
            tokenizer=tokenizer,
            seed_texts=seed_texts,
            device=device,
            encoder_hidden=encoder_hidden,
            encoder_attention_mask=attention_mask,
            target_len=target_len,
        )
        if seed_hidden is not None:
            z = _blend_state(z, seed_hidden.to(z.dtype), trm.settings.seed_from_decoder_blend)

    lm_head = getattr(base_model, "lm_head", None)
    if lm_head is None:
        raise ValueError("TRM requires base_model.lm_head")

    max_steps = max(1, int(trm.settings.max_steps or 1))
    n_latent = max(0, int(trm.settings.n_latent or 0))
    use_halt = bool(trm.settings.use_halt)
    threshold = float(trm.settings.halt_threshold or 0.99)

    tokens_last = torch.full((bsz, target_len), int(tokenizer.pad_token_id), device=device, dtype=torch.long)
    eos_id = tokenizer.eos_token_id

    with torch.no_grad():
        for _t in range(max_steps):
            for _k in range(n_latent):
                z = trm.update_z(x, y, z)
            y = trm.update_y(x, y, z)
            logits = lm_head(y)
            logits = _apply_t5_logits_scaling(base_model, logits)
            logits = _apply_logits_bias(base_model, logits)
            tokens_last = logits.argmax(dim=-1)
            if eos_id is not None:
                # Zero out everything after the first EOS to keep decoding clean.
                eos_mask = tokens_last.eq(int(eos_id))
                if eos_mask.any():
                    # Compute first EOS position per row (or target_len if none)
                    idxs = eos_mask.float().argmax(dim=1)
                    for i, stop in enumerate(idxs.tolist()):
                        if stop <= 0 and not eos_mask[i, 0].item():
                            continue
                        stop_i = int(stop)
                        if stop_i + 1 < target_len:
                            tokens_last[i, stop_i + 1 :] = int(tokenizer.pad_token_id)
            if use_halt and trm.halt_probability(z) >= threshold:
                break

    token_ids = tokens_last.detach().cpu().tolist()
    decoded = tokenizer.batch_decode(tokens_last, skip_special_tokens=True)
    decoded = [d.strip() for d in decoded]
    out: list[list[str]] = []
    rep = max(1, int(num_return_sequences or 1))
    for text in decoded:
        out.append([text] * rep)
    if return_token_ids:
        return out, token_ids
    return out


def save_trm(output_dir: str, *, trm: TrmModule) -> str:
    os.makedirs(output_dir, exist_ok=True)
    payload = {
        "settings": asdict(trm.settings),
        "hidden_size": trm.hidden_size,
        "state_dict": trm.state_dict(),
    }
    path = os.path.join(output_dir, TRM_STATE_FILENAME)
    torch.save(payload, path)
    return path


def load_trm(output_dir: str, *, device: torch.device, hidden_size: int) -> TrmModule | None:
    path = os.path.join(output_dir, TRM_STATE_FILENAME)
    if not os.path.exists(path):
        return None
    payload = torch.load(path, map_location="cpu")
    settings_dict = payload.get("settings") or {}
    try:
        settings = TrmSettings(**settings_dict)
    except Exception:
        settings = TrmSettings(enabled=True)
        for k, v in settings_dict.items():
            if hasattr(settings, k):
                setattr(settings, k, v)
    saved_hidden = payload.get("hidden_size")
    if saved_hidden is not None:
        with suppress(Exception):
            hidden_size = int(saved_hidden)
    trm = TrmModule(hidden_size=hidden_size, settings=settings)
    state_dict = payload.get("state_dict") or {}
    trm.load_state_dict(state_dict, strict=False)
    trm.to(device)
    trm.eval()
    return trm
