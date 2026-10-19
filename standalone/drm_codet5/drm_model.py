"""Small, checkpoint-compatible port of the ordinary support-conditioned DRM.

The competition notebook cannot import the research repository.  This file is
therefore a deliberately narrow port of the path used by the ordinary C4
W1280/W2048 checkpoints:

* shared convolutional support encoder (mean pooled demonstrations),
* two dense recurrent transformer layers, used for two warm-up cycles and one
  gradient cycle, and
* the W2048 support edit-logit prior.

Optional routed blocks, auxiliary critics, learned positional embeddings and
experimental schedulers are intentionally rejected.  They are not present in
the checkpoint manifests supported here.  The names of all trainable modules
match ``RecursiveReasoningCore`` so a saved ``model_state_dict`` loads without
key guessing.  ``load_checkpoint`` accepts the compiled prefix used by the
source checkpoints and reports every unsupported or missing key.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F


IGNORE_LABEL_ID = -100
PAD_TOKEN_ID = 0
EOS_TOKEN_ID = 1
COLOR_TOKEN_START = 2
MASK_TOKEN_ID = 12
VOCAB_SIZE = 13
SEQ_LEN = 900
PREFIX_TOKENS = 16


def _trunc_normal_(tensor: torch.Tensor, std: float) -> torch.Tensor:
    """The JAX/Flax truncated normal used by the source ``common.py``."""
    if std == 0:
        return tensor.zero_()
    lower, upper = -2.0, 2.0
    sqrt2 = math.sqrt(2.0)
    a = math.erf(lower / sqrt2)
    b = math.erf(upper / sqrt2)
    z = (b - a) / 2.0
    c = (2.0 * math.pi) ** -0.5
    pdf_u = c * math.exp(-0.5 * lower**2)
    pdf_l = c * math.exp(-0.5 * upper**2)
    corrected = std / math.sqrt(
        1.0
        - (upper * pdf_u - lower * pdf_l) / z
        - ((pdf_u - pdf_l) / z) ** 2
    )
    with torch.no_grad():
        tensor.uniform_(a, b).erfinv_().mul_(sqrt2 * corrected)
        tensor.clip_(lower * corrected, upper * corrected)
    return tensor


class CastedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        _trunc_normal_(self.weight, 1.0 / math.sqrt(in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(value.dtype)
        bias = self.bias.to(value.dtype) if self.bias is not None else None
        return F.linear(value, weight, bias)


class CastedEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, cast_to: torch.dtype) -> None:
        super().__init__()
        self.cast_to = cast_to
        self.embedding_weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        _trunc_normal_(self.embedding_weight, 1.0 / math.sqrt(embedding_dim))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return F.embedding(value, self.embedding_weight.to(self.cast_to))


def rms_norm(value: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    dtype = value.dtype
    value = value.to(torch.float32)
    value = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps)
    return value.to(dtype)


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    first, second = value[..., : value.shape[-1] // 2], value[..., value.shape[-1] // 2 :]
    return torch.cat((-second, first), dim=-1)


def _apply_rope(query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    dtype = query.dtype
    query = query.to(cos.dtype)
    key = key.to(cos.dtype)
    query = query * cos.unsqueeze(-2) + _rotate_half(query) * sin.unsqueeze(-2)
    key = key * cos.unsqueeze(-2) + _rotate_half(key) * sin.unsqueeze(-2)
    return query.to(dtype), key.to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        positions = torch.arange(max_position_embeddings, dtype=torch.float32)
        frequencies = torch.outer(positions, inv_freq)
        embeddings = torch.cat((frequencies, frequencies), dim=-1)
        self.register_buffer("cos_cached", embeddings.cos(), persistent=False)
        self.register_buffer("sin_cached", embeddings.sin(), persistent=False)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos_cached, self.sin_cached


class Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, head_dim: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.qkv_proj = CastedLinear(hidden_size, 3 * num_heads * head_dim, bias=False)
        self.o_proj = CastedLinear(num_heads * head_dim, hidden_size, bias=False)

    def forward(self, cos_sin: tuple[torch.Tensor, torch.Tensor], hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, token_count, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states).view(batch_size, token_count, 3 * self.num_heads, self.head_dim)
        query, key, value = qkv.chunk(3, dim=2)
        query, key = _apply_rope(query, key, *cos_sin)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        output = F.scaled_dot_product_attention(query, key, value, is_causal=False)
        output = output.transpose(1, 2).reshape(batch_size, token_count, -1)
        return self.o_proj(output)


def _find_multiple(value: int, multiple: int) -> int:
    return -((-value) // multiple) * multiple


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, expansion: float) -> None:
        super().__init__()
        intermediate = _find_multiple(round(expansion * hidden_size * 2 / 3), 256)
        self.gate_up_proj = CastedLinear(hidden_size, 2 * intermediate, bias=False)
        self.down_proj = CastedLinear(intermediate, hidden_size, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        gate, update = self.gate_up_proj(value).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * update)


class Layer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, expansion: float) -> None:
        super().__init__()
        self.self_attn = Attention(hidden_size, num_heads, hidden_size // num_heads)
        self.mlp = SwiGLU(hidden_size, expansion)

    def forward(self, cos_sin: tuple[torch.Tensor, torch.Tensor], hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = rms_norm(hidden_states + self.self_attn(cos_sin, hidden_states))
        hidden_states = rms_norm(hidden_states + self.mlp(hidden_states))
        return hidden_states


class RecurrentBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, expansion: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [Layer(hidden_size, num_heads, expansion), Layer(hidden_size, num_heads, expansion)]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_injection: torch.Tensor,
        *,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        hidden_states = hidden_states + input_injection
        for layer in self.layers:
            hidden_states = layer(cos_sin, hidden_states)
        return hidden_states


class SupportSetEncoder(nn.Module):
    """Exact mean-pooled conv support encoder used by ordinary C4 checkpoints."""

    def __init__(self, vocab_size: int, hidden_size: int, channels: int = 64) -> None:
        super().__init__()
        token_dim = max(channels // 2, 16)
        self.token_embedding = nn.Embedding(vocab_size, token_dim, padding_idx=0)
        self.pair_encoder = nn.Sequential(
            nn.Conv2d(2 * token_dim, channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, 2 * channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(2 * channels, 2 * channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.project = nn.Sequential(
            nn.Linear(2 * channels, 2 * channels),
            nn.GELU(),
            nn.Linear(2 * channels, hidden_size),
        )
        self.no_support = nn.Parameter(torch.zeros(hidden_size))
        self.output_scale = hidden_size ** -0.5

    def forward(
        self,
        support_inputs: torch.Tensor,
        support_labels: torch.Tensor,
        support_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, support_count, sequence_length = support_inputs.shape
        side = math.isqrt(sequence_length)
        if side * side != sequence_length:
            raise ValueError("support sequence length must be square")
        input_tokens = self.token_embedding(support_inputs.to(torch.long))
        label_tokens = self.token_embedding(support_labels.to(torch.long))
        pairs = torch.cat((input_tokens, label_tokens), dim=-1)
        pairs = pairs.view(batch_size * support_count, side, side, -1).permute(0, 3, 1, 2)
        vectors = self.pair_encoder(pairs).flatten(1).view(batch_size, support_count, -1)
        valid = support_mask.to(torch.bool)
        weights = valid.to(vectors.dtype).unsqueeze(-1)
        pooled = (vectors * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        task_vector = self.project(pooled) * self.output_scale
        return torch.where(valid.any(dim=1, keepdim=True), task_vector, self.no_support.unsqueeze(0))


class SupportEditLogitPrior(nn.Module):
    """The two-gate W2048 support transition prior, copied from dense_priors.

    The ordinary W2048 checkpoint used the ``observed_only_neutral`` control.
    Keeping that mode explicit matters for unseen source colors: they must not
    receive the identity-copy fallback used by the source class default.
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int = VOCAB_SIZE,
        mask_token_id: int = MASK_TOKEN_ID,
        mode: str = "observed_only_neutral",
    ) -> None:
        super().__init__()
        if mode not in {"support_with_copy_fallback", "observed_only_neutral", "identity_copy_only"}:
            raise ValueError(f"unsupported support edit prior mode: {mode}")
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.mask_token_id = mask_token_id
        self.mode = mode
        self.gate_weight = nn.Parameter(torch.zeros(hidden_size))
        self.gate_bias = nn.Parameter(torch.zeros(()))

    def _is_color(self, tokens: torch.Tensor) -> torch.Tensor:
        return (tokens >= COLOR_TOKEN_START) & (tokens < COLOR_TOKEN_START + 10)

    def _transition(self, support_inputs: torch.Tensor, support_labels: torch.Tensor, support_mask: torch.Tensor):
        source = support_inputs.to(torch.long) - COLOR_TOKEN_START
        target = support_labels.to(torch.long) - COLOR_TOKEN_START
        input_colors = self._is_color(support_inputs)
        output_colors = self._is_color(support_labels)
        aligned = (input_colors == output_colors).all(dim=-1) & support_mask.to(torch.bool)
        valid = aligned.unsqueeze(-1) & input_colors & output_colors
        pair_ids = source * 10 + target
        safe = torch.where(valid, pair_ids, torch.zeros_like(pair_ids))
        counts = torch.zeros(support_inputs.shape[0], 100, device=support_inputs.device, dtype=torch.float32)
        counts.scatter_add_(1, safe.reshape(safe.shape[0], -1), valid.reshape(valid.shape[0], -1).float())
        counts = counts.view(-1, 10, 10)
        rows = counts.sum(-1, keepdim=True)
        seen = rows.squeeze(-1) > 0
        empirical = counts / rows.clamp_min(1)
        identity = torch.eye(10, device=counts.device, dtype=counts.dtype).unsqueeze(0)
        if self.mode == "identity_copy_only":
            distributions = identity.expand(counts.shape[0], -1, -1)
        elif self.mode == "observed_only_neutral":
            neutral = torch.full_like(identity, 1 / 10)
            distributions = torch.where(seen.unsqueeze(-1), empirical, neutral)
        else:
            distributions = torch.where(seen.unsqueeze(-1), empirical, identity)
        return distributions, seen

    def logit_delta(self, hidden_states, query_inputs, support_inputs, support_labels, support_mask):
        distributions, seen = self._transition(support_inputs, support_labels, support_mask)
        source_rows = query_inputs.to(torch.long) - COLOR_TOKEN_START
        valid_query = self._is_color(query_inputs)
        safe_rows = source_rows.clamp(0, 9)
        batch_indices = torch.arange(query_inputs.shape[0], device=query_inputs.device).view(-1, 1)
        selected = distributions[batch_indices, safe_rows]
        query_seen = seen[batch_indices, safe_rows] & valid_query
        log_prior = selected.clamp_min(1e-6).log()
        log_prior = log_prior - log_prior.mean(dim=-1, keepdim=True)
        if self.mode == "observed_only_neutral":
            # Avoid depending on rounded log(0.1)-log(0.1) cancellation for
            # unseen rows; neutral rows are causally zero by definition.
            log_prior = torch.where(
                query_seen.unsqueeze(-1), log_prior, torch.zeros_like(log_prior)
            )
        log_prior = torch.where(valid_query.unsqueeze(-1), log_prior, torch.zeros_like(log_prior))
        gate = torch.tanh(
            (hidden_states * self.gate_weight.to(hidden_states.dtype).view(1, 1, -1)).sum(dim=-1, keepdim=True)
            + self.gate_bias.to(hidden_states.dtype)
        )
        color_delta = gate.to(log_prior.dtype) * log_prior
        delta = F.pad(color_delta, (COLOR_TOKEN_START, self.vocab_size - (COLOR_TOKEN_START + 10)))
        return delta.to(hidden_states.dtype)


@dataclass(frozen=True)
class DRMConfig:
    hidden_size: int
    num_heads: int
    expansion: float = 4.0
    seq_len: int = SEQ_LEN
    vocab_size: int = VOCAB_SIZE
    mask_token_id: int = MASK_TOKEN_ID
    puzzle_emb_len: int = PREFIX_TOKENS
    h_cycles: int = 3
    l_cycles: int = 4
    diffusion_train_steps: int = 1000
    diffusion_inference_steps: int = 16
    dense_edit_logit_prior_mode: str = "observed_only_neutral"
    halt_loss_backprop_to_backbone: bool = False
    elastic_recurrence_depths: tuple[int, ...] = ()
    elastic_recurrence_schedule: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Validate the small subset of source config controls we support.

        The source model rejects malformed elastic controls while it is being
        constructed.  Keeping that check here prevents an open-coded notebook
        config from silently selecting an invalid train-time recurrence depth;
        inference remains the fixed C4 path regardless of these fields.
        """
        depths = tuple(int(depth) for depth in self.elastic_recurrence_depths)
        schedule = tuple(int(depth) for depth in self.elastic_recurrence_schedule)
        if any(depth <= 0 for depth in depths):
            raise ValueError("elastic_recurrence_depths must contain positive values")
        if len(set(depths)) != len(depths):
            raise ValueError("elastic_recurrence_depths must not contain duplicates")
        if schedule and not depths:
            raise ValueError("elastic_recurrence_schedule requires elastic_recurrence_depths")
        if any(depth <= 0 for depth in schedule):
            raise ValueError("elastic_recurrence_schedule must contain positive values")
        if any(depth not in depths for depth in schedule):
            raise ValueError("elastic_recurrence_schedule must use configured elastic depths")


class DRMModel(nn.Module):
    """Ordinary DRM adapter consumed by :mod:`drm_engine`.

    ``train_batch`` performs one source-compatible diffusion/recurrence call;
    ``predict`` performs the source's fixed 16-boundary denoising loop and
    returns token logits for AIRV aggregation.
    """

    def __init__(self, width: int = 2048, *, config: DRMConfig | None = None) -> None:
        super().__init__()
        explicit_config = config is not None
        self.config = config or DRMConfig(hidden_size=width, num_heads=32 if width == 2048 else 20)
        if not explicit_config and self.config.hidden_size not in (1280, 2048):
            raise ValueError("standalone ordinary DRM supports W1280 and W2048")
        if self.config.hidden_size % self.config.num_heads or self.config.hidden_size // self.config.num_heads != 64:
            raise ValueError("ordinary DRM requires 64-dimensional attention heads")
        self.embed_scale = math.sqrt(self.config.hidden_size)
        self.embed_tokens = CastedEmbedding(self.config.vocab_size, self.config.hidden_size, torch.bfloat16)
        self.embed_tokens_labels = CastedEmbedding(self.config.vocab_size, self.config.hidden_size, torch.bfloat16)
        self.lm_head = CastedLinear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.q_head = CastedLinear(self.config.hidden_size, 2, bias=True)
        self.support_encoder = SupportSetEncoder(self.config.vocab_size, self.config.hidden_size)
        self.recurrent_block = RecurrentBlock(self.config.hidden_size, self.config.num_heads, self.config.expansion)
        self.support_edit_logit_prior = (
            SupportEditLogitPrior(
                self.config.hidden_size,
                mode=self.config.dense_edit_logit_prior_mode,
            )
            if self.config.hidden_size == 2048
            else None
        )
        self.rotary_emb = RotaryEmbedding(
            self.config.hidden_size // self.config.num_heads,
            self.config.seq_len + self.config.puzzle_emb_len,
        )
        self.register_buffer("decode_init", torch.empty(self.config.hidden_size, dtype=torch.bfloat16), persistent=True)
        self.register_buffer("scratchpad_init", torch.empty(self.config.hidden_size, dtype=torch.bfloat16), persistent=True)
        with torch.no_grad():
            _trunc_normal_(self.decode_init, 1.0)
            _trunc_normal_(self.scratchpad_init, 1.0)
            self.q_head.weight.zero_()
            self.q_head.bias.fill_(-5)

    @property
    def core(self) -> "DRMModel":
        # Compatibility with callers that inspect the source model's core.
        return self

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        width: int | None = None,
        config: DRMConfig | None = None,
        map_location: str | torch.device = "cpu",
    ) -> "DRMModel":
        path = Path(path)
        checkpoint = torch.load(str(path), map_location=map_location, weights_only=True, mmap=True)
        state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, Mapping) else checkpoint
        if not isinstance(state, Mapping):
            raise TypeError("checkpoint does not contain a model_state_dict")
        stripped = {}
        for key, value in state.items():
            key = str(key)
            for prefix in ("_orig_mod.model.", "model.", "_orig_mod."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    break
            stripped[key] = value
        if width is None:
            width = int(stripped["core.embed_tokens.embedding_weight"].shape[-1]) if "core.embed_tokens.embedding_weight" in stripped else int(stripped["embed_tokens.embedding_weight"].shape[-1])
        model = cls(width=width, config=config)
        model.load_state_dict(_normalize_state_keys(stripped), strict=True)
        return model

    def load_checkpoint(self, path: str | Path, *, strict: bool = True) -> tuple[list[str], list[str]]:
        checkpoint = torch.load(str(Path(path)), map_location="cpu", weights_only=True, mmap=True)
        state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, Mapping) else checkpoint
        normalized = _normalize_state_keys(state)
        result = self.load_state_dict(normalized, strict=strict)
        return list(result.missing_keys), list(result.unexpected_keys)

    def _prefix(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        vector = self.support_encoder(batch["support_inputs"], batch["support_labels"], batch["support_mask"])
        tail = torch.zeros(vector.shape[0], self.config.puzzle_emb_len - 1, self.config.hidden_size, device=vector.device, dtype=vector.dtype)
        return torch.cat((vector.to(torch.bfloat16).unsqueeze(1), tail.to(torch.bfloat16)), dim=1)

    def _embed(self, tokens: torch.Tensor, prefix: torch.Tensor, *, labels: bool) -> torch.Tensor:
        embedding = (self.embed_tokens_labels if labels else self.embed_tokens)(tokens)
        return self.embed_scale * torch.cat((prefix, embedding), dim=1)

    def _diffusion_state(self, batch: Mapping[str, torch.Tensor], prefix: torch.Tensor):
        labels = batch["labels"].clone()
        labels = torch.where(labels == IGNORE_LABEL_ID, torch.zeros_like(labels), labels)
        # The source runner can provide a replayed diffusion draw.  Honor it
        # so CPU verification and checkpoint-resume callers can compare the
        # complete denoising path without relying on RNG implementation order.
        if "drm_training_initial_tokens" in batch:
            noisy = batch["drm_training_initial_tokens"].to(device=labels.device, dtype=torch.long)
            timesteps = batch.get("drm_training_initial_timesteps")
            mask = batch.get("drm_training_initial_mask")
            if timesteps is None or mask is None:
                raise KeyError("replayed diffusion state requires timesteps and mask")
            if noisy.shape != labels.shape or timesteps.shape != (labels.shape[0],) or mask.shape != labels.shape:
                raise ValueError("replayed diffusion state has incompatible shapes")
            if mask.dtype != torch.bool:
                raise TypeError("replayed diffusion mask must be boolean")
        else:
            timesteps = torch.randint(0, self.config.diffusion_train_steps, (labels.shape[0],), device=labels.device)
            x = timesteps.to(torch.float32) / self.config.diffusion_train_steps
            s = 0.008
            mask_ratio = 1.0 - torch.cos(0.5 * math.pi * ((x + s) / (1 + s)).clamp(0, 1)).square()
            mask = torch.rand_like(labels, dtype=torch.float32) < mask_ratio[:, None]
            noisy = torch.where(mask, torch.full_like(labels, self.config.mask_token_id), labels)
        return self._embed(noisy, prefix, labels=True), mask

    def _recur(
        self,
        decode: torch.Tensor,
        scratch: torch.Tensor,
        input_embedding: torch.Tensor,
        *,
        grad_cycles: int | None = None,
    ):
        cycles = self.config.l_cycles if grad_cycles is None else int(grad_cycles)
        if cycles <= 0:
            raise ValueError("recurrent depth must be positive")
        cos_sin = self.rotary_emb()
        with torch.no_grad():
            for _ in range(self.config.h_cycles - 1):
                for step in range(cycles):
                    scratch = self.recurrent_block(scratch, decode + input_embedding, cos_sin=cos_sin)
                decode = self.recurrent_block(decode, scratch, cos_sin=cos_sin)
        for _ in range(cycles):
            scratch = self.recurrent_block(scratch, decode + input_embedding, cos_sin=cos_sin)
        decode = self.recurrent_block(decode, scratch, cos_sin=cos_sin)
        return decode, scratch

    def _training_grad_cycles(self, batch: Mapping[str, torch.Tensor]) -> int:
        """Resolve the source's batch-coherent elastic TTT depth."""
        configured = tuple(
            int(value)
            for value in (self.config.elastic_recurrence_schedule or self.config.elastic_recurrence_depths)
        )
        if not configured:
            return self.config.l_cycles
        depth = batch.get("elastic_recurrence_depth")
        step = batch.get("elastic_recurrence_train_step")
        batch_size = int(batch["inputs"].shape[0])
        if depth is None or step is None:
            raise ValueError("elastic recurrence training requires depth and train-step controls")
        if depth.shape != (batch_size,) or step.shape != (batch_size,):
            raise ValueError("elastic recurrence controls must match the batch size")
        selected_depth = int(depth[0].item())
        optimizer_step = int(step[0].item())
        if bool((depth != selected_depth).any().item()) or bool((step != optimizer_step).any().item()):
            raise ValueError("elastic recurrence controls must be batch coherent")
        expected_depth = configured[(optimizer_step - 1) % len(configured)]
        if optimizer_step <= 0 or selected_depth != expected_depth:
            raise ValueError("elastic recurrence depth does not match its optimizer-step schedule")
        if selected_depth <= 0:
            raise ValueError("elastic recurrence depth must be positive")
        return selected_depth

    def _logits(self, decode: torch.Tensor, batch: Mapping[str, torch.Tensor], prefix_tokens: int) -> torch.Tensor:
        hidden = decode[:, prefix_tokens:]
        logits = self.lm_head(hidden)
        if self.support_edit_logit_prior is not None:
            logits = logits + self.support_edit_logit_prior.logit_delta(
                hidden,
                batch["inputs"],
                batch["support_inputs"],
                batch["support_labels"],
                batch["support_mask"],
            )
        return logits

    def train_batch(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        prefix = self._prefix(batch)
        input_embedding = self._embed(batch["inputs"], prefix, labels=False)
        decode, mask = self._diffusion_state(batch, prefix)
        scratch = self.scratchpad_init.to(decode.device).expand_as(decode).clone()
        decode, _ = self._recur(
            decode,
            scratch,
            input_embedding,
            grad_cycles=self._training_grad_cycles(batch),
        )
        logits = self._logits(decode, batch, self.config.puzzle_emb_len)
        labels = batch["labels"]
        valid = labels != IGNORE_LABEL_ID
        stable = _stablemax_cross_entropy(logits, labels, valid)
        divisor = valid.sum(dim=-1).clamp_min(1)
        per_example_lm = stable.sum(dim=-1) / divisor
        # The source ACT loss head trains the halt head alongside the token
        # objective.  The standalone engine uses a mean scalar per microbatch,
        # so retain the source's 0.5 weighting before that reduction.
        with torch.no_grad():
            predicted = logits.argmax(dim=-1)
            sequence_correct = ((predicted == labels) | ~valid).all(dim=-1)
        q_features = decode[:, 0]
        if not self.config.halt_loss_backprop_to_backbone:
            q_features = q_features.detach()
        q_logits = self.q_head(q_features).to(torch.float32)[:, 0]
        q_loss = F.binary_cross_entropy_with_logits(
            q_logits,
            sequence_correct.to(q_logits.dtype),
            reduction="none",
        )
        return (per_example_lm + 0.5 * q_loss).mean()

    @torch.no_grad()
    def predict(self, batch: Mapping[str, torch.Tensor], task: Any = None) -> Mapping[str, torch.Tensor]:
        prefix = self._prefix(batch)
        input_embedding = self._embed(batch["inputs"], prefix, labels=False)
        current = torch.full_like(batch["inputs"], self.config.mask_token_id)
        scratch = self.scratchpad_init.to(input_embedding.device).expand(input_embedding.shape[0], input_embedding.shape[1], -1).clone()
        last_logits = None
        timesteps = self._inference_timesteps()
        for timestep in timesteps:
            decode = self._embed(current, prefix, labels=True)
            decode, scratch = self._recur(decode, scratch, input_embedding)
            last_logits = self._logits(decode, {**batch, "inputs": batch["inputs"]}, self.config.puzzle_emb_len)
            # The source evaluator remasks the raw argmax prediction.  It does
            # not suppress MASK before this argmax; the final reported output
            # is also the raw final argmax from the last model call.
            predictions = last_logits.argmax(dim=-1)
            noise = torch.rand_like(predictions, dtype=torch.float32)
            current = torch.where(noise < float(timestep) / self.config.diffusion_train_steps, torch.full_like(predictions, self.config.mask_token_id), predictions)
        assert last_logits is not None
        q_halt_logits = self.q_head(decode[:, 0]).to(torch.float32)[:, 0]
        return {
            "logits": last_logits,
            "predictions": last_logits.argmax(dim=-1),
            "q_halt_logits": q_halt_logits,
            "scores": q_halt_logits.to(torch.float64).sigmoid(),
        }

    def _inference_timesteps(self) -> list[int]:
        points = torch.linspace(0, 1, self.config.diffusion_inference_steps)
        values = points.square() / points.square().max() * (self.config.diffusion_train_steps - 1) + 1
        return list(torch.flip(values.long(), dims=[0]).tolist())

    def forward(self, batch: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        return {"loss": self.train_batch(batch)}


def _normalize_state_keys(state: Mapping[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in state.items():
        key = str(key)
        for prefix in ("_orig_mod.model.", "model.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        if key.startswith("core."):
            key = key[5:]
        normalized[key] = value
    return normalized


def build_model(settings: Mapping[str, Any], checkpoint_path: str | Path, device: torch.device | str = "cpu") -> DRMModel:
    width = int(settings.get("width", 2048))
    config = DRMConfig(
        hidden_size=width,
        num_heads=32 if width == 2048 else 20,
        dense_edit_logit_prior_mode=str(settings.get("dense_edit_logit_prior_mode", "observed_only_neutral")),
        halt_loss_backprop_to_backbone=bool(settings.get("halt_loss_backprop_to_backbone", False)),
        elastic_recurrence_depths=tuple(int(value) for value in settings.get("elastic_recurrence_depths", ())),
        elastic_recurrence_schedule=tuple(int(value) for value in settings.get("elastic_recurrence_schedule", ())),
    )
    model = DRMModel.from_checkpoint(checkpoint_path, width=width, config=config, map_location="cpu")
    return model.to(device)


def load_state_dict_metadata(path: str | Path) -> dict[str, Any]:
    """Read checkpoint metadata on ``meta`` without materializing optimizer tensors."""
    checkpoint = torch.load(str(Path(path)), map_location="meta", weights_only=True, mmap=True)
    state = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state, Mapping):
        raise TypeError("checkpoint does not contain a mapping state dict")
    return {"keys": tuple(sorted(_normalize_state_keys(state))), "shapes": {key: tuple(value.shape) for key, value in _normalize_state_keys(state).items()}}


def _stablemax_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    x = logits.float()
    negative = x < 0
    log_s = torch.where(negative, -torch.log1p(-torch.where(negative, x, torch.zeros_like(x))), torch.log1p(torch.where(negative, torch.zeros_like(x), x)))
    log_probs = log_s - torch.logsumexp(log_s, dim=-1, keepdim=True)
    safe_labels = torch.where(valid, labels, torch.zeros_like(labels)).long()
    picked = torch.gather(log_probs, -1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return torch.where(valid, -picked, torch.zeros_like(picked))


__all__ = ["DRMConfig", "DRMModel", "build_model", "load_state_dict_metadata"]
