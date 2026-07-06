from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
import math
import os
from contextlib import suppress
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # pragma: no cover - optional in minimal test envs
    from transformers.modeling_outputs import BaseModelOutput
except Exception:  # pragma: no cover
    BaseModelOutput = None  # type: ignore


LBR_STATE_NAME = "lbr_router_state.pt"


@dataclass
class LBRSettings:
    enabled: bool = False
    depth: int = 1
    width: int = 3
    router_dim: int = 128
    router_heads: int = 4
    router_dropout: float = 0.0
    router_temperature: float = 1.0
    sampling_temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    max_depth: int = 8
    router_policy: str = "learned"
    route_strategy: str = "argmax"
    sample_with_replacement: bool = False
    train_router: bool = True
    router_loss_weight: float = 1.0
    training_positions: int = 1
    force_gold_root: bool = True
    router_lr: float = 1e-4
    base_lr: float | None = None
    seed: int | None = None
    state_name: str = LBR_STATE_NAME

    @staticmethod
    def from_config(config: dict[str, Any] | None, *, enabled_default: bool = False) -> "LBRSettings":
        raw = dict(config or {})
        if "K" in raw and "width" not in raw:
            raw["width"] = raw["K"]
        if "L" in raw and "depth" not in raw:
            raw["depth"] = raw["L"]
        allowed = {field.name for field in LBRSettings.__dataclass_fields__.values()}
        values = {key: raw[key] for key in raw if key in allowed}
        settings = LBRSettings(**values)
        settings.enabled = _as_bool(raw.get("enabled", enabled_default if "enabled" not in raw else settings.enabled))
        settings.depth = max(1, int(settings.depth))
        settings.width = max(1, int(settings.width))
        settings.router_dim = max(1, int(settings.router_dim))
        settings.router_heads = max(1, int(settings.router_heads))
        settings.max_depth = max(int(settings.max_depth), int(settings.depth))
        settings.router_temperature = max(float(settings.router_temperature or 1.0), 1e-6)
        settings.sampling_temperature = float(settings.sampling_temperature or 1.0)
        settings.top_k = max(0, int(settings.top_k or 0))
        settings.top_p = float(settings.top_p if settings.top_p is not None else 1.0)
        settings.top_p = max(0.0, min(1.0, settings.top_p))
        settings.router_policy = str(settings.router_policy or "learned").strip().lower()
        settings.route_strategy = str(settings.route_strategy or "argmax").strip().lower()
        settings.training_positions = max(0, int(settings.training_positions or 0))
        settings.router_loss_weight = max(0.0, float(settings.router_loss_weight or 0.0))
        settings.router_lr = max(0.0, float(settings.router_lr or 0.0))
        settings.sample_with_replacement = _as_bool(settings.sample_with_replacement)
        settings.train_router = _as_bool(settings.train_router)
        settings.force_gold_root = _as_bool(settings.force_gold_root)
        if settings.base_lr is not None:
            settings.base_lr = max(0.0, float(settings.base_lr))
        if settings.seed is not None:
            try:
                settings.seed = int(settings.seed)
            except Exception:
                settings.seed = None
        settings.state_name = str(settings.state_name or LBR_STATE_NAME)
        return settings


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "enabled"}:
        return True
    if text in {"0", "false", "no", "off", "disabled", "none", ""}:
        return False
    return bool(value)


class SetAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn, _ = self.mha(x, x, x, need_weights=False)
        y = self.ln1(x + self.dropout(attn))
        return self.ln2(y + self.ffn(y))


class AttnPool(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.mha = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.query.expand(x.size(0), -1, -1)
        pooled, _ = self.mha(q, x, x, need_weights=False)
        return self.ln(q + pooled).squeeze(1)


class LBRRouter(nn.Module):
    """Hierarchical set-attention router from the LBR paper, adapted for HF tensors."""

    def __init__(self, hidden_dim: int, settings: LBRSettings):
        super().__init__()
        if float(settings.router_dropout) != 0.0:
            raise ValueError("LBR router dropout must stay at 0.0 to preserve set symmetry.")
        self.hidden_dim = int(hidden_dim)
        self.settings = settings
        p = int(settings.router_dim)
        self.input_proj = nn.Linear(self.hidden_dim, p)
        self.depth_embed = nn.Embedding(max(int(settings.max_depth), int(settings.depth)), p)
        self.cls = nn.Parameter(torch.randn(1, 1, p) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=p,
            nhead=int(settings.router_heads),
            dim_feedforward=p * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.path_encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.subtree_sab = SetAttentionBlock(p, int(settings.router_heads), 0.0)
        self.subtree_pool = AttnPool(p, int(settings.router_heads), 0.0)
        self.candidate_sab = SetAttentionBlock(p, int(settings.router_heads), 0.0)
        self.score = nn.Linear(p, 1)

    def forward(self, path_hidden_states: torch.Tensor, width: int | None = None) -> torch.Tensor:
        if path_hidden_states.dim() != 4:
            raise ValueError(
                "LBR router expects hidden states shaped (batch, paths, depth, hidden), "
                f"got {tuple(path_hidden_states.shape)}"
            )
        bsz, total_paths, depth, hidden = path_hidden_states.shape
        if hidden != self.hidden_dim:
            raise ValueError(f"LBR hidden dim mismatch: router={self.hidden_dim}, input={hidden}")
        k = int(width or self.settings.width)
        if total_paths % k != 0:
            raise ValueError(f"LBR path count {total_paths} is not divisible by width {k}")

        flat = path_hidden_states.reshape(bsz * total_paths, depth, hidden)
        x = self.input_proj(flat)
        positions = torch.arange(depth, device=x.device).clamp(max=self.depth_embed.num_embeddings - 1)
        x = x + self.depth_embed(positions).unsqueeze(0)
        cls = self.cls.expand(x.size(0), -1, -1)
        encoded = self.path_encoder(torch.cat([cls, x], dim=1))[:, 0]
        rollout_features = encoded.reshape(bsz, total_paths, -1)

        per_subtree = total_paths // k
        grouped = rollout_features.reshape(bsz * k, per_subtree, -1)
        subtree = self.subtree_pool(self.subtree_sab(grouped)).reshape(bsz, k, -1)
        compared = self.candidate_sab(subtree)
        logits = self.score(compared).squeeze(-1)
        return logits / float(self.settings.router_temperature or 1.0)


@dataclass
class LBRPath:
    tokens: list[int]
    hidden_states: list[torch.Tensor]
    next_logits: torch.Tensor
    logprob: float


@dataclass
class LBRTree:
    paths: list[LBRPath]
    path_hidden_states: torch.Tensor
    path_token_ids: torch.Tensor
    branch_scores: torch.Tensor


@dataclass
class LBRBatchTree:
    path_hidden_states: torch.Tensor
    path_token_ids: torch.Tensor
    branch_scores: torch.Tensor


@dataclass
class _LBRBatchPath:
    owner: int
    tokens: list[int]
    hidden_states: list[torch.Tensor]
    next_logits: torch.Tensor
    logprob: float


def infer_lbr_hidden_dim(model) -> int:
    cfg = getattr(model, "config", None)
    for name in ("d_model", "hidden_size", "n_embd"):
        value = getattr(cfg, name, None)
        if value is not None:
            return int(value)
    raise ValueError("Unable to infer hidden size for LBR router from model.config.")


def attach_lbr_router(model, settings: LBRSettings, *, device=None, dtype=None) -> LBRRouter:
    router = getattr(model, "lbr_router", None)
    hidden_dim = infer_lbr_hidden_dim(model)
    if isinstance(router, LBRRouter):
        return router
    router = LBRRouter(hidden_dim, settings)
    if device is None:
        with suppress(StopIteration):
            device = next(model.parameters()).device
    if dtype is None:
        with suppress(StopIteration):
            dtype = next(model.parameters()).dtype
    if device is not None:
        router = router.to(device=device)
    if dtype is not None and dtype.is_floating_point:
        router = router.to(dtype=dtype)
    model.add_module("lbr_router", router)
    return router


def _settings_from_router(router: LBRRouter) -> dict[str, Any]:
    payload = asdict(router.settings)
    payload["hidden_dim"] = int(router.hidden_dim)
    return payload


def save_lbr_router(output_dir: str, model) -> str | None:
    router = getattr(model, "lbr_router", None)
    if not isinstance(router, LBRRouter):
        return None
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, str(router.settings.state_name or LBR_STATE_NAME))
    torch.save(
        {
            "settings": _settings_from_router(router),
            "state_dict": router.state_dict(),
        },
        path,
    )
    with open(os.path.join(output_dir, "lbr_router_config.json"), "w", encoding="utf-8") as fh:
        json.dump(_settings_from_router(router), fh, indent=2, sort_keys=True)
    return path


def load_lbr_router(model, model_dir: str, settings: LBRSettings, *, device=None, strict: bool = False) -> LBRRouter | None:
    path = os.path.join(model_dir, str(settings.state_name or LBR_STATE_NAME))
    if not os.path.exists(path):
        return None
    payload = torch.load(path, map_location=device or "cpu")
    saved_settings = payload.get("settings") if isinstance(payload, dict) else None
    if isinstance(saved_settings, dict):
        merged = {**asdict(settings), **{k: v for k, v in saved_settings.items() if k in asdict(settings)}}
        settings = LBRSettings.from_config(merged, enabled_default=settings.enabled)
    router = attach_lbr_router(model, settings, device=device)
    state = payload.get("state_dict") if isinstance(payload, dict) else payload
    missing, unexpected = router.load_state_dict(state, strict=strict)
    if strict and (missing or unexpected):
        raise RuntimeError(f"LBR router load mismatch: missing={missing}, unexpected={unexpected}")
    return router


def _filter_logits(logits: torch.Tensor, settings: LBRSettings) -> torch.Tensor:
    filtered = logits.float()
    if settings.sampling_temperature and settings.sampling_temperature > 0:
        filtered = filtered / float(settings.sampling_temperature)
    top_k = int(settings.top_k or 0)
    if top_k > 0 and top_k < filtered.numel():
        kth = torch.topk(filtered, top_k).values[..., -1]
        filtered = filtered.masked_fill(filtered < kth, float("-inf"))
    top_p = float(settings.top_p if settings.top_p is not None else 1.0)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(filtered, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > top_p
        if remove.numel() > 0:
            remove[1:] = remove[:-1].clone()
            remove[0] = False
        remove_idx = sorted_idx[remove]
        filtered = filtered.scatter(0, remove_idx, float("-inf"))
    return filtered


def _sample_candidates(
    logits: torch.Tensor,
    settings: LBRSettings,
    *,
    required_token: int | None = None,
    generator: torch.Generator | None = None,
) -> tuple[list[int], list[float]]:
    k = int(settings.width)
    filtered = _filter_logits(logits, settings)
    log_probs = F.log_softmax(filtered, dim=-1)
    probs = log_probs.exp()
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        probs = log_probs.exp()
    if settings.sampling_temperature <= 0:
        tokens = torch.topk(logits.float(), k=min(k, logits.numel())).indices.tolist()
        while len(tokens) < k:
            tokens.append(int(tokens[-1] if tokens else 0))
    else:
        nonzero = int(probs.gt(0).sum().detach().cpu().item())
        replacement = bool(settings.sample_with_replacement) or nonzero < k
        tokens = torch.multinomial(
            probs,
            num_samples=k,
            replacement=replacement,
            generator=generator,
        ).tolist()
    if required_token is not None and required_token not in tokens:
        tokens[0] = int(required_token)
    return [int(tok) for tok in tokens], [float(log_probs[int(tok)].detach().cpu().item()) for tok in tokens]


def _repeat_encoder_outputs(encoder_hidden: torch.Tensor, batch_size: int):
    if BaseModelOutput is None:
        return (encoder_hidden.repeat(batch_size, 1, 1),)
    return BaseModelOutput(last_hidden_state=encoder_hidden.repeat(batch_size, 1, 1))


def _select_encoder_outputs(encoder_hidden: torch.Tensor, owner_indices: list[int]):
    device = encoder_hidden.device
    owners = torch.tensor(owner_indices, dtype=torch.long, device=device)
    selected = encoder_hidden.index_select(0, owners)
    if BaseModelOutput is None:
        return (selected,)
    return BaseModelOutput(last_hidden_state=selected)


def _decoder_start_id(model, tokenizer=None) -> int:
    cfg = getattr(model, "config", None)
    for value in (
        getattr(cfg, "decoder_start_token_id", None),
        getattr(cfg, "bos_token_id", None),
        getattr(tokenizer, "bos_token_id", None),
        getattr(tokenizer, "pad_token_id", None),
        getattr(cfg, "pad_token_id", None),
    ):
        if value is not None:
            return int(value)
    return 0


def _eos_id(model, tokenizer=None) -> int | None:
    cfg = getattr(model, "config", None)
    for value in (getattr(tokenizer, "eos_token_id", None), getattr(cfg, "eos_token_id", None)):
        if value is not None:
            return int(value)
    return None


def _forward_decoder_paths(
    model,
    encoder_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    decoder_start_id: int,
    committed: list[int],
    paths: list[list[int]],
    *,
    output_hidden_states: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    device = encoder_hidden.device
    batch = len(paths)
    rows = [[decoder_start_id, *committed, *path] for path in paths]
    max_len = max(len(row) for row in rows)
    pad = decoder_start_id
    decoder_input_ids = torch.full((batch, max_len), pad, dtype=torch.long, device=device)
    decoder_attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    for idx, row in enumerate(rows):
        decoder_input_ids[idx, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)
        decoder_attention_mask[idx, : len(row)] = 1
    outputs = model(
        encoder_outputs=_repeat_encoder_outputs(encoder_hidden, batch),
        attention_mask=attention_mask.repeat(batch, 1),
        decoder_input_ids=decoder_input_ids,
        decoder_attention_mask=decoder_attention_mask,
        use_cache=False,
        output_hidden_states=output_hidden_states,
        return_dict=True,
    )
    lengths = decoder_attention_mask.sum(dim=1).clamp(min=1) - 1
    next_logits = outputs.logits[torch.arange(batch, device=device), lengths]
    hidden = None
    if output_hidden_states:
        hidden_states = getattr(outputs, "decoder_hidden_states", None)
        if hidden_states is None:
            hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is not None:
            hidden = hidden_states[-1][torch.arange(batch, device=device), lengths]
    return next_logits, hidden


def _forward_decoder_paths_batched(
    model,
    encoder_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    decoder_start_id: int,
    committed_by_owner: list[list[int]],
    paths: list[list[int]],
    owner_indices: list[int],
    *,
    output_hidden_states: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    device = encoder_hidden.device
    batch = len(paths)
    rows = [[decoder_start_id, *committed_by_owner[owner], *path] for owner, path in zip(owner_indices, paths)]
    max_len = max(len(row) for row in rows)
    pad = decoder_start_id
    decoder_input_ids = torch.full((batch, max_len), pad, dtype=torch.long, device=device)
    decoder_attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    for idx, row in enumerate(rows):
        decoder_input_ids[idx, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)
        decoder_attention_mask[idx, : len(row)] = 1
    owner_tensor = torch.tensor(owner_indices, dtype=torch.long, device=device)
    outputs = model(
        encoder_outputs=_select_encoder_outputs(encoder_hidden, owner_indices),
        attention_mask=attention_mask.index_select(0, owner_tensor),
        decoder_input_ids=decoder_input_ids,
        decoder_attention_mask=decoder_attention_mask,
        use_cache=False,
        output_hidden_states=output_hidden_states,
        return_dict=True,
    )
    lengths = decoder_attention_mask.sum(dim=1).clamp(min=1) - 1
    next_logits = outputs.logits[torch.arange(batch, device=device), lengths]
    hidden = None
    if output_hidden_states:
        hidden_states = getattr(outputs, "decoder_hidden_states", None)
        if hidden_states is None:
            hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is not None:
            hidden = hidden_states[-1][torch.arange(batch, device=device), lengths]
    return next_logits, hidden


def build_lbr_tree(
    model,
    encoder_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    committed: list[int],
    settings: LBRSettings,
    *,
    tokenizer=None,
    required_root_token: int | None = None,
    generator: torch.Generator | None = None,
) -> LBRTree:
    decoder_start = _decoder_start_id(model, tokenizer)
    root_logits, _ = _forward_decoder_paths(
        model,
        encoder_hidden,
        attention_mask,
        decoder_start,
        committed,
        [[]],
        output_hidden_states=False,
    )
    current = [LBRPath(tokens=[], hidden_states=[], next_logits=root_logits[0], logprob=0.0)]
    for depth_idx in range(int(settings.depth)):
        child_tokens: list[list[int]] = []
        child_logps: list[float] = []
        child_paths: list[list[int]] = []
        child_hidden_prefixes: list[list[torch.Tensor]] = []
        for parent in current:
            required = required_root_token if depth_idx == 0 else None
            toks, logps = _sample_candidates(parent.next_logits, settings, required_token=required, generator=generator)
            for tok, logp in zip(toks, logps):
                new_path = [*parent.tokens, int(tok)]
                child_tokens.append(new_path)
                child_logps.append(float(parent.logprob) + float(logp))
                child_paths.append(new_path)
                child_hidden_prefixes.append(list(parent.hidden_states))
        next_logits, hidden = _forward_decoder_paths(
            model,
            encoder_hidden,
            attention_mask,
            decoder_start,
            committed,
            child_paths,
            output_hidden_states=True,
        )
        if hidden is None:
            raise RuntimeError("LBR requires decoder hidden states, but the model did not return them.")
        current = [
            LBRPath(
                tokens=list(child_tokens[idx]),
                hidden_states=[*child_hidden_prefixes[idx], hidden[idx]],
                next_logits=next_logits[idx],
                logprob=float(child_logps[idx]),
            )
            for idx in range(len(child_paths))
        ]
    path_hidden_states = torch.stack([torch.stack(path.hidden_states, dim=0) for path in current], dim=0)
    path_token_ids = torch.tensor([path.tokens for path in current], dtype=torch.long, device=encoder_hidden.device)
    branch_scores = torch.tensor([path.logprob for path in current], dtype=torch.float32, device=encoder_hidden.device)
    return LBRTree(current, path_hidden_states, path_token_ids, branch_scores)


def build_lbr_trees_batched(
    model,
    encoder_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    committed_by_owner: list[list[int]],
    settings: LBRSettings,
    *,
    tokenizer=None,
    generators: list[torch.Generator | None] | None = None,
) -> LBRBatchTree:
    num_sequences = len(committed_by_owner)
    if num_sequences <= 0:
        raise ValueError("build_lbr_trees_batched requires at least one active sequence.")
    decoder_start = _decoder_start_id(model, tokenizer)
    owners = list(range(num_sequences))
    root_logits, _ = _forward_decoder_paths_batched(
        model,
        encoder_hidden,
        attention_mask,
        decoder_start,
        committed_by_owner,
        [[] for _ in range(num_sequences)],
        owners,
        output_hidden_states=False,
    )
    current = [
        _LBRBatchPath(owner=idx, tokens=[], hidden_states=[], next_logits=root_logits[idx], logprob=0.0)
        for idx in range(num_sequences)
    ]
    gens = generators or [None] * num_sequences
    for _depth_idx in range(int(settings.depth)):
        child_paths: list[list[int]] = []
        child_owners: list[int] = []
        child_tokens: list[list[int]] = []
        child_logps: list[float] = []
        child_hidden_prefixes: list[list[torch.Tensor]] = []
        for parent in current:
            gen = gens[parent.owner] if parent.owner < len(gens) else None
            toks, logps = _sample_candidates(parent.next_logits, settings, generator=gen)
            for tok, logp in zip(toks, logps):
                new_path = [*parent.tokens, int(tok)]
                child_paths.append(new_path)
                child_owners.append(int(parent.owner))
                child_tokens.append(new_path)
                child_logps.append(float(parent.logprob) + float(logp))
                child_hidden_prefixes.append(list(parent.hidden_states))
        next_logits, hidden = _forward_decoder_paths_batched(
            model,
            encoder_hidden,
            attention_mask,
            decoder_start,
            committed_by_owner,
            child_paths,
            child_owners,
            output_hidden_states=True,
        )
        if hidden is None:
            raise RuntimeError("LBR requires decoder hidden states, but the model did not return them.")
        current = [
            _LBRBatchPath(
                owner=int(child_owners[idx]),
                tokens=list(child_tokens[idx]),
                hidden_states=[*child_hidden_prefixes[idx], hidden[idx]],
                next_logits=next_logits[idx],
                logprob=float(child_logps[idx]),
            )
            for idx in range(len(child_paths))
        ]

    paths_per_sequence = int(settings.width) ** int(settings.depth)
    expected = num_sequences * paths_per_sequence
    if len(current) != expected:
        raise RuntimeError(f"LBR batch tree shape mismatch: got {len(current)} paths, expected {expected}.")
    path_hidden_states = torch.stack([torch.stack(path.hidden_states, dim=0) for path in current], dim=0)
    hidden_dim = path_hidden_states.size(-1)
    path_hidden_states = path_hidden_states.reshape(num_sequences, paths_per_sequence, int(settings.depth), hidden_dim)
    path_token_ids = torch.tensor([path.tokens for path in current], dtype=torch.long, device=encoder_hidden.device)
    path_token_ids = path_token_ids.reshape(num_sequences, paths_per_sequence, int(settings.depth))
    branch_scores = torch.tensor([path.logprob for path in current], dtype=torch.float32, device=encoder_hidden.device)
    branch_scores = branch_scores.reshape(num_sequences, paths_per_sequence)
    return LBRBatchTree(path_hidden_states, path_token_ids, branch_scores)


def _select_lbr_branch(model, tree: LBRTree, settings: LBRSettings, *, generator=None) -> int:
    k = int(settings.width)
    policy = str(settings.router_policy or "learned").lower()
    router = getattr(model, "lbr_router", None)
    if policy == "learned" and isinstance(router, LBRRouter):
        logits = router(tree.path_hidden_states.unsqueeze(0), k).squeeze(0).float()
        probs = F.softmax(logits, dim=-1)
        if settings.route_strategy in {"sample", "multinomial"}:
            return int(torch.multinomial(probs, 1, generator=generator).item())
        return int(torch.argmax(probs).item())

    per_subtree = max(1, int(tree.path_hidden_states.size(0)) // k)
    scores = tree.branch_scores.reshape(k, per_subtree)
    if policy in {"random", "uniform"}:
        return int(torch.randint(0, k, (1,), device=tree.branch_scores.device, generator=generator).item())
    if policy in {"greedy", "greedy_prob", "first_path"}:
        return int(torch.argmax(scores[:, 0]).item())
    # Probability-weighted subtree score: logsumexp over rollout paths.
    return int(torch.argmax(torch.logsumexp(scores, dim=1)).item())


def _select_lbr_branches(
    model,
    tree: LBRBatchTree,
    settings: LBRSettings,
    *,
    generators: list[torch.Generator | None] | None = None,
) -> list[int]:
    k = int(settings.width)
    num_sequences = int(tree.path_hidden_states.size(0))
    policy = str(settings.router_policy or "learned").lower()
    router = getattr(model, "lbr_router", None)
    gens = generators or [None] * num_sequences
    if policy == "learned" and isinstance(router, LBRRouter):
        logits = router(tree.path_hidden_states, k).float()
        probs = F.softmax(logits, dim=-1)
        if settings.route_strategy in {"sample", "multinomial"}:
            return [
                int(torch.multinomial(probs[idx], 1, generator=gens[idx] if idx < len(gens) else None).item())
                for idx in range(num_sequences)
            ]
        return torch.argmax(probs, dim=-1).detach().cpu().tolist()

    per_subtree = max(1, int(tree.path_hidden_states.size(1)) // k)
    scores = tree.branch_scores.reshape(num_sequences, k, per_subtree)
    if policy in {"random", "uniform"}:
        return [
            int(
                torch.randint(
                    0,
                    k,
                    (1,),
                    device=tree.branch_scores.device,
                    generator=gens[idx] if idx < len(gens) else None,
                ).item()
            )
            for idx in range(num_sequences)
        ]
    if policy in {"greedy", "greedy_prob", "first_path"}:
        return torch.argmax(scores[:, :, 0], dim=1).detach().cpu().tolist()
    return torch.argmax(torch.logsumexp(scores, dim=2), dim=1).detach().cpu().tolist()


def _lbr_generator(settings: LBRSettings, device: torch.device, row_idx: int, sample_idx: int) -> torch.Generator | None:
    if settings.seed is None:
        return None
    seed = (int(settings.seed) + row_idx * 104729 + sample_idx * 1009) % (2**63 - 1)
    try:
        gen = torch.Generator(device=device)
    except Exception:
        gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def _cache_supports_batch_ops(past: Any) -> bool:
    return hasattr(past, "batch_repeat_interleave") and hasattr(past, "batch_select_indices")


def _lbr_generate_texts_depth1_cached(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    generation_cfg,
    settings: LBRSettings,
) -> list[list[str]]:
    if BaseModelOutput is None:
        raise RuntimeError("Cached LBR generation requires transformers BaseModelOutput support.")

    device = input_ids.device
    enc = model.get_encoder()(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
    hidden = enc.last_hidden_state
    eos = _eos_id(model, tokenizer)
    nrs = max(1, int(getattr(generation_cfg, "num_return_sequences", 1) or 1))
    max_new = max(1, int(getattr(generation_cfg, "max_generation_length", 1) or 1))
    batch_rows = int(input_ids.size(0))
    rows: list[list[str | None]] = [[None for _ in range(nrs)] for _ in range(batch_rows)]

    seq_rows: list[int] = []
    seq_samples: list[int] = []
    committed_by_seq: list[list[int]] = []
    generators_by_seq: list[torch.Generator | None] = []
    for row_idx in range(batch_rows):
        for sample_idx in range(nrs):
            seq_rows.append(row_idx)
            seq_samples.append(sample_idx)
            committed_by_seq.append([])
            generators_by_seq.append(_lbr_generator(settings, device, row_idx, sample_idx))

    active_global = list(range(len(seq_rows)))
    if not active_global:
        return [[] for _ in range(batch_rows)]

    active_row_tensor = torch.tensor([seq_rows[idx] for idx in active_global], dtype=torch.long, device=device)
    active_hidden = hidden.index_select(0, active_row_tensor)
    active_mask = attention_mask.index_select(0, active_row_tensor)
    decoder_start = _decoder_start_id(model, tokenizer)
    start_ids = torch.full((len(active_global), 1), decoder_start, dtype=torch.long, device=device)
    root_outputs = model(
        encoder_outputs=BaseModelOutput(last_hidden_state=active_hidden),
        attention_mask=active_mask,
        decoder_input_ids=start_ids,
        use_cache=True,
        output_hidden_states=False,
        return_dict=True,
    )
    past = getattr(root_outputs, "past_key_values", None)
    if past is None or not _cache_supports_batch_ops(past):
        raise RuntimeError("Model cache does not support LBR batch select/repeat operations.")
    root_logits = root_outputs.logits[:, -1, :]
    k = int(settings.width)

    for _step in range(max_new):
        if not active_global:
            break

        candidate_tokens: list[int] = []
        candidate_logps: list[float] = []
        for local_idx, seq_idx in enumerate(active_global):
            toks, logps = _sample_candidates(
                root_logits[local_idx],
                settings,
                generator=generators_by_seq[seq_idx],
            )
            candidate_tokens.extend(toks)
            candidate_logps.extend(logps)

        candidate_past = copy.deepcopy(past)
        candidate_past.batch_repeat_interleave(k)
        candidate_ids = torch.tensor(candidate_tokens, dtype=torch.long, device=device).view(-1, 1)
        candidate_hidden = active_hidden.repeat_interleave(k, dim=0)
        candidate_mask = active_mask.repeat_interleave(k, dim=0)
        candidate_outputs = model(
            encoder_outputs=BaseModelOutput(last_hidden_state=candidate_hidden),
            attention_mask=candidate_mask,
            decoder_input_ids=candidate_ids,
            past_key_values=candidate_past,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        decoder_hidden_states = getattr(candidate_outputs, "decoder_hidden_states", None)
        if decoder_hidden_states is None:
            decoder_hidden_states = getattr(candidate_outputs, "hidden_states", None)
        if decoder_hidden_states is None:
            raise RuntimeError("Cached LBR requires decoder hidden states, but the model did not return them.")

        active_count = len(active_global)
        cand_hidden = decoder_hidden_states[-1][:, -1, :].reshape(active_count, k, 1, -1)
        cand_token_ids = candidate_ids.reshape(active_count, k, 1)
        cand_scores = torch.tensor(candidate_logps, dtype=torch.float32, device=device).reshape(active_count, k)
        tree = LBRBatchTree(cand_hidden, cand_token_ids, cand_scores)
        branches = _select_lbr_branches(
            model,
            tree,
            settings,
            generators=[generators_by_seq[idx] for idx in active_global],
        )

        next_flat_indices: list[int] = []
        next_local_indices: list[int] = []
        next_active_global: list[int] = []
        flat_next_logits = candidate_outputs.logits[:, -1, :]
        for local_idx, seq_idx in enumerate(active_global):
            branch = int(branches[local_idx])
            flat_idx = local_idx * k + branch
            token = int(cand_token_ids[local_idx, branch, 0].item())
            committed_by_seq[seq_idx].append(token)
            if eos is not None and token == eos:
                rows[seq_rows[seq_idx]][seq_samples[seq_idx]] = tokenizer.decode(
                    committed_by_seq[seq_idx],
                    skip_special_tokens=True,
                )
                continue
            next_flat_indices.append(flat_idx)
            next_local_indices.append(local_idx)
            next_active_global.append(seq_idx)

        if not next_active_global:
            active_global = []
            break

        select_flat = torch.tensor(next_flat_indices, dtype=torch.long, device=device)
        select_local = torch.tensor(next_local_indices, dtype=torch.long, device=device)
        next_past = candidate_outputs.past_key_values
        next_past.batch_select_indices(select_flat)
        past = next_past
        root_logits = flat_next_logits.index_select(0, select_flat)
        active_hidden = active_hidden.index_select(0, select_local)
        active_mask = active_mask.index_select(0, select_local)
        active_global = next_active_global

    for seq_idx, toks in enumerate(committed_by_seq):
        row = seq_rows[seq_idx]
        sample = seq_samples[seq_idx]
        if rows[row][sample] is None:
            rows[row][sample] = tokenizer.decode(toks, skip_special_tokens=True)
    return [[text if isinstance(text, str) else "" for text in row] for row in rows]


@torch.no_grad()
def lbr_generate_texts(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    generation_cfg,
    lbr_config: dict[str, Any] | LBRSettings | None,
) -> list[list[str]]:
    settings = lbr_config if isinstance(lbr_config, LBRSettings) else LBRSettings.from_config(lbr_config, enabled_default=True)
    if not settings.enabled:
        raise ValueError("lbr_generate_texts called with LBR disabled.")
    if getattr(model.config, "is_encoder_decoder", False) is not True:
        raise ValueError("Portable LBR generation currently supports encoder-decoder models only.")
    if int(settings.depth) == 1:
        try:
            return _lbr_generate_texts_depth1_cached(
                model,
                tokenizer,
                input_ids,
                attention_mask,
                generation_cfg,
                settings,
            )
        except Exception as exc:
            if _as_bool(os.environ.get("CODET5_LBR_STRICT_CACHE", False)):
                raise
            with suppress(Exception):
                print(f"[LBR] Cached depth-1 generation unavailable; falling back to full-prefix path: {exc}", flush=True)

    device = input_ids.device
    enc = model.get_encoder()(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
    hidden = enc.last_hidden_state
    eos = _eos_id(model, tokenizer)
    nrs = max(1, int(getattr(generation_cfg, "num_return_sequences", 1) or 1))
    max_new = max(1, int(getattr(generation_cfg, "max_generation_length", 1) or 1))
    batch_rows = int(input_ids.size(0))
    rows: list[list[str | None]] = [[None for _ in range(nrs)] for _ in range(batch_rows)]
    seq_rows: list[int] = []
    seq_samples: list[int] = []
    committed: list[list[int]] = []
    done: list[bool] = []
    generators: list[torch.Generator | None] = []
    for row_idx in range(batch_rows):
        for sample_idx in range(nrs):
            seq_rows.append(row_idx)
            seq_samples.append(sample_idx)
            committed.append([])
            done.append(False)
            generators.append(_lbr_generator(settings, device, row_idx, sample_idx))

    for _step in range(max_new):
        active = [idx for idx, is_done in enumerate(done) if not is_done]
        if not active:
            break
        active_rows = torch.tensor([seq_rows[idx] for idx in active], dtype=torch.long, device=device)
        tree = build_lbr_trees_batched(
            model,
            hidden.index_select(0, active_rows),
            attention_mask.index_select(0, active_rows),
            [committed[idx] for idx in active],
            settings,
            tokenizer=tokenizer,
            generators=[generators[idx] for idx in active],
        )
        branches = _select_lbr_branches(
            model,
            tree,
            settings,
            generators=[generators[idx] for idx in active],
        )
        per_subtree = max(1, int(tree.path_token_ids.size(1)) // int(settings.width))
        for local_idx, seq_idx in enumerate(active):
            first_path_idx = int(branches[local_idx]) * per_subtree
            token = int(tree.path_token_ids[local_idx, first_path_idx, 0].item())
            committed[seq_idx].append(token)
            if eos is not None and token == eos:
                done[seq_idx] = True

    for seq_idx, toks in enumerate(committed):
        rows[seq_rows[seq_idx]][seq_samples[seq_idx]] = tokenizer.decode(toks, skip_special_tokens=True)
    return [[text if isinstance(text, str) else "" for text in row] for row in rows]


def lbr_supervised_router_loss(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    settings: LBRSettings,
    *,
    tokenizer=None,
) -> torch.Tensor | None:
    router = getattr(model, "lbr_router", None)
    if not isinstance(router, LBRRouter):
        return None
    if not settings.train_router or settings.router_loss_weight <= 0 or settings.training_positions <= 0:
        return None
    if getattr(model.config, "is_encoder_decoder", False) is not True:
        return None
    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with torch.no_grad():
            enc = model.get_encoder()(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            hidden = enc.last_hidden_state

        losses: list[torch.Tensor] = []
        k = int(settings.width)
        per_subtree = int(k ** max(0, int(settings.depth) - 1))
        for batch_idx in range(labels.size(0)):
            valid = torch.nonzero(labels[batch_idx].ne(-100), as_tuple=False).flatten()
            if valid.numel() == 0:
                continue
            if valid.numel() <= settings.training_positions:
                chosen_positions = valid
            else:
                perm = torch.randperm(valid.numel(), device=valid.device)[: int(settings.training_positions)]
                chosen_positions = valid[perm].sort().values
            for pos_tensor in chosen_positions:
                pos = int(pos_tensor.item())
                gold = int(labels[batch_idx, pos].item())
                prefix_tensor = labels[batch_idx, :pos]
                prefix = [int(tok.item()) for tok in prefix_tensor if int(tok.item()) != -100]
                with torch.no_grad():
                    tree = build_lbr_tree(
                        model,
                        hidden[batch_idx : batch_idx + 1],
                        attention_mask[batch_idx : batch_idx + 1],
                        prefix,
                        settings,
                        tokenizer=tokenizer,
                        required_root_token=gold if settings.force_gold_root else None,
                    )
                root_tokens = tree.path_token_ids[::per_subtree, 0]
                matches = torch.nonzero(root_tokens.eq(gold), as_tuple=False).flatten()
                if matches.numel() == 0:
                    continue
                target = matches[0].view(1).to(device=tree.path_hidden_states.device)
                logits = router(tree.path_hidden_states.detach().unsqueeze(0), k)
                losses.append(F.cross_entropy(logits.float(), target))
    finally:
        model.train(was_training)
    if not losses:
        return None
    return torch.stack(losses).mean()
