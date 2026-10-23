"""Long-context machinery for router KD on Flash-Next (research/router_kd_feasibility_20261022.md section 2; D2 of the pilot).

* :func:`install_vectorized_indexer`: the QSA indexer without the per-query Python loop.  transformers' reference walks every query, takes its
  visible indices, mean-pools complete 4-token blocks, scores them and keeps the top ``indexer_budget / indexer_compress_ratio`` blocks plus
  the incomplete tail.  For batch 1 with a causal, unpadded mask (always the case here) the visible set of query i is the prefix
  ``[0, past + i]``, so the blocks are the same for every query: pool them once per layer, score all queries of a chunk with one matmul, mask
  the blocks a query cannot see, top-k, scatter.  Anything else (batch > 1, padding) falls back to the reference.
* :func:`prepare_inputs`: input embeddings with the image features scattered in (vision tower under no-grad), the 3-D M-RoPE positions
  (``get_rope_index``; plain arange for text) and the PLE token ids, for the whole sequence once.
* :func:`prefill`: the text model over ``[start, end)`` in chunks under no-grad, writing a ``DynamicCache`` (attention KV + QSA indexer keys +
  GatedDeltaNet conv/recurrent state + PLE short-conv and n-gram history + ``cache.position_ids``); ``on_chunk`` sees each chunk's hidden states.
* :class:`FrozenCache`: ARC-2's ``moe_lib.prefix_cache`` freeze (train_router.py ``--window``, commit 753ed79f) extended to Flash-Next: every
  cache write becomes a non-mutating read (``update``, ``update_indexer``, ``update_conv_state``, ``update_recurrent_state``), the decoder
  layers keep the cache under gradient checkpointing (``_can_checkpoint_with_cache``), and ``cache.position_ids`` is restored on exit, so a
  checkpoint recompute in backward sees exactly the cache of the first pass.  Run forward AND backward inside the ``with`` block.
* :func:`window_hidden`: the last-layer hidden states of ``[w0, w1)`` with grad, given the cache of ``[0, w0)``.
"""

from __future__ import annotations

import math
import types
from typing import Any, Callable

import torch

CHUNK = 8192


# ------------------------------------------------------------------------------------------------------------------------ accessors
def text_model(model):
    """The ``Qwen4ExpTextModel`` inside a ConditionalGeneration / CausalLM / text model."""
    for path in ("model.language_model", "model", ""):
        obj = model
        for part in [p for p in path.split(".") if p]:
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None and type(obj).__name__ == "Qwen4ExpTextModel":
            return obj
    raise TypeError(f"no Qwen4ExpTextModel inside {type(model).__name__}")


def lm_head(model):
    return model.lm_head


def new_cache(model):
    from transformers import DynamicCache  # noqa: PLC0415

    return DynamicCache(config=text_model(model).config)


# --------------------------------------------------------------------------------------------------------------- vectorized indexer
def _causal_prefix(visible: torch.Tensor, past: int) -> bool:
    """visible [1, 1, S, L] bool: row i must be exactly [0, past + i] (checked on the counts and the two ends of each row)."""
    _, _, s, length = visible.shape
    if length != past + s:
        return False
    rows = visible[0, 0]
    want = torch.arange(past + 1, past + s + 1, device=rows.device)
    if not torch.equal(rows.sum(-1), want):
        return False
    return bool(rows[:, 0].all()) and bool(rows.gather(1, (want - 1).unsqueeze(1)).all())


def vectorized_indexer_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values, *, query_chunk: int = 512):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb  # noqa: PLC0415

    batch_size, seq_length, _ = hidden_states.shape
    if batch_size != 1:
        return self._reference_forward(hidden_states, position_embeddings, attention_mask, past_key_values)
    full_cos, full_sin = position_embeddings
    current_cos, current_sin = full_cos[:, -seq_length:, :], full_sin[:, -seq_length:, :]
    hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
    qk = self.index_qk_proj(hidden_states)
    q, token_k = torch.split(qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1)
    q, raw_keys = q.reshape(*hidden_shape), token_k.reshape(*hidden_shape).squeeze(2)
    q = self.q_layernorm(q)
    q = apply_rotary_pos_emb(q, cos=current_cos, sin=current_sin, unsqueeze_dim=2)
    if past_key_values is not None:
        raw_keys = past_key_values.update_indexer(raw_keys, self.layer_idx)
    visible = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
    kv_length = attention_mask.shape[-1]
    past = kv_length - seq_length
    if raw_keys.shape[1] != kv_length or not _causal_prefix(visible, past):
        return self._reference_forward_after(q, raw_keys, full_cos, full_sin, attention_mask, visible)
    ratio = self.compress_ratio
    n_blocks = kv_length // ratio
    out = torch.zeros((1, 1, seq_length, kv_length), dtype=torch.bool, device=hidden_states.device)
    if n_blocks:
        groups = raw_keys[0, : n_blocks * ratio].view(n_blocks, ratio, self.index_head_dim)
        pooled = self.k_layernorm(groups.float().mean(dim=1).to(raw_keys.dtype))
        starts = torch.arange(n_blocks, device=raw_keys.device) * ratio
        block_keys = apply_rotary_pos_emb(pooled.unsqueeze(1), cos=full_cos[0].index_select(0, starts),
                                          sin=full_sin[0].index_select(0, starts)).squeeze(1).float()     # [nb, d]
    block_ids = torch.arange(max(n_blocks, 1), device=hidden_states.device)
    token_ids = torch.arange(kv_length, device=hidden_states.device)
    k = min(self.block_topk, n_blocks)
    for c0 in range(0, seq_length, query_chunk):
        c1 = min(seq_length, c0 + query_chunk)
        n_vis = past + torch.arange(c0, c1, device=hidden_states.device) + 1                                # [c]
        n_complete = n_vis // ratio
        rows = torch.zeros((c1 - c0, kv_length), dtype=torch.bool, device=hidden_states.device)
        if k > 0:
            scores = torch.relu(torch.einsum("chd,bd->chb", q[0, c0:c1].float(), block_keys)).sum(dim=1) / math.sqrt(self.index_head_dim)
            valid = block_ids[None, :n_blocks] < n_complete[:, None]
            scores = scores.masked_fill(~valid, float("-inf"))
            top = scores.topk(k, dim=-1).indices
            picked = torch.zeros((c1 - c0, n_blocks), dtype=torch.bool, device=hidden_states.device)
            picked.scatter_(1, top, valid.gather(1, top))
            rows[:, : n_blocks * ratio] = picked.repeat_interleave(ratio, dim=1)
        tail = (token_ids[None, :] >= (n_complete * ratio)[:, None]) & (token_ids[None, :] < n_vis[:, None])
        out[0, 0, c0:c1] = rows | tail
    if attention_mask.is_floating_point():
        min_dtype = torch.finfo(attention_mask.dtype).min
        return torch.where(out, attention_mask.new_zeros(()), min_dtype)
    return out


def _reference_forward_after(self, q, raw_keys, full_cos, full_sin, attention_mask, visible):
    """The reference selection loop (transformers 5.18 ``Qwen4ExpTextQSAIndexer.forward`` after the key update), for the fallback."""
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb  # noqa: PLC0415

    batch_size, seq_length = q.shape[:2]
    selected = torch.full((batch_size, seq_length, self.token_budget + self.compress_ratio - 1), -1, dtype=torch.int32, device=q.device)
    for b in range(batch_size):
        for qi in range(seq_length):
            local = torch.nonzero(visible[b, 0, qi], as_tuple=False).flatten()
            nb = local.shape[-1] // self.compress_ratio
            if nb > 0:
                bti = local[: nb * self.compress_ratio].view(nb, self.compress_ratio)
                kg = raw_keys[b].index_select(0, bti.flatten()).view(*bti.shape, self.index_head_dim)
                pooled = self.k_layernorm(kg.float().mean(dim=1).to(raw_keys.dtype))
                gs = bti[:, 0]
                bk = apply_rotary_pos_emb(pooled.unsqueeze(1), cos=full_cos[b].index_select(0, gs), sin=full_sin[b].index_select(0, gs)).squeeze(1)
                sc = torch.matmul(q[b, qi].float(), bk.float().transpose(-1, -2)).transpose(-1, -2)
                sc = torch.relu(sc).sum(dim=-1) / math.sqrt(self.index_head_dim)
                sel = bti.index_select(0, sc.topk(min(self.block_topk, nb), dim=0).indices).flatten()
            else:
                sel = torch.tensor([], device=q.device)
            sel = torch.cat([sel, local[nb * self.compress_ratio:]]).to(torch.int32)
            selected[b, qi, : sel.numel()] = sel
    kv_length = attention_mask.shape[-1]
    mask = torch.zeros((*selected.shape[:-1], kv_length + 1), device=attention_mask.device, dtype=torch.bool)
    mask = mask.scatter(-1, torch.where(selected >= 0, selected, kv_length), True)[..., :kv_length].unsqueeze(1)
    if attention_mask.is_floating_point():
        return torch.where(mask, attention_mask.new_zeros(()), torch.finfo(attention_mask.dtype).min)
    return mask


def install_vectorized_indexer(model, *, query_chunk: int = 512) -> int:
    """Swap every QSA indexer's forward (instance-level; the class is untouched).  Returns the number of indexers swapped."""
    n = 0
    for module in model.modules():
        if type(module).__name__ == "Qwen4ExpTextQSAIndexer" and not getattr(module, "_vectorized", False):
            module._reference_forward = module.forward
            module._reference_forward_after = types.MethodType(_reference_forward_after, module)
            module.forward = types.MethodType(lambda self, *a, **kw: vectorized_indexer_forward(self, *a, query_chunk=query_chunk, **kw), module)
            module._vectorized = True
            n += 1
    return n


# ----------------------------------------------------------------------------------------------------------------------- inputs
@torch.no_grad()
def prepare_inputs(model, input_ids: torch.Tensor, *, pixel_values=None, image_grid_thw=None, mm_token_type_ids=None) -> dict[str, Any]:
    """{inputs_embeds [1, T, H], position_ids [3, 1, T], ple_input_ids [1, T]} for the whole sequence (``input_ids`` [1, T] or [T])."""
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    lm = text_model(model)
    device = lm.embed_tokens.weight.device
    input_ids = input_ids.to(device)
    embeds = lm.embed_tokens(input_ids)
    t = input_ids.shape[1]
    if pixel_values is not None:
        mm = model.model
        feats = mm.get_image_features(pixel_values.to(device), image_grid_thw.to(device), return_dict=True).pooler_output
        feats = torch.cat(list(feats), dim=0).to(embeds.device, embeds.dtype)
        mask, _ = mm.get_placeholder_mask(input_ids, inputs_embeds=embeds, image_features=feats)
        embeds = embeds.masked_scatter(mask, feats)
        position_ids, _ = mm.get_rope_index(input_ids, image_grid_thw=image_grid_thw.to(device), video_grid_thw=None, attention_mask=None,
                                            mm_token_type_ids=mm_token_type_ids.to(device) if mm_token_type_ids is not None else None)
    else:
        position_ids = torch.arange(t, device=device).view(1, 1, t).expand(3, 1, t)
    return {"inputs_embeds": embeds, "position_ids": position_ids, "ple_input_ids": input_ids, "length": t}


def _slice(inputs: dict[str, Any], a: int, b: int) -> dict[str, Any]:
    return {"inputs_embeds": inputs["inputs_embeds"][:, a:b], "position_ids": inputs["position_ids"][..., a:b],
            "ple_input_ids": inputs["ple_input_ids"][:, a:b]}


@torch.no_grad()
def prefill(model, inputs: dict[str, Any], cache, start: int, end: int, *, chunk: int = CHUNK,
            on_chunk: Callable[[int, int, torch.Tensor], None] | None = None) -> None:
    """Advance ``cache`` (holding ``[0, start)``) through ``[start, end)`` in chunks, eval mode, no grad."""
    lm = text_model(model)
    was = lm.training
    lm.eval()
    try:
        for a in range(start, end, chunk):
            b = min(end, a + chunk)
            out = lm(**_slice(inputs, a, b), past_key_values=cache, use_cache=True)
            if on_chunk is not None:
                on_chunk(a, b, out.last_hidden_state[0])
    finally:
        lm.train(was)


# ------------------------------------------------------------------------------------------------------------------- frozen cache
class FrozenCache:
    """Read-only view of a cache for the grad window (see the module docstring).  ``with FrozenCache(cache, model): forward; backward``."""

    def __init__(self, cache, model):
        self.cache, self.lm = cache, text_model(model)
        self._patched: list[tuple[Any, str]] = []

    def __enter__(self):
        c = self.cache
        self._positions = getattr(c, "position_ids", None)
        for layer in c.layers:
            keys = getattr(layer, "keys", None)
            if getattr(layer, "is_initialized", False) and keys is not None and keys.numel():
                k0, v0 = layer.keys, layer.values
                self._set(layer, "update", lambda key_states, value_states, *a, _k=k0, _v=v0, **kw:
                          (torch.cat([_k, key_states], dim=-2), torch.cat([_v, value_states], dim=-2)))
            if getattr(layer, "is_indexer_initialized", False):
                ik = layer.indexer_keys
                self._set(layer, "update_indexer", lambda new, *a, _ik=ik, **kw: torch.cat([_ik, new], dim=1))
            if hasattr(layer, "conv_states"):
                states = layer.conv_states   # {state_idx: tensor | None} (transformers 5.18; a list in older versions)
                keys_ = states.keys() if isinstance(states, dict) else range(len(states))
                cs = {i: (states[i].clone() if states[i] is not None else None) for i in keys_}
                self._set(layer, "update_conv_state", lambda conv_states, state_idx=0, conv_kernel_size=None, _cs=cs, **kw:
                          torch.cat([_cs[state_idx], conv_states], dim=-1))
                self._set(layer, "update_recurrent_state", lambda recurrent_states, state_idx=0, **kw: recurrent_states)
        for dl in self.lm.layers:
            self._set(dl, "_can_checkpoint_with_cache", True)
        return self

    def _set(self, obj, name, value):
        self._patched.append((obj, name, name in vars(obj), vars(obj).get(name)))
        setattr(obj, name, value)

    def __exit__(self, *exc):
        for obj, name, had, old in reversed(self._patched):
            if had:
                setattr(obj, name, old)
            else:
                delattr(obj, name)
        self._patched.clear()
        if self._positions is None:
            if hasattr(self.cache, "position_ids"):
                del self.cache.position_ids
        else:
            self.cache.position_ids = self._positions
        return False


def window_hidden(model, inputs: dict[str, Any], cache, w0: int, w1: int) -> torch.Tensor:
    """Hidden states [w1 - w0, H] of the window with grad.  ``cache`` holds ``[0, w0)`` and must be wrapped in :class:`FrozenCache` by the
    caller for ``w0 > 0`` (forward and backward inside it); ``w0 == 0`` runs without a cache.  Train mode, so the decoder layers checkpoint
    when gradient checkpointing is enabled."""
    lm = text_model(model)
    lm.train()
    if w0 == 0:
        out = lm(**_slice(inputs, 0, w1), use_cache=False)
    else:
        out = lm(**_slice(inputs, w0, w1), past_key_values=cache, use_cache=True)
    return out.last_hidden_state[0]


def full_hidden(model, inputs: dict[str, Any], *, chunk: int = CHUNK) -> torch.Tensor:
    """No-grad hidden states of the whole sequence via chunked prefill (for checks and teacher passes)."""
    rows = []
    prefill(model, inputs, new_cache(model), 0, inputs["length"], chunk=chunk, on_chunk=lambda a, b, h: rows.append(h))
    return torch.cat(rows, dim=0)
