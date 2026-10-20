"""Views into the QSA main-KV page in vLLM's int4_per_token_head layout (torch only, no Triton)."""
from __future__ import annotations

import torch


def int4_cache_views(kv_cache: torch.Tensor, head_size: int):
    """Split the QSA uint8 cache [B, H, N, 2 * (hs/2 + 4)] into packed K/V views [B, N, H, hs/2] and float32
    scale views [B, N, H], the layout vLLM's triton backend uses for int4_per_token_head."""
    num_blocks, nkv, block_size, content = kv_cache.shape
    half = head_size // 2
    padded = half + 4
    assert content == 2 * padded and kv_cache.element_size() == 1, (tuple(kv_cache.shape), kv_cache.dtype)
    key_cache = kv_cache[..., :half].transpose(1, 2)
    value_cache = kv_cache[..., padded:padded + half].transpose(1, 2)
    base = torch.tensor([], dtype=torch.float32, device=kv_cache.device).set_(kv_cache.untyped_storage())
    s = kv_cache.stride()
    assert all(x % 4 == 0 for x in s[:3]) and kv_cache.storage_offset() % 4 == 0 and half % 4 == 0
    off = kv_cache.storage_offset() // 4
    k_scales = torch.as_strided(base, (num_blocks, block_size, nkv), (s[0] // 4, s[2] // 4, s[1] // 4), off + half // 4)
    v_scales = torch.as_strided(base, (num_blocks, block_size, nkv), (s[0] // 4, s[2] // 4, s[1] // 4),
                                off + (padded + half) // 4)
    return key_cache, value_cache, k_scales, v_scales
