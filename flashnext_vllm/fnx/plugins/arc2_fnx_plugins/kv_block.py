"""Attention block size for FN's packed hybrid KV pool (ARC2_FNX_KV_BLOCK=<tokens>): lanes, not padding.

vLLM 0.30 sizes a hybrid model's attention block so that one attention layer's page covers one GDN state, then pads
every Mamba-type state page up to that page. For FN that is 3,104 tokens (INT4 QSA main KV, head 256: 264 B/token,
x 3,104 = 819,456 B >= the 817,152 B GDN state). FN's pool is packed block-outermost: a block is the widest KV cache
group's pages side by side, here the 12 indexer + 12 QSA layers = 12.2 MB. Every lane also holds one block per state
group: 3 GDN groups (12 layers, 9.8 MB each), the PLE short-conv state (0.18 MB) and the indexer's raw-key ring
(12 KB), so 61 MB of blocks for 30 MB of state, plus half a 3,104-token block of tail on average.

With a smaller attention block the state pages need not equal an attention page. The packing in
kv_cache_utils._get_packed_kv_cache_groups then splits the 36 GDN layers into more groups, each filling a block
(1,248 tokens: 4.9 MB blocks, 6 GDN groups of 6 layers), and the PLE and ring groups waste a small block instead of a
large one. Bytes per token, kernels and math are unchanged; only block ids, block-table width and the group count
(6 -> 9 at 1,248) change. The size must be a multiple of 32: the QSA kernels take multiples of 16, the indexer
compresses 4 tokens per state and its raw-key ring holds 4.
"""
from __future__ import annotations

import logging

log = logging.getLogger("vllm.arc2_fnx_plugins")


def install(tokens: int) -> None:
    if tokens <= 0 or tokens % 32:
        raise ValueError(f"ARC2_FNX_KV_BLOCK={tokens}: the attention block must be a positive multiple of 32 tokens")
    from vllm.platforms import interface

    stock = interface.Platform._align_hybrid_block_size.__func__

    def _align_hybrid_block_size(cls, vllm_config, backend_cls, _stock=stock):
        _stock(cls, vllm_config, backend_cls)
        cache = vllm_config.cache_config
        if getattr(cache, "mamba_cache_mode", "none") != "none":
            # prefix-cached Mamba states are tied to the attention block; keep vLLM's sizes there
            log.warning("arc2_fnx_plugins: KV block %d not applied (mamba_cache_mode %s); block %d",
                        tokens, cache.mamba_cache_mode, cache.block_size)
            return
        log.warning("arc2_fnx_plugins: attention block %d -> %d tokens, Mamba state pages unpadded (was %s)",
                    cache.block_size, tokens, cache.mamba_page_size_padded)
        cache.block_size = tokens
        cache.mamba_page_size_padded = None

    _align_hybrid_block_size.__wrapped_original__ = stock
    interface.Platform._align_hybrid_block_size = classmethod(_align_hybrid_block_size)
