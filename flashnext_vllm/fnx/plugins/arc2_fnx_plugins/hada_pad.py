"""Row-padded Hadamard for vLLM's INT4 KV write (ARC2_FNX_HADA_PAD=<rows>, e.g. 128).

hunt2-1024 placed the first-prefill illegal address of the s56k / REAP-256 stacks inside reshape_and_cache_int4, the
INT4 KV write of the first QSA layer: single_rht(key / value) -> fast_hadamard_transform -> ops.hadacore_transform
(tensor-core CUDA kernel, in place) on [tokens, kv heads, 256], then the Triton write (int64 addressing, checked).
Decode transforms graph-sized batches (multiples of 4) and the profile run 2048 tokens; the first served prefill is a
few tokens. If hadacore works in row tiles without a bound check, a short odd batch reads and writes past its
tensor, and whether that faults depends on what memory follows it (hada_check.py measures it).

This pads the rows given to fast_hadamard_transform to a multiple of <rows> with zeros and slices the result back.
Each row is transformed on its own, so real rows come out bitwise as before; only the out-of-bounds tail is gone.
"""
from __future__ import annotations

import logging
import os

import torch

log = logging.getLogger("vllm.arc2_fnx_plugins")


def install(multiple: int) -> None:
    from vllm.v1.attention.ops import int4_per_token_head as m

    if getattr(m, "_arc2_hada_pad", False):
        return
    stock = m.fast_hadamard_transform

    def fast_hadamard_transform(x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1]
        rows = x.numel() // d if d else 0
        pad = (-rows) % multiple
        if not pad or x.device.type != "cuda":
            return stock(x)
        buf = torch.zeros((rows + pad, d), dtype=x.dtype, device=x.device)
        buf[:rows].copy_(x.reshape(rows, d))
        return stock(buf)[:rows].reshape(x.shape)

    m.fast_hadamard_transform = fast_hadamard_transform
    m._arc2_hada_pad = True
    log.warning("arc2_fnx_plugins: INT4 KV write Hadamard rows padded to a multiple of %d (pid %d)", multiple,
                os.getpid())
