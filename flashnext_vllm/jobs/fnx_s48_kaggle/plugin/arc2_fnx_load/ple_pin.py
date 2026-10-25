"""Page-lock the host-offloaded PLE table at its exact size (ARC2_FNX_PLE_REGISTER=1).

vLLM 0.30 allocates each TP rank's PLE table with torch.empty(..., pin_memory=True). torch's pinned host allocator
rounds every allocation up to a power of two, so Flash-Next's 25.6 GB per-rank table takes 32 GiB (34.4 GB) of
page-locked RAM: 137 GB for DP2 x TP2, against Kaggle's 185.8 GB container limit. This maps the same table as
ordinary host memory and page-locks exactly its bytes with cudaHostRegister (how vLLM's own DeepSeek engram pins its
shared table: mmap, numpy view, register): 102 GB for DP2 x TP2. Same dtype, shape and bytes; the UVA lookup sees an ordinary pinned
tensor (is_pinned() is True), so nothing downstream changes. Falls back to the stock allocation if registering fails.
"""
from __future__ import annotations

import logging

log = logging.getLogger("vllm.arc2_fnx_load")
_STATE = {"installed": False, "gb": 0.0}


def install() -> None:
    if _STATE["installed"]:
        return
    import mmap

    import numpy as np
    import torch
    from vllm.models.qwen4_exp.nvidia import ngram_embedding as ne

    cls = ne.Qwen4ExpPLEPinnedHostEmbedding
    stock = cls.allocate_embedding_weight

    def allocate_embedding_weight(self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype) -> torch.Tensor:
        nbytes = num_embeddings * embedding_dim * torch.empty(0, dtype=dtype).element_size()
        if not nbytes:
            return stock(self, num_embeddings, embedding_dim, dtype)
        # an anonymous mapping (page-aligned, untouched until registered), viewed through numpy as vLLM's engram does;
        # the numpy array keeps the mapping alive for as long as the tensor lives
        owner = np.frombuffer(mmap.mmap(-1, nbytes), dtype=np.uint8)
        t = torch.from_numpy(owner).view(dtype).view(num_embeddings, embedding_dim)
        rc = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), nbytes, 0)
        if rc.value != 0 or not t.is_pinned():
            log.warning("arc2_fnx_load: cudaHostRegister of %.2f GB failed (%s); stock pinned allocation",
                        nbytes / 1e9, rc)
            del t, owner
            return stock(self, num_embeddings, embedding_dim, dtype)
        try:  # the UVA view the lookup kernel reads through (raises if CUDA has no device pointer for the range)
            from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

            get_accelerator_view_from_cpu_tensor(t)
        except Exception as exc:  # noqa: BLE001
            torch.cuda.cudart().cudaHostUnregister(t.data_ptr())
            log.warning("arc2_fnx_load: no UVA view of the registered PLE table (%r); stock pinned allocation", exc)
            del t, owner
            return stock(self, num_embeddings, embedding_dim, dtype)
        _STATE["gb"] += nbytes / 1e9
        log.warning("arc2_fnx_load: PLE table %s page-locked at its exact size: %.2f GB (this process: %.2f GB)",
                    getattr(self, "prefix", "?"), nbytes / 1e9, _STATE["gb"])
        return t

    allocate_embedding_weight._fnx = True
    cls.allocate_embedding_weight = allocate_embedding_weight
    _STATE["installed"] = True
