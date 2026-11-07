"""Input embedding in pinned host memory, read through UVA (ARC2_FNX_EMBED_HOST=1).

embed_tokens is a gather: a step reads one 5 KB row per scheduled token, so the table need not sit in GPU memory.
Right after the model loads (inside the runner's load-time memory profile, so before vLLM sizes the KV cache), each
rank's embed_tokens shard is copied to pinned host memory and the parameter's storage is swapped for a CUDA view of
it (UVA, as vLLM's own pinned PLE table does). The stock lookup kernels (the fused vocab-parallel gather at TP > 1,
F.embedding at TP 1) then read the same bytes over PCIe: the output is bitwise unchanged, and the kernel is the same
in eager mode and inside CUDA graphs (the host pages are pinned, so the captured pointer stays valid). The freed GPU
memory (1.18 GiB / TP per rank in BF16; the whole table per GPU under DP x TP1) becomes KV pool.

Skipped with a warning when another parameter shares the embedding storage (a tied lm_head would read the whole
table over PCIe every step) or when UVA is unavailable.
"""
from __future__ import annotations

import logging
import os

import torch

log = logging.getLogger("arc2_fnx_plugins")

NAMES = ("embed_tokens",)
_INSTALLED = False


def offload(model: torch.nn.Module) -> int:
    """Move every input-embedding table of `model` to pinned host memory; returns the GPU bytes freed."""
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
    from vllm.utils.platform_utils import is_uva_available
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    if not is_uva_available():
        log.warning("arc2_fnx_plugins: embed_tokens stays on the GPU: UVA is not available (pid %d)", os.getpid())
        return 0
    targets = [(n, m) for n, m in model.named_modules()
               if n.rsplit(".", 1)[-1] in NAMES and isinstance(m, VocabParallelEmbedding)
               and not isinstance(m, ParallelLMHead)]
    freed = 0
    for name, mod in targets:
        w = mod.weight
        if getattr(mod, "_arc2_host_weight", None) is not None or not w.is_cuda:
            continue  # already moved (a drafter sharing the target's module), or not a GPU table
        ptr = w.data_ptr()
        sharers = [n for n, p in model.named_parameters(remove_duplicate=False)
                   if n != f"{name}.weight" and p.data_ptr() == ptr]
        if sharers:
            log.warning("arc2_fnx_plugins: %s stays on the GPU: its storage is shared with %s", name, sharers[:3])
            continue
        dev = w.device
        host = torch.empty(w.shape, dtype=w.dtype, device="cpu", pin_memory=True)
        host.copy_(w.data)
        with torch.cuda.device(dev):
            view = get_accelerator_view_from_cpu_tensor(host)
        if view.device != dev or view.shape != w.shape or view.stride() != w.stride():
            log.warning("arc2_fnx_plugins: %s stays on the GPU: UVA view is %s %s on %s", name, tuple(view.shape),
                        view.stride(), view.device)
            continue
        nbytes = w.numel() * w.element_size()
        w.data = view  # same Parameter object: loaders and attributes are untouched
        mod._arc2_host_weight = host  # the view holds it too; this marks the module as moved
        freed += nbytes
        log.warning("arc2_fnx_plugins: %s %s %s -> pinned host via UVA, %.3f GiB freed on %s (pid %d)", name,
                    tuple(w.shape), w.dtype, nbytes / 2**30, dev, os.getpid())
    if freed:
        torch.cuda.empty_cache()
    return freed


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from vllm.model_executor.model_loader import base_loader

    stock = base_loader.BaseModelLoader.load_model

    def load_model(self, vllm_config, model_config, prefix: str = ""):
        model = stock(self, vllm_config, model_config, prefix)
        offload(model)
        return model

    base_loader.BaseModelLoader.load_model = load_model
    _INSTALLED = True
