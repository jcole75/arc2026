"""Quantized lm_head for Qwen4Exp (ARC2_FNX_QUANT_LM_HEAD=1).

Stock Qwen4ExpForCausalLM builds its ParallelLMHead without a quant config, so a requantized lm_head
(arc2vllm/requant_dense.py --modules ...,lm_head --module-bits lm_head=8) cannot load. This hands the model's
quant config to that ParallelLMHead; INC then resolves the checkpoint's "lm_head" entry (W8A16 Marlin) and the
logits go through quant_method.apply. Under DP4 x TP1 every GPU reads the whole 248,320 x 2,560 head each step
(1.27 GB in BF16), so INT8 halves it.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("arc2_fnx_plugins")


def install() -> None:
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.models.qwen4_exp.nvidia import model as model_mod

    class QuantLMHead(ParallelLMHead):
        def __init__(self, num_embeddings, embedding_dim, *args, quant_config=None, prefix="", **kwargs):
            if quant_config is None and prefix.endswith("lm_head"):
                quant_config = get_current_vllm_config().quant_config
            super().__init__(num_embeddings, embedding_dim, *args, quant_config=quant_config, prefix=prefix, **kwargs)

    model_mod.ParallelLMHead = QuantLMHead
    log.warning("arc2_fnx_plugins: quantized lm_head (pid %d)", os.getpid())
