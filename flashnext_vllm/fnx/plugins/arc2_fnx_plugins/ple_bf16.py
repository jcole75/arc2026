"""BF16 n-gram PLE on the W4A16 hybrid (ARC2_FNX_PLE_BF16=1).

vLLM 0.30's `Qwen4ExpPLEEmbeddingMethod.from_quant_config` picks the FP8 table only through the config key
`ple_embedding_dtype == "float8_e4m3fn"`, and with any other quant config that is not Fp8 / ModelOpt (ours is
auto-round W4A16) it raises NotImplementedError instead of falling back to the unquantized table. With the PLE shards
swapped for the BF16 originals (arc2vllm/ple_bf16_swap.py) and the config key removed, this returns the unquantized
method, so the table is allocated in BF16 (pinned host memory under cpu_offload, 102 GB) and looked up as is.
"""
from __future__ import annotations

import logging

log = logging.getLogger("vllm.arc2_fnx_plugins")


def install() -> None:
    from vllm.models.qwen4_exp.nvidia import ngram_embedding as ne

    orig = ne.Qwen4ExpPLEEmbeddingMethod.from_quant_config

    def from_quant_config(quant_config, prefix, embedding_dtype=None):
        if embedding_dtype in (None, "bfloat16", "float16"):
            log.warning("arc2_fnx_plugins: PLE %s served unquantized (BF16 table) with quant config %s", prefix,
                        type(quant_config).__name__ if quant_config is not None else None)
            return ne.Qwen4ExpPLEUnquantizedEmbeddingMethod()
        return orig(quant_config, prefix, embedding_dtype)

    ne.Qwen4ExpPLEEmbeddingMethod.from_quant_config = staticmethod(from_quant_config)
