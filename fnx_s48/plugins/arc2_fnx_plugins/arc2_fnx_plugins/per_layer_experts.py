"""Per-layer routed-expert counts for Qwen4Exp on stock vLLM 0.30 (ARC2_FNX_PER_LAYER_EXPERTS=1).

vLLM builds every MoE layer from the single `text_config.num_experts`. A checkpoint pruned with uneven keeps
(arc2vllm/prune_experts.py --allow-uneven) also carries `text_config.num_experts_per_layer` = [K_0, ..., K_47]
(and num_experts = max K). With this plugin each target-model MoE block is built with its own K: router rows, the
expert tensors, the EP split (K must divide by the EP size) and the weight-loading map all follow from it. MTP
layers (index >= num_hidden_layers) keep `mtp_num_experts` if set, else num_experts.
"""
from __future__ import annotations

_INSTALLED = False


def layer_experts(config, layer_idx: int) -> int | None:
    per = getattr(config, "num_experts_per_layer", None)
    if not per:
        return None
    if layer_idx >= len(per):
        return getattr(config, "mtp_num_experts", None)
    return int(per[layer_idx])


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from vllm.distributed import get_ep_group
    from vllm.model_executor.models.utils import extract_layer_index
    from vllm.models.qwen4_exp.nvidia import model as model_mod

    base = model_mod.Qwen4ExpSparseMoeBlock

    class PerLayerQwen4ExpSparseMoeBlock(base):
        def __init__(self, vllm_config, prefix: str = "") -> None:
            config = vllm_config.model_config.hf_text_config
            k = layer_experts(config, extract_layer_index(prefix))
            if k is None:
                super().__init__(vllm_config=vllm_config, prefix=prefix)
                return
            ep = get_ep_group().device_group.size() if vllm_config.parallel_config.enable_expert_parallel else 1
            if k % ep:
                raise ValueError(f"{prefix}: {k} experts do not split over EP size {ep}")
            saved = config.num_experts
            config.num_experts = k  # model init is single-threaded; restored right after
            try:
                super().__init__(vllm_config=vllm_config, prefix=prefix)
            finally:
                config.num_experts = saved

    model_mod.Qwen4ExpSparseMoeBlock = PerLayerQwen4ExpSparseMoeBlock
    _INSTALLED = True
