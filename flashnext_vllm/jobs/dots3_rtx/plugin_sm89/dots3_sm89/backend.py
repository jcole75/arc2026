"""dots3-note DSA attention backend for sm8x (L4 / RTX 30xx-40xx) in vLLM 0.30.

Replaces ``Dots3NotePaddedSparseBackend`` (FA3, Hopper only) with the same
metadata/builder machinery but a Triton decode-kernel ``forward_mqa`` (see
sparse_decode.py).  Everything else is inherited:

* prefill with every request <= index_topk tokens of context: dense MHA via
  the MLA prefill backend (FlashAttention-2 on sm8x), exact;
* longer prefills, short extends (<= reorder threshold) and decode: the
  sparse top-k MQA path, exact over the indexer's 2048 selected rows;
* KV cache write: ``concat_and_cache_mla`` into the 576-wide logical slice of
  NOTE's 1088-wide padded BF16 rows (``_logical_cache``).
"""

from __future__ import annotations

import os
from typing import Any, ClassVar

import torch
from vllm.config.cache import CacheDType
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionLayer, MultipleOf
from vllm.v1.attention.backends.mla.flashattn_mla_sparse import (
    FlashAttnMLASparseBackend,
    FlashAttnMLASparseMetadata,
    FlashAttnMLASparseMetadataBuilder,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.kv_cache_interface import KVCacheLayout
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

from . import sparse_decode
from .sparse_decode import ROW_SPLIT_BUDGET, choose_num_splits, sparse_mla_decode

BACKEND_NAME = "DOTS3_SM89_TRITON_MLA_SPARSE"
SUPPORTED_MAJORS = tuple(
    int(x) for x in os.environ.get("DOTS3_SM89_CC_MAJORS", "8").split(",")
)
# Rows per sparse-decode launch; bounds the split-KV scratch
# (rows x heads x splits x 513 x fp32).  256 x 128 x 1 x 513 x 4 B = 67 MB.
ROW_CHUNK = int(os.environ.get("DOTS3_SM89_ROW_CHUNK", str(ROW_SPLIT_BUDGET)))


class Dots3Sm89SparseMetadataBuilder(FlashAttnMLASparseMetadataBuilder):
    """FA3-sparse metadata (req_id_per_token, block_table, prefill chunks)
    plus a reservation of the Triton split-KV scratch."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        threshold = os.environ.get("DOTS3_SM89_DECODE_THRESHOLD")
        if threshold is not None:
            self._init_reorder_batch_threshold(
                int(threshold), supports_spec_as_decode=True
            )
        self._reserve_attn_logits_workspace(vllm_config)

    def _reserve_attn_logits_workspace(self, vllm_config) -> None:
        if not is_workspace_manager_initialized():
            return
        num_heads = vllm_config.model_config.get_num_attention_heads(
            vllm_config.parallel_config
        )
        lse_dim = self.mla_dims.kv_lora_rank + 1
        current_workspace_manager().get_simultaneous(
            ((ROW_CHUNK, num_heads, 1, lse_dim), torch.float32),
        )


class Dots3Sm89SparseBackend(FlashAttnMLASparseBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "float16",
    ]

    @staticmethod
    def get_name() -> str:
        return BACKEND_NAME

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # NOTE packs the DSA indexer pages beside the padded MLA/SWA pages
        # (same declaration as Dots3NotePaddedSparseBackend).
        return (KVCacheLayout.BLHNC,)

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        return [64]

    @staticmethod
    def get_builder_cls() -> type[Dots3Sm89SparseMetadataBuilder]:
        return Dots3Sm89SparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["Dots3Sm89SparseImpl"]:
        return Dots3Sm89SparseImpl

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major in SUPPORTED_MAJORS

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if kv_cache_dtype not in (None, "auto", "float16", "bfloat16"):
            return f"{BACKEND_NAME} supports only BF16/FP16 KV cache"
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None and vllm_config.model_config is not None:
            if vllm_config.parallel_config.decode_context_parallel_size > 1:
                return f"{BACKEND_NAME} does not support DCP"
            if vllm_config.parallel_config.prefill_context_parallel_size > 1:
                return f"{BACKEND_NAME} does not support PCP"
            if not hasattr(vllm_config.model_config.hf_text_config, "index_topk"):
                return f"{BACKEND_NAME} requires a model with index_topk"
        return None


def _import_padded_impl():
    from vllm.models.dots3_note.nvidia.attention import Dots3NotePaddedSparseImpl

    return Dots3NotePaddedSparseImpl


class Dots3Sm89SparseImpl(_import_padded_impl()):  # type: ignore[misc]
    """Dots3NotePaddedSparseImpl (padded-row cache update / dense prefill)
    with the FA3 top-k MQA replaced by the Triton page-size-1 decode."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # FlashInfer's JIT concat kernel is not needed; plain torch.cat.
        self._use_flashinfer_concat_mla_k = False
        self._sm_count = current_platform.num_compute_units()
        self.kv_lora_rank: int
        self.scale: float

    def forward_mqa(  # type: ignore[override]
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashAttnMLASparseMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not isinstance(q, tuple):
            raise NotImplementedError(
                "Dots3Sm89SparseImpl expects split (q_nope, q_rope) input."
            )
        q_nope, q_rope = q
        num_toks = q_rope.shape[0]
        assert self.topk_indices_buffer is not None
        topk_indices = self.topk_indices_buffer[:num_toks]

        # Flat [row, 1088] view of the padded cache; rows of other layers'
        # pages between consecutive blocks are skipped via block_stride_rows.
        kv_rows, block_stride_rows = flat_kv_row_view(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        topk_rows, valid_counts = triton_convert_req_index_to_global_index(
            attn_metadata.req_id_per_token[:num_toks],
            attn_metadata.block_table,
            topk_indices,
            BLOCK_SIZE=attn_metadata.block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            return_valid_counts=True,
        )
        q_cat = torch.cat([q_nope, q_rope], dim=-1)  # [T, H, 576]
        num_heads = q_cat.shape[1]
        out = q_cat.new_empty((num_toks, num_heads, self.kv_lora_rank))
        lse = q_cat.new_empty((num_toks, num_heads))
        lse_dim = self.kv_lora_rank + 1
        for start in range(0, num_toks, ROW_CHUNK):
            end = min(start + ROW_CHUNK, num_toks)
            rows = end - start
            splits = choose_num_splits(rows)
            shape = (rows, num_heads, splits, lse_dim)
            if is_workspace_manager_initialized():
                (attn_logits,) = current_workspace_manager().get_simultaneous(
                    (shape, torch.float32)
                )
            else:
                attn_logits = torch.empty(shape, dtype=torch.float32, device=q_cat.device)
            sparse_mla_decode(
                q_cat[start:end],
                kv_rows,
                topk_rows[start:end],
                valid_counts[start:end],
                attn_logits,
                out[start:end],
                lse[start:end],
                self.scale,
                layer._k_scale,
                self.kv_lora_rank,
                num_kv_splits=splits,
                **sparse_decode.tune_for_rows(rows),
            )
        return out, None


__all__ = [
    "BACKEND_NAME",
    "Dots3Sm89SparseBackend",
    "Dots3Sm89SparseImpl",
    "Dots3Sm89SparseMetadataBuilder",
    "sparse_decode",
]
