"""dots3-note-prev on SM120 (RTX PRO 6000 / RTX 50xx) for vLLM 0.30.0.

Stock vLLM 0.30 hard-wires the 13 DSA (full-attention) layers of dots3_note to
``Dots3NotePaddedSparseBackend`` (vllm/models/dots3_note/nvidia/attention.py:692),
a subclass of ``FlashAttnMLASparseBackend`` whose kernel is FA3 varlen
(``fa_version=3``, SM90 only).  Everything else on the dots3 forward path already
has an SM120 implementation in 0.30 (DeepGEMM sm120 indexer logits, persistent
top-k, Triton SWA MLA decode, FA2 SWA prefill, Marlin int4 MoE, FP8-block GEMM).

This patch swaps only the DSA attention kernel for vLLM's own
``FlashInferMLASparseSM120Backend`` (FlashInfer ``sparse_mla_sm120``; the path
DeepSeek-V3.2 uses on SM120).  That kernel reads only the packed ``fp8_ds_mla``
row (656 B/token: 512 x fp8 latent + 4 x fp32 scales + 64 x bf16 rope), so the
DSA KV dtype becomes ``fp8_ds_mla`` (MLAAttention canonicalizes ``auto``/``fp8``
to it because our backend keeps the stock name).

KV packing (v2).  NOTE uses a block-outermost layout (BLHNC): every layer's
per-block stride is the allocator's ``bytes_per_block`` = the largest KV-cache
group's summed page bytes (kv_cache_utils._get_kv_cache_bytes_per_block,
get_kv_cache_config_from_groups ``interleaved_block_stride``).  For dots3 that
is normally the 17-layer SWA group.  MLAAttention.bind_kv_cache (jit-warmup
branch, mla_attention.py:733) asserts that this stride is a whole number of
656-B DSA rows.  v1 padded the DSA page to the SWA page (64 x 1088 B), which
does not divide by 656 and failed that assert.

v2 instead makes EVERY page in the model a multiple of 656 B, so any group sum
(and therefore bytes_per_block, whatever groups the packer forms) is too:
  * DSA (fp8_ds_mla):  64 x 656  = 41,984 B  -> already a multiple, no padding
  * SWA (fp8):         64 x 1088 = 69,632 B  -> padded to 70,192 (107 x 656)
    (SWA bf16 option:  139,264 B -> 139,728 = 213 x 656)
  * DSA indexer:       64 x 132  =  8,448 B  -> padded to  8,528 ( 13 x 656)
656 = 16 x 41, so every page and every layer offset in a block stays 16-B
aligned (TMA / vector loads).  Pages do not need to be equal: the packer
already mixes the 8,448-B indexer page with the MLA pages on the GH200.

SWA layers follow model.py:434 (fp8_ds_mla -> fp8, 1088 B/token).  Set
``DOTS3_SM120_SWA_KV=bf16`` to keep them BF16 (2176 B/token, as on the GH200).

Install: call ``register()`` from a vLLM general plugin (entry point group
``vllm.general_plugins``), so it runs in the engine-core and every worker
process.  Serve with ``--kv-cache-dtype auto --block-size 64`` (the SM120 decode
kernel needs 64).  ``DOTS3_SM120_PATCH=0`` disables it; ``=1`` forces it on
non-SM120 (testing).
"""

from __future__ import annotations

import os
from dataclasses import replace

_APPLIED = False
_PAGE_BLOCK_SIZE = 64  # flashinfer _DECODE_DSV3_2_PAGE_BLOCK_SIZE
_DSA_ROW_BYTES = 656  # fp8_ds_mla bytes/token (flashinfer _BPT_DSV3_2)


def _wanted() -> bool:
    flag = os.environ.get("DOTS3_SM120_PATCH", "auto").lower()
    if flag in ("0", "false", "off"):
        return False
    if flag in ("1", "true", "on"):
        return True
    from vllm.platforms import current_platform

    return current_platform.is_cuda() and current_platform.is_device_capability_family(
        120
    )


def _swa_kv_bf16() -> bool:
    return os.environ.get("DOTS3_SM120_SWA_KV", "fp8").lower() in (
        "bf16",
        "bfloat16",
        "auto",
    )


def _pad_page_to_dsa_rows(spec):
    """Pad a page to a whole number of 656-B DSA rows (page_size_padded)."""
    page = spec.page_size_bytes
    padded = -(-page // _DSA_ROW_BYTES) * _DSA_ROW_BYTES
    if padded == page:
        return spec
    return replace(spec, page_size_padded=padded)


def _pad_layer_kv_spec(layer) -> None:
    """Wrap one cache layer's get_kv_cache_spec (instance-level override)."""
    if getattr(layer, "_dots3_sm120_padded", False):
        return
    orig = layer.get_kv_cache_spec

    def get_kv_cache_spec(vllm_config):
        return _pad_page_to_dsa_rows(orig(vllm_config))

    layer.get_kv_cache_spec = get_kv_cache_spec
    layer._dots3_sm120_padded = True


def register() -> None:
    global _APPLIED
    if _APPLIED or not _wanted():
        return

    from vllm.model_executor.layers.attention import MLAAttention
    from vllm.models.dots3_note.nvidia import model as note_model
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        FlashInferMLASparseSM120Backend,
    )
    from vllm.v1.kv_cache_interface import KVCacheLayout, MLAAttentionSpec

    swa_bf16 = _swa_kv_bf16()

    class Dots3NoteSM120SparseBackend(FlashInferMLASparseSM120Backend):
        """FlashInfer SM120 sparse MLA with NOTE's block-outermost packing.

        get_name() is inherited ("FLASHINFER_MLA_SPARSE_SM120") on purpose:
        MLAAttention._canonicalize_sparse_mla_kv_cache_dtype keys on it.
        """

        @classmethod
        def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
            # Same as Dots3NotePaddedSparseBackend: indexer and SWA pages are
            # packed beside the DSA pages inside each block.
            return (KVCacheLayout.BLHNC,)

        @staticmethod
        def get_supported_kernel_block_sizes():
            return [_PAGE_BLOCK_SIZE]

    padded_cls = note_model.Dots3NotePaddedMLAAttention

    def padded_init(self, *args, physical_head_size: int, **kwargs) -> None:
        kwargs["attn_backend"] = Dots3NoteSM120SparseBackend
        MLAAttention.__init__(self, *args, **kwargs)
        if self.kv_cache_dtype != "fp8_ds_mla":
            raise RuntimeError(
                "dots3 SM120 DSA layers need the fp8_ds_mla KV layout; serve with "
                f"--kv-cache-dtype auto (got {self.kv_cache_dtype!r})"
            )
        assert physical_head_size >= self.head_size
        self.physical_head_size = physical_head_size
        # The DSA indexer's k-cache (DeepseekV32IndexerCache, 132 B/token) is
        # packed in the same block group; pad its page to 656-B rows too.
        indexer = kwargs.get("indexer")
        k_cache = getattr(indexer, "k_cache", None)
        if k_cache is not None:
            _pad_layer_kv_spec(k_cache)

    def padded_get_kv_cache_spec(self, vllm_config) -> MLAAttentionSpec:
        spec = MLAAttention.get_kv_cache_spec(self, vllm_config)
        assert isinstance(spec, MLAAttentionSpec)
        assert spec.cache_dtype_str == "fp8_ds_mla", spec
        if spec.block_size != _PAGE_BLOCK_SIZE:
            raise RuntimeError(
                f"dots3 SM120 needs --block-size {_PAGE_BLOCK_SIZE}, "
                f"got {spec.block_size}"
            )
        # 64 x 656 B: already whole DSA rows; no head_size override, no padding.
        assert spec.page_size_bytes % _DSA_ROW_BYTES == 0, spec
        return spec

    def padded_bind_kv_cache(self, kv_cache) -> None:
        stride = kv_cache.squeeze(1).stride(0)
        if stride % _DSA_ROW_BYTES:
            raise RuntimeError(
                f"dots3 SM120: DSA block stride {stride} B is not a whole number "
                f"of {_DSA_ROW_BYTES}-B rows; some KV page escaped the 656-B "
                "padding (check every layer's page_size_bytes)"
            )
        MLAAttention.bind_kv_cache(self, kv_cache)

    padded_cls.__init__ = padded_init
    padded_cls.get_kv_cache_spec = padded_get_kv_cache_spec
    padded_cls.bind_kv_cache = padded_bind_kv_cache

    sliding_cls = note_model.Dots3NoteSlidingAttention
    sliding_init_orig = sliding_cls.__init__

    def sliding_init(self, vllm_config, config, prefix, topk_indices_buffer=None):
        cache_config = vllm_config.cache_config
        saved = cache_config.cache_dtype
        if swa_bf16 and saved == "fp8_ds_mla":
            # The first DSA layer (layer 0) has already canonicalized the
            # shared cache_config to fp8_ds_mla; model.py:434 would turn that
            # into fp8 for SWA.  Build SWA layers against "auto" (BF16).
            cache_config.cache_dtype = "auto"
        try:
            sliding_init_orig(self, vllm_config, config, prefix, topk_indices_buffer)
        finally:
            cache_config.cache_dtype = saved
        _pad_layer_kv_spec(self.mla_attn)

    sliding_cls.__init__ = sliding_init

    _APPLIED = True
