"""dots3-note-prev on sm8x (4x L4 PP=4, RTX 30xx/40xx) for vLLM 0.30.0.

Stock vLLM 0.30 can only run dots3's 13 DSA (full-attention) layers on Hopper:
the model hard-codes ``Dots3NotePaddedSparseBackend`` (FA3 varlen with the
top-k list as block table, ``capability.major == 9``) and the lightning
indexer calls DeepGEMM's ``fp8_mqa_logits`` / ``fp8_paged_mqa_logits``
(sm90/sm100/sm120 only).  The 33 sliding-window layers (Triton decode, FA2
prefill), the int4 Marlin MoE and the FP8-block dense GEMMs (Marlin/Triton
fallbacks) already run on sm8x.

This plugin (entry point ``vllm.general_plugins``, loaded in the engine core
and every worker) monkeypatches at ``register()``:

1. ``AttentionBackendEnum.FLASH_ATTN_MLA_SPARSE`` -> ``Dots3Sm89SparseBackend``
   (backend.py).  The base ``DeepseekV2MLAAttention`` first builds an inner
   MLA layer through the normal selector, which on sm8x finds no sparse
   backend otherwise; the override makes that construction succeed.
2. ``Dots3NotePaddedMLAAttention.__init__`` -> ``attn_backend`` =
   ``Dots3Sm89SparseBackend`` (the layer dots3 actually runs).  BF16 KV, the
   1088-wide padded rows of the GH200 layout, exact top-2048 attention via
   vLLM's Triton MLA decode kernel with a page-size-1 block table.
3. Indexer: ``sparse_attn_indexer.fp8_fp4_mqa_logits`` /
   ``fp8_fp4_paged_mqa_logits`` -> Triton kernels (indexer_kernels.py);
   DeepGEMM presence checks stubbed (the op's ``has_deep_gemm`` -> True so the
   layer constructs; the metadata builder's -> False so it skips DeepGEMM's
   scheduling metadata and takes the native (non-flattened) decode path).
   Top-k stays on vLLM's own kernels ("auto" -> ``persistent_topk`` on sm8x;
   ``--kernel-config '{"sparse_indexer_topk_backend": "flashinfer"}'`` or
   ``"torch"`` are the fallbacks).

Nothing here is rank-specific: with PP=4 each rank patches its own classes and
only sees its own layers.  dots3 puts DSA layers at 0, 1, 5, 9, 13, ..., 45,
so the default even split (46 layers -> 12/12/11/11) gives rank 0 four DSA
layers plus the embeddings and ranks 1-3 three each; use
``VLLM_PP_LAYER_PARTITION=10,12,12,12`` to even out the DSA count (3/3/3/4)
and move work off the embedding rank.

Serve (4x L4, see serve_l4_pp4.sh):
  VLLM_USE_DEEP_GEMM=0 vllm serve <model> --pipeline-parallel-size 4 \
    --kv-cache-dtype auto --block-size 64 --max-model-len 65536 ...

Env: DOTS3_SM89_PATCH=0 disables; =1 forces on non-sm8x (tests);
DOTS3_SM89_CC_MAJORS="8,9" widens the backend's capability gate.
"""

from __future__ import annotations

import os

_APPLIED = False


def _wanted() -> bool:
    flag = os.environ.get("DOTS3_SM89_PATCH", "auto").lower()
    if flag in ("0", "false", "off"):
        return False
    if flag in ("1", "true", "on"):
        return True
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        return False
    cap = current_platform.get_device_capability()
    return cap is not None and cap.major == 8


def is_applied() -> bool:
    return _APPLIED


def register() -> None:
    global _APPLIED
    if _APPLIED or not _wanted():
        return

    from vllm.logger import init_logger

    logger = init_logger("dots3_sm89")

    # 1. selector override so the base DeepSeek layer can be constructed.
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )

    register_backend(
        AttentionBackendEnum.FLASH_ATTN_MLA_SPARSE,
        "dots3_sm89.backend.Dots3Sm89SparseBackend",
    )

    # 2. the dots3 DSA layer itself.
    from vllm.model_executor.layers.attention import MLAAttention
    from vllm.models.dots3_note.nvidia import model as note_model

    from .backend import Dots3Sm89SparseBackend

    padded_cls = note_model.Dots3NotePaddedMLAAttention

    def padded_init(self, *args, physical_head_size: int, **kwargs) -> None:
        kwargs["attn_backend"] = Dots3Sm89SparseBackend
        MLAAttention.__init__(self, *args, **kwargs)
        if self.kv_cache_dtype not in ("auto", "bfloat16", "float16"):
            raise RuntimeError(
                "dots3 sm89 DSA layers need a BF16/FP16 KV cache; got "
                f"{self.kv_cache_dtype!r} (serve with --kv-cache-dtype auto)"
            )
        assert physical_head_size >= self.head_size
        self.physical_head_size = physical_head_size

    padded_cls.__init__ = padded_init

    # 3. indexer kernels + DeepGEMM stubs.
    import vllm.model_executor.layers.sparse_attn_indexer as sai
    import vllm.v1.attention.backends.mla.indexer as idx

    from . import indexer_kernels

    sai.fp8_fp4_mqa_logits = indexer_kernels.fp8_mqa_logits
    sai.fp8_fp4_paged_mqa_logits = indexer_kernels.fp8_paged_mqa_logits
    sai.has_deep_gemm = lambda: True  # SparseAttnIndexer.__init__ presence check
    idx.has_deep_gemm = lambda: False  # no schedule metadata; native decode path

    _APPLIED = True
    logger.info(
        "dots3_sm89: DSA layers -> %s (Triton page-size-1 sparse decode), "
        "indexer -> Triton fp8 mqa logits",
        Dots3Sm89SparseBackend.get_name(),
    )
