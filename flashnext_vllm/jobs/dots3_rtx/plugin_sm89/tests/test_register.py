"""register() wiring: selector override, dots3 layer backend, indexer stubs."""

from __future__ import annotations

import os

import pytest
import torch


@pytest.fixture(scope="module")
def registered():
    os.environ["DOTS3_SM89_PATCH"] = "1"
    import dots3_sm89

    dots3_sm89.register()
    assert dots3_sm89.is_applied()
    return dots3_sm89


def test_selector_override(registered):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from dots3_sm89.backend import Dots3Sm89SparseBackend

    cls = AttentionBackendEnum.FLASH_ATTN_MLA_SPARSE.get_class()
    assert cls is Dots3Sm89SparseBackend
    assert cls.is_mla() and cls.is_sparse()
    assert cls.get_name() == "DOTS3_SM89_TRITON_MLA_SPARSE"


def test_capability_gate(registered):
    from vllm.platforms.interface import DeviceCapability

    from dots3_sm89.backend import Dots3Sm89SparseBackend as B

    assert B.supports_compute_capability(DeviceCapability(8, 9))
    assert B.supports_compute_capability(DeviceCapability(8, 6))
    assert not B.supports_compute_capability(DeviceCapability(9, 0))
    assert not B.supports_compute_capability(DeviceCapability(12, 0))


def test_validate_configuration_sm89(registered):
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backend import AttentionType

    from dots3_sm89.backend import Dots3Sm89SparseBackend as B

    reasons = B.validate_configuration(
        head_size=576,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=64,
        use_mla=True,
        has_sink=False,
        use_sparse=True,
        use_mm_prefix=False,
        use_per_head_quant_scales=False,
        device_capability=DeviceCapability(8, 9),
        attn_type=AttentionType.DECODER,
    )
    assert reasons == [], reasons
    bad = B.validate_configuration(
        head_size=576, dtype=torch.bfloat16, kv_cache_dtype="fp8", block_size=64,
        use_mla=True, has_sink=False, use_sparse=True, use_mm_prefix=False,
        use_per_head_quant_scales=False, device_capability=DeviceCapability(8, 9),
        attn_type=AttentionType.DECODER,
    )
    assert bad, "fp8 KV must be rejected (Triton MLA sparse path is BF16-only here)"


def test_dots3_layer_uses_backend(registered):
    from vllm.models.dots3_note.nvidia import model as note_model

    from dots3_sm89.backend import Dots3Sm89SparseBackend

    src = note_model.Dots3NotePaddedMLAAttention.__init__
    assert src.__name__ == "padded_init"
    captured = [c.cell_contents for c in (src.__closure__ or ())]
    assert Dots3Sm89SparseBackend in captured
    assert Dots3Sm89SparseBackend.get_impl_cls().__name__ == "Dots3Sm89SparseImpl"
    assert Dots3Sm89SparseBackend.get_builder_cls().__name__ == "Dots3Sm89SparseMetadataBuilder"


def test_indexer_stubs(registered):
    import vllm.model_executor.layers.sparse_attn_indexer as sai
    import vllm.v1.attention.backends.mla.indexer as idx

    from dots3_sm89 import indexer_kernels as ik

    assert sai.fp8_fp4_mqa_logits is ik.fp8_mqa_logits
    assert sai.fp8_fp4_paged_mqa_logits is ik.fp8_paged_mqa_logits
    assert sai.has_deep_gemm() is True
    assert idx.has_deep_gemm() is False
    # the custom op body resolves these names from the module globals
    assert sai.sparse_attn_indexer.__globals__ is vars(sai)
    # no flattening / varlen on sm8x: native next_n == 1 decode path
    assert idx._supports_native_decode(1) and not idx._supports_varlen_paged_mqa_logits()


def test_impl_class_hierarchy(registered):
    from vllm.models.dots3_note.nvidia.attention import Dots3NotePaddedSparseImpl

    from dots3_sm89.backend import Dots3Sm89SparseImpl

    assert issubclass(Dots3Sm89SparseImpl, Dots3NotePaddedSparseImpl)
    assert Dots3Sm89SparseImpl.supports_dense_mha_prefill
    assert Dots3Sm89SparseImpl.is_sparse
