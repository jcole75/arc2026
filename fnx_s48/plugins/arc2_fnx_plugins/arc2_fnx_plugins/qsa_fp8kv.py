"""Low-bit main K/V cache for Qwen4Exp QSA attention on stock vLLM 0.30: FP8 (e4m3) or INT4 (K4V4).

Enabled by ARC2_FNX_QSA_FP8KV=1 together with --kv-cache-dtype fp8_e4m3 (or fp8), or int4_per_token_head: vLLM's
own int4 write path (RHT + nibble pack + per-token-head scale/zero-point, 264 B per token-head-layer vs 1024 for
BF16) with our QSA reader in qsa_int4_kernel.py (lossy, judged by replay drift). Stock 0.30 refuses anything but
BF16 there (vllm/models/qwen4_exp/nvidia/qsa.py:67, 110, 189). This patch:
  - builds the QSA owner as usual, then switches its cache dtype to FP8: the KV spec becomes uint8 storage (half
    the page bytes), and writes go through the stock reshape_and_cache_flash (x / scale -> e4m3, saturating);
  - reads with qsa_fp8_kernel.qsa_sparse_paged_attention_fp8 (vLLM's split-K kernel with an e4m3 load + dequant);
  - warms the FP8 kernel instead of the BF16 one.
Per-tensor scales default to 1.0 (e4m3 spans +-448; QSA K is RMS-normed). Optional:
  ARC2_FNX_QSA_KV_SCALES='{"3": [k_scale, v_scale], ...}'   per QSA layer id
  ARC2_FNX_QSA_KV_STATS=<dir>   for the first 1536 calls per layer (then it switches itself off, so later speed
                                runs are unaffected), every 256 calls append max |K|, max |V| and the share of nonzero
                                values below e4m3's smallest normal (2^-6) to <dir>/qsa_kv_stats_rank<r>.jsonl
The indexer's caches are separate (stock --attention-config '{"indexer_kv_dtype": "fp8"}').
"""
from __future__ import annotations

import json
import os

import torch

FP8_NAMES = ("fp8", "fp8_e4m3")
INT4_NAME = "int4_per_token_head"  # K4V4: vLLM's own int4 write path, our QSA read kernel (qsa_int4_kernel)
LOWBIT_NAMES = FP8_NAMES + (INT4_NAME,)
_INSTALLED = False


def _scales_from_env() -> dict[str, list[float]]:
    raw = os.environ.get("ARC2_FNX_QSA_KV_SCALES")
    return {str(k): [float(x) for x in v] for k, v in json.loads(raw).items()} if raw else {}


class _KVStats:
    """Opt-in K/V magnitude probe (QSA runs eagerly, outside CUDA graphs, so the syncs here are allowed)."""

    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.calls: dict[int, int] = {}
        self.acc: dict[int, torch.Tensor] = {}

    LIMIT = 1536

    def update(self, layer_id: int, key: torch.Tensor, value: torch.Tensor, n: int):
        if n == 0 or self.calls.get(layer_id, 0) >= self.LIMIT or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            return
        k, v = key[:n].float(), value[:n].float()
        tiny = 2.0 ** -6
        cur = torch.stack([k.abs().amax(), v.abs().amax(),
                           ((k.abs() < tiny) & (k != 0)).float().mean(), ((v.abs() < tiny) & (v != 0)).float().mean()])
        prev = self.acc.get(layer_id)
        self.acc[layer_id] = cur if prev is None else torch.stack([torch.maximum(prev[0], cur[0]),
                                                                    torch.maximum(prev[1], cur[1]),
                                                                    (prev[2] + cur[2]) / 2, (prev[3] + cur[3]) / 2])
        self.calls[layer_id] = self.calls.get(layer_id, 0) + 1
        if self.calls[layer_id] % 256 == 0:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            kmax, vmax, ksub, vsub = self.acc[layer_id].tolist()
            os.makedirs(self.out_dir, exist_ok=True)
            with open(os.path.join(self.out_dir, f"qsa_kv_stats_rank{rank}.jsonl"), "a") as fh:
                fh.write(json.dumps({"layer": layer_id, "calls": self.calls[layer_id], "k_absmax": kmax,
                                     "v_absmax": vmax, "k_subnormal_share": ksub, "v_subnormal_share": vsub}) + "\n")


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from vllm.models.qwen4_exp.nvidia import model as model_mod
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
    from vllm.models.qwen4_exp.nvidia.ops import qsa as ops_mod
    from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype

    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVQuantMode

    from .qsa_fp8_kernel import FP8, qsa_sparse_paged_attention_fp8, warmup_qsa_sparse_paged_attention_fp8

    def int4_content(head_size: int, head_size_v: int) -> int:  # [K nibbles | K f32 scale | V nibbles | V f32 scale]
        return head_size // 2 + 4 + head_size_v // 2 + 4

    base_attn = qsa_mod.Qwen4ExpQSAAttention
    base_impl = qsa_mod.Qwen4ExpQSAFlashAttentionImpl
    backend = qsa_mod.Qwen4ExpQSAFlashAttentionBackend
    scales = _scales_from_env()
    stats = _KVStats(os.environ["ARC2_FNX_QSA_KV_STATS"]) if os.environ.get("ARC2_FNX_QSA_KV_STATS") else None

    class FP8KVQSAImpl(base_impl):
        """forward_qsa over an e4m3 or int4 cache; the FP8 cache write is the stock impl, the int4 one is vLLM's
        reshape_and_cache_int4 on views of the QSA page."""

        def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
            if self.kv_cache_dtype != INT4_NAME:
                return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)
            from vllm.v1.attention.ops.int4_per_token_head import reshape_and_cache_int4

            from .qsa_int4_views import int4_cache_views

            key_cache, value_cache, k_scales, v_scales = int4_cache_views(kv_cache, self.head_size)
            reshape_and_cache_int4(key, value, key_cache, value_cache, slot_mapping, k_scale_cache=k_scales,
                                   v_scale_cache=v_scales)

        def forward_qsa(self, layer, query, key, value, kv_cache, attn_metadata, output, token_to_req,
                        use_prefill_config, output_gate, output_scale=None, output_block_scale=None):
            if self.kv_cache_dtype not in LOWBIT_NAMES:
                return super().forward_qsa(layer, query, key, value, kv_cache, attn_metadata, output, token_to_req,
                                           use_prefill_config, output_gate, output_scale, output_block_scale)
            if output_scale is not None or output_block_scale is not None:
                raise NotImplementedError("QSA does not support fused output quantization")
            num_tokens = attn_metadata.num_actual_tokens
            output.zero_()
            if num_tokens == 0:
                return output
            topk_buffer = getattr(layer, "topk_indices_buffer", None)
            if topk_buffer is None:
                raise RuntimeError("QSA owner did not provide its top-k buffer")
            if stats is not None:
                stats.update(layer.layer_id_for_stats, key, value, num_tokens)
            if self.kv_cache_dtype == INT4_NAME:
                from .qsa_int4_kernel import qsa_sparse_paged_attention_int4

                qsa_sparse_paged_attention_int4(
                    query[:num_tokens], kv_cache, topk_buffer[:num_tokens], attn_metadata.block_table,
                    token_to_req[:num_tokens], use_prefill_config, output[:num_tokens],
                    output_gate=output_gate[:num_tokens])
                return output
            key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
            if query.dtype != torch.bfloat16 or key_cache.element_size() != 1:
                raise NotImplementedError("FP8 QSA needs BF16 queries and a 1-byte cache")
            qsa_sparse_paged_attention_fp8(
                query[:num_tokens], key_cache.view(FP8), value_cache.view(FP8), layer._k_scale_float,
                layer._v_scale_float, topk_buffer[:num_tokens], attn_metadata.block_table, token_to_req[:num_tokens],
                use_prefill_config, output[:num_tokens], output_gate=output_gate[:num_tokens])
            return output

    class FP8KVQSAAttention(base_attn):
        """Stock QSA owner built against a BF16 cache, then switched to an FP8 cache when one is configured."""

        def __init__(self, *, vllm_config, config, layer_id, quant_config=None, reduce_results=True, prefix=""):
            cache_config = vllm_config.cache_config
            want = cache_config.cache_dtype
            if want not in LOWBIT_NAMES:
                super().__init__(vllm_config=vllm_config, config=config, layer_id=layer_id,
                                 quant_config=quant_config, reduce_results=reduce_results, prefix=prefix)
                return
            cache_config.cache_dtype = "bfloat16"  # model init is single-threaded; restored right after
            try:
                super().__init__(vllm_config=vllm_config, config=config, layer_id=layer_id,
                                 quant_config=quant_config, reduce_results=reduce_results, prefix=prefix)
            finally:
                cache_config.cache_dtype = want
            self.kv_cache_dtype = want
            self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(want, vllm_config.model_config)
            self.impl.kv_cache_dtype = want
            self.impl.__class__ = FP8KVQSAImpl
            self.layer_id_for_stats = int(layer_id)
            k_s, v_s = scales.get(str(layer_id), (1.0, 1.0))
            self._k_scale.fill_(k_s)
            self._v_scale.fill_(v_s)
            self._k_scale_float, self._v_scale_float = float(k_s), float(v_s)
            self._k_scale_cpu = torch.tensor(float(k_s))
            self._v_scale_cpu = torch.tensor(float(v_s))

        def get_kv_cache_spec(self, vllm_config):
            spec = super().get_kv_cache_spec(vllm_config)
            if self.kv_cache_dtype == INT4_NAME:
                from dataclasses import replace

                spec = replace(spec, state_content_bytes=int4_content(spec.head_size, spec.head_size_v))
            return spec

    stock_supports = backend.supports_kv_cache_dtype.__func__

    def supports_kv_cache_dtype(cls, kv_cache_dtype):
        return kv_cache_dtype in LOWBIT_NAMES or stock_supports(cls, kv_cache_dtype)

    backend.supports_kv_cache_dtype = classmethod(supports_kv_cache_dtype)
    backend.supported_kv_cache_dtypes = list(backend.supported_kv_cache_dtypes) + list(LOWBIT_NAMES)

    # Page sizing: vLLM's hybrid block-size alignment asks the first non-SSM backend (the QSA side-cache backend)
    # to size a plain FullAttentionSpec for the cache dtype; report the packed int4 content there and on the QSA
    # backend so the estimate matches the spec the QSA owner returns.
    from vllm.models.qwen4_exp.common.qsa_cache import QSAStateBackend

    for cls_ in (backend, QSAStateBackend):
        stock_customize = cls_.customize_spec.__func__

        def customize_spec(cls, spec, _stock=stock_customize):
            spec = _stock(cls, spec)
            if (type(spec) is FullAttentionSpec and spec.kv_quant_mode == KVQuantMode.INT4_PER_TOKEN_HEAD
                    and spec.state_content_bytes is None):
                from dataclasses import replace

                spec = replace(spec, state_content_bytes=int4_content(spec.head_size, spec.head_size_v))
            return spec

        cls_.customize_spec = classmethod(customize_spec)

    stock_warmup = ops_mod.warmup_qsa_sparse_paged_attention

    def warmup(kv_cache, block_table, *, num_query_heads, selection_width):
        half = kv_cache.shape[-1] // 2
        if kv_cache.element_size() == 1 and half & (half - 1):  # int4 page (2 x (hd/2 + 4)): compiled on first use
            return ()
        if kv_cache.element_size() == 1:
            return warmup_qsa_sparse_paged_attention_fp8(kv_cache, block_table, num_query_heads=num_query_heads,
                                                         selection_width=selection_width)
        return stock_warmup(kv_cache, block_table, num_query_heads=num_query_heads, selection_width=selection_width)

    ops_mod.warmup_qsa_sparse_paged_attention = warmup
    model_mod.Qwen4ExpQSAAttention = FP8KVQSAAttention  # the decoder layer (and MTP's) builds it by this name
    _INSTALLED = True
