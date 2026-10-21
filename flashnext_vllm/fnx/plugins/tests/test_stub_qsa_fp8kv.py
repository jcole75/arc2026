"""Needs torch (CPU is fine), not vLLM. Exercise arc2_fnx_plugins.qsa_fp8kv.install() against stub vLLM modules (no GPU / Linux needed)."""
import os
import sys
import types
from pathlib import Path

import torch

PLUG = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1])
sys.path.insert(0, PLUG)


def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


for n in ("vllm", "vllm.models", "vllm.models.qwen4_exp", "vllm.models.qwen4_exp.nvidia",
          "vllm.models.qwen4_exp.nvidia.ops", "vllm.model_executor", "vllm.model_executor.warmup", "vllm.utils",
          "vllm.models.qwen4_exp.common", "vllm.v1", "vllm.v1.attention", "vllm.v1.attention.ops"):
    mod(n)
import dataclasses  # noqa: E402
import enum  # noqa: E402


class KVQuantMode(enum.Enum):
    NONE = 0
    FP8_PER_TENSOR = 1
    INT4_PER_TOKEN_HEAD = 4


@dataclasses.dataclass(frozen=True)
class FullAttentionSpec:
    block_size: int
    num_kv_heads: int
    head_size: int
    head_size_v: int
    dtype: object
    kv_quant_mode: KVQuantMode = KVQuantMode.NONE
    state_content_bytes: int = None


class StateBackend:
    @classmethod
    def customize_spec(cls, spec):
        return spec


mod("vllm.v1.kv_cache_interface", FullAttentionSpec=FullAttentionSpec, KVQuantMode=KVQuantMode)
mod("vllm.models.qwen4_exp.common.qsa_cache", QSAStateBackend=StateBackend)
WRITES = []
mod("vllm.v1.attention.ops.int4_per_token_head",
    reshape_and_cache_int4=lambda k, v, kc, vc, sm, k_scale_cache, v_scale_cache: WRITES.append(
        (tuple(kc.shape), tuple(vc.shape), tuple(k_scale_cache.shape))),
    single_rht=lambda x, inverse=False: x)


class FABackend:
    supported_kv_cache_dtypes = ["auto", "bfloat16"]

    @classmethod
    def supports_kv_cache_dtype(cls, d):
        return d in cls.supported_kv_cache_dtypes


class QSABackend(FABackend):
    @classmethod
    def customize_spec(cls, spec):
        return spec


class Impl:
    def __init__(self, kv_cache_dtype):
        if kv_cache_dtype not in ("auto", "bfloat16"):
            raise NotImplementedError("Qwen4Exp QSA requires a BF16 main KV cache")
        self.kv_cache_dtype = kv_cache_dtype
        self.head_size = 4

    def forward_qsa(self, *a, **k):
        return "stock"


class Attn:
    def __init__(self, *, vllm_config, config, layer_id, quant_config=None, reduce_results=True, prefix=""):
        cc = vllm_config.cache_config
        if cc.cache_dtype not in ("auto", "bfloat16"):
            raise NotImplementedError("Qwen4Exp QSA requires a BF16 main KV cache")
        self.kv_cache_dtype = cc.cache_dtype
        self.kv_cache_torch_dtype = torch.bfloat16
        self.impl = Impl(self.kv_cache_dtype)
        self._k_scale = torch.tensor(1.0)
        self._v_scale = torch.tensor(1.0)
        self._k_scale_float = self._v_scale_float = 1.0
        self.kv_cache_torch_dtype = torch.uint8 if cc.cache_dtype != "bfloat16" else torch.bfloat16

    def get_kv_cache_spec(self, vllm_config):
        mode = {"int4_per_token_head": KVQuantMode.INT4_PER_TOKEN_HEAD}.get(self.kv_cache_dtype, KVQuantMode.NONE)
        return FullAttentionSpec(16, 1, 256, 256, self.kv_cache_torch_dtype, mode)


calls = []
mod("vllm.models.qwen4_exp.nvidia.qsa", Qwen4ExpQSAAttention=Attn, Qwen4ExpQSAFlashAttentionImpl=Impl,
    Qwen4ExpQSAFlashAttentionBackend=QSABackend)
model_mod = mod("vllm.models.qwen4_exp.nvidia.model", Qwen4ExpQSAAttention=Attn)
ops = mod("vllm.models.qwen4_exp.nvidia.ops.qsa", warmup_qsa_sparse_paged_attention=lambda kv, bt, **k: calls.append("stock_warm"),
          _qsa_merge_splitk_kernel=None, _select_config=None)
mod("vllm.utils.torch_utils", kv_cache_dtype_str_to_dtype=lambda s, m: torch.uint8 if s.startswith("fp8") else torch.bfloat16)
mod("vllm.model_executor.warmup.jit_warmup_triton_helper", TritonWarmupTensor=None, triton_scalar_specialization_rep=None)
mod("vllm.triton_utils", tl=None, triton=types.SimpleNamespace(jit=lambda **k: (lambda f: f)))
kern = mod("arc2_fnx_plugins.qsa_fp8_kernel", FP8=torch.float8_e4m3fn,
           qsa_sparse_paged_attention_fp8=lambda *a, **k: calls.append(("fp8_kernel", a[3], a[4])),
           warmup_qsa_sparse_paged_attention_fp8=lambda kv, bt, **k: calls.append("fp8_warm"))
import arc2_fnx_plugins  # noqa: E402

sys.modules["arc2_fnx_plugins.qsa_fp8_kernel"] = kern
os.environ["ARC2_FNX_QSA_FP8KV"] = "1"
os.environ["ARC2_FNX_QSA_KV_SCALES"] = '{"7": [0.5, 2.0]}'
arc2_fnx_plugins.register()
Patched = model_mod.Qwen4ExpQSAAttention
assert Patched is not Attn and issubclass(Patched, Attn)

cfg = types.SimpleNamespace(cache_config=types.SimpleNamespace(cache_dtype="fp8_e4m3"), model_config=None)
a = Patched(vllm_config=cfg, config=None, layer_id=7)
assert cfg.cache_config.cache_dtype == "fp8_e4m3", "cache dtype restored"
assert a.kv_cache_dtype == "fp8_e4m3" and a.kv_cache_torch_dtype == torch.uint8
assert a.impl.kv_cache_dtype == "fp8_e4m3" and type(a.impl).__name__ == "FP8KVQSAImpl"
assert a._k_scale_float == 0.5 and float(a._v_scale) == 2.0
b = Patched(vllm_config=types.SimpleNamespace(cache_config=types.SimpleNamespace(cache_dtype="bfloat16")), config=None,
            layer_id=3)
assert type(b.impl) is Impl and b.kv_cache_dtype == "bfloat16"

# forward_qsa routes to the FP8 kernel with the layer's scales
layer = types.SimpleNamespace(topk_indices_buffer=torch.zeros(8, 5, dtype=torch.int32), _k_scale_float=0.5,
                              _v_scale_float=2.0, layer_id_for_stats=7)
md = types.SimpleNamespace(num_actual_tokens=3, block_table=torch.zeros(1, 1, dtype=torch.int32))
kv = torch.zeros(10, 1, 16, 8, dtype=torch.uint8)
out = torch.zeros(4, 2, 4, dtype=torch.bfloat16)
a.impl.forward_qsa(layer, torch.zeros(4, 2, 4, dtype=torch.bfloat16), None, None, kv, md, out,
                   torch.zeros(4, dtype=torch.int32), False, torch.zeros(4, 8, dtype=torch.bfloat16))
assert calls[-1] == ("fp8_kernel", 0.5, 2.0), calls
assert b.impl.forward_qsa() == "stock"

ops.warmup_qsa_sparse_paged_attention(torch.zeros(2, 1, 16, 8, dtype=torch.uint8), None, num_query_heads=6,
                                      selection_width=2051)
ops.warmup_qsa_sparse_paged_attention(torch.zeros(2, 1, 16, 8, dtype=torch.bfloat16), None, num_query_heads=6,
                                      selection_width=2051)
assert calls[-2:] == ["fp8_warm", "stock_warm"], calls
assert QSABackend.supports_kv_cache_dtype("fp8_e4m3") and QSABackend.supports_kv_cache_dtype("bfloat16")
assert not QSABackend.supports_kv_cache_dtype("int8") and "fp8" in QSABackend.supported_kv_cache_dtypes
# int4 (K4V4): spec content, routed write, backend page sizing
mod_int4 = sys.modules["arc2_fnx_plugins.qsa_fp8kv"]
int4_calls = []
sys.modules["arc2_fnx_plugins.qsa_int4_kernel"] = types.SimpleNamespace(
    int4_cache_views=__import__("importlib").import_module("arc2_fnx_plugins.qsa_int4_views").int4_cache_views,
    qsa_sparse_paged_attention_int4=lambda *a, **k: int4_calls.append(len(a)))
c4 = types.SimpleNamespace(cache_config=types.SimpleNamespace(cache_dtype="int4_per_token_head"), model_config=None)
a4 = Patched(vllm_config=c4, config=None, layer_id=3)
assert a4.kv_cache_dtype == "int4_per_token_head" and type(a4.impl).__name__ == "FP8KVQSAImpl"
spec = a4.get_kv_cache_spec(None)
assert spec.state_content_bytes == 264, spec
kv4 = torch.zeros(5, 1, 16, 264, dtype=torch.uint8)
a4.impl.head_size = 256
a4.impl.do_kv_cache_update(a4, torch.zeros(3, 1, 256), torch.zeros(3, 1, 256), kv4, torch.zeros(3, dtype=torch.long))
assert WRITES[-1] == ((5, 16, 1, 128), (5, 16, 1, 128), (5, 16, 1)), WRITES
a4.impl.forward_qsa(layer, torch.zeros(4, 2, 4, dtype=torch.bfloat16), None, None, kv4, md, out,
                    torch.zeros(4, dtype=torch.int32), False, torch.zeros(4, 8, dtype=torch.bfloat16))
assert int4_calls, "int4 read kernel not called"
est = StateBackend.customize_spec(FullAttentionSpec(1, 1, 256, 256, torch.uint8, KVQuantMode.INT4_PER_TOKEN_HEAD))
assert est.state_content_bytes == 264
assert StateBackend.customize_spec(FullAttentionSpec(1, 1, 256, 256, torch.uint8)).state_content_bytes is None
assert ops.warmup_qsa_sparse_paged_attention(kv4, None, num_query_heads=6, selection_width=2051) == ()
print("STUB PLUGIN TEST OK")
