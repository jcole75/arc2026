"""Stub-module test of arc2_fnx_plugins.force_car and moe_block (stdlib only).
Run: python fnx/plugins/tests/test_stub_car_moe_block.py [PLUGINS_DIR]"""
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1]))


def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


for name in ("vllm", "vllm.platforms", "vllm.model_executor", "vllm.model_executor.layers",
             "vllm.model_executor.layers.fused_moe", "vllm.model_executor.layers.fused_moe.experts"):
    mod(name)


class CudaPlatformBase:
    @classmethod
    def is_fully_connected(cls, ids):
        return False


class NvmlCudaPlatform(CudaPlatformBase):
    @classmethod
    def is_fully_connected(cls, ids):
        return False


mod("vllm.platforms.cuda", CudaPlatformBase=CudaPlatformBase, NvmlCudaPlatform=NvmlCudaPlatform)

# a real file, so inspect.getsource works: same selection loop as vLLM 0.30's fused_marlin_moe
src = '''
def fused_marlin_moe(M, topk, E):
    for block_size_m in [8, 16, 32, 48, 64]:
        if M * topk / E / block_size_m < 0.9:
            break
    return block_size_m


def caller(M, topk, E):
    return fused_marlin_moe(M, topk, E)
'''
d = Path(tempfile.mkdtemp())
(d / "marlin_moe_stub.py").write_text(src)
sys.path.insert(0, str(d))
import marlin_moe_stub  # noqa: E402

sys.modules["vllm.model_executor.layers.fused_moe.experts.marlin_moe"] = marlin_moe_stub
sys.modules["vllm.model_executor.layers.fused_moe.experts"].marlin_moe = marlin_moe_stub

os.environ.update(ARC2_FNX_FORCE_CAR="1", ARC2_FNX_MOE_BM_MIN="16")
import arc2_fnx_plugins  # noqa: E402

assert marlin_moe_stub.caller(4, 10, 96) == 8  # stock pick at decode
arc2_fnx_plugins.register()
assert NvmlCudaPlatform.is_fully_connected([0, 1, 2, 3]) is True
assert CudaPlatformBase.is_fully_connected([0, 1]) is True
assert marlin_moe_stub.caller(4, 10, 96) == 16, marlin_moe_stub.caller(4, 10, 96)  # minimum applied
assert marlin_moe_stub.caller(4000, 10, 96) == 64  # big batches unchanged
print("STUB CAR + MOE BLOCK TEST OK")

# unquant_moe: 'marlin' maps to the given backend for unquantized MoE only
class _Enum:
    def __init__(self, v):
        self.value = v


def _orig(rb):
    if rb not in ("triton", "batched_triton"):
        raise ValueError(f"moe_backend='{rb}' is not supported for unquantized MoE")
    return "TRITON" if rb == "triton" else "BATCHED"


mod("vllm.model_executor.layers.fused_moe.oracle")
uq = mod("vllm.model_executor.layers.fused_moe.oracle.unquantized", map_unquantized_backend=_orig)
sys.modules["vllm.model_executor.layers.fused_moe.oracle"].unquantized = uq
from arc2_fnx_plugins.unquant_moe import install as install_uq  # noqa: E402

install_uq("triton")
assert uq.map_unquantized_backend("marlin") == "TRITON"
assert uq.map_unquantized_backend(_Enum("marlin")) == "TRITON"
assert uq.map_unquantized_backend("batched_triton") == "BATCHED"
print("STUB UNQUANT MOE TEST OK")
