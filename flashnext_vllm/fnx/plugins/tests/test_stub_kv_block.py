"""Stub-module test of arc2_fnx_plugins.kv_block (stdlib only).
Run: python fnx/plugins/tests/test_stub_kv_block.py [PLUGINS_DIR]"""
import sys
import types
from pathlib import Path

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1]))


def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


CALLS = []


class Platform:
    @classmethod
    def _align_hybrid_block_size(cls, vllm_config, backend_cls):  # vLLM 0.30's result for FN
        CALLS.append(cls.__name__)
        vllm_config.cache_config.block_size = 3104
        vllm_config.cache_config.mamba_page_size_padded = 819456


class CudaPlatform(Platform):
    pass


mod("vllm")
mod("vllm.platforms")
mod("vllm.platforms.interface", Platform=Platform)

from arc2_fnx_plugins import kv_block  # noqa: E402


def cfg(mode="none"):
    cache = types.SimpleNamespace(block_size=16, mamba_page_size_padded=None, mamba_cache_mode=mode)
    return types.SimpleNamespace(cache_config=cache)


for bad in (0, 1000, -32):
    try:
        kv_block.install(bad)
        raise AssertionError(f"{bad} accepted")
    except ValueError:
        pass

kv_block.install(1248)
c = cfg()
CudaPlatform._align_hybrid_block_size(c, None)  # the subclass resolves the patched classmethod
assert CALLS == ["CudaPlatform"], CALLS  # stock alignment still runs first, on the subclass
assert c.cache_config.block_size == 1248 and c.cache_config.mamba_page_size_padded is None, vars(c.cache_config)

c = cfg("align")  # prefix-cached Mamba keeps vLLM's sizes
CudaPlatform._align_hybrid_block_size(c, None)
assert c.cache_config.block_size == 3104 and c.cache_config.mamba_page_size_padded == 819456, vars(c.cache_config)
print("kv_block stub test: ok")
