"""Regression boundaries for C10b's opt-in nonquantized KV-scale repair."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace


spec = importlib.util.spec_from_file_location("c10b_audit", Path(__file__).parents[1] / "scripts/task_c10b_vllm_audit_20261012.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Scalar:
    def __init__(self, value):
        self.value = value

    def fill_(self, value):
        self.value = value


def layer(dtype):
    result = SimpleNamespace(kv_cache_dtype=dtype, _q_scale_float=1.0,
                             _k_scale_float=0.032470703125, _v_scale_float=0.019287109375)
    for name, value in (("_q_scale", 1.0), ("_k_scale", result._k_scale_float),
                        ("_v_scale", result._v_scale_float), ("_k_scale_cpu", result._k_scale_float),
                        ("_v_scale_cpu", result._v_scale_float), ("_prob_scale", 1.0)):
        setattr(result, name, Scalar(value))
    return result


def test_bf16_cache_preserves_unscaled_attention():
    model_layer = layer("auto")
    receipt = audit.reset_nonquantized_kv_scales(model_layer)
    assert receipt["changed"]
    assert receipt["before"]["_v_scale_float"] == 0.019287109375
    # Native attention's q*k softmax factor and v multiplier must both be one.
    assert model_layer._q_scale_float * model_layer._k_scale_float == 1.0
    assert model_layer._v_scale_float == 1.0
    assert model_layer._k_scale.value == model_layer._k_scale_cpu.value == 1.0
    assert model_layer._v_scale.value == model_layer._v_scale_cpu.value == 1.0
    assert model_layer._prob_scale.value == 1.0


def test_fp8_cache_retains_calibrated_attention():
    model_layer = layer("fp8")
    assert audit.reset_nonquantized_kv_scales(model_layer) is None
    assert model_layer._k_scale_float == model_layer._k_scale.value == model_layer._k_scale_cpu.value == 0.032470703125
    assert model_layer._v_scale_float == model_layer._v_scale.value == model_layer._v_scale_cpu.value == 0.019287109375
