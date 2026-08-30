from __future__ import annotations

from types import SimpleNamespace

from scripts.eval_nemotron_nano_arc_direct import install_nemotron_h_cache_compatibility
import torch


class _FakeCache:
    def __init__(self) -> None:
        self.conv_states = [torch.zeros(1, 2, 4)]
        self.ssm_states = [torch.zeros(1, 2, 3)]


class _FakeModel:
    def __init__(self, model_type: str = "nemotron_h") -> None:
        self.config = SimpleNamespace(model_type=model_type, conv_kernel=4)
        self.received_past = None

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.Tensor,
        past_key_values: object | None = None,
        **_: object,
    ) -> dict[str, object]:
        del input_ids
        self.received_past = past_key_values
        return {"past_key_values": past_key_values or _FakeCache()}


def test_nemotron_h_cache_compatibility_maps_and_repairs_cache() -> None:
    model = _FakeModel()

    assert install_nemotron_h_cache_compatibility(model)
    prepared = model.prepare_inputs_for_generation(torch.tensor([[1]]))

    assert "past_key_values" not in prepared
    cache = prepared["cache_params"]
    assert isinstance(cache, _FakeCache)
    assert cache.conv_kernel_size == 4
    assert cache.seqlen_offset == 0

    cache.update_conv_state(0, torch.ones(1, 2, 4), cache_init=True)
    cache.update_ssm_state(0, torch.ones(1, 2, 3))
    assert bool(torch.all(cache.conv_states[0] == 1))
    assert bool(torch.all(cache.ssm_states[0] == 1))

    model.prepare_inputs_for_generation(torch.tensor([[2]]), cache_params=cache)
    assert model.received_past is cache


def test_cache_compatibility_ignores_other_model_types() -> None:
    model = _FakeModel(model_type="qwen")
    original = model.prepare_inputs_for_generation

    assert not install_nemotron_h_cache_compatibility(model)
    assert model.prepare_inputs_for_generation == original
