import torch
from omegaconf import OmegaConf

from initialize_support_variant_from_checkpoint import (
    _plain_data,
    copy_identity_preserving_state,
    source_function_preserved,
    source_tensors_preserved,
)


def test_source_tensors_preserved_requires_values_and_shapes() -> None:
    source = {"a": torch.ones(2), "b": torch.zeros(3)}
    candidate = {
        "a": torch.ones(2),
        "b": torch.zeros(3),
        "new": torch.randn(4),
    }
    assert source_tensors_preserved(source, candidate)

    candidate["a"][0] = 0
    assert not source_tensors_preserved(source, candidate)


def test_plain_data_converts_nested_omegaconf_values() -> None:
    value = OmegaConf.create({"evaluators": [{"pass_Ks": [1, 2, 1000]}]})

    assert _plain_data(value) == {
        "evaluators": [{"pass_Ks": [1, 2, 1000]}]
    }


def test_diffmap_conv_expansion_is_an_exact_zero_channel_extension() -> None:
    key = "core.support_encoder.pair_encoder.0.weight"
    source = {
        key: torch.randn(8, 65, 3, 3),
        "core.other.weight": torch.randn(4, 4),
    }
    candidate = {
        key: torch.randn(8, 81, 3, 3),
        "core.other.weight": torch.randn(4, 4),
        "core.support_encoder.transition_embedding.weight": torch.randn(256, 16),
    }

    copied, expanded = copy_identity_preserving_state(source, candidate)

    assert copied == sorted(source)
    assert expanded == [key]
    torch.testing.assert_close(candidate[key][:, :65], source[key], rtol=0, atol=0)
    assert torch.count_nonzero(candidate[key][:, 65:]).item() == 0
    assert source_function_preserved(source, candidate, expanded)


def test_unrelated_shape_change_is_rejected() -> None:
    source = {"core.other.weight": torch.randn(4, 4)}
    candidate = {"core.other.weight": torch.randn(5, 4)}

    copied, expanded = copy_identity_preserving_state(source, candidate)

    assert copied == []
    assert expanded == []
    assert not source_function_preserved(source, candidate, expanded)
