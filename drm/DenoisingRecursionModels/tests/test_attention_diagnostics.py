import pytest
import torch

from models.attention_diagnostics import attention_region_features
from models.layers import Attention


def test_attention_region_features_supports_grouped_query_attention():
    generator = torch.Generator().manual_seed(17)
    query = torch.randn(2, 4, 7, 8, generator=generator)
    key = torch.randn(2, 2, 7, 8, generator=generator)
    features = attention_region_features(
        query, key, prefix_tokens=2, query_chunk_size=3
    )
    assert set(features) == {
        "support_prefix_mass", "grid_mass", "self_mass", "attention_entropy"
    }
    for value in features.values():
        assert value.shape == (2, 7)
        assert torch.isfinite(value).all()
    torch.testing.assert_close(
        features["support_prefix_mass"] + features["grid_mass"],
        torch.ones(2, 7),
    )
    assert bool((features["attention_entropy"] >= 0).all())
    assert bool((features["attention_entropy"] <= 1 + 1e-6).all())


def test_attention_observer_is_opt_in_and_output_preserving():
    module = Attention(
        hidden_size=32, head_dim=8, num_heads=4,
        num_key_value_heads=4, causal=False, prefix_tokens=2,
    ).eval()
    hidden = torch.randn(2, 7, 32)
    baseline = module(None, hidden)
    observations = []

    def observe(query, key, prefix_tokens):
        observations.append((query, key, prefix_tokens))

    module.set_attention_diagnostic_observer(observe)
    torch.testing.assert_close(module(None, hidden), baseline)
    assert len(observations) == 1
    query, key, prefix_tokens = observations[0]
    assert query.shape == (2, 4, 7, 8)
    assert key.shape == (2, 4, 7, 8)
    assert prefix_tokens == 2
    assert not query.requires_grad and not key.requires_grad
    module.set_attention_diagnostic_observer(None)
    module(None, hidden)
    assert len(observations) == 1


def test_attention_region_features_rejects_invalid_head_ratio():
    with pytest.raises(ValueError, match="divisible"):
        attention_region_features(
            torch.randn(1, 3, 5, 4),
            torch.randn(1, 2, 5, 4),
            prefix_tokens=1,
        )
