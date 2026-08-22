import pytest
import torch

from models.layers import Attention
from scripts.analyze_drm_attention_commitment import (
    LastAttentionCollector,
    boundary_bin,
    token_features,
)


def test_boundary_bin_partitions_trajectory():
    assert [boundary_bin(i, 6) for i in range(6)] == [
        "early", "early", "middle", "middle", "late", "late"
    ]
    with pytest.raises(ValueError):
        boundary_bin(6, 6)


def test_last_attention_collector_consumes_grid_features():
    module = Attention(
        hidden_size=16, head_dim=4, num_heads=4,
        num_key_value_heads=4, prefix_tokens=2,
    )
    collector = LastAttentionCollector()
    collector.attach(module)
    module(None, torch.randn(1, 7, 16))
    features = collector.consume(query_chunk_size=2)
    assert all(value.shape == (1, 5) for value in features.values())
    collector.close()
    assert module._attention_diagnostic_observer is None


def test_token_features_excludes_mask_token():
    logits = torch.tensor([[[0.0, 4.0, 9.0], [3.0, 2.0, 8.0]]])
    result = token_features(logits, mask_token_id=2)
    assert result["predictions"].tolist() == [[1, 0]]
    assert bool((result["top_probability"] > 0.5).all())
