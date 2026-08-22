from __future__ import annotations

import pytest
import torch

from scripts.analyze_drm_embedding_geometry import embedding_geometry


def test_embedding_geometry_reports_orthogonal_constant_norm_tokens() -> None:
    embedding = torch.zeros(13, 12)
    for token_id in range(2, 13):
        embedding[token_id, token_id - 2] = 2.0

    report = embedding_geometry(embedding)

    assert report["color_norm"]["mean"] == pytest.approx(2.0)
    assert report["color_norm"]["coefficient_of_variation"] == 0.0
    assert report["mask_color_angle_degrees"]["mean"] == pytest.approx(90.0)
    assert report["color_pair_angle_degrees"]["mean"] == pytest.approx(90.0)
    assert report["mask_color_cosine"]["maximum"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"color_count": 1}, "at least two colors"),
        ({"color_start": 5, "color_count": 10}, "outside the vocabulary"),
        ({"mask_token_id": 2}, "must not overlap"),
    ],
)
def test_embedding_geometry_rejects_invalid_token_contracts(
    kwargs: dict[str, int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        embedding_geometry(torch.eye(13), **kwargs)


def test_embedding_geometry_rejects_zero_norm_arc_tokens() -> None:
    embedding = torch.eye(13)
    embedding[12].zero_()
    with pytest.raises(ValueError, match="positive norm"):
        embedding_geometry(embedding)
