from __future__ import annotations

import pytest
import torch

from models.drm_rl import orthogonal_diverse_diffusion_logits


def test_odd_alpha_zero_is_exact_control() -> None:
    logits = torch.randn(4, 7, 6)
    tokens = torch.full((4, 7), 5, dtype=torch.long)

    adjusted, metrics = orthogonal_diverse_diffusion_logits(
        logits,
        tokens,
        group_size=2,
        mask_token_id=5,
        alpha=0.0,
    )

    assert adjusted is logits
    assert metrics["mean_update_norm"].item() == 0
    assert metrics["active_row_fraction"].item() == 0


def test_odd_is_group_local_sequential_and_protects_committed_boundaries() -> None:
    generator = torch.Generator().manual_seed(20260811)
    one_group = torch.randn(3, 11, 6, generator=generator)
    logits = torch.cat((one_group, one_group.clone()), dim=0)
    tokens = torch.full((6, 11), 5, dtype=torch.long)
    tokens[:, 0] = 3

    adjusted, metrics = orthogonal_diverse_diffusion_logits(
        logits,
        tokens,
        group_size=3,
        mask_token_id=5,
        alpha=8.0,
    )

    assert torch.isfinite(adjusted).all()
    # The first member establishes the basis and is never repelled.
    torch.testing.assert_close(adjusted[0], logits[0], rtol=0, atol=0)
    torch.testing.assert_close(adjusted[3], logits[3], rtol=0, atol=0)
    assert not torch.equal(adjusted[1], logits[1])
    assert not torch.equal(adjusted[2], logits[2])
    # Identical contiguous groups are processed independently and identically.
    torch.testing.assert_close(adjusted[:3], adjusted[3:], rtol=0, atol=0)
    # A committed cell and PAD/EOS/MASK channels are never perturbed.
    torch.testing.assert_close(adjusted[:, 0], logits[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(adjusted[..., [0, 1, 5]], logits[..., [0, 1, 5]])
    assert metrics["active_row_fraction"].item() == pytest.approx(4 / 6)
    assert metrics["maximum_update_norm"].item() > 0


def test_odd_is_invariant_to_unsampleable_mask_logits() -> None:
    generator = torch.Generator().manual_seed(11)
    logits = torch.randn(4, 9, 6, generator=generator)
    shifted = logits.clone()
    shifted[..., 5] += 10_000
    tokens = torch.full((4, 9), 5, dtype=torch.long)

    adjusted, _ = orthogonal_diverse_diffusion_logits(
        logits,
        tokens,
        group_size=2,
        mask_token_id=5,
        alpha=8.0,
    )
    shifted_adjusted, _ = orthogonal_diverse_diffusion_logits(
        shifted,
        tokens,
        group_size=2,
        mask_token_id=5,
        alpha=8.0,
    )

    torch.testing.assert_close(
        adjusted[..., :5] - logits[..., :5],
        shifted_adjusted[..., :5] - shifted[..., :5],
        rtol=0,
        atol=1e-6,
    )


def test_spatial_odd_retains_sequential_prefix_invariance() -> None:
    generator = torch.Generator().manual_seed(29)
    logits = torch.randn(4, 9, 6, generator=generator)
    tokens = torch.full((4, 9), 5, dtype=torch.long)
    adjusted, metrics = orthogonal_diverse_diffusion_logits(
        logits,
        tokens,
        group_size=2,
        mask_token_id=5,
        alpha=8.0,
        feature_mode="spatial_flat",
    )
    torch.testing.assert_close(adjusted[0], logits[0], rtol=0, atol=0)
    torch.testing.assert_close(adjusted[2], logits[2], rtol=0, atol=0)
    assert not torch.equal(adjusted[1], logits[1])
    assert not torch.equal(adjusted[3], logits[3])
    assert metrics["active_row_fraction"].item() == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("group_size", "alpha"),
    ((1, 1.0), (3, 1.0), (2, -1.0)),
)
def test_odd_rejects_invalid_groups_and_alpha(group_size: int, alpha: float) -> None:
    logits = torch.randn(4, 3, 6)
    tokens = torch.full((4, 3), 5, dtype=torch.long)
    with pytest.raises(ValueError):
        orthogonal_diverse_diffusion_logits(
            logits,
            tokens,
            group_size=group_size,
            mask_token_id=5,
            alpha=alpha,
        )
