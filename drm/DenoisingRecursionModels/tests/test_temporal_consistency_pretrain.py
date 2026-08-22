from types import SimpleNamespace

import pytest
import torch

from models.losses import IGNORE_LABEL_ID
from pretrain import _build_temporal_consistency_states


class _LinearMaskScheduler:
    num_train_timesteps = 8

    def get_noise(self, labels: torch.Tensor, device) -> torch.Tensor:
        del labels, device
        return torch.tensor(
            [[0.10, 0.30, 0.60, 0.90], [0.05, 0.40, 0.70, 0.95]]
        )

    def get_mask_ratios(self, timesteps: torch.Tensor) -> torch.Tensor:
        return timesteps.to(torch.float32) / self.num_train_timesteps


def test_temporal_consistency_states_share_noise_and_are_nested(monkeypatch) -> None:
    monkeypatch.setattr(
        torch,
        "randint",
        lambda low, high, shape, device: torch.tensor([6, 4], device=device),
    )
    labels = torch.tensor(
        [[2, 3, 4, IGNORE_LABEL_ID], [5, 6, 7, 8]]
    )

    states = _build_temporal_consistency_states(
        labels,
        _LinearMaskScheduler(),
        mask_token_id=12,
        stride_steps=2,
    )

    assert states["noisier_timesteps"].tolist() == [6, 4]
    assert states["cleaner_timesteps"].tolist() == [4, 2]
    assert not bool(
        (states["cleaner_mask"] & ~states["noisier_mask"]).any()
    )
    assert not states["valid_cell_mask"][0, 3]
    assert states["noisier_tokens"][0].tolist() == [12, 12, 12, 0]
    assert states["cleaner_tokens"][0].tolist() == [12, 12, 4, 0]
    assert states["noisier_tokens"][1].tolist() == [12, 12, 7, 8]
    assert states["cleaner_tokens"][1].tolist() == [12, 6, 7, 8]


@pytest.mark.parametrize("stride", [0, 8, 9])
def test_temporal_consistency_states_reject_invalid_stride(stride: int) -> None:
    with pytest.raises(ValueError, match="stride"):
        _build_temporal_consistency_states(
            torch.tensor([[2, 3]]),
            _LinearMaskScheduler(),
            mask_token_id=12,
            stride_steps=stride,
        )
