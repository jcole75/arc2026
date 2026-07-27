import pytest
import torch

from pretrain import _apply_eval_support_mode


def _batch() -> dict[str, torch.Tensor]:
    return {
        "support_inputs": torch.tensor([[[10]], [[20]], [[0]]]),
        "support_labels": torch.tensor([[[11]], [[21]], [[0]]]),
        "support_mask": torch.tensor([[True], [True], [False]]),
    }


def test_eval_support_none_uses_no_support_path() -> None:
    batch = _batch()
    _apply_eval_support_mode(batch, "none")
    assert not batch["support_mask"].any()
    assert batch["support_inputs"][:, 0, 0].tolist() == [10, 20, 0]


def test_eval_support_shuffle_rotates_only_real_rows() -> None:
    batch = _batch()
    _apply_eval_support_mode(batch, "shuffle")
    assert batch["support_inputs"][:, 0, 0].tolist() == [20, 10, 0]
    assert batch["support_labels"][:, 0, 0].tolist() == [21, 11, 0]
    assert batch["support_mask"][:, 0].tolist() == [True, True, False]


def test_eval_support_mode_rejects_unknown_value() -> None:
    with pytest.raises(ValueError, match="eval_support_mode"):
        _apply_eval_support_mode(_batch(), "bogus")
