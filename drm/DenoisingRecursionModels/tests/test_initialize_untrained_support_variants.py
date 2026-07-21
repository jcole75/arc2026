from __future__ import annotations

import torch

from initialize_untrained_support_variants import (
    copy_matching_state,
    matching_state_keys,
)


def test_variant_initializer_copies_every_shape_compatible_tensor() -> None:
    baseline = {
        "model.core.shared.weight": torch.tensor([1.0, 2.0]),
        "model.core.support_encoder.common": torch.tensor([3.0]),
        "model.core.support_encoder.baseline_only": torch.zeros(2),
    }
    candidate = {
        "model.core.shared.weight": torch.tensor([-1.0, -2.0]),
        "model.core.support_encoder.common": torch.tensor([-3.0]),
        "model.core.support_encoder.baseline_only": torch.zeros(3),
        "model.core.support_encoder.new": torch.tensor([7.0]),
    }
    assert matching_state_keys(baseline, candidate) == [
        "model.core.shared.weight",
        "model.core.support_encoder.common",
    ]
    copied = copy_matching_state(baseline, candidate)
    assert copied == matching_state_keys(baseline, candidate)
    torch.testing.assert_close(
        candidate["model.core.shared.weight"],
        baseline["model.core.shared.weight"],
    )
    torch.testing.assert_close(
        candidate["model.core.support_encoder.common"],
        baseline["model.core.support_encoder.common"],
    )
    torch.testing.assert_close(
        candidate["model.core.support_encoder.new"],
        torch.tensor([7.0]),
    )
