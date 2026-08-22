from __future__ import annotations

import math

import pytest
from scripts.compare_checkpoint_update_geometry import compare_states
import torch


def test_compare_states_reports_matched_update_geometry() -> None:
    source = {
        "model.core.a.weight": torch.tensor([0.0, 0.0]),
        "model.core.b.weight": torch.tensor([1.0]),
    }
    treatment = {
        "model.core.a.weight": torch.tensor([1.0, 0.0]),
        "model.core.b.weight": torch.tensor([2.0]),
        "model.core.input_denoiser.head.weight": torch.tensor([3.0]),
    }
    control = {
        "model.core.a.weight": torch.tensor([0.0, 1.0]),
        "model.core.b.weight": torch.tensor([2.0]),
    }

    result = compare_states(source, treatment, control, group_depth=2)

    assert result["treatment_only_tensor_count"] == 1
    assert result["shared_tensor_count"] == 2
    assert result["global"]["parameter_count"] == 3
    assert result["global"]["treatment_control_cosine"] == pytest.approx(0.5)
    assert result["global"]["treatment_update_l2"] == pytest.approx(math.sqrt(2))
    assert result["global"]["control_update_l2"] == pytest.approx(math.sqrt(2))
    assert result["global"]["treatment_control_difference_l2"] == pytest.approx(
        math.sqrt(2)
    )


def test_compare_states_rejects_control_architecture_change() -> None:
    source = {"a": torch.zeros(1)}
    treatment = {"a": torch.ones(1)}
    control = {"a": torch.ones(1), "unexpected": torch.ones(1)}

    with pytest.raises(ValueError, match="control architecture differs"):
        compare_states(source, treatment, control)


def test_compare_states_rejects_unexpected_treatment_append() -> None:
    source = {"a": torch.zeros(1)}
    treatment = {"a": torch.ones(1), "unrelated": torch.ones(1)}
    control = {"a": torch.ones(1)}

    with pytest.raises(ValueError, match="unexpected appended tensors"):
        compare_states(source, treatment, control)


def test_compare_states_rejects_shape_mismatch() -> None:
    source = {"a": torch.zeros(1)}
    treatment = {"a": torch.ones(2)}
    control = {"a": torch.ones(1)}

    with pytest.raises(ValueError, match="shape mismatch"):
        compare_states(source, treatment, control)
