from __future__ import annotations

import torch

from models.layers import SpatialConvSwiGLU, SwiGLU


def _matched_modules() -> tuple[SwiGLU, SpatialConvSwiGLU]:
    torch.manual_seed(0)
    control = SwiGLU(hidden_size=32, expansion=2)
    spatial = SpatialConvSwiGLU(
        hidden_size=32,
        expansion=2,
        grid_tokens=16,
        prefix_tokens=2,
        kernel_size=3,
    )
    with torch.no_grad():
        spatial.gate_up_proj.weight.copy_(control.gate_up_proj.weight)
        spatial.down_proj.weight.copy_(control.down_proj.weight)
    return control, spatial


def test_delta_initialized_spatial_swiglu_matches_control_exactly() -> None:
    control, spatial = _matched_modules()
    inputs = torch.randn(3, 18, 32)

    torch.testing.assert_close(spatial(inputs), control(inputs), rtol=0, atol=0)


def test_spatial_swiglu_preserves_prefix_path_and_learns_neighbor_mixing() -> None:
    control, spatial = _matched_modules()
    with torch.no_grad():
        spatial.depthwise_weight[:, 0, 1, 2] = 0.25
    inputs = torch.randn(2, 18, 32)
    control_output = control(inputs)
    spatial_output = spatial(inputs)

    torch.testing.assert_close(
        spatial_output[:, :2], control_output[:, :2], rtol=0, atol=0
    )
    assert not torch.allclose(spatial_output[:, 2:], control_output[:, 2:])


def test_spatial_swiglu_backpropagates_to_depthwise_kernel() -> None:
    _control, spatial = _matched_modules()
    spatial(torch.randn(2, 18, 32)).square().mean().backward()

    assert spatial.depthwise_weight.grad is not None
    assert torch.isfinite(spatial.depthwise_weight.grad).all()
