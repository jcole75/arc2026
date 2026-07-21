from __future__ import annotations

import torch

from models.losses import log_stablemax, stablemax_cross_entropy


def _reference_log_stablemax(logits: torch.Tensor) -> torch.Tensor:
    logits = logits.to(torch.float64)
    stable = torch.where(logits < 0, 1 / (1 - logits), logits + 1)
    return torch.log(stable / stable.sum(dim=-1, keepdim=True))


def test_log_stablemax_float32_matches_float64_reference() -> None:
    torch.manual_seed(23)
    logits = (torch.randn(8, 13) * 20).requires_grad_(True)
    reference_logits = logits.detach().to(torch.float64).requires_grad_(True)

    actual = log_stablemax(logits)
    reference = _reference_log_stablemax(reference_logits)

    assert actual.dtype == torch.float32
    assert torch.allclose(actual.double(), reference, atol=2e-6, rtol=2e-6)

    actual.square().mean().backward()
    reference.square().mean().backward()
    assert torch.allclose(
        logits.grad.double(),
        reference_logits.grad,
        atol=2e-6,
        rtol=2e-5,
    )


def test_stablemax_cross_entropy_is_finite_for_extreme_logits() -> None:
    logits = torch.tensor(
        [
            [1e20, -1e20, 0.0],
            [-1e20, 1e20, 0.0],
        ],
        requires_grad=True,
    )
    labels = torch.tensor([0, 1])

    loss = stablemax_cross_entropy(logits, labels).mean()

    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_compiled_stablemax_has_finite_gradients_across_both_branches() -> None:
    compiled_loss = torch.compile(stablemax_cross_entropy)
    logits = torch.tensor(
        [
            [100.0, 3.0, -2.0, -100.0],
            [-30.0, -1.0, 0.0, 40.0],
        ],
        requires_grad=True,
    )
    labels = torch.tensor([1, 2])

    loss = compiled_loss(logits, labels).mean()

    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
