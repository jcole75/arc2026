from __future__ import annotations

import torch

from models.recursive_reasoning.rm import RecurrentConditioning


def test_recurrent_conditioning_is_zero_at_initialization() -> None:
    conditioning = RecurrentConditioning(hidden_size=8, scratch_steps=4)

    for step in range(5):
        mode = (
            RecurrentConditioning.WRITE_MODE
            if step == 4
            else RecurrentConditioning.THINK_MODE
        )
        torch.testing.assert_close(
            conditioning(step, mode, dtype=torch.float32),
            torch.zeros(1, 1, 8),
            rtol=0,
            atol=0,
        )


def test_recurrent_conditioning_distinguishes_step_and_mode_and_backpropagates() -> None:
    conditioning = RecurrentConditioning(hidden_size=8, scratch_steps=4)
    with torch.no_grad():
        conditioning.step_embeddings[2, 3] = 0.5
        conditioning.mode_embeddings[RecurrentConditioning.WRITE_MODE, 3] = 1.0

    think = conditioning(
        2, RecurrentConditioning.THINK_MODE, dtype=torch.float32
    )
    write = conditioning(
        2, RecurrentConditioning.WRITE_MODE, dtype=torch.float32
    )
    assert think[0, 0, 3].item() == 0.5
    assert write[0, 0, 3].item() == 1.5

    sum(
        conditioning(
            step,
            RecurrentConditioning.THINK_MODE,
            dtype=torch.float32,
        ).square().mean()
        for step in range(4)
    ).backward()
    assert conditioning.step_embeddings.grad is not None
    assert conditioning.mode_embeddings.grad is not None
    assert torch.isfinite(conditioning.step_embeddings.grad).all()
