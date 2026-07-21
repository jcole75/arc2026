from __future__ import annotations

import torch

from models.recursive_reasoning.rm import SupportPrefixMemory


def test_support_prefix_memory_initializes_as_first_slot_only() -> None:
    memory = SupportPrefixMemory(hidden_size=8, prefix_tokens=4)
    task_vector = torch.randn(3, 8)
    expected = torch.cat(
        (task_vector.unsqueeze(1), torch.zeros(3, 3, 8)), dim=1
    )

    torch.testing.assert_close(memory(task_vector), expected, rtol=0, atol=0)


def test_support_prefix_memory_learns_task_spread_and_register_seeds() -> None:
    memory = SupportPrefixMemory(hidden_size=8, prefix_tokens=4)
    task_vector = torch.randn(3, 8, requires_grad=True)
    with torch.no_grad():
        memory.task_scales[1, 0] = 0.5
        memory.memory_tokens[2, 3] = 1.25

    prefix = memory(task_vector)
    torch.testing.assert_close(prefix[:, 1], task_vector * 0.5)
    torch.testing.assert_close(
        prefix[:, 2, 3], torch.full((3,), 1.25)
    )
    prefix.square().mean().backward()

    assert memory.task_scales.grad is not None
    assert memory.memory_tokens.grad is not None
    assert task_vector.grad is not None
    assert torch.isfinite(memory.task_scales.grad).all()
    assert torch.isfinite(memory.memory_tokens.grad).all()
