from __future__ import annotations

import torch

from initialize_untrained_ablation import _copy_shared_state, _shared_state_keys


def test_shared_initialization_copies_only_architecture_independent_tensors() -> None:
    id_state = {
        "model.core.shared.weight": torch.tensor([1.0, 2.0]),
        "model.core.puzzle_emb.weights": torch.zeros(3, 2),
        "model.core.id_only": torch.tensor([5.0]),
    }
    support_state = {
        "model.core.shared.weight": torch.tensor([-1.0, -2.0]),
        "model.core.support_encoder.weight": torch.tensor([7.0]),
        "model.core.id_only": torch.zeros(2),
    }

    assert _shared_state_keys(id_state, support_state) == [
        "model.core.shared.weight"
    ]
    copied = _copy_shared_state(id_state, support_state)

    assert copied == ["model.core.shared.weight"]
    torch.testing.assert_close(
        support_state["model.core.shared.weight"],
        id_state["model.core.shared.weight"],
    )
    torch.testing.assert_close(
        support_state["model.core.support_encoder.weight"],
        torch.tensor([7.0]),
    )
