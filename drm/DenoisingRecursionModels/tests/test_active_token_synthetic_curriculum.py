from __future__ import annotations

import torch

from scripts.train_active_token_synthetic_curriculum import (
    CurriculumConfig,
    FixedSyntheticCodec,
    forward_program,
    generate_batch,
    teacher_program,
)
from models.active_token_workspace import ActiveTokenWorkspace


def test_compositional_splits_are_disjoint() -> None:
    config = CurriculumConfig()
    train = generate_batch(
        config,
        256,
        split="train",
        generator=torch.Generator().manual_seed(1),
        device=torch.device("cpu"),
    )
    heldout = generate_batch(
        config,
        256,
        split="heldout",
        generator=torch.Generator().manual_seed(2),
        device=torch.device("cpu"),
    )

    def signatures(batch: dict[str, torch.Tensor]) -> torch.Tensor:
        rows = torch.arange(batch["operation"].shape[0])
        return (
            11 * batch["operation"]
            + 3 * batch["source"]
            + 5 * batch["target"]
            + 7 * batch["values"][rows, batch["source"]]
            + 13 * batch["values"][rows, batch["target"]]
        )

    assert torch.all(signatures(train).remainder(config.holdout_modulus) != 0)
    assert torch.all(signatures(heldout).remainder(config.holdout_modulus) == 0)


def test_teacher_program_is_two_step_and_selective() -> None:
    batch = {
        "operation": torch.tensor([0, 1, 2, 3]),
    }
    first, second = teacher_program(batch, num_tokens=4)

    assert first[:, 0].tolist() == [0, 0, 0, 3]
    assert second[:, 0].tolist() == [3, 1, 2, 3]
    assert torch.all(first[:, 1:] == 3)
    assert torch.all(second[:, 1:] == 3)


def test_forward_program_teacher_forcing_has_expected_shapes() -> None:
    config = CurriculumConfig(hidden_size=32, rank=16)
    codec = FixedSyntheticCodec(config)
    workspace = ActiveTokenWorkspace(
        hidden_size=config.hidden_size,
        grid_tokens=config.grid_tokens,
        num_tokens=config.num_tokens,
        rank=config.rank,
    )
    batch = generate_batch(
        config,
        8,
        split="train",
        generator=torch.Generator().manual_seed(3),
        device=torch.device("cpu"),
    )

    output = forward_program(workspace, codec, batch, teacher_force=True)

    assert output["cells2"].shape == (8, config.grid_tokens, 32)
    assert output["tokens2"].shape == (8, config.num_tokens, 32)
    assert output["diagnostics1"]["opcode_logits"].shape == (8, 4, 4)
    assert output["diagnostics2"]["pointer_probabilities"].shape == (
        8,
        4,
        config.grid_tokens,
    )


def test_synthetic_workspace_state_matches_arc_workspace_shapes() -> None:
    config = CurriculumConfig()
    synthetic = ActiveTokenWorkspace(
        hidden_size=config.hidden_size,
        grid_tokens=config.grid_tokens,
        num_tokens=config.num_tokens,
        rank=config.rank,
    )
    arc = ActiveTokenWorkspace(
        hidden_size=256,
        grid_tokens=900,
        num_tokens=4,
        rank=32,
    )

    assert synthetic.state_dict().keys() == arc.state_dict().keys()
    assert {
        key: value.shape for key, value in synthetic.state_dict().items()
    } == {key: value.shape for key, value in arc.state_dict().items()}
