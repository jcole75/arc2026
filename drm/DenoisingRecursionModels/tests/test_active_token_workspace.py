from __future__ import annotations

import pytest
import torch

from models.active_token_workspace import ActiveTokenWorkspace
from models.routed_loop_controller import (
    RoutedLoopController,
    RoutedLoopControllerContext,
)


HIDDEN = 16
GRID_TOKENS = 9
PREFIX_TOKENS = 2
ACTIVE_TOKENS = 4


def _workspace() -> ActiveTokenWorkspace:
    torch.manual_seed(7)
    return ActiveTokenWorkspace(
        hidden_size=HIDDEN,
        grid_tokens=GRID_TOKENS,
        num_tokens=ACTIVE_TOKENS,
        rank=8,
    )


def _inputs(batch_size: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(19)
    cells = torch.randn(
        batch_size,
        GRID_TOKENS,
        HIDDEN,
        generator=generator,
    )
    task = torch.randn(batch_size, HIDDEN, generator=generator)
    return cells, task


def test_workspace_is_zero_start_but_exercises_all_opcodes() -> None:
    workspace = _workspace()
    workspace.train()
    cells, task = _inputs()
    tokens = workspace.initialize(cells, task)

    next_tokens, residual, diagnostics = workspace.step(
        cells,
        tokens,
        task,
        microstep=0,
    )

    assert next_tokens.shape == tokens.shape
    assert torch.count_nonzero(next_tokens - tokens) > 0
    assert torch.equal(residual, torch.zeros_like(residual))
    torch.testing.assert_close(
        diagnostics["opcode_load"],
        torch.full((4,), 0.25),
    )
    assert diagnostics["write_rate"].item() == pytest.approx(0.25)
    assert diagnostics["halt_rate"].item() == pytest.approx(0.25)
    torch.testing.assert_close(
        diagnostics["opcode_probabilities"].sum(dim=-1),
        torch.ones(cells.shape[0], ACTIVE_TOKENS),
    )


def test_zero_start_write_projection_receives_task_gradient() -> None:
    workspace = _workspace()
    workspace.train()
    cells, task = _inputs()
    tokens = workspace.initialize(cells, task)

    _, residual, _ = workspace.step(
        cells,
        tokens,
        task,
        microstep=0,
    )
    residual.sum().backward()

    gradient = workspace.write_out.weight.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient) > 0


def test_inactive_examples_do_not_update_or_write() -> None:
    workspace = _workspace()
    workspace.eval()
    cells, task = _inputs(batch_size=2)
    tokens = workspace.initialize(cells, task)
    with torch.no_grad():
        workspace.write_out.weight.fill_(0.02)

    next_tokens, residual, _ = workspace.step(
        cells,
        tokens,
        task,
        microstep=0,
        active=torch.tensor((1.0, 0.0)),
    )

    assert torch.count_nonzero(next_tokens[0] - tokens[0]) > 0
    assert torch.equal(next_tokens[1], tokens[1])
    assert torch.count_nonzero(residual[0]) > 0
    assert torch.equal(residual[1], torch.zeros_like(residual[1]))


@pytest.mark.parametrize("opcode", range(4))
def test_forced_opcode_supports_counterfactual_oracles(opcode: int) -> None:
    workspace = _workspace()
    workspace.eval()
    cells, task = _inputs(batch_size=2)
    tokens = workspace.initialize(cells, task)

    _, _, diagnostics = workspace.step(
        cells,
        tokens,
        task,
        microstep=0,
        forced_opcode=opcode,
    )

    assert torch.all(diagnostics["opcode_indices"] == opcode)
    expected_load = torch.zeros(4)
    expected_load[opcode] = 1
    torch.testing.assert_close(diagnostics["opcode_load"], expected_load)


def test_conservative_oracle_writes_exactly_one_token() -> None:
    workspace = _workspace()
    workspace.eval()
    cells, task = _inputs(batch_size=2)
    tokens = workspace.initialize(cells, task)
    with torch.no_grad():
        workspace.write_out.weight.fill_(0.02)

    _, residual, diagnostics = workspace.step(
        cells,
        tokens,
        task,
        microstep=0,
        forced_opcode=workspace.HALT_OPCODE,
        forced_write_token=2,
    )

    expected = torch.full((2, ACTIVE_TOKENS), workspace.HALT_OPCODE)
    expected[:, 2] = workspace.WRITE_OPCODE
    assert torch.equal(diagnostics["opcode_indices"], expected)
    assert diagnostics["write_rate"].item() == pytest.approx(0.25)
    assert diagnostics["oracle_write_rate"].item() == pytest.approx(0.25)
    assert torch.count_nonzero(residual) > 0


def test_conservative_oracle_rejects_invalid_token() -> None:
    workspace = _workspace()
    workspace.eval()
    cells, task = _inputs(batch_size=1)
    tokens = workspace.initialize(cells, task)

    with pytest.raises(ValueError, match="write token"):
        workspace.step(
            cells,
            tokens,
            task,
            microstep=0,
            forced_write_token=ACTIVE_TOKENS,
        )


def test_teacher_opcodes_support_synthetic_curriculum() -> None:
    workspace = _workspace()
    workspace.train()
    cells, task = _inputs(batch_size=2)
    tokens = workspace.initialize(cells, task)
    teacher = torch.tensor(
        [
            [workspace.READ_OPCODE, 3, 3, 3],
            [workspace.WRITE_OPCODE, 3, 3, 3],
        ]
    )

    _, _, diagnostics = workspace.step(
        cells,
        tokens,
        task,
        microstep=0,
        teacher_opcode_indices=teacher,
    )

    assert torch.equal(diagnostics["opcode_indices"], teacher)
    assert diagnostics["opcode_logits"].shape == (2, ACTIVE_TOKENS, 4)
    assert diagnostics["pointer_probabilities"].shape == (
        2,
        ACTIVE_TOKENS,
        GRID_TOKENS,
    )
    torch.testing.assert_close(
        diagnostics["pointer_probabilities"].sum(dim=-1),
        torch.ones(2, ACTIVE_TOKENS),
    )


def test_teacher_opcodes_reject_forced_combination() -> None:
    workspace = _workspace()
    cells, task = _inputs(batch_size=1)
    tokens = workspace.initialize(cells, task)
    teacher = torch.zeros((1, ACTIVE_TOKENS), dtype=torch.long)

    with pytest.raises(ValueError, match="cannot be combined"):
        workspace.step(
            cells,
            tokens,
            task,
            microstep=0,
            forced_opcode=workspace.HALT_OPCODE,
            teacher_opcode_indices=teacher,
        )


def test_controller_active_tokens_preserve_checkpoint_and_prefix() -> None:
    controller = RoutedLoopController(
        hidden_size=HIDDEN,
        grid_tokens=GRID_TOKENS,
        prefix_tokens=PREFIX_TOKENS,
        mode="option_critic",
        num_options=4,
        rank=8,
        microsteps=2,
        option_dwell=2,
        active_tokens=ACTIVE_TOKENS,
        active_token_rank=8,
    )
    controller.train()
    cells, task = _inputs()
    prefix = torch.randn(cells.shape[0], PREFIX_TOKENS, HIDDEN)
    hidden = torch.cat((prefix, cells), dim=1)
    context = RoutedLoopControllerContext(
        task_vector=task,
        outer_timestep=torch.linspace(0.2, 0.8, cells.shape[0]),
        mask_fraction=torch.linspace(0.9, 0.3, cells.shape[0]),
        inner_step=1,
        inner_steps=3,
        mode=0,
        route_call=0,
        total_route_calls=6,
    )

    output, diagnostics = controller(hidden, context=context)

    assert torch.equal(output, hidden)
    assert torch.equal(output[:, :PREFIX_TOKENS], prefix)
    assert diagnostics["active_token_opcode_load"].shape == (4,)
    torch.testing.assert_close(
        diagnostics["active_token_opcode_load"].sum(),
        torch.tensor(1.0),
    )
    assert diagnostics["active_token_pointer_entropy"].item() > 0
    assert diagnostics["active_token_residual_rms"].item() == 0
    output[:, PREFIX_TOKENS:].sum().backward()
    gradient = controller.active_token_workspace.write_out.weight.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient) > 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        ({"num_tokens": 0}, "num_tokens"),
        ({"rank": 0}, "rank"),
        ({"temperature": 0.0}, "temperature"),
    ),
)
def test_workspace_rejects_invalid_settings(
    kwargs: dict[str, int | float],
    message: str,
) -> None:
    settings: dict[str, int | float] = {
        "hidden_size": HIDDEN,
        "grid_tokens": GRID_TOKENS,
        "num_tokens": ACTIVE_TOKENS,
        "rank": 8,
        "temperature": 1.0,
    }
    settings.update(kwargs)
    with pytest.raises(ValueError, match=message):
        ActiveTokenWorkspace(**settings)  # type: ignore[arg-type]
