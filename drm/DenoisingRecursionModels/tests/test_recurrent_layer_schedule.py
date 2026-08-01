from __future__ import annotations

import copy
import types

import pytest
import torch
from torch import nn

from models.recursive_reasoning.rm import RecurrentBlock
from pretrain import _upgrade_dense_checkpoint_depth


class _NonlinearLayer(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.projection = nn.Linear(width, width)

    def forward(self, *, hidden_states: torch.Tensor, **_kwargs) -> torch.Tensor:
        return torch.tanh(self.projection(hidden_states))


class _RecordingLayer(nn.Module):
    def __init__(self, index: int, calls: list[int]) -> None:
        super().__init__()
        self.index = index
        self.calls = calls

    def forward(self, *, hidden_states: torch.Tensor, **_kwargs) -> torch.Tensor:
        self.calls.append(self.index)
        return hidden_states + float(self.index + 1)


class _DenseDepthModel(nn.Module):
    def __init__(
        self,
        layers: int,
        width: int = 5,
        schedule: str | None = None,
    ) -> None:
        super().__init__()
        self.core = nn.Module()
        self.core.config = types.SimpleNamespace(
            recurrent_layer_schedule=schedule
            or ("alternating_pairs" if layers == 4 else "all")
        )
        self.core.recurrent_block = nn.Module()
        self.core.recurrent_block.layers = nn.ModuleList(
            [nn.Linear(width, width) for _ in range(layers)]
        )


def test_alternating_pairs_exactly_matches_cloned_two_layer_calls() -> None:
    torch.manual_seed(7)
    source_layers = [_NonlinearLayer(6), _NonlinearLayer(6)]
    source = RecurrentBlock(
        layers=source_layers,
        hidden_size=6,
    )
    scheduled = RecurrentBlock(
        layers=[
            copy.deepcopy(source_layers[0]),
            copy.deepcopy(source_layers[1]),
            copy.deepcopy(source_layers[0]),
            copy.deepcopy(source_layers[1]),
        ],
        hidden_size=6,
        layer_schedule="alternating_pairs",
    )
    source_hidden = torch.randn(3, 9, 6)
    scheduled_hidden = source_hidden.clone()
    injections = [torch.randn_like(source_hidden) for _ in range(5)]

    for step in range(4):
        source_hidden = source(
            source_hidden,
            injections[step],
            recurrent_step=step,
        )
        scheduled_hidden = scheduled(
            scheduled_hidden,
            injections[step],
            recurrent_step=step,
        )
        torch.testing.assert_close(
            scheduled_hidden,
            source_hidden,
            rtol=0,
            atol=0,
        )

    source_hidden = source(
        source_hidden,
        injections[-1],
        recurrent_step=4,
        write_mode=True,
    )
    scheduled_hidden = scheduled(
        scheduled_hidden,
        injections[-1],
        recurrent_step=4,
        write_mode=True,
    )
    torch.testing.assert_close(
        scheduled_hidden,
        source_hidden,
        rtol=0,
        atol=0,
    )


def test_single_microcycle_is_bitwise_historical_behavior() -> None:
    torch.manual_seed(9)
    layers = [_NonlinearLayer(6), _NonlinearLayer(6)]
    historical = RecurrentBlock(
        layers=copy.deepcopy(layers),
        hidden_size=6,
    )
    explicit = RecurrentBlock(
        layers=copy.deepcopy(layers),
        hidden_size=6,
        layer_microcycles=1,
        layer_microcycle_scope="last",
    )
    hidden = torch.randn(2, 7, 6)
    injection = torch.randn_like(hidden)

    torch.testing.assert_close(
        explicit(hidden, injection),
        historical(hidden, injection),
        rtol=0,
        atol=0,
    )
    assert explicit.state_dict().keys() == historical.state_dict().keys()


@pytest.mark.parametrize(
    ("scope", "expected"),
    (
        ("all", [0, 0, 1, 1]),
        ("last", [0, 1, 1]),
    ),
)
def test_per_layer_microcycles_execute_consecutively(
    scope: str,
    expected: list[int],
) -> None:
    calls: list[int] = []
    block = RecurrentBlock(
        layers=[
            _RecordingLayer(0, calls),
            _RecordingLayer(1, calls),
        ],
        hidden_size=3,
        layer_microcycles=2,
        layer_microcycle_scope=scope,
    )

    block(torch.zeros(1, 2, 3), torch.zeros(1, 2, 3))

    assert calls == expected


def test_phase_pairs_apply_microcycles_within_the_selected_pair() -> None:
    calls: list[int] = []
    block = RecurrentBlock(
        layers=[_RecordingLayer(index, calls) for index in range(4)],
        hidden_size=3,
        layer_schedule="alternating_pairs",
        layer_microcycles=2,
    )
    hidden = torch.zeros(1, 2, 3)
    injection = torch.zeros_like(hidden)

    block(hidden, injection, recurrent_step=0)
    block(hidden, injection, recurrent_step=1)
    block(hidden, injection, recurrent_step=4, write_mode=True)

    assert calls == [
        0,
        0,
        1,
        1,
        2,
        2,
        3,
        3,
        0,
        0,
        1,
        1,
    ]


def test_cyclic_single_executes_one_physical_layer_per_recurrent_call() -> None:
    calls: list[int] = []
    block = RecurrentBlock(
        layers=[_RecordingLayer(index, calls) for index in range(4)],
        hidden_size=3,
        layer_schedule="cyclic_single",
    )
    hidden = torch.zeros(1, 2, 3)
    injection = torch.zeros_like(hidden)

    for step in range(9):
        block(hidden, injection, recurrent_step=step)
    block(hidden, injection, recurrent_step=9, write_mode=True)

    assert calls == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]


def _record_schedule(
    schedule: str,
    *,
    layers: int,
    think_steps: int,
) -> list[int]:
    calls: list[int] = []
    block = RecurrentBlock(
        layers=[_RecordingLayer(index, calls) for index in range(layers)],
        hidden_size=3,
        layer_schedule=schedule,
    )
    hidden = torch.zeros(1, 2, 3)
    injection = torch.zeros_like(hidden)
    for step in range(think_steps):
        hidden = block(
            hidden,
            injection,
            recurrent_step=step,
        )
    block(
        hidden,
        injection,
        recurrent_step=think_steps,
        write_mode=True,
    )
    return calls


def test_reversive_pairs_alternates_composition_and_writes_forward() -> None:
    assert _record_schedule(
        "reversive_pairs",
        layers=2,
        think_steps=4,
    ) == [0, 1, 1, 0, 0, 1, 1, 0, 0, 1]


def test_forward_reverse_pair_keeps_each_reverse_inside_one_think_update() -> None:
    calls: list[int] = []
    block = RecurrentBlock(
        layers=[_RecordingLayer(index, calls) for index in range(2)],
        hidden_size=3,
        layer_schedule="forward_reverse_pair",
    )
    hidden = torch.zeros(1, 2, 3)
    injection = torch.zeros_like(hidden)

    block(hidden, injection, recurrent_step=0)
    assert calls == [0, 1, 1, 0]
    block(hidden, injection, recurrent_step=1)
    assert calls == [0, 1, 1, 0, 0, 1, 1, 0]
    block(hidden, injection, recurrent_step=2, write_mode=True)
    assert calls == [0, 1, 1, 0, 0, 1, 1, 0, 0, 1]


def test_forward_reverse_pair_is_thirty_calls_over_three_h_cycles() -> None:
    calls: list[int] = []
    block = RecurrentBlock(
        layers=[_RecordingLayer(index, calls) for index in range(2)],
        hidden_size=3,
        layer_schedule="forward_reverse_pair",
    )
    hidden = torch.zeros(1, 2, 3)
    injection = torch.zeros_like(hidden)

    for _outer_step in range(3):
        for recurrent_step in range(2):
            block(hidden, injection, recurrent_step=recurrent_step)
        block(hidden, injection, recurrent_step=2, write_mode=True)

    assert len(calls) == 30


def test_reversive_schedule_can_use_forward_only_at_inference() -> None:
    calls: list[int] = []
    block = RecurrentBlock(
        layers=[_RecordingLayer(index, calls) for index in range(2)],
        hidden_size=3,
        layer_schedule="reversive_pairs",
        inference_schedule="forward_only",
    )
    hidden = torch.zeros(1, 2, 3)
    injection = torch.zeros_like(hidden)

    block.train()
    for step in range(4):
        block(hidden, injection, recurrent_step=step)
    block(hidden, injection, recurrent_step=4, write_mode=True)
    assert calls == [0, 1, 1, 0, 0, 1, 1, 0, 0, 1]

    calls.clear()
    block.eval()
    for step in range(4):
        block(hidden, injection, recurrent_step=step)
    block(hidden, injection, recurrent_step=4, write_mode=True)
    assert calls == [0, 1] * 5


def test_staggered_single_pair_has_ten_applications_per_cycle() -> None:
    assert _record_schedule(
        "staggered_single_pair",
        layers=2,
        think_steps=6,
    ) == [0, 0, 1, 1, 0, 0, 1, 1, 0, 1]


def test_permutative_pairs_walks_overlapping_three_layer_edges() -> None:
    assert _record_schedule(
        "permutative_pairs",
        layers=3,
        think_steps=4,
    ) == [0, 1, 1, 2, 0, 2, 1, 2, 0, 1]


@pytest.mark.parametrize(
    ("schedule", "layers", "message"),
    (
        ("reversive_pairs", 3, "exactly two"),
        ("staggered_single_pair", 3, "exactly two"),
        ("forward_reverse_pair", 3, "exactly two"),
        ("permutative_pairs", 2, "exactly three"),
    ),
)
def test_explicit_schedule_depth_validation(
    schedule: str,
    layers: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        RecurrentBlock(
            layers=[_NonlinearLayer(3) for _ in range(layers)],
            hidden_size=3,
            layer_schedule=schedule,
        )


def test_forward_only_inference_requires_a_reverse_pair_schedule() -> None:
    with pytest.raises(ValueError, match="reverse schedules"):
        RecurrentBlock(
            layers=[_NonlinearLayer(3), _NonlinearLayer(3)],
            hidden_size=3,
            inference_schedule="forward_only",
        )


@pytest.mark.parametrize(
    ("microcycles", "scope", "message"),
    (
        (0, "all", "positive"),
        (1, "middle", "'all' or 'last'"),
    ),
)
def test_per_layer_microcycle_validation(
    microcycles: int,
    scope: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        RecurrentBlock(
            layers=[_NonlinearLayer(3), _NonlinearLayer(3)],
            hidden_size=3,
            layer_microcycles=microcycles,
            layer_microcycle_scope=scope,
        )


def test_dense_depth_upgrade_clones_layer_pair_cyclically() -> None:
    torch.manual_seed(11)
    source = _DenseDepthModel(2)
    target = _DenseDepthModel(4)

    upgraded = _upgrade_dense_checkpoint_depth(
        source.state_dict(),
        target,
    )

    for suffix in ("weight", "bias"):
        torch.testing.assert_close(
            upgraded[f"core.recurrent_block.layers.2.{suffix}"],
            upgraded[f"core.recurrent_block.layers.0.{suffix}"],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            upgraded[f"core.recurrent_block.layers.3.{suffix}"],
            upgraded[f"core.recurrent_block.layers.1.{suffix}"],
            rtol=0,
            atol=0,
        )
    target.load_state_dict(upgraded, strict=True)


def test_cyclic_single_depth_upgrade_clones_layer_pair_cyclically() -> None:
    torch.manual_seed(12)
    source = _DenseDepthModel(2)
    target = _DenseDepthModel(4, schedule="cyclic_single")

    upgraded = _upgrade_dense_checkpoint_depth(
        source.state_dict(),
        target,
    )

    for suffix in ("weight", "bias"):
        torch.testing.assert_close(
            upgraded[f"core.recurrent_block.layers.2.{suffix}"],
            upgraded[f"core.recurrent_block.layers.0.{suffix}"],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            upgraded[f"core.recurrent_block.layers.3.{suffix}"],
            upgraded[f"core.recurrent_block.layers.1.{suffix}"],
            rtol=0,
            atol=0,
        )
    target.load_state_dict(upgraded, strict=True)


def test_permutative_depth_upgrade_clones_layer_zero_into_layer_two() -> None:
    torch.manual_seed(13)
    source = _DenseDepthModel(2)
    target = _DenseDepthModel(3, schedule="permutative_pairs")

    upgraded = _upgrade_dense_checkpoint_depth(
        source.state_dict(),
        target,
    )

    for suffix in ("weight", "bias"):
        torch.testing.assert_close(
            upgraded[f"core.recurrent_block.layers.2.{suffix}"],
            upgraded[f"core.recurrent_block.layers.0.{suffix}"],
            rtol=0,
            atol=0,
        )
    target.load_state_dict(upgraded, strict=True)


def test_dense_depth_upgrade_rejects_partial_source_layer() -> None:
    source = _DenseDepthModel(2).state_dict()
    del source["core.recurrent_block.layers.1.bias"]

    with pytest.raises(ValueError, match="has no source tensor"):
        _upgrade_dense_checkpoint_depth(source, _DenseDepthModel(4))
