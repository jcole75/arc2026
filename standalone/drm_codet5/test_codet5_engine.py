"""CPU-only checks for the standalone CodeT5 engine helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from codet5_engine import _generate, _generate_batch, _inverse_transform, _legacy_prompt, _target_text, _transform, parse_grid
from codet5_engine import _train_model


def test_d4_color_views_round_trip() -> None:
    grid = [[0, 1, 2], [3, 4, 5]]
    color_map = [3, 7, 1, 9, 0, 2, 8, 6, 5, 4]
    views = []
    for op in range(8):
        view = _transform(grid, op, color_map)
        views.append(view)
        assert _inverse_transform(view, op, color_map) == grid
    assert len({repr(view) for view in views}) == 8


def test_legacy_prompt_and_target_are_stable() -> None:
    task = {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    prompt = _legacy_prompt(task)
    assert prompt == "solve: train input1 0 output1 1 1 1 1 1. test tinput1 2 toutput1 "
    assert _target_text([[1]]) == " 1 1 1 1 1."


def test_parser_accepts_legacy_header() -> None:
    assert parse_grid(" 5 2 2 01 01 10.") == [[0, 1], [1, 0]]
    assert parse_grid("2 2\n01\n10") is None
    assert parse_grid("01\n10") == [[0, 1], [1, 0]]


def test_cpu_tiny_training_loop_uses_last_partial_accumulation_window() -> None:
    class TinyTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, _text, **_kwargs):
            return {"input_ids": torch.tensor([[1, 2, 1]]), "attention_mask": torch.tensor([[1, 1, 1]])}

        def encode(self, _text, **_kwargs):
            return [1, 2, 1]

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(1))

        def forward(self, input_ids, attention_mask, labels):
            del input_ids, attention_mask
            return SimpleNamespace(logits=self.weight.expand(labels.shape[0], labels.shape[1], 8))

    report = _train_model(
        TinyModel(),
        TinyTokenizer(),
        TinyTokenizer(),
        [{"prompt": "p", "target": "t"}] * 3,
        {"grad_accum": 2, "epochs": 1, "bf16": False, "seed": 1},
        1e9,
        "cpu",
    )
    assert report["items"] == 3
    assert report["optimizer_steps"] == 2


def test_training_rejects_zero_retained_items() -> None:
    with pytest.raises(RuntimeError, match="retained zero prompt-only TTT items"):
        _train_model(torch.nn.Linear(1, 1), None, None, [], {}, 1e9, "cpu")


def test_training_rejects_nonfinite_loss() -> None:
    class TinyTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, _text, **_kwargs):
            return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}

        def encode(self, _text, **_kwargs):
            return [1, 2]

    class NaNModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(float("nan")))

        def forward(self, input_ids, attention_mask, labels):
            del input_ids, attention_mask
            return SimpleNamespace(logits=self.weight.expand(labels.shape[0], labels.shape[1], 4))

    with pytest.raises(FloatingPointError, match="Non-finite CodeT5 loss"):
        _train_model(
            NaNModel(),
            TinyTokenizer(),
            TinyTokenizer(),
            [{"prompt": "p", "target": "t"}],
            {"grad_accum": 1, "epochs": 1, "bf16": False},
            1e9,
            "cpu",
        )


def test_cpu_generation_reenables_kv_cache() -> None:
    class TinyTokenizer:
        def __call__(self, _text, **_kwargs):
            return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}

        def decode(self, _ids, **_kwargs):
            return " 1 1 1 1 1."

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(use_cache=False)

        def generate(self, **_kwargs):
            return SimpleNamespace(
                sequences=torch.tensor([[1, 2], [1, 2]]),
                sequences_scores=torch.tensor([0.0, -1.0]),
            )

    outputs = _generate(TinyModel(), TinyTokenizer(), "p", {"bf16": False, "beams": 2}, "cpu")
    assert len(outputs) == 2


def test_cpu_batched_generation_preserves_query_and_beam_order() -> None:
    class BatchTokenizer:
        def __call__(self, texts, **_kwargs):
            assert texts == ["query0", "query1"]
            return {
                "input_ids": torch.tensor([[1, 2], [3, 4]]),
                "attention_mask": torch.ones((2, 2), dtype=torch.long),
            }

        def decode(self, ids, **_kwargs):
            return f"q{int(ids[0])}"

    class BatchModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(use_cache=False)

        def generate(self, **kwargs):
            assert kwargs["input_ids"].shape == (2, 2)
            return SimpleNamespace(
                sequences=torch.tensor([[10, 1], [11, 1], [20, 1], [21, 1]]),
                sequences_scores=torch.tensor([0.0, -0.1, -2.0, -2.1]),
            )

    outputs = _generate_batch(BatchModel(), BatchTokenizer(), ["query0", "query1"], {"bf16": False, "beams": 2}, "cpu")
    assert [row[0] for row in outputs[0]] == ["q10", "q11"]
    assert [row[0] for row in outputs[1]] == ["q20", "q21"]
    assert [row[1] for row in outputs[0]] == pytest.approx([0.0, -0.1])
    assert [row[1] for row in outputs[1]] == pytest.approx([-2.0, -2.1])
