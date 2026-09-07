from __future__ import annotations

from typing import ClassVar

import torch

from src.modules import architects_llada_runner as runner


class _CharacterTokenizer:
    token_ids: ClassVar[dict[str, int]] = {"A": 1, "B": 2, "C": 3, ".": 5}

    def __call__(self, prompt: str, **_: object) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.tensor([[self.token_ids[char] for char in prompt]], dtype=torch.long)}


def _loaded(*, model: object | None = None) -> runner._LoadedLLaDA:
    return runner._LoadedLLaDA(
        model=model,
        tokenizer=_CharacterTokenizer(),
        device=torch.device("cpu"),
        mask_token_id=78,
        dot_token_id=5,
        digit_token_to_value={10: 0, 11: 1},
    )


def test_encode_prompts_preserves_original_positions_and_right_pads() -> None:
    batch = runner._encode_prompts(_loaded(), ["A.BC", "AB"])

    assert batch["input_ids"].tolist() == [[1, 2, 3], [1, 2, 5]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batch["position_ids"].tolist() == [[0, 2, 3], [0, 1, 0]]
    assert batch["sequence_lengths"] == [3, 2]


class _FakeModel:
    def generate(self, *, input_ids: torch.Tensor, **_: object) -> torch.Tensor:
        output = input_ids.clone()
        output[0, 0] = 10
        output[0, 1] = 11
        output[1, 0] = 10
        return output


def test_generate_many_decodes_each_padded_batch_row(monkeypatch) -> None:
    def fake_encode_prompts(_: runner._LoadedLLaDA, __: list[str]) -> dict[str, object]:
        return {
            "input_ids": torch.tensor([[78, 78], [78, 5]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1], [1, 0]], dtype=torch.long),
            "position_ids": torch.tensor([[0, 1], [0, 0]], dtype=torch.long),
            "sequence_lengths": [2, 1],
        }

    monkeypatch.setattr(runner, "_encode_prompts", fake_encode_prompts)
    task = {"train": [], "test": [{"input": [[0]]}]}
    requests = [
        runner._GenerationRequest("task_a_0", task, (1, 2), []),
        runner._GenerationRequest("task_b_0", task, (1, 1), []),
    ]

    grids, metrics = runner._generate_many(_loaded(model=_FakeModel()), requests, recursions=8)

    assert grids == [[[0, 1]], [[0]]]
    assert metrics["batch_size"] == 2
    assert metrics["recursive_forwards"] == 16
    assert metrics["mask_tokens"] == [2, 1]
