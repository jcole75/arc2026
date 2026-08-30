from __future__ import annotations

from scripts.eval_qwen35_arc_chat_lora import (
    build_nvarc_chat_prompt,
    dense_accuracy,
    parse_generated_grid,
)


def test_nvarc_prompt_and_parser_round_trip() -> None:
    task = {
        "train": [{"input": [[1, 2]], "output": [[3, 4]]}],
        "test": [{"input": [[5, 6]]}],
    }
    prompt = build_nvarc_chat_prompt(task, 0)
    assert prompt.endswith("<|im_start|>assistant\n")
    assert "<|im_start|>user\n12<|im_end|>" in prompt
    assert parse_generated_grid("34\n56<|im_end|>ignored") == [[3, 4], [5, 6]]


def test_dense_accuracy_penalizes_wrong_geometry() -> None:
    assert dense_accuracy([[1, 0]], [[1, 0], [0, 0]]) == 0.5
