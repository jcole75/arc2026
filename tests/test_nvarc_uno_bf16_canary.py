from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.experimental.nvarc_uno_cpu_interface import (
    LORA_TARGETS,
    attach_projection_lora,
    build_proposal_layout,
    forward_layout,
    make_tiny_qwen3,
    save_runtime_lora_adapter,
    validate_runtime_lora_adapter,
)
from scripts.experimental.run_nvarc_uno_bf16_canary import (
    MASK_TOKEN_ID,
    NOISE_HIGH_EXCLUSIVE,
    NOISE_LOW,
    build_frozen_split,
    make_proposal_example,
)


class _FakeCompactTokenizer:
    """Deterministic stand-in for the pinned 16-token tokenizer."""

    def encode(self, _text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        if _text == "<|im_start|>assistant\n":
            return [14, 12, 10]
        if _text == "<|im_end|>":
            return [15]
        # Prompt + assistant message, with an output span after a long input
        # span.  The output deliberately contains all compact IDs so the test
        # also proves that 0/13/15 are not silently removed from targets.
        return [14, 11, 10] + list(range(16)) * 3 + [15, 10, 14, 12, 10] + list(range(16)) + [15, 10]


def _pair(value: int) -> dict[str, list[list[int]]]:
    return {
        "input": [[value, value], [value, value]],
        "output": [[(value + 1) % 10, (value + 1) % 10], [(value + 1) % 10, (value + 1) % 10]],
    }


def test_split_is_salted_task_disjoint_and_removes_eval_pair_overlap() -> None:
    shared = _pair(1)
    training = {
        "eval-id": {"train": [shared]},
        "task-a": {"train": [shared, _pair(2)]},
        "task-b": {"train": [_pair(3)]},
        "task-c": {"train": [_pair(4)]},
    }
    evaluation = {
        "eval-id": {
            "train": [shared],
            "test": [{"input": [[9]], "output": [[9]]}],
        }
    }
    split = build_frozen_split(
        training,
        evaluation,
        salt="unit-test-salt",
        train_task_count=2,
        validation_task_count=1,
    )
    assert split["excluded_evaluation_task_count"] == 1
    assert split["excluded_exact_pair_count"] == 1
    assert split["train_task_ids"] == build_frozen_split(
        training,
        evaluation,
        salt="unit-test-salt",
        train_task_count=2,
        validation_task_count=1,
    )["train_task_ids"]
    assert not set(split["train_task_ids"]) & set(split["validation_task_ids"])
    chosen_ids = split["train_task_ids"] + split["validation_task_ids"]
    assert all(task_id != "eval-id" for task_id in chosen_ids)
    kept = [
        pair
        for task_id in chosen_ids
        for pair in split["filtered_pairs"][task_id]
    ]
    assert shared not in kept


def test_proposal_example_has_deterministic_bounded_noise_and_all_vocab_targets() -> None:
    tokenizer = _FakeCompactTokenizer()
    pair = _pair(2)
    first = make_proposal_example(
        task_id="task-a",
        pair_index=0,
        pair=pair,
        tokenizer=tokenizer,
        seed=20260909,
        max_prefix_tokens=20,
        block_size=4,
    )
    second = make_proposal_example(
        task_id="task-a",
        pair_index=0,
        pair=pair,
        tokenizer=tokenizer,
        seed=20260909,
        max_prefix_tokens=20,
        block_size=4,
    )
    assert torch.equal(first["clean_ids"], second["clean_ids"])
    assert torch.equal(first["draft_ids"], second["draft_ids"])
    assert first["draft_ids"][0] == first["clean_ids"][first["context_length"]]
    assert int(first["noise_ids"].min()) >= NOISE_LOW
    assert int(first["noise_ids"].max()) < NOISE_HIGH_EXCLUSIVE
    assert MASK_TOKEN_ID == 13
    assert first["target_role"] == "assistant_output_grid"
    assert first["window_start_original"] > 0
    assert first["target_start_original"] >= first["assistant_output_start_original"]
    assert first["target_end_original_exclusive"] <= first["assistant_output_end_original_exclusive"]
    assert first["clean_ids"].numel() <= 20


def test_all_projection_lora_routes_bf16_and_exports_runtime_names(tmp_path: Path) -> None:
    model = make_tiny_qwen3(seed=23)
    wrappers = attach_projection_lora(
        model,
        rank=2,
        alpha=4,
        parameter_dtype=torch.bfloat16,
    )
    assert len(wrappers) == 2 * len(LORA_TARGETS)
    assert all(module.lora_A.dtype is torch.bfloat16 for module in wrappers)
    assert all(module.lora_B.dtype is torch.bfloat16 for module in wrappers)

    clean = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
    draft = torch.tensor([[3, 9, 10, 11]], dtype=torch.long)
    layout = build_proposal_layout(clean, draft, context_length=2)
    logits = forward_layout(model, layout, lora=wrappers)
    assert logits.dtype is torch.float32
    assert torch.isfinite(logits).all()

    adapter_dir = tmp_path / "adapter"
    info = save_runtime_lora_adapter(
        model,
        adapter_dir,
        base_model_name_or_path="/approved/model",
        rank=2,
        alpha=4,
    )
    validation = validate_runtime_lora_adapter(
        adapter_dir,
        expected_layer_count=2,
        expected_targets=LORA_TARGETS,
    )
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    assert info["tensor_count"] == 2 * len(LORA_TARGETS) * 2
    assert validation["runtime_loader_name_check"] is True
    assert validation["engine_load_test"] is False
    assert set(config["target_modules"]) == set(LORA_TARGETS)
    assert config["modules_to_save"] is None
