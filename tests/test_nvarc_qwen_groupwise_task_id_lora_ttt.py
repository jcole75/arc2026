from __future__ import annotations

from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from nvarc_qwen_groupwise_single_example_task_id_lora_ttt import (  # noqa: E402
    pair_view_for_update,
)
from nvarc_qwen_groupwise_task_id_lora_ttt import (  # noqa: E402
    GroupwisePromptEmbedding,
    consecutive_groups,
    derive_group_seed,
)
from nvarc_qwen_task_aug_embedding_lora_ttt import derive_task_seed  # noqa: E402


def test_consecutive_groups_preserve_explicit_order() -> None:
    task_ids = [f"task_{index}" for index in range(10)]

    assert consecutive_groups(task_ids, 5) == [task_ids[:5], task_ids[5:]]
    assert consecutive_groups(task_ids, 10) == [task_ids]


def test_single_task_group_seed_matches_task_local_evaluator() -> None:
    assert derive_group_seed(42, ["task_7"]) == derive_task_seed(42, "task_7")


def test_factorized_rows_are_zero_initialized_and_task_view_specific() -> None:
    prompt = GroupwisePromptEmbedding(
        tasks=2,
        views=3,
        virtual_tokens=1,
        token_dim=2,
        mode="factorized",
    )
    composite = torch.tensor([0, 1, 3, 5])

    assert torch.equal(prompt(torch.empty(4, 0), composite), torch.zeros(4, 1, 2))
    with torch.no_grad():
        prompt.task[1, 0] = torch.tensor([10.0, 20.0])
        prompt.augmentation[1, 2, 0] = torch.tensor([1.0, 2.0])
    output = prompt(torch.empty(4, 0), composite)

    assert torch.equal(output[0], torch.tensor([[0.0, 0.0]]))
    assert torch.equal(output[1], torch.tensor([[0.0, 0.0]]))
    assert torch.equal(output[2], torch.tensor([[10.0, 20.0]]))
    assert torch.equal(output[3], torch.tensor([[11.0, 22.0]]))


def test_shared_mode_freezes_only_augmentation_rows() -> None:
    prompt = GroupwisePromptEmbedding(
        tasks=2,
        views=4,
        virtual_tokens=1,
        token_dim=3,
        mode="shared",
    )

    assert prompt.task.requires_grad is True
    assert prompt.augmentation.requires_grad is False


def test_single_example_stream_matches_view_outer_pair_inner_contract() -> None:
    pairs = [{"pair": index} for index in range(4)]
    views = [{"id": index} for index in range(4)]

    first_cycle = [pair_view_for_update(step, pairs, views) for step in range(16)]
    assert [row[2] for row in first_cycle] == [0, 1, 2, 3] * 4
    assert [row[1]["id"] for row in first_cycle] == [
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        3,
        3,
        3,
        3,
    ]
    assert pair_view_for_update(16, pairs, views) == first_cycle[0]
