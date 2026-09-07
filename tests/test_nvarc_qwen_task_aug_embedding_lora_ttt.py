from pathlib import Path
import sys

import pytest
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import nvarc_qwen_task_aug_embedding_lora_ttt as runner  # noqa: E402


def test_matched_training_stream_is_batch_partition_invariant() -> None:
    pairs = [{"name": "a"}, {"name": "b"}]
    views = [{"id": 0}, {"id": 1}]
    flat = runner.matched_training_stream(pairs, views, 10)

    assert [(pair["name"], view["id"]) for pair, view in flat] == [
        ("a", 0),
        ("b", 0),
        ("a", 1),
        ("b", 1),
        ("a", 0),
        ("b", 0),
        ("a", 1),
        ("b", 1),
        ("a", 0),
        ("b", 0),
    ]
    assert [item for batch in [flat[i : i + 4] for i in range(0, 10, 4)] for item in batch] == flat


def test_additive_id_targets_first_attended_tokens_with_left_padding() -> None:
    class FakeModel:
        def __init__(self) -> None:
            self.embedding = nn.Embedding(16, 3)
            with torch.no_grad():
                self.embedding.weight.zero_()

        def get_input_embeddings(self) -> nn.Embedding:
            return self.embedding

    class FakePrompt(nn.Module):
        def forward(self, indices: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
            del indices, task_ids
            return torch.ones((2, 2, 3))

    input_ids = torch.tensor([[0, 0, 3, 4], [0, 5, 6, 7]])
    attention_mask = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
    result = runner.prepend_prompt(
        FakeModel(),
        FakePrompt(),
        input_ids,
        attention_mask,
        torch.tensor([0, 1]),
        injection="additive",
    )

    embedded = result["inputs_embeds"]
    assert torch.equal(embedded[0, :2], torch.zeros((2, 3)))
    assert torch.equal(embedded[0, 2:], torch.ones((2, 3)))
    assert torch.equal(embedded[1, 0], torch.zeros(3))
    assert torch.equal(embedded[1, 1:3], torch.ones((2, 3)))
    assert torch.equal(embedded[1, 3], torch.zeros(3))


def test_low_rank_prompt_reuses_projection_but_starts_as_exact_zero() -> None:
    projection = torch.randn(8, 3)
    prompt = runner.FactorizedPromptEmbedding(
        views=4,
        virtual_tokens=2,
        token_dim=4,
        initial=torch.zeros(4),
        mode="factorized",
        projection_weight=projection,
    )

    output = prompt(torch.empty((2, 0), dtype=torch.long), torch.tensor([0, 3]))

    assert torch.equal(output, torch.zeros_like(output))
    assert prompt.projection is not None
    assert not prompt.projection.weight.requires_grad
    assert torch.equal(prompt.projection.weight, projection)


def test_shared_task_id_uses_one_trainable_row_and_no_view_residual() -> None:
    prompt = runner.FactorizedPromptEmbedding(
        views=4,
        virtual_tokens=2,
        token_dim=3,
        initial=torch.zeros(3),
        mode="shared",
    )
    with torch.no_grad():
        prompt.embedding.weight.fill_(0.25)

    output = prompt(torch.empty((4, 0), dtype=torch.long), torch.tensor([0, 1, 2, 3]))

    assert prompt.embedding.weight.requires_grad
    assert not prompt.augmentation.requires_grad
    assert torch.equal(prompt.augmentation, torch.zeros_like(prompt.augmentation))
    assert all(torch.equal(output[0], output[index]) for index in range(1, 4))
    assert torch.equal(output[0], torch.full((2, 3), 0.25))


def test_score_submission_receipt_inputs_can_be_hashed_after_prediction(tmp_path: Path) -> None:
    solutions = tmp_path / "solutions.json"
    solutions.write_text('{"task_0": [[[1]]]}\n', encoding="utf-8")
    submission = {"task_0": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}

    score = runner.score_submission(solutions, submission, ["task_0"])

    assert score["task_hits"] == 1
    assert runner.sha256(solutions) == "11aad381e15800956bd72f62c7a07f573c374b6f9eee84ebcee66ee5ba9a20f8"


def test_prompt_update_horizon_is_independent_of_lora_horizon() -> None:
    assert [runner.prompt_update_active(step, 2) for step in range(5)] == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert all(runner.prompt_update_active(step, None) for step in range(5))


def test_zero_step_contract_consumes_no_support_examples() -> None:
    assert runner.support_usage_contract(0, None) == (
        "no support examples consumed; decode the visible input board only"
    )
    assert "fresh task ID" in runner.support_usage_contract(64, None)
    assert runner.loss_endpoints([]) == (None, None)
    assert runner.loss_endpoints([1.5, 0.25]) == (1.5, 0.25)


def test_task_seed_is_stable_and_independent_of_panel_order() -> None:
    first = runner.derive_task_seed(42, "task_31")
    assert first == runner.derive_task_seed(42, "task_31")
    assert first != runner.derive_task_seed(42, "task_32")
    assert first != runner.derive_task_seed(43, "task_31")
    assert 0 <= first < 2**32


def test_adaptation_cache_path_is_stable_and_traversal_safe(tmp_path: Path) -> None:
    first = runner.adaptation_cache_path(tmp_path, "../private/task")
    second = runner.adaptation_cache_path(tmp_path, "../private/task")

    assert first == second
    assert first.parent == tmp_path
    assert first.suffix == ".pt"
    assert "private" not in first.name


def test_copy_named_parameters_requires_exact_names_and_shapes() -> None:
    parameter = nn.Parameter(torch.zeros(2, 3))
    runner.copy_named_parameters([("adapter", parameter)], {"adapter": torch.ones(2, 3)})
    assert torch.equal(parameter, torch.ones(2, 3))

    with pytest.raises(ValueError, match="names"):
        runner.copy_named_parameters([("adapter", parameter)], {"wrong": torch.ones(2, 3)})


def test_canonical_generation_tokens_strips_only_batch_padding() -> None:
    assert runner.canonical_generation_tokens([3, 4, 2, 0, 0], 2, 0) == [3, 4, 2]
    assert runner.canonical_generation_tokens([3, 4, 0, 0], 2, 0) == [3, 4]
    assert runner.canonical_generation_tokens([3, 0, 4], 2, 0) == [3, 0, 4]
