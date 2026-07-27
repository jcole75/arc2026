from pathlib import Path

import pytest
import torch
from torch import nn

from scripts.train_codet5_postttt_rl import (
    Candidate,
    SupportRecord,
    _inverse_transform_grid,
    _transform_grid,
    build_support_records,
    cell_level_advantages,
    candidate_features,
    enforce_rollout_preflight,
    generalization_bundle_rewards,
    generated_policy_token_ids,
    mc_dropout_rollout_mode,
    normalized_masked_sum,
    rollout_preflight_metrics,
    score_grid,
    split_records,
    token_cell_indices,
)


class _PieceTokenizer:
    all_special_ids = [0]

    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, token_ids, **_kwargs):
        return "".join(self.pieces[token_id] for token_id in token_ids)


def test_reward_requires_correct_dimensions_and_exact_dominates():
    target = [[1, 2], [3, 4]]
    assert score_grid(None, target) == (False, False, 0.0, -0.25)
    assert score_grid([[1, 2]], target) == (False, False, 0.0, 0.0)
    partial = score_grid([[1, 2], [3, 0]], target)
    exact = score_grid(target, target)
    assert partial[:3] == (False, True, 0.75)
    assert exact[:3] == (True, True, 1.0)
    assert exact[3] > partial[3]


def test_support_records_never_use_evaluation_solutions(tmp_path: Path):
    challenge = {
        "task": {
            "train": [
                {"input": [[1]], "output": [[2]]},
                {"input": [[3]], "output": [[4]]},
            ],
            "test": [{"input": [[9]]}],
        }
    }
    path = tmp_path / "challenges.json"
    path.write_text(__import__("json").dumps(challenge))
    records = build_support_records(path, transforms_per_holdout=2, seed=7)
    assert len(records) == 4
    assert all("9" not in record.target_text for record in records)
    assert {record.heldout_index for record in records} == {0, 1}
    train, validation = split_records(records, validation_modulus=2)
    assert train and validation


def test_candidate_features_include_group_consensus():
    candidates = [
        Candidate("a", [1], [[1]], True, True, 1.0, 3.0, -0.1, -0.2),
        Candidate("b", [2], [[1]], True, True, 1.0, 3.0, -0.3, -0.4),
        Candidate("c", [3], [[2]], False, True, 0.0, 0.5, -0.5, -0.6),
    ]
    features = candidate_features(candidates)
    assert features.shape == (3, 7)
    assert features[0, -1].item() == features[1, -1].item()
    assert features[0, -1].item() > features[2, -1].item()


def test_token_cell_indices_map_merged_row_tokens_to_each_emitted_cell():
    tokenizer = _PieceTokenizer(
        {0: "", 1: " 5", 2: " 2", 3: " 2", 4: " 1234", 5: " 12", 6: " 34", 7: "."}
    )
    candidate = Candidate(
        " 5 2 2 1234 12 34.",
        [1, 2, 3, 4, 5, 6, 7, 0],
        [[1, 2], [3, 4]],
        True,
        True,
        1.0,
        3.0,
        -0.1,
        -0.2,
    )
    mapping = token_cell_indices(tokenizer, candidate, [[1, 2], [3, 4]])
    assert mapping[:4] == [[], [], [], []]
    assert mapping[4] == [0, 1]
    assert mapping[5] == [2, 3]
    assert mapping[6:] == [[], []]


def test_cell_level_advantages_are_local_when_global_rewards_match():
    tokenizer = _PieceTokenizer(
        {
            0: "",
            1: " 5",
            2: " 2",
            3: " 2",
            4: " 120",
            5: " 12",
            6: " 00",
            7: ".",
            8: " 034",
            9: " 00",
            10: " 34",
        }
    )
    first = Candidate(
        " 5 2 2 120 12 00.", [1, 2, 3, 4, 5, 6, 7, 0],
        [[1, 2], [0, 0]], False, True, 0.5, 0.75, -0.1, -0.2,
    )
    second = Candidate(
        " 5 2 2 034 00 34.", [1, 2, 3, 8, 9, 10, 7, 0],
        [[0, 0], [3, 4]], False, True, 0.5, 0.75, -0.1, -0.2,
    )
    advantages, metrics = cell_level_advantages(
        [first, second], [[1, 2], [3, 4]], tokenizer,
        global_coef=1.0, cell_coef=1.0,
    )
    assert advantages[0][:4].tolist() == [0.0] * 4
    assert advantages[0][4:6].tolist() == [1.0, -1.0]
    assert advantages[1][4:6].tolist() == [-1.0, 1.0]
    assert metrics["mapped_cells"] == 8.0


def test_inverse_transform_recovers_rectangular_grid_for_every_d4_view():
    grid = [[0, 1, 2], [3, 4, 5]]
    for transform_index in range(8):
        transformed = _transform_grid(grid, transform_index, color_seed=123)
        assert (
            _inverse_transform_grid(
                transformed, transform_index, color_seed=123
            )
            == grid
        )


def test_generalization_reward_prefers_canonical_cross_view_consistency():
    canonical = [[1, 2], [3, 4]]
    records = []
    consistent = []
    inconsistent = []
    for transform_index in (0, 1):
        color_seed = 77
        target = _transform_grid(canonical, transform_index, color_seed)
        records.append(
            SupportRecord(
                task_id="task",
                heldout_index=0,
                transform_index=transform_index,
                color_seed=color_seed,
                prompt="prompt",
                target_text="target",
                target_grid=target,
            )
        )
        consistent.append(
            Candidate(
                "x", [1], target, True, True, 1.0, 3.0, -0.1, -0.2
            )
        )
        wrong = [row[:] for row in target]
        wrong[0][0] = (wrong[0][0] + 1) % 10
        inconsistent.append(
            Candidate(
                "x", [1], wrong, False, True, 0.75, 0.875, -0.1, -0.2
            )
        )
    rewards, metrics = generalization_bundle_rewards(
        records,
        [
            [consistent[0], inconsistent[0]],
            [consistent[1], inconsistent[1]],
        ],
        minimum_weight=0.5,
        consistency_weight=0.25,
    )
    assert rewards[0] > rewards[1]
    assert metrics["canonical_consistency_mean"] >= 0.5


class _DropoutCheckpointModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gradient_checkpointing = True
        self.dropout = 0.1
        self.dropout_layer = nn.Dropout(0.2)


def test_mc_dropout_rollout_mode_suspends_checkpointing_and_restores_exact_state():
    model = _DropoutCheckpointModel()
    model.eval()
    model.dropout_layer.train()
    original_training = [module.training for module in model.modules()]

    with pytest.raises(RuntimeError, match="probe"):
        with mc_dropout_rollout_mode(
            model, enabled=True, dropout_rate=0.025
        ):
            assert model.training
            assert model.dropout_layer.training
            assert not model.gradient_checkpointing
            assert model.dropout == pytest.approx(0.025)
            assert model.dropout_layer.p == pytest.approx(0.025)
            raise RuntimeError("probe")

    assert [module.training for module in model.modules()] == original_training
    assert model.gradient_checkpointing
    assert model.dropout == pytest.approx(0.1)
    assert model.dropout_layer.p == pytest.approx(0.2)


def test_generated_policy_tokens_strip_decoder_start_and_align_to_logits():
    generated = torch.tensor([[0, 11, 12, 13], [0, 21, 22, 23]])
    logits = torch.zeros((2, 3, 32))
    selected = generated_policy_token_ids(generated, logits)
    assert selected.tolist() == [[11, 12, 13], [21, 22, 23]]
    with pytest.raises(ValueError, match="align"):
        generated_policy_token_ids(generated, torch.zeros((2, 5, 32)))


def test_rollout_preflight_rejects_silent_zero_mapping_runs():
    healthy_rows = [
        {
            "mapped_cells": 12.0,
            "parsed_candidate_fraction": 0.75,
            "dimension_candidate_fraction": 0.5,
            "policy_loss": 0.1,
        }
        for _ in range(10)
    ]
    healthy = rollout_preflight_metrics(healthy_rows)
    enforce_rollout_preflight(
        healthy,
        min_mapped_step_fraction=0.8,
        min_dimension_step_fraction=0.8,
        min_active_policy_step_fraction=0.5,
    )

    broken_rows = [
        {
            "mapped_cells": 0.0,
            "parsed_candidate_fraction": 0.0,
            "dimension_candidate_fraction": 0.0,
            "policy_loss": 0.0,
        }
        for _ in range(10)
    ]
    broken = rollout_preflight_metrics(broken_rows)
    with pytest.raises(RuntimeError, match="mapped_step_fraction"):
        enforce_rollout_preflight(
            broken,
            min_mapped_step_fraction=0.8,
            min_dimension_step_fraction=0.8,
            min_active_policy_step_fraction=0.5,
        )


def test_policy_microbatch_normalization_matches_full_batch_value_and_gradient():
    full_values = torch.tensor(
        [[1.0, 2.0, 9.0], [3.0, 8.0, 9.0]], requires_grad=True
    )
    mask = torch.tensor([[True, True, False], [True, False, False]])
    full = normalized_masked_sum(full_values, mask, total_count=3)
    full.backward()
    full_gradient = full_values.grad.clone()

    split_values = full_values.detach().clone().requires_grad_(True)
    split = normalized_masked_sum(split_values[:1], mask[:1], total_count=3)
    split = split + normalized_masked_sum(
        split_values[1:], mask[1:], total_count=3
    )
    split.backward()

    assert split.item() == pytest.approx(full.item())
    assert torch.equal(split_values.grad, full_gradient)
