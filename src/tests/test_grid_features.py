from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from src.modules.dataset_generator import prep_ttt_dataset
from src.modules.grid_features import (
    GRID_FEATURE_COLUMNS,
    GridFeatureHead,
    attach_grid_feature_head,
    build_grid_feature_metadata,
    dimension_support,
    extract_features,
    filter_candidates_by_dimensions,
    grid_feature_loss,
    predict_grid_features,
    rank_grid_candidates,
    score_grid_candidate_detailed,
)


def test_extractor_covers_palette_projection_components_holes_and_regularity():
    grid = [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 0, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0],
    ]
    targets = extract_features(grid, grid)

    assert (targets.output_height, targets.output_width) == (5, 5)
    assert targets.palette_present.tolist() == [True, True] + [False] * 8
    np.testing.assert_allclose(targets.color_mass[:2], [17 / 25, 8 / 25])
    assert targets.num_colors == 2
    assert targets.same_size is True
    assert targets.aligned_edits_available is True
    assert not targets.change_mask[:5, :5].any()
    assert targets.component_count_4[:2].tolist() == [2, 1]
    assert targets.component_count_8[:2].tolist() == [2, 1]
    assert targets.hole_count[:2].tolist() == [1, 1]
    np.testing.assert_allclose(targets.top_component_area_fraction[1, 0], 8 / 25)
    assert targets.num_unique_rows == 3
    assert targets.num_unique_columns == 3
    assert targets.horizontal_period == 4
    assert targets.vertical_period == 4
    assert targets.symmetry_available.tolist() == [True] * 5
    np.testing.assert_allclose(targets.symmetry_error, 0.0)


def test_aligned_edit_targets_are_unavailable_for_shape_changes():
    targets = extract_features([[0, 1], [1, 0]], [[2, 2, 2]])

    assert targets.same_size is False
    assert targets.aligned_edits_available is False
    assert not targets.change_mask.any()
    assert not targets.change_mask_valid.any()
    assert not targets.transition_matrix.any()
    assert targets.valid_rows.tolist()[:1] == [True]
    assert targets.valid_columns.tolist()[:3] == [True, True, True]


def test_diagonal_symmetry_errors_use_the_two_diagonal_reflections():
    grid = [[0, 1, 2], [3, 4, 1], [2, 3, 0]]

    targets = extract_features([[0]], grid)

    assert targets.symmetry_error[4] == 0.0
    assert targets.symmetry_error[3] > 0.0


def test_metadata_has_exact_fixed_shapes_and_all_target_columns():
    metadata = build_grid_feature_metadata([[0, 1]], [[1, 1]])

    assert set(metadata) == set(GRID_FEATURE_COLUMNS)
    assert np.asarray(metadata["change_mask"]).shape == (30, 30)
    assert np.asarray(metadata["row_color_mass"]).shape == (30, 10)
    assert np.asarray(metadata["column_color_mass"]).shape == (30, 10)
    assert np.asarray(metadata["top_component_area_fraction"]).shape == (10, 4)


def test_ttt_dataset_builds_targets_with_the_shared_extractor():
    train_ds, _ = prep_ttt_dataset(
        [
            {
                "prompt": "prompt",
                "target": " 1 1.",
                "target_grid": [[1]],
                "prompt_task": {"train": [], "test": [{"input": [[0]]}]},
            }
        ],
        test_size=0.0,
        include_grid_features=True,
    )

    assert set(GRID_FEATURE_COLUMNS).issubset(set(train_ds.column_names))
    assert train_ds["output_height"] == [1]
    assert train_ds["output_width"] == [1]


def test_dimension_support_is_smallest_joint_mass_support():
    height = np.zeros(30, dtype=np.float32)
    width = np.zeros(30, dtype=np.float32)
    height[1] = 0.8
    height[2] = 0.2
    width[3] = 0.9
    width[4] = 0.1
    support = dimension_support(height, width, mass=0.71)

    assert support == {(2, 4)}
    assert dimension_support(height, width, mass=0.995) == {(2, 4), (2, 5), (3, 4), (3, 5)}


def test_dimension_filter_falls_back_when_calibration_would_remove_everything():
    predicted = {
        "output_height_probs": [1.0] + [0.0] * 29,
        "output_width_probs": [1.0] + [0.0] * 29,
    }
    candidates = [[[1]], [[1, 1]]]
    assert filter_candidates_by_dimensions(candidates, predicted) == [[[1]]]

    empty_support_prediction = {
        "output_height_probs": [0.0] * 30,
        "output_width_probs": [0.0] * 30,
    }
    assert filter_candidates_by_dimensions(candidates, empty_support_prediction) == candidates


def test_feature_head_loss_masks_aligned_edits_and_backpropagates():
    head = GridFeatureHead(hidden_size=8, head_dim=4)
    hidden = torch.randn(2, 4, 8, requires_grad=True)
    outputs = head(hidden, torch.ones(2, 4, dtype=torch.long))
    first = extract_features([[0, 1], [1, 0]], [[0, 0], [1, 0]]).as_dict()
    second = extract_features([[0, 1]], [[1, 1], [1, 1]]).as_dict()
    targets = {
        column: torch.as_tensor([first[column], second[column]])
        for column in GRID_FEATURE_COLUMNS
    }
    loss = grid_feature_loss(outputs, targets)

    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert hidden.grad is not None
    assert any(parameter.grad is not None for parameter in head.parameters())


def test_feature_prediction_invokes_encoder_factory_before_encoder_call():
    class FakeEncoder:
        def __call__(self, input_ids, attention_mask=None, return_dict=True):
            del attention_mask, return_dict
            hidden = torch.zeros(input_ids.shape[0], input_ids.shape[1], 8)
            return SimpleNamespace(last_hidden_state=hidden)

    class FakeModel:
        def __init__(self):
            self.grid_feature_head = GridFeatureHead(hidden_size=8, head_dim=4)
            self.encoder = FakeEncoder()
            self.get_encoder_calls = 0

        def get_encoder(self):
            self.get_encoder_calls += 1
            return self.encoder

    model = FakeModel()
    input_ids = torch.zeros(2, 3, dtype=torch.long)
    prediction = predict_grid_features(model, input_ids, torch.ones_like(input_ids))

    assert model.get_encoder_calls == 1
    assert prediction.values["output_height_probs"].shape == (2, 30)


def test_grid_feature_head_resolves_hidden_size_through_peft_wrapper():
    class PeftLikeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(peft_type="LORA")
            self.base_model = SimpleNamespace(
                model=SimpleNamespace(config=SimpleNamespace(hidden_size=8))
            )
            self.proj = torch.nn.Linear(8, 8)

    head = attach_grid_feature_head(PeftLikeModel(), head_dim=4, dropout=0.0)

    assert head.hidden_size == 8


def test_grid_feature_head_resolves_nested_encoder_text_config():
    class T5GemmaLikeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                model_type="t5gemma2",
                encoder=SimpleNamespace(
                    text_config=SimpleNamespace(hidden_size=8)
                ),
            )
            self.proj = torch.nn.Linear(8, 8)

    head = attach_grid_feature_head(T5GemmaLikeModel(), head_dim=4, dropout=0.0)

    assert head.hidden_size == 8


def test_grid_feature_head_accepts_bfloat16_hidden_states_with_fp32_weights():
    head = GridFeatureHead(hidden_size=8, head_dim=4, dropout=0.0).float()
    hidden = torch.randn(2, 3, 8, dtype=torch.bfloat16, requires_grad=True)

    outputs = head(hidden, attention_mask=torch.ones(2, 3, dtype=torch.long))
    sum(value.float().sum() for value in outputs.values()).backward()

    assert outputs["output_height_logits"].shape == (2, 30)
    assert all(value.dtype == torch.float32 for value in outputs.values())
    assert hidden.grad is not None


def test_grid_feature_attachment_keeps_head_fp32_for_bfloat16_model():
    model = torch.nn.Linear(8, 8).to(dtype=torch.bfloat16)
    model.config = SimpleNamespace(hidden_size=8)

    head = attach_grid_feature_head(model, head_dim=4, dropout=0.0)

    assert next(head.parameters()).dtype == torch.float32


def test_candidate_score_prefers_matching_features():
    input_grid = [[0, 1], [1, 0]]
    good = [[1, 0], [0, 1]]
    bad = [[1, 1], [1, 1]]
    target = extract_features(input_grid, good)
    predicted = {
        "output_height_probs": np.eye(30, dtype=np.float32)[1],
        "output_width_probs": np.eye(30, dtype=np.float32)[1],
        "palette_present_probs": target.palette_present.astype(np.float32),
        "color_mass": target.color_mass,
        "num_colors_probs": np.eye(10, dtype=np.float32)[1],
        "same_size_prob": 1.0,
        "change_mask_probs": target.change_mask.astype(np.float32),
        "transition_matrix": target.transition_matrix,
        "row_color_mass": target.row_color_mass,
        "column_color_mass": target.column_color_mass,
        "component_count_4_probs": np.eye(17, dtype=np.float32)[target.component_count_4.clip(0, 16)],
        "component_count_8_probs": np.eye(17, dtype=np.float32)[target.component_count_8.clip(0, 16)],
        "hole_count_probs": np.eye(17, dtype=np.float32)[target.hole_count.clip(0, 16)],
        "top_component_area_fraction": target.top_component_area_fraction,
        "symmetry_error": target.symmetry_error,
        "num_unique_rows_probs": np.eye(30, dtype=np.float32)[target.num_unique_rows - 1],
        "num_unique_columns_probs": np.eye(30, dtype=np.float32)[target.num_unique_columns - 1],
        "horizontal_period_probs": np.eye(30, dtype=np.float32)[target.horizontal_period - 1],
        "vertical_period_probs": np.eye(30, dtype=np.float32)[target.vertical_period - 1],
    }

    good_score = score_grid_candidate_detailed(input_grid, good, predicted)["score"]
    bad_score = score_grid_candidate_detailed(input_grid, bad, predicted)["score"]
    assert good_score > bad_score
    ranked = rank_grid_candidates(input_grid, [bad, good], predicted)
    assert ranked[0] == good
