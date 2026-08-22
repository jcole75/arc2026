from pathlib import Path

import pytest
import torch

from scripts.diagnose_capo_sequence_calibration import (
    action_weighted_sequence_confidence,
    calibration_aware_advantages,
    reference_likelihood_mask,
    scheduled_token_action_counts,
    summarize_capo_gate,
    summarize_consensus_gate,
)


def test_capo_sequence_confidence_weights_every_selected_action_once() -> None:
    counts = scheduled_token_action_counts(
        [75, 50, 25, 0],
        num_positions=100,
        num_train_timesteps=100,
    )
    scores = torch.tensor([[-4.0, -3.0, -2.0, -1.0]])

    confidence = action_weighted_sequence_confidence(scores, counts)

    assert counts.tolist() == [25.0, 50.0, 75.0, 100.0]
    assert confidence.item() == pytest.approx(
        (-4 * 25 - 3 * 50 - 2 * 75 - 1 * 100) / 250
    )


def test_capo_sequence_confidence_forces_full_terminal_readout() -> None:
    counts = scheduled_token_action_counts(
        [100, 100],
        num_positions=900,
        num_train_timesteps=100,
    )
    assert counts.tolist() == [0.0, 900.0]


def test_capo_advantages_focus_on_misranked_correct_wrong_pairs() -> None:
    confidence = torch.tensor([-2.0, -1.0, -0.5, -3.0], dtype=torch.float64)
    exact = torch.tensor([True, False, True, False])

    advantages, weights = calibration_aware_advantages(
        confidence, exact, group_size=4, temperature=0.5
    )

    assert advantages[exact].gt(0).all()
    assert advantages[~exact].lt(0).all()
    assert advantages.sum() == pytest.approx(0.0)
    assert weights.numel() == 4
    # Correct confidence -2 versus wrong confidence -1 is misranked and must
    # receive greater logistic weight than correct -0.5 versus wrong -3.
    assert weights[0] > weights[-1]


def test_capo_homogeneous_groups_receive_zero_credit() -> None:
    confidence = torch.tensor([-1.0, -2.0, -3.0, -4.0])
    exact = torch.tensor([True, True, False, False])

    advantages, weights = calibration_aware_advantages(
        confidence, exact, group_size=2, temperature=0.6
    )

    assert advantages.eq(0).all()
    assert weights.numel() == 0


def test_reference_mask_removes_low_confidence_correct_and_high_confidence_wrong() -> None:
    confidence = torch.tensor([-4.0, -3.0, -2.0, -1.0, -4.0, -3.0, -2.0, -1.0])
    exact = torch.tensor([True, True, True, True, False, False, False, False])

    keep, thresholds = reference_likelihood_mask(
        confidence, exact, quantile=0.25
    )

    assert keep[:4].tolist() == [False, True, True, True]
    assert keep[4:].tolist() == [True, True, True, False]
    assert thresholds["class_conditional_available"] is True
    assert thresholds["correct_confidence_floor"] == pytest.approx(-3.25)
    assert thresholds["wrong_confidence_ceiling"] == pytest.approx(-1.75)


@pytest.mark.parametrize("exact_value", [False, True])
def test_reference_mask_reports_unavailable_for_one_class(
    exact_value: bool,
) -> None:
    confidence = torch.tensor([-4.0, -3.0, -2.0, -1.0])
    exact = torch.full((4,), exact_value, dtype=torch.bool)

    keep, thresholds = reference_likelihood_mask(
        confidence, exact, quantile=0.25
    )

    assert keep.tolist() == [True, True, True, True]
    assert thresholds == {
        "quantile": 0.25,
        "class_conditional_available": False,
        "correct_confidence_floor": None,
        "wrong_confidence_ceiling": None,
    }


@pytest.mark.parametrize("exact_value", [False, True])
def test_capo_summary_fails_gate_cleanly_for_one_class(
    exact_value: bool,
) -> None:
    confidence = torch.tensor([-0.1, -1.0, -1.2, -1.4] * 3)
    exact = torch.full((12,), exact_value, dtype=torch.bool)
    cell = torch.linspace(0.0, 1.0, 12)

    summary = summarize_capo_gate(
        confidence,
        exact,
        cell,
        group_size=4,
        temperature=0.6,
        reference_mask_quantile=0.25,
    )

    assert summary["exact_trajectory_count"] == (12 if exact_value else 0)
    assert summary["incorrect_trajectory_count"] == (0 if exact_value else 12)
    assert summary["mixed_groups"] == 0
    assert summary["correct_wrong_pair_count"] == 0
    assert summary["reference_mask"]["class_conditional_available"] is False
    assert summary["gate_checks"]["both_correctness_classes_present"] is False
    assert summary["recommend_matched_capo_training_arm"] is False


def test_capo_summary_exposes_selection_and_training_gate() -> None:
    # Twelve mixed groups, each with one exact high-confidence trajectory.
    confidence = torch.tensor([-0.1, -1.0, -1.2, -1.4] * 12)
    exact = torch.tensor([True, False, False, False] * 12)
    cell = torch.tensor([1.0, 0.8, 0.7, 0.6] * 12)
    # Force enough calibration headroom for the prespecified gate.
    confidence[0] = -2.0
    confidence[4] = -2.0

    summary = summarize_capo_gate(
        confidence,
        exact,
        cell,
        group_size=4,
        temperature=0.6,
        reference_mask_quantile=0.0,
    )

    assert summary["mixed_groups"] == 12
    assert summary["correct_wrong_pair_count"] == 36
    assert summary["oracle_sibling_exact"] == pytest.approx(1.0)
    assert summary["highest_confidence_exact"] < 1.0
    assert summary["capo_pair_weight_misranked_mean"] > summary[
        "capo_pair_weight_correctly_ranked_mean"
    ]
    assert summary["recommend_matched_capo_training_arm"] is True


def test_consensus_summary_removes_translation_and_reports_support_gate() -> None:
    predictions = torch.zeros(12, 16, dtype=torch.long)
    canvases = predictions.reshape(12, 4, 4)
    for group in range(4):
        offset = group * 3
        canvases[offset, :2, :2] = torch.tensor([[2, 3], [4, 5]])
        canvases[offset + 1, 2:, 2:] = torch.tensor([[2, 3], [4, 5]])
        canvases[offset + 2, 1:3, 1:3] = torch.tensor([[2, 3], [4, 6]])
    confidence = torch.tensor([-2.0, -1.0, -0.5] * 4)
    exact = torch.tensor([True, True, False] * 4)
    cell = torch.tensor([1.0, 1.0, 0.75] * 4)

    summary, tensors = summarize_consensus_gate(
        predictions,
        confidence,
        exact,
        cell,
        group_size=3,
        grid_size=4,
    )

    assert summary["groups"] == 4
    assert summary["exact_duplicate_groups"] == 4
    assert summary["ordered_pair_exact_fraction"] == pytest.approx(1 / 3)
    assert summary["utility_exact_auc"] == pytest.approx(1.0)
    assert summary["highest_consensus_exact"] == pytest.approx(1.0)
    assert summary["highest_behavior_confidence_exact"] == pytest.approx(0.0)
    assert tensors["utility"].tolist() == pytest.approx(
        [0.9375, 0.9375, 0.875] * 4
    )


def test_consensus_summary_measures_groups_without_exact_duplicates() -> None:
    predictions = torch.zeros(6, 16, dtype=torch.long)
    canvases = predictions.reshape(6, 4, 4)
    values = [
        [[2, 3], [4, 5]],
        [[2, 3], [4, 6]],
        [[2, 7], [8, 9]],
    ]
    for group in range(2):
        for index, value in enumerate(values):
            canvases[group * 3 + index, :2, :2] = torch.tensor(value)
    confidence = torch.tensor([-2.0, -1.0, -0.5] * 2)
    exact = torch.tensor([True, False, False] * 2)
    cell = torch.tensor([1.0, 0.75, 0.25] * 2)

    summary, _ = summarize_consensus_gate(
        predictions,
        confidence,
        exact,
        cell,
        group_size=3,
        grid_size=4,
    )

    assert summary["exact_duplicate_groups"] == 0
    assert summary["no_exact_duplicate_groups"] == 2
    assert summary["no_duplicate_highest_consensus_cell_accuracy"] == pytest.approx(0.75)
    assert summary["no_duplicate_highest_behavior_confidence_cell_accuracy"] == pytest.approx(0.25)


def test_capo_diagnostic_is_support_only_zero_update_with_online_augmentations() -> None:
    source = (
        Path(__file__).parents[1]
        / "scripts"
        / "diagnose_capo_sequence_calibration.py"
    ).read_text(encoding="utf-8")
    assert 'Path(args.data_path) / "train" / "dataset.json"' in source
    assert 'Path(args.data_path) / "test"' not in source
    assert '"query_labels_loaded": False' in source
    assert '"optimizer_updates": 0' in source
    assert "_augment_prompt_views(" in source
    assert 'mode="full"' in source
    assert '"support_labels_used_only_posthoc": True' in source
    assert '"position_action_likelihood_included": False' in source
    assert '"diagnostic_only_no_claim_of_paper_faithful_training": True' in source
    assert "CAPO sibling groups cross puzzle identifiers" in source
    assert '"gold_references_used_by_utility": False' in source
    assert '"support_labels_used_only_for_posthoc_gate_measurement": True' in source
    assert "summarize_consensus_gate(" in source
    assert 'output / "rollout_tensors.pt"' in source
    assert source.index('output / "rollout_tensors.pt"') < source.index(
        "metrics = summarize_capo_gate("
    )
