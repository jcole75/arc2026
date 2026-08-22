from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.diagnose_peer_scratchpad_hsd import (
    select_peer_rows,
    summarize_peer_condition_metrics,
)


def _summary_tensors(*, random_lift: float = 0.05) -> dict[str, torch.Tensor]:
    rows = 20
    own = torch.full((rows,), 0.20)
    return {
        "prompt_view_index": torch.arange(rows),
        "own_target_probability": own,
        "successful_target_probability": own + 0.20,
        "random_failed_target_probability": own + random_lift,
        "endpoint_target_probability": own + 0.50,
        "successful_kl": torch.full((rows,), 0.25),
        "successful_kl_disagreement": torch.full((rows,), 0.40),
        "successful_kl_agreement": torch.full((rows,), 0.10),
        "random_failed_kl": torch.full((rows,), 0.05),
        "endpoint_kl": torch.full((rows,), 0.80),
        "terminal_error_fraction": torch.full((rows,), 0.30),
    }


def test_select_peer_rows_uses_success_and_distinct_failed_control() -> None:
    exact = torch.tensor(
        [
            [True, False, False, False],
            [False, False, False, False],
            [True, True, True, False],
        ]
    )
    selected = select_peer_rows(exact)
    assert selected["failed_rows"].tolist() == [1, 2, 3, 11]
    assert selected["successful_rows"].tolist() == [0, 0, 0, 8]
    assert selected["random_failed_rows"].tolist() == [2, 3, 1, -1]
    assert selected["prompt_rows"].tolist() == [0, 0, 0, 2]


def test_select_peer_rows_requires_boolean_groups() -> None:
    with pytest.raises(ValueError, match="boolean"):
        select_peer_rows(torch.ones(2, 4))
    with pytest.raises(ValueError, match="larger than one"):
        select_peer_rows(torch.ones(2, 1, dtype=torch.bool))


def test_select_peer_rows_seeded_uniform_is_reproducible_and_valid() -> None:
    exact = torch.tensor(
        [
            [True, True, False, False],
            [True, False, True, False],
        ]
    )
    first = select_peer_rows(
        exact, generator=torch.Generator(device="cpu").manual_seed(17)
    )
    second = select_peer_rows(
        exact, generator=torch.Generator(device="cpu").manual_seed(17)
    )
    assert all(torch.equal(first[key], second[key]) for key in first)
    flat_exact = exact.flatten()
    assert flat_exact[first["successful_rows"]].all()
    assert (~flat_exact[first["failed_rows"]]).all()
    available = first["random_failed_rows"] >= 0
    assert (~flat_exact[first["random_failed_rows"][available]]).all()
    assert torch.all(
        first["random_failed_rows"][available] != first["failed_rows"][available]
    )


def test_peer_summary_promotes_localized_cross_view_signal() -> None:
    summary = summarize_peer_condition_metrics(
        _summary_tensors(), prompt_view_count=20, augmentation_views=2
    )
    assert summary["mixed_original_prompt_count"] == 10
    assert summary["mixed_prompt_view_count"] == 20
    assert summary["paired_view_count"] == 10
    assert summary["paired_view_lift_sign_agreement"] == 1.0
    assert summary["paired_view_positive_lift_fraction"] == 1.0
    assert summary["successful_peer_target_probability_lift"] == pytest.approx(0.20)
    assert summary["random_failed_peer_target_probability_lift"] == pytest.approx(0.05)
    assert summary["recommend_matched_training_arm"] is True


def test_peer_summary_rejects_random_control_explanation() -> None:
    summary = summarize_peer_condition_metrics(
        _summary_tensors(random_lift=0.30),
        prompt_view_count=20,
        augmentation_views=2,
    )
    assert summary["successful_peer_target_probability_lift"] < summary[
        "random_failed_peer_target_probability_lift"
    ]
    assert summary["recommend_matched_training_arm"] is False


def test_peer_summary_rejects_schema_and_index_errors() -> None:
    tensors = _summary_tensors()
    tensors.pop("endpoint_kl")
    with pytest.raises(ValueError, match="schema"):
        summarize_peer_condition_metrics(
            tensors, prompt_view_count=20, augmentation_views=2
        )

    tensors = _summary_tensors()
    tensors["prompt_view_index"][-1] = 20
    with pytest.raises(ValueError, match="out of range"):
        summarize_peer_condition_metrics(
            tensors, prompt_view_count=20, augmentation_views=2
        )


def test_peer_scratchpad_launcher_is_support_only_and_serialized() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (root / "scripts/run_local_w2048_peer_scratchpad_hsd.sh").read_text()
    assert "HAPO_TOKEN_CREDIT_DIAGNOSTIC_COMPLETE" in source
    assert "arc2_holdout30_aug0_seed626262" in source
    assert '"query_labels_loaded": False' in source
    assert '"paper_faithful_training_objective": False' in source
    assert '"optimizer_updates": 0' in source
    assert '"augmentation_views": 2' in source
    assert '"group_size": 4' in source
    assert "94 * 2 * 4 * 16" in source
    assert "--augmentation-views 2" in source
    assert "--group-size 4" in source
    assert "successful_peer_state_contains_target_grid" in source
    diagnostic = (root / "scripts/diagnose_peer_scratchpad_hsd.py").read_text()
    assert '"peer_selection"' in diagnostic
