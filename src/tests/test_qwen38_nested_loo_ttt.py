from __future__ import annotations

import pytest

from src.modules.qwen38_nested_loo_ttt import (
    LooStepMetric,
    build_final_all_demo_rows,
    build_nested_loo_folds,
    choose_loo_update_budget,
    ttpo_rescue_is_admissible,
)


def _challenge() -> dict:
    return {
        "task": {
            "train": [
                {"input": [[1]], "output": [[2]]},
                {"input": [[3]], "output": [[4]]},
                {"input": [[5]], "output": [[6]]},
            ],
            "test": [{"input": [[7]]}],
        }
    }


def test_nested_outer_target_never_enters_adaptation_rows() -> None:
    folds = build_nested_loo_folds(_challenge(), ["task"], views=("identity",))

    assert len(folds) == 3
    for fold in folds:
        assert fold.heldout_train_index not in fold.adaptation_train_indices
        assert {row.heldout_train_index for row in fold.adaptation_rows}.issubset(
            set(fold.adaptation_train_indices)
        )
        heldout_output = _challenge()["task"]["train"][fold.heldout_train_index]["output"]
        assert fold.validation_targets == (heldout_output,)


def test_two_demo_outer_fold_has_one_supervised_inner_row() -> None:
    challenge = _challenge()
    challenge["task"]["train"] = challenge["task"]["train"][:2]

    folds = build_nested_loo_folds(challenge, ["task"], views=("identity", "rot90"))

    assert len(folds) == 2
    assert all(len(fold.adaptation_rows) == 2 for fold in folds)
    assert all(len(fold.validation_rows) == 2 for fold in folds)


def test_real_test_output_is_rejected_at_the_data_boundary() -> None:
    challenge = _challenge()
    challenge["task"]["test"][0]["output"] = [[8]]

    with pytest.raises(ValueError, match="label-free input"):
        build_nested_loo_folds(challenge, ["task"])


def test_final_refit_uses_every_demo_as_a_training_target() -> None:
    rows = build_final_all_demo_rows(_challenge(), "task", views=("identity",))

    assert {row.heldout_train_index for row in rows} == {0, 1, 2}


def test_budget_selection_prefers_exactness_then_lower_update_count() -> None:
    selected = choose_loo_update_budget(
        [
            LooStepMetric(0, 2, 6, 1, 2, 0.90, 0.30),
            LooStepMetric(3, 4, 6, 2, 2, 0.94, 0.20),
            LooStepMetric(5, 4, 6, 2, 2, 0.94, 0.20),
            LooStepMetric(15, 5, 6, 1, 2, 0.97, 0.10),
        ]
    )

    assert selected.updates == 3


def test_ttpo_only_fills_unresolved_nonregressing_three_of_four() -> None:
    assert ttpo_rescue_is_admissible(
        loo_candidate_present=False,
        ttpo_votes=3,
        total_views=4,
        loo_exact_folds=2,
        ttpo_exact_folds=2,
    )
    assert not ttpo_rescue_is_admissible(
        loo_candidate_present=True,
        ttpo_votes=4,
        total_views=4,
        loo_exact_folds=2,
        ttpo_exact_folds=3,
    )
    assert not ttpo_rescue_is_admissible(
        loo_candidate_present=False,
        ttpo_votes=4,
        total_views=4,
        loo_exact_folds=3,
        ttpo_exact_folds=2,
    )

