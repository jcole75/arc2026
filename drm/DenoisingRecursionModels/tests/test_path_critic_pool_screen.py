from __future__ import annotations

from scripts.train_drm_path_critic_pool_screen import (
    POOL_NAMES,
    _outer_gate,
    _select_pool,
)


def _scorer(
    *,
    auc: float,
    recall: float,
    terminal_recall: float | None = None,
    pearson: float = 0.0,
) -> dict[str, object]:
    return {
        "state": {
            "exact_auc": auc,
            "reward_pearson": pearson,
            "exact_positive_trajectories": 4,
            "exact_negative_trajectories": 12,
        },
        "decision": {
            "mean_path": {"exact_top1_recall": recall},
            "terminal_boundary": {
                "exact_top1_recall": (
                    recall if terminal_recall is None else terminal_recall
                )
            },
        },
    }


def test_pool_selection_uses_inner_mean_path_then_auc() -> None:
    heads = {
        name: _scorer(auc=0.60, recall=0.50)
        for name in POOL_NAMES
    }
    heads["uncertainty"] = _scorer(auc=0.80, recall=0.60)
    heads["instability"] = _scorer(auc=0.90, recall=0.60)

    assert _select_pool({"exact_heads": heads}) == "instability"


def test_outer_gate_uses_selected_head_and_reward_head_contract() -> None:
    heads = {
        name: _scorer(auc=0.65, recall=0.60)
        for name in POOL_NAMES
    }
    heads["uncertainty"] = _scorer(auc=0.82, recall=0.80)
    comparators = {
        "reward_critic": _scorer(auc=0.70, recall=0.70, pearson=0.80),
        "confidence_mean": _scorer(auc=0.60, recall=0.60, pearson=0.40),
        "negative_entropy_mean": _scorer(auc=0.55, recall=0.50, pearson=0.30),
        "stability": _scorer(auc=0.58, recall=0.55, pearson=0.35),
        "agreement": _scorer(auc=0.59, recall=0.50, pearson=0.20),
    }

    report = _outer_gate(
        "uncertainty",
        {"exact_heads": heads, "comparators": comparators},
    )
    assert report["passed"] is True
    assert report["decision_mode"] == "mean_path"

    # The selected exact head need not correlate with the separate shaped
    # reward; that contract belongs to reward_critic.
    heads["uncertainty"]["state"]["reward_pearson"] = -1.0
    assert _outer_gate(
        "uncertainty",
        {"exact_heads": heads, "comparators": comparators},
    )["passed"] is True

    comparators["agreement"]["decision"]["mean_path"]["exact_top1_recall"] = 0.76
    assert _outer_gate(
        "uncertainty",
        {"exact_heads": heads, "comparators": comparators},
    )["passed"] is False
