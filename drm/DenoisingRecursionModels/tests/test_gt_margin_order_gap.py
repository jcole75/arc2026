from __future__ import annotations

from pathlib import Path

import torch

from scripts.analyze_drm_gt_margin_order_gap import (
    gt_margin_scores,
    select_score_prefix,
)


def test_gt_margin_separates_safe_gold_token_from_wrong_argmax() -> None:
    logits = torch.tensor(
        [[[4.0, 2.0, 0.0, -3.0], [4.0, 3.0, 0.0, -3.0]]]
    )
    labels = torch.tensor([[0, 1]])

    scores = gt_margin_scores(logits, labels, mask_token_id=3)

    assert scores["predictions"].tolist() == [[0, 0]]
    assert scores["correct"].tolist() == [[True, False]]
    assert float(scores["gt_margin"][0, 0]) > 0
    assert float(scores["gt_margin"][0, 1]) < 0
    assert float(scores["gt_margin"][0, 0]) > float(scores["gt_margin"][0, 1])


def test_select_score_prefix_uses_rowwise_ceil_and_candidate_mask() -> None:
    selected = select_score_prefix(
        torch.tensor([[0.1, 0.9, 0.8, 0.7], [0.4, 0.3, 0.2, 0.1]]),
        torch.tensor(
            [[True, True, True, False], [False, True, False, False]]
        ),
        fraction=0.5,
    )

    assert selected.tolist() == [
        [False, True, True, False],
        [False, True, False, False],
    ]


def test_gt_margin_launcher_is_support_only_and_serialized() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (
        root / "scripts" / "run_local_w2048_gt_margin_order_gap.sh"
    ).read_text(encoding="utf-8")
    diagnostic = (
        root / "scripts" / "analyze_drm_gt_margin_order_gap.py"
    ).read_text(encoding="utf-8")

    assert "arc2_holdout30_aug0_seed626262" in launcher
    assert "PRISM_SCREEN_COMPLETE" in launcher
    assert "--mask-ratios 0.25 0.50 0.75" in launcher
    assert "--selection-fractions 0.10 0.25" in launcher
    assert '"data_split": "support outputs only"' in diagnostic
    assert '"query_labels_loaded": False' in diagnostic
    assert '"drm_parameter_updates": 0' in diagnostic
    assert '"oracle_scores_deployable": False' in diagnostic
