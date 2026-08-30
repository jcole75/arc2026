from __future__ import annotations

import pytest
import torch

from scripts.analyze_rma_arc1_code_geometry import summarize_code_geometry


def test_code_geometry_reports_address_collapse() -> None:
    code = torch.tensor(
        [
            [4.0, 3.0, 0.0, 0.0],
            [4.0, 2.0, 0.0, 0.0],
            [4.0, 1.0, 0.0, 0.0],
        ]
    )
    top_indices = torch.tensor([[0, 1], [0, 1], [0, 1]])
    top_weights = torch.softmax(code[:, :2], dim=-1)

    summary = summarize_code_geometry(code, top_indices, top_weights)

    assert summary["tasks"] == 3
    assert summary["atoms"] == 4
    assert summary["unique_top1_atoms"] == 1
    assert summary["unique_topk_signatures"] == 1
    assert summary["top1_counts"] == {"0": 3}
    assert summary["selection_top_weight"] > 0.7
    assert summary["centered_effective_rank"] == pytest.approx(1.0)
