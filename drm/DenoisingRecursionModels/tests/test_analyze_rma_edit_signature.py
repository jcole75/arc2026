import numpy as np
import pytest
import torch

from puzzle_dataset import _encode_arc_grid
from scripts.analyze_rma_edit_signature import score_payload, selection_audit


def _tokens(grid: list[list[int]]) -> torch.Tensor:
    return torch.from_numpy(_encode_arc_grid(np.asarray(grid, dtype=np.uint8), 0, 0))


def _labels(grid: list[list[int]]) -> torch.Tensor:
    tokens = _tokens(grid).to(torch.int32)
    tokens[tokens == 0] = -100
    return tokens


def test_score_payload_separates_exact_and_wrong_edit_signatures() -> None:
    input_tokens = _tokens([[0, 1], [0, 0]])
    label_tokens = _labels([[0, 2], [0, 0]])
    wrong_tokens = _tokens([[0, 1, 1], [0, 0, 0]])

    exact = score_payload(
        {"inputs": input_tokens[None], "labels": label_tokens[None], "preds": label_tokens[None]}
    )
    wrong = score_payload(
        {"inputs": input_tokens[None], "labels": label_tokens[None], "preds": wrong_tokens[None]}
    )

    assert exact["edit_signature_score"] == 1.0
    assert exact["aligned_change_mask_f1"] == 1.0
    assert wrong["boundary_signature"] < exact["boundary_signature"]
    assert wrong["edit_signature_score"] < exact["edit_signature_score"]


def test_score_payload_ignores_fixed_batch_padding() -> None:
    tokens = _tokens([[1]]).to(torch.int32)
    labels = _labels([[1]])
    padding = torch.zeros_like(tokens)
    ignore = torch.full(tokens.shape, -100, dtype=torch.int32)

    metrics = score_payload(
        {
            "inputs": torch.stack([tokens, padding]).to(torch.int32),
            "labels": torch.stack([labels, ignore]),
            "preds": torch.stack([tokens, padding]).to(torch.int32),
        }
    )

    assert metrics["examples"] == 1
    assert metrics["padded_examples"] == 1
    assert metrics["edit_signature_score"] == 1.0


def test_selection_audit_prefers_high_score_and_matching_utility() -> None:
    rows = [
        {"result": "x", "arm": "a", "edit_signature_score": 0.8,
         "shuffled_minus_correct": 2.0, "no_read_minus_correct": 0.0},
        {"result": "y", "arm": "b", "edit_signature_score": 0.2,
         "shuffled_minus_correct": 1.0, "no_read_minus_correct": 1.0},
    ]

    audit = selection_audit(rows)

    assert audit["pairwise"]["shuffled_minus_correct"]["concordance"] == 1.0
    assert audit["pairwise"]["no_read_minus_correct"]["concordance"] == 0.0
    assert audit["selected"]["shuffled_minus_correct_rank"] == 1
    assert audit["selected"]["no_read_minus_correct_rank"] == 2
