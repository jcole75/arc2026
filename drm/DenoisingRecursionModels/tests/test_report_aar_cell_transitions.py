from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


def _module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "report_aar_cell_transitions.py"
    spec = importlib.util.spec_from_file_location("report_aar_cell_transitions", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _payload(preds: list[list[int]]) -> dict[str, torch.Tensor]:
    return {
        "inputs": torch.tensor([[1, 2, 3]]),
        "labels": torch.tensor([[1, 2, -100]]),
        "puzzle_identifiers": torch.tensor([7]),
        "preds": torch.tensor(preds),
    }


def test_paired_transitions_count_only_valid_aligned_cells() -> None:
    result = _module().compare(_payload([[0, 2, 3]]), _payload([[1, 0, 3]]))
    assert result == {
        "valid_label_cells": 2,
        "control_wrong_to_candidate_right": 1,
        "control_right_to_candidate_wrong": 1,
        "net_correct_cell_delta": 0,
    }


def test_paired_transitions_reject_misaligned_rows() -> None:
    control = _payload([[0, 2, 3]])
    candidate = _payload([[1, 0, 3]])
    candidate["puzzle_identifiers"] = torch.tensor([8])
    with pytest.raises(ValueError, match="puzzle_identifiers"):
        _module().compare(control, candidate)
