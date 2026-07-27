import numpy as np
import torch

import evaluators.arc as arc_module
from evaluators.arc import ARC


def _encoded_grid(value: int) -> torch.Tensor:
    grid = torch.zeros(30, 30, dtype=torch.uint8)
    grid[0, 0] = value + 2
    return grid.flatten()


def test_intermediate_candidates_exclude_final_duplicate(monkeypatch) -> None:
    monkeypatch.setattr(
        arc_module,
        "inverse_aug",
        lambda name: (name, lambda grid: grid),
    )
    evaluator = ARC.__new__(ARC)
    evaluator.blank_identifier_id = 0
    evaluator.identifier_map = ["<blank>", "suite::task"]
    evaluator._local_hmap = {}
    evaluator._local_preds = {}

    evaluator._update_intermediate_candidates(
        {
            "puzzle_identifier": torch.tensor(1),
            "inputs": _encoded_grid(0),
            "predictions": [
                _encoded_grid(1),
                _encoded_grid(1),
                _encoded_grid(2),
                _encoded_grid(3),
            ],
            "q_halt_probs": [0.1, 0.15, 0.2, 0.3],
        }
    )

    query = next(iter(evaluator._local_preds["suite::task"].values()))
    assert len(query) == 2
    hashes = {
        arc_module.grid_hash(np.array([[value]], dtype=np.uint8))
        for value in (1, 2)
    }
    assert set(query) == hashes
    assert sorted(stats[1] for stats in query.values()) == [0.15, 0.2]
    assert all(stats[0] == 1 for stats in query.values())


def test_intermediate_candidates_skip_blank_identifier() -> None:
    evaluator = ARC.__new__(ARC)
    evaluator.blank_identifier_id = 0
    evaluator._local_hmap = {}
    evaluator._local_preds = {}

    evaluator._update_intermediate_candidates(
        {
            "puzzle_identifier": torch.tensor(0),
            "inputs": _encoded_grid(0),
            "predictions": [_encoded_grid(1), _encoded_grid(2)],
        }
    )

    assert evaluator._local_preds == {}
