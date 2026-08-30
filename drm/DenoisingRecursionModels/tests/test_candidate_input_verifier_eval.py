from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


MODULE_PATH = (
    Path(__file__).parents[1]
    / "scripts"
    / "evaluate_candidate_input_verifier.py"
)
SPEC = importlib.util.spec_from_file_location("candidate_verifier_eval", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_deterministic_mask_is_candidate_independent_and_rate_exact() -> None:
    encoded = np.zeros(900, dtype=np.uint8)
    encoded[:20] = np.arange(20, dtype=np.uint8) % 10 + 2
    first = MODULE.deterministic_mask(
        encoded,
        task_id="abcdef01",
        test_index=0,
        rate=0.25,
        seed=7,
    )
    second = MODULE.deterministic_mask(
        encoded,
        task_id="abcdef01",
        test_index=0,
        rate=0.25,
        seed=7,
    )
    np.testing.assert_array_equal(first, second)
    assert first.sum() == 5
    assert not first[20:].any()
    output_side = MODULE.deterministic_mask(
        encoded,
        task_id="abcdef01",
        test_index=0,
        rate=0.25,
        seed=7,
        namespace="output",
    )
    assert output_side.sum() == 5
    assert not np.array_equal(first, output_side)


def test_encode_task_batch_repeats_known_context_not_candidates() -> None:
    task = {
        "train": [
            {"input": [[1, 2]], "output": [[2], [1]]},
            {"input": [[3]], "output": [[4]]},
        ]
    }
    candidates = [[[5]], [[6, 7]]]
    batch, encoded_candidates = MODULE.encode_task_batch(
        task,
        [[8, 9]],
        candidates,
    )
    assert batch["inputs"].shape == (2, 900)
    assert batch["support_inputs"].shape == (2, 8, 900)
    assert batch["support_mask"].tolist() == [
        [True, True, False, False, False, False, False, False],
        [True, True, False, False, False, False, False, False],
    ]
    assert encoded_candidates.shape == (2, 900)
    assert not np.array_equal(
        encoded_candidates[0].numpy(),
        encoded_candidates[1].numpy(),
    )
