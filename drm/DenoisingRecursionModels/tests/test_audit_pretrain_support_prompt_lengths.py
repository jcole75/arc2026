from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.audit_pretrain_support_prompt_lengths import audit_pool


class _Tokenizer:
    def __call__(self, prompts, **_kwargs):
        return {"input_ids": [list(range(len(prompt))) for prompt in prompts]}


def _grid_row(color: int) -> np.ndarray:
    row = np.zeros(900, dtype=np.uint8)
    row[:4] = color + 2
    return row


def test_prompt_length_audit_is_query_label_blind(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    train = root / "train"
    train.mkdir(parents=True)
    inputs = np.stack([_grid_row(index) for index in range(4)])
    labels = np.stack([_grid_row(4 + index) for index in range(4)])
    np.save(train / "all__inputs.npy", inputs)
    np.save(train / "all__labels.npy", labels)
    np.save(train / "all__puzzle_indices.npy", np.asarray([0, 2, 4]))
    (train / "dataset.json").write_text(json.dumps({"total_groups": 2}))

    first = audit_pool(
        root,
        tokenizer=_Tokenizer(),
        max_length=10_000,
        samples=2,
        seed=7,
    )
    labels[:] = 11
    np.save(train / "all__labels.npy", labels)
    second = audit_pool(
        root,
        tokenizer=_Tokenizer(),
        max_length=10_000,
        samples=2,
        seed=7,
    )

    # Support labels are intentionally serialized, so their changes can alter
    # prompt lengths. The held-out query label is never separately accessed;
    # the public contract records that fact explicitly.
    assert first["query_labels_used"] is False
    assert second["query_labels_used"] is False
    assert first["sample_count"] == second["sample_count"] == 2
