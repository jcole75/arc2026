import json
from pathlib import Path

import numpy as np

from scripts.audit_mosc_fullsuite_support import audit_support_suite


def test_audit_uses_only_support_labels_and_covers_translated_rectangles(tmp_path: Path) -> None:
    root = tmp_path / "suite"
    train = root / "train"
    test = root / "test"
    train.mkdir(parents=True)
    test.mkdir(parents=True)
    (train / "dataset.json").write_text(
        json.dumps(
            {
                "pad_id": 0,
                "seq_len": 16,
                "ignore_label_id": 0,
                "blank_identifier_id": 0,
                "vocab_size": 13,
                "mask_token_id": 12,
                "num_puzzle_identifiers": 3,
                "total_groups": 2,
                "mean_puzzle_examples": 1.0,
                "total_puzzles": 2,
                "sets": ["all"],
            }
        )
    )
    labels = np.zeros((2, 16), dtype=np.uint8)
    first = labels[0].reshape(4, 4)
    first[:2, :2] = 2
    first[2, :2] = 1
    first[:2, 2] = 1
    second = labels[1].reshape(4, 4)
    second[1:3, 1:3] = 7
    second[3, 1:3] = 1
    second[1:3, 3] = 1
    np.save(train / "all__labels.npy", labels)
    np.save(train / "all__group_indices.npy", np.array([0, 1, 2], dtype=np.int32))
    # This deliberately invalid query file proves the audit never opens it.
    (test / "all__labels.npy").write_bytes(b"not-a-numpy-file")

    report = audit_support_suite(root, seed=5, patch_cells=3)
    assert report["status"] == "passed"
    assert report["query_label_array_opened"] is False
    assert report["production_collator_verified"] is True
    assert report["model_ignore_label_id"] == -100
    assert report["support_label_rows"] == 2
    assert report["task_count"] == 2
    assert report["output_rectangle_stats"]["translated_row_count"] == 1
    assert report["regions"]["patch"]["hidden_cells_min"] == 3
    assert report["regions"]["full"]["hidden_cells_max"] == 8
    assert report["eos_action_count"] == 8
