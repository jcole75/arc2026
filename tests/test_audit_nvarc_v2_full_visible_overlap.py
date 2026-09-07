from __future__ import annotations

from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_nvarc_v2_full_visible_overlap as audit  # noqa: E402
from audit_llada_nvarc_v2_visible_family_overlap import d4_views  # noqa: E402


def test_invariant_signature_is_d4_and_color_invariant() -> None:
    left = ([[0, 1, 0], [2, 2, 0]], [[1, 0], [2, 1], [0, 0]])
    right = ([[7, 9], [4, 9], [7, 7]], [[4, 9, 7], [7, 4, 7]])
    assert audit.invariant_signature(*left) == audit.invariant_signature(*right)


def test_prefilter_and_canonical_hash_cover_every_shared_d4_color_view() -> None:
    input_grid = [[0, 1, 2], [2, 0, 1]]
    output_grid = [[2, 1], [0, 2], [1, 0]]
    color_map = {0: 7, 1: 9, 2: 4}

    def recolor(grid: list[list[int]]) -> list[list[int]]:
        return [[color_map[cell] for cell in row] for row in grid]

    signature = audit.invariant_signature(input_grid, output_grid)
    canonical = audit.canonical_pair_hash(input_grid, output_grid)
    for transformed_input, transformed_output in zip(
        d4_views(input_grid), d4_views(output_grid), strict=True
    ):
        candidate = (recolor(transformed_input), recolor(transformed_output))
        assert audit.invariant_signature(*candidate) == signature
        assert audit.canonical_pair_hash(*candidate) == canonical


def test_streaming_scan_reports_only_target_matches(tmp_path: Path) -> None:
    dataset = tmp_path / "part.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "puzzle_name": "nvarc_training-family-001",
                    "messages": [
                        {"role": "user", "content": "01\n10"},
                        {"role": "assistant", "content": "11\n00"},
                        {"role": "user", "content": "2"},
                        {"role": "assistant", "content": "3"},
                    ],
                }
            ]
        ),
        dataset,
    )
    challenges = {
        "task_1": {
            "train": [{"input": [[0, 1], [1, 0]], "output": [[1, 1], [0, 0]]}],
            "test": [{"input": [[0]]}],
        }
    }
    targets = audit.target_pairs(challenges, ["task_1"])
    scan = audit.scan_corpus([dataset], targets)

    assert scan["rows"] == 1
    assert scan["demonstration_pairs"] == 2
    assert scan["matches"][0]["exact_match_count"] == 1
    assert scan["matches"][0]["d4_color_canonical_match_count"] == 1


def test_target_pairs_rejects_test_labels() -> None:
    challenges = {
        "task_1": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[0]], "output": [[1]]}],
        }
    }
    with pytest.raises(RuntimeError, match="test-output field present"):
        audit.target_pairs(challenges, ["task_1"])
