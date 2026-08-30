from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_arc_sdg_pair_collisions import (
    audit_records,
    canonical_pair_sha256,
    exact_pair_sha256,
    program_reference_pairs,
)


def test_canonical_pair_hash_is_joint_d4_and_color_invariant() -> None:
    input_grid = [[0, 1], [2, 0]]
    output_grid = [[1, 2], [0, 1]]
    rotated_input = [[2, 0], [0, 1]]
    rotated_output = [[0, 1], [1, 2]]
    recolored_input = [[0, 7], [4, 0]]
    recolored_output = [[7, 4], [0, 7]]
    assert exact_pair_sha256(input_grid, output_grid) != exact_pair_sha256(rotated_input, rotated_output)
    assert canonical_pair_sha256(input_grid, output_grid) == canonical_pair_sha256(rotated_input, rotated_output)
    assert canonical_pair_sha256(input_grid, output_grid) == canonical_pair_sha256(recolored_input, recolored_output)


def test_audit_records_reports_canonical_collision(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    path.write_text(json.dumps({"accepted": True}), encoding="utf-8")
    record = {
        "task_id": "generated",
        "accepted": True,
        "pairs": [{"input": [[0, 7], [4, 0]], "output": [[7, 4], [0, 7]]}],
    }
    references = [
        {"task_id": "reference", "kind": "test", "index": 0, "input": [[0, 1], [2, 0]], "output": [[1, 2], [0, 1]]}
    ]
    result = audit_records([record], [path], references)
    assert result["generated_pairs"] == 1
    assert result["collision_pairs"] == 1
    assert result["tasks"][0]["collisions"][0]["exact_matches"] == []
    assert result["tasks"][0]["collisions"][0]["canonical_matches"][0]["task_id"] == "reference"


def test_program_references_and_internal_duplicates_are_reported(tmp_path: Path) -> None:
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(
        json.dumps(
            {
                "task_id": "prior",
                "accepted": True,
                "pairs": [{"input": [[0, 1]], "output": [[1, 0]]}],
            }
        ),
        encoding="utf-8",
    )
    generated_path = tmp_path / "generated.json"
    generated_path.write_text("{}", encoding="utf-8")
    record = {
        "task_id": "generated",
        "accepted": True,
        "pairs": [
            {"input": [[0, 7]], "output": [[7, 0]]},
            {"input": [[0, 7]], "output": [[7, 0]]},
        ],
    }
    result = audit_records(
        [record],
        [generated_path],
        program_reference_pairs([reference_path]),
    )
    assert result["collision_pairs"] == 2
    assert result["internal_duplicate_pairs"] == 1
    assert result["tasks"][0]["internal_duplicates"][0]["generated_pair_index"] == 1
