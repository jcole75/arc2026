from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


AUDITOR_PATH = Path(__file__).resolve().parents[1] / "scripts" / "audit_llada_nvarc_v2_visible_family_overlap.py"
SPEC = importlib.util.spec_from_file_location("audit_llada_nvarc_v2_visible_family_overlap", AUDITOR_PATH)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def recolor(grid: audit.Grid, mapping: dict[int, int]) -> audit.Grid:
    return [[mapping[value] for value in row] for row in grid]


def test_canonical_pair_hash_is_d4_and_color_invariant() -> None:
    input_grid = [[0, 1, 0], [2, 2, 0]]
    output_grid = [[1, 0], [2, 1], [0, 0]]
    mapping = {0: 7, 1: 4, 2: 9}

    transformed_input = audit.reflect(audit.rotate(input_grid))
    transformed_output = audit.reflect(audit.rotate(output_grid))
    assert audit.canonical_pair_hash(input_grid, output_grid) == audit.canonical_pair_hash(
        recolor(transformed_input, mapping), recolor(transformed_output, mapping)
    )


def test_canonical_pair_hash_rejects_different_output() -> None:
    input_grid = [[0, 1], [1, 0]]
    assert audit.canonical_pair_hash(input_grid, [[1, 0]]) != audit.canonical_pair_hash(input_grid, [[1, 1]])


def run_main(
    monkeypatch: pytest.MonkeyPatch,
    dataset: Path,
    challenges: Path,
    output: Path,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit",
            "--dataset",
            str(dataset),
            "--challenges",
            str(challenges),
            "--task-start",
            "1",
            "--task-end",
            "1",
            "--output",
            str(output),
        ],
    )
    audit.main()


def test_main_reports_overlap_without_test_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tmp_path / "sample.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "puzzle_name": "arc_one_point_five-example-001-01",
                    "messages": [
                        {"role": "user", "content": "01\n10"},
                        {"role": "assistant", "content": "11\n00"},
                    ],
                }
            ]
        ),
        dataset,
    )
    challenges = tmp_path / "challenges.json"
    challenges.write_text(
        json.dumps(
            {
                "task_1": {
                    "train": [{"input": [[0, 1], [1, 0]], "output": [[1, 1], [0, 0]]}],
                    "test": [{"input": [[0]]}],
                }
            }
        )
    )
    output = tmp_path / "audit.json"
    run_main(monkeypatch, dataset, challenges, output)
    report = json.loads(output.read_text())
    assert report["label_safety"]["test_outputs_present"] is False
    assert report["summary"]["tasks_with_exact_pair_overlap"] == 1
    assert report["summary"]["tasks_with_d4_color_canonical_pair_overlap"] == 1


def test_main_fails_closed_if_test_output_is_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tmp_path / "sample.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "puzzle_name": "sample-001",
                    "messages": [
                        {"role": "user", "content": "0"},
                        {"role": "assistant", "content": "0"},
                    ],
                }
            ]
        ),
        dataset,
    )
    challenges = tmp_path / "challenges.json"
    challenges.write_text(
        json.dumps(
            {
                "task_1": {
                    "train": [{"input": [[0]], "output": [[0]]}],
                    "test": [{"input": [[0]], "output": [[0]]}],
                }
            }
        )
    )
    with pytest.raises(RuntimeError, match="test-output field present"):
        run_main(monkeypatch, dataset, challenges, tmp_path / "audit.json")
