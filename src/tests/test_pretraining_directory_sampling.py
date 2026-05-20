from __future__ import annotations

import csv
import gzip
import random
from pathlib import Path

import pytest

from src.modules.pretraining_data import PretrainingDataError, sample_directory_records, sample_file_records


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_csv_gz(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_sample_directory_records_supports_csv_gz(tmp_path: Path) -> None:
    directory = tmp_path / "pretrain"
    directory.mkdir()
    flat = directory / "flat.csv"
    gz = directory / "compressed.csv.gz"

    _write_csv(
        flat,
        [
            {"prompt": "flat_1", "correct_answer": "a1"},
            {"prompt": "flat_2", "correct_answer": "a2"},
        ],
    )
    _write_csv_gz(
        gz,
        [
            {"prompt": "gz_1", "correct_answer": "a3"},
            {"prompt": "gz_2", "correct_answer": "a4"},
        ],
    )

    records, meta = sample_directory_records(
        directory,
        limit=3,
        rng=random.Random(0),
        shuffle_files=False,
    )

    assert len(records) == 3
    prompts = {record["prompt"] for record in records}
    assert prompts <= {"flat_1", "flat_2", "gz_1", "gz_2"}
    assert meta["records_requested"] == 3
    assert meta["records_loaded"] == 3
    assert meta["files_used"] == [str(gz), str(flat)]


def test_sample_directory_records_respects_shuffled_file_order(tmp_path: Path) -> None:
    directory = tmp_path / "pretrain"
    directory.mkdir()
    files = []
    for idx in range(3):
        file_path = directory / f"file_{idx}.csv"
        _write_csv(
            file_path,
            [
                {"prompt": f"p{idx}", "correct_answer": f"a{idx}"},
            ],
        )
        files.append(file_path)

    seed = 7
    expected_order = files.copy()
    random.Random(seed).shuffle(expected_order)
    expected_used = [str(expected_order[0]), str(expected_order[1])]

    records, meta = sample_directory_records(
        directory,
        limit=2,
        rng=random.Random(seed),
    )

    assert len(records) == 2
    assert meta["files_used"] == expected_used
    prompts = {record["prompt"] for record in records}
    assert prompts == {Path(path).stem.replace("file_", "p") for path in expected_used}


def test_sample_directory_records_raises_when_empty(tmp_path: Path) -> None:
    directory = tmp_path / "empty"
    directory.mkdir()
    with pytest.raises(PretrainingDataError):
        sample_directory_records(directory, limit=3)


def test_sample_file_records_uses_bounded_reservoir_sampling(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for idx in range(10):
            handle.write(
                f'{{"prompt": "p{idx}", "correct_answer": "a{idx}", "row": {idx}}}\n'
            )

    records, meta = sample_file_records(path, limit=3, rng=random.Random(123))

    assert len(records) == 3
    assert meta["records_requested"] == 3
    assert meta["records_seen"] == 10
    assert meta["records_loaded"] == 3
    assert meta["sample_mode"] == "reservoir"
    assert {record["prompt"] for record in records} <= {f"p{idx}" for idx in range(10)}
