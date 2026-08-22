from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.compare_holder_replication_training import METRICS, compare


def _write(path: Path, *, steps: int, offset: float = 0.0) -> None:
    rows = []
    for step in range(1, steps + 1):
        row = {
            "step": step,
            "train/optimizer_updates": step * 4,
            "rl/holder_p": 2.0,
        }
        for index, metric in enumerate(METRICS):
            row[metric] = offset + step / 100 + index / 1000
        row["rl/active_group_fraction"] = 1.0
        rows.append(row)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_compares_complete_holder_training_windows(tmp_path: Path) -> None:
    original, replication = tmp_path / "original.jsonl", tmp_path / "replication.jsonl"
    _write(original, steps=50)
    _write(replication, steps=50, offset=0.1)
    result = compare(original, replication)
    assert result["status"] == "pass"
    assert result["expected_optimizer_updates"] == 200
    reward = result["metrics"]["rl/reward"]
    assert reward["replication_minus_original_mean"] == pytest.approx(0.1)
    assert len(reward["windows"]) == 5
    assert reward["windows"][-1]["steps"] == [41, 50]


def test_rejects_partial_or_inactive_training(tmp_path: Path) -> None:
    original, replication = tmp_path / "original.jsonl", tmp_path / "replication.jsonl"
    _write(original, steps=50)
    _write(replication, steps=49)
    with pytest.raises(ValueError, match="row count mismatch"):
        compare(original, replication)

    _write(replication, steps=50)
    rows = [json.loads(line) for line in replication.read_text().splitlines()]
    rows[20]["rl/active_group_fraction"] = 0.0
    replication.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="inactive Holder group"):
        compare(original, replication)
