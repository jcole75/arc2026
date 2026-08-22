from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.analyze_holder_seed_factorial import MATCHED_TRAINING_FIELDS
from scripts.compare_holder_policy_training import compare
from scripts.compare_holder_replication_training import METRICS


def _arm(root: Path, *, holder_p: float, offset: float = 0.0) -> None:
    arm = root / "arm"
    arm.mkdir(parents=True)
    metadata = {field: 1 for field in MATCHED_TRAINING_FIELDS}
    metadata.update({
        "seed": 820181,
        "holder_p_start": holder_p,
        "holder_p_end": holder_p,
    })
    (arm / "rl_run.json").write_text(json.dumps(metadata))
    rows = []
    for step in range(1, 51):
        row = {
            "step": step,
            "train/optimizer_updates": step * 4,
            "rl/holder_p": holder_p,
        }
        for index, metric in enumerate(METRICS):
            row[metric] = offset + step / 100 + index / 1000
        row["rl/active_group_fraction"] = 1.0
        rows.append(row)
    (arm / "training_metrics.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )


def test_compares_matched_seed_holder_policies(tmp_path: Path) -> None:
    geometric, static = tmp_path / "geometric", tmp_path / "static"
    _arm(geometric, holder_p=0.0)
    _arm(static, holder_p=2.0, offset=0.1)
    result = compare(geometric, static)
    assert result["status"] == "pass"
    assert result["optimizer_updates"] == 200
    reward = result["metrics"]["rl/reward"]
    assert reward["static_minus_geometric_mean"] == pytest.approx(0.1)
    assert reward["windows"][-1]["steps"] == [41, 50]


def test_rejects_matched_contract_drift(tmp_path: Path) -> None:
    geometric, static = tmp_path / "geometric", tmp_path / "static"
    _arm(geometric, holder_p=0.0)
    _arm(static, holder_p=2.0)
    metadata = json.loads((static / "arm/rl_run.json").read_text())
    metadata["learning_rate"] = 2
    (static / "arm/rl_run.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="learning_rate"):
        compare(geometric, static)
