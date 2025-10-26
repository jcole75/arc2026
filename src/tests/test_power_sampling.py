from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.power_sampling import (  # noqa: E402
    PowerSampler,
    PowerSamplingSettings,
    estimate_task_weight,
)


class TestPowerSampler:
    def test_sampler_biases_towards_high_weight(self):
        items = ["easy", "medium", "hard"]
        weights = {"easy": 1.0, "medium": 2.0, "hard": 6.0}
        sampler = PowerSampler(items, weights, power=2.0, burn_in=32, seed=7)
        draws = sampler.sample(600)
        counts = Counter(draws)
        assert counts["hard"] > counts["medium"] > counts["easy"]
        assert counts["hard"] >= counts["medium"] * 1.2

    def test_next_unique_returns_expected_size(self):
        items = ["a", "b", "c", "d"]
        weights = {key: idx + 1 for idx, key in enumerate(items)}
        sampler = PowerSampler(items, weights, power=1.0, burn_in=8, seed=11)
        batch = sampler.next_unique(3)
        assert len(batch) == 3
        assert len(set(batch)) == 3
        assert all(item in items for item in batch)


def test_settings_from_config_parses_fields():
    cfg = {
        "enabled": "true",
        "targets": ["ttt", "inference"],
        "power": "1.5",
        "burn_in": "40",
        "seed": "101",
        "min_weight": "0.01",
        "boost_ids": ["task_1"],
        "boost_multiplier": 1.8,
    }
    settings = PowerSamplingSettings.from_config(cfg)
    assert settings.enabled
    assert settings.power == pytest.approx(1.5)
    assert settings.burn_in == 40
    assert settings.seed == 101
    assert settings.min_weight == pytest.approx(0.01)
    assert "task_1" in settings.boost_ids
    assert settings.boost_multiplier == pytest.approx(1.8)


def test_estimate_task_weight_positive():
    task = {
        "train": [
            {"input": [[1, 2], [3, 4]], "output": [[1, 1], [2, 2]]},
            {"input": [[0, 0], [0, 0]], "output": [[0, 1], [1, 0]]},
        ],
        "test": [{"input": [[1, 0], [2, 3]]}],
    }
    weight = estimate_task_weight(task)
    assert weight > 0
    balanced = estimate_task_weight(task, strategy="balanced")
    aggressive = estimate_task_weight(task, strategy="aggressive")
    assert balanced > 0
    assert aggressive > weight
