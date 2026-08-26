from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from split_arc_holdout_panels import build_manifest, split_panels  # noqa: E402


def _challenge(size: int, *, tests: int = 1) -> dict:
    grid = [[(row + col) % 3 for col in range(size)] for row in range(size)]
    return {
        "train": [{"input": grid, "output": [list(reversed(row)) for row in grid]}],
        "test": [{"input": grid} for _ in range(tests)],
    }


def test_split_is_deterministic_disjoint_exhaustive_and_balanced():
    challenges = {
        "d": _challenge(8, tests=2),
        "b": _challenge(6),
        "a": _challenge(3),
        "c": _challenge(4, tests=2),
    }
    dev, confirm, pairs, features = split_panels(challenges)
    reversed_dev, reversed_confirm, reversed_pairs, _ = split_panels(
        dict(reversed(list(challenges.items())))
    )

    assert dev == reversed_dev
    assert confirm == reversed_confirm
    assert pairs == reversed_pairs
    assert len(dev) == len(confirm) == 2
    assert set(dev).isdisjoint(confirm)
    assert set(dev) | set(confirm) == set(challenges)
    assert len(pairs) == 2
    assert set(features) == set(challenges)


def test_split_rejects_any_test_output_label():
    challenges = {"a": _challenge(2), "b": _challenge(3)}
    challenges["a"]["test"][0]["output"] = [[9]]
    with pytest.raises(ValueError, match="exposes an output label"):
        split_panels(challenges)


def test_manifest_records_source_hash_and_no_solution_dependency(tmp_path):
    path = tmp_path / "challenges.json"
    path.write_text(json.dumps({"a": _challenge(2), "b": _challenge(5)}))
    manifest = build_manifest(path)

    assert manifest["protocol"] == "arc2-label-free-paired-panels-v1"
    assert manifest["source"]["task_count"] == 2
    assert len(manifest["source"]["sha256"]) == 64
    assert manifest["panel_totals"]["dev"]["tasks"] == 1
    assert manifest["panel_totals"]["confirm"]["tasks"] == 1
    assert manifest["source"]["path"] == str(path)
    assert not any(
        key.lower() in {"solution", "solutions", "test_outputs"}
        for key in manifest
    )
