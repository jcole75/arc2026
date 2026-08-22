from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from scripts.audit_airv_prefix_consistency import (
    audit_dataset_identifier_prefixes,
    audit_prefix_consistency,
)


def _payloads():
    passes = {f"pass@{k}": 0.1 + k / 1000 for k in (1, 2, 5, 10, 32)}
    replay = {
        "full_replay_validated": True,
        "additional_model_forwards": 0,
        "rows": [
            {
                "airv_budget": 32,
                "task_count": 220,
                "query_count": 272,
                "pass": passes,
                "groups": {
                    "arc15_hard100": {"pass": passes},
                    "arc2_full120": {"pass": passes},
                },
            }
        ],
    }
    metrics = {"metrics": {}}
    for prefix in ("ARC", "ARC/arc15_hard100", "ARC/arc2_full120"):
        for key, value in passes.items():
            metrics["metrics"][f"{prefix}/{key}"] = value
    return replay, metrics


def test_accepts_exact_full_suite_prefix_reproduction() -> None:
    replay, metrics = _payloads()
    result = audit_prefix_consistency(replay, metrics, budget=32)
    assert result["status"] == "pass"
    assert result["task_count"] == 220 and result["query_count"] == 272
    assert result["comparisons"]["combined"]["pass@2"]["delta"] == 0


def test_rejects_unvalidated_or_drifting_prefix() -> None:
    replay, metrics = _payloads()
    replay["full_replay_validated"] = False
    with pytest.raises(ValueError, match="not fully validated"):
        audit_prefix_consistency(replay, metrics, budget=32)

    replay, metrics = _payloads()
    drifted = copy.deepcopy(metrics)
    drifted["metrics"]["ARC/pass@2"] += 0.01
    with pytest.raises(ValueError, match="prefix mismatch"):
        audit_prefix_consistency(replay, drifted, budget=32)


def test_reports_non_nested_standalone_as_stochastic_replication() -> None:
    replay, metrics = _payloads()
    metrics["metrics"]["ARC/pass@2"] += 0.01
    dataset_audit = {
        "task_groups": 220,
        "nested_prefix_groups": 1,
        "canonical_view_match_groups": 220,
        "is_nested_prefix": False,
        "first_non_nested_groups": [1, 2],
    }
    result = audit_prefix_consistency(
        replay, metrics, budget=32, dataset_prefix_audit=dataset_audit
    )
    assert result["status"] == "pass_non_nested"
    assert "independent stochastic" in result["interpretation"]
    assert result["comparisons"]["combined"]["pass@2"]["equal"] is False


def test_detects_global_rng_budget_drift(tmp_path) -> None:
    small = tmp_path / "small"
    large = tmp_path / "large"
    for root, names, puzzle_ids, groups in (
        (small, ["<blank>", "a", "a1", "b", "b1"], [1, 2, 3, 4], [0, 2, 4]),
        (
            large,
            ["<blank>", "a", "a1", "a2", "b", "b9", "b8"],
            [1, 2, 3, 4, 5, 6],
            [0, 3, 6],
        ),
    ):
        (root / "test").mkdir(parents=True)
        (root / "identifiers.json").write_text(json.dumps(names))
        np.save(root / "test/all__puzzle_identifiers.npy", np.asarray(puzzle_ids))
        np.save(root / "test/all__group_indices.npy", np.asarray(groups))
    result = audit_dataset_identifier_prefixes(small, large)
    assert result["nested_prefix_groups"] == 1
    assert result["canonical_view_match_groups"] == 2
    assert result["is_nested_prefix"] is False
