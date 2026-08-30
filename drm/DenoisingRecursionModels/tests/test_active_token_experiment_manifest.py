from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.active_token_experiment_manifest import (
    _assert_matched_configs,
    _validate_dataset,
    canonical_sha256,
    sha256_tree,
    write_immutable_manifest,
)


def _dataset_fixture(root: Path, *, query_blind: bool = True) -> Path:
    data = root / "arc_subset"
    (data / "train").mkdir(parents=True)
    (data / "test").mkdir()
    manifest = {
        "task_count": 2,
        "support_pairs": 5,
        "query_outputs": 2,
        "selected_task_ids": ["a", "b"],
        "selection_is_query_solution_blind": query_blind,
        "sources": {
            "challenges": {"sha256": "c" * 64},
            "solutions": {
                "sha256": "s" * 64,
                "used_for_selection": False,
            },
        },
    }
    (data / "easy_suite_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    (data / "train" / "dataset.json").write_text(
        json.dumps(
            {
                "total_groups": 2,
                "mean_puzzle_examples": 2.5,
            }
        ),
        encoding="utf-8",
    )
    (data / "test" / "dataset.json").write_text(
        json.dumps(
            {
                "total_groups": 2,
                "mean_puzzle_examples": 1.0,
            }
        ),
        encoding="utf-8",
    )
    return data


def test_tree_hash_is_stable_and_content_sensitive(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "a.txt").write_text("a", encoding="utf-8")
    (root / "b.txt").write_text("b", encoding="utf-8")

    first_hash, first_entries = sha256_tree(root)
    second_hash, second_entries = sha256_tree(root)
    assert first_hash == second_hash
    assert first_entries == second_entries

    (root / "b.txt").write_text("changed", encoding="utf-8")
    changed_hash, _ = sha256_tree(root)
    assert changed_hash != first_hash


def test_dataset_validation_proves_demo_query_separation(tmp_path: Path) -> None:
    data = _dataset_fixture(tmp_path)

    metadata = _validate_dataset(data)

    assert metadata["selection_is_query_solution_blind"] is True
    assert metadata["task_count"] == 2
    assert metadata["support_pairs"] == 5
    assert metadata["query_outputs"] == 2


def test_dataset_validation_rejects_solution_selected_cohort(
    tmp_path: Path,
) -> None:
    data = _dataset_fixture(tmp_path, query_blind=False)

    with pytest.raises(ValueError, match="query-solution-blind"):
        _validate_dataset(data)


def test_matched_config_validation_isolates_active_token_fields() -> None:
    shared = {"global_batch_size": 8, "seed": 42}
    dense_arch = {"hidden_size": 256, "num_heads": 8}
    option_arch = {
        **dense_arch,
        "routed_loop_controller_mode": "option_critic",
        "routed_loop_controller_rank": 64,
    }
    active_arch = {
        **option_arch,
        "routed_loop_controller_active_tokens": 4,
        "routed_loop_controller_active_token_rank": 32,
    }
    configs = {
        "dense": {**shared, "arch": dense_arch},
        "option_loop": {**shared, "arch": option_arch},
        "active_token": {**shared, "arch": active_arch},
    }

    _assert_matched_configs(configs)

    configs["active_token"]["global_batch_size"] = 4
    with pytest.raises(ValueError, match="not matched"):
        _assert_matched_configs(configs)


def test_immutable_manifest_reuses_same_fingerprint_and_rejects_change(
    tmp_path: Path,
) -> None:
    first = {"experiment_fingerprint": canonical_sha256({"a": 1})}
    path = write_immutable_manifest(first, tmp_path)
    assert json.loads(path.read_text(encoding="utf-8")) == first

    reused = write_immutable_manifest(first, tmp_path)
    assert reused == path

    changed = {"experiment_fingerprint": canonical_sha256({"a": 2})}
    with pytest.raises(RuntimeError, match="choose a new OutputRoot"):
        write_immutable_manifest(changed, tmp_path)
