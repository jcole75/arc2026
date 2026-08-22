from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.consolidate_arc1_support_experiments import (
    EXPECTED_ARMS,
    RUN_NAMES,
    _build_report,
    _load_run,
    _validate_dataset_provenance,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def _drm_row(tmp_path: Path, key: str, arm: str) -> dict[str, object]:
    metrics = tmp_path / "metrics" / key / arm / "metrics.json"
    _write_json(metrics, {"status": "complete"})
    row: dict[str, object] = {
        "arm": arm,
        "pass_at_1": 9 / 24,
        "pass_at_2": 10 / 24,
        "pass_at_5": 11 / 24,
        "pass_at_10": 12 / 24,
        "pass_at_32": 13 / 24,
        "cell_accuracy": 0.8,
        "lm_loss": 0.9,
        "training_seconds": 600.0,
        "evaluation_seconds": 30.0,
        "metrics_path": str(metrics),
    }
    if key == "large":
        row.update(
            total_parameter_count=100_000_000,
            trainable_parameter_count=40_000_000,
            frozen_encoder_parameter_count=57_000_000,
            support_projection_parameter_count=3_000_000,
        )
    return row


def _native_row(arm: str) -> dict[str, object]:
    return {
        "arm": arm,
        "canonical_exact": 8,
        "canonical_total": 24,
        "canonical_accuracy": 8 / 24,
        "task_any_view_exact": 10,
        "task_total": 24,
        "task_any_view_accuracy": 10 / 24,
        "view_exact": 20,
        "view_total": 792,
        "view_accuracy": 20 / 792,
        "train_loss": 0.2,
        "train_accuracy_pct": 90.0,
        "train_runtime_seconds": 500.0,
        "train_steps_per_second": 7.0,
        "generation_seconds": 20.0,
        "parameter_count": 58_000_000,
    }


def _make_run_tree(tmp_path: Path) -> Path:
    runs = tmp_path / "runs"
    drm_dataset = tmp_path / "drm_dataset"
    (drm_dataset / "source").mkdir(parents=True)
    (drm_dataset / "identifiers.json").write_text('["task"]\n', encoding="utf-8")
    (drm_dataset / "source" / "selected_arc1_training_challenges.json").write_text(
        '{"task": {"train": [], "test": []}}\n', encoding="utf-8"
    )
    (drm_dataset / "source" / "selected_arc1_training_solutions.json").write_text(
        '{"task": []}\n', encoding="utf-8"
    )
    source_hashes = {
        "identifiers": hashlib.sha256((drm_dataset / "identifiers.json").read_bytes()).hexdigest(),
        "challenges": hashlib.sha256(
            (drm_dataset / "source" / "selected_arc1_training_challenges.json").read_bytes()
        ).hexdigest(),
        "solutions": hashlib.sha256(
            (drm_dataset / "source" / "selected_arc1_training_solutions.json").read_bytes()
        ).hexdigest(),
    }
    native_dataset = tmp_path / "native_dataset"
    _write_json(
        native_dataset / "codet5_arc_subset_manifest.json",
        {
            "tokenizer_contract": "original_codet5_input_and_output",
            "task_count": 24,
            "train_rows": 792,
            "source_sha256": source_hashes,
        },
    )
    for key, name in RUN_NAMES.items():
        root = runs / name
        root.mkdir(parents=True)
        (root / "COMPLETE").write_text("done\n", encoding="utf-8")
        (root / "source_contract.sha256").write_text("abc  source.py\n", encoding="utf-8")
        if key == "native":
            summary = {
                "status": "complete",
                "tokenizer_contract": "original_codet5_input_and_output",
                "rows": [_native_row(arm) for arm in sorted(EXPECTED_ARMS[key])],
            }
            manifest = {
                "tokenizer_contract": "original_codet5_input_and_output",
                "dataset": str(native_dataset),
            }
        else:
            summary = {
                "status": "complete",
                "rows": [_drm_row(tmp_path, key, arm) for arm in sorted(EXPECTED_ARMS[key])],
            }
            manifest = {
                "experiment": key,
                "data_path" if key == "w1280" else "dataset": str(drm_dataset),
            }
            if key == "large":
                prompt_audit = {
                    "query_labels_used": False,
                    "arms": {
                        arm: {
                            "count": 24,
                            "median": 120,
                            "max": 300,
                            "max_length": 512 if arm == "nvarc_qwen4b" else 2048,
                            "over_limit_count": 0,
                        }
                        for arm in EXPECTED_ARMS[key]
                    },
                }
                _write_json(root / "prompt_length_preflight.json", prompt_audit)
                manifest["prompt_length_audit"] = {
                    "sha256": hashlib.sha256(
                        (root / "prompt_length_preflight.json").read_bytes()
                    ).hexdigest(),
                    "query_labels_used": False,
                    "all_prompts_within_configured_limits": True,
                }
        _write_json(root / "summary.json", summary)
        _write_json(root / "program_manifest.json", manifest)
    return runs


def test_consolidator_validates_all_arms_and_builds_target_tuned_report(tmp_path: Path) -> None:
    runs_root = _make_run_tree(tmp_path)
    runs = {key: _load_run(key, runs_root) for key in RUN_NAMES}
    provenance = _validate_dataset_provenance(runs)

    report = _build_report(runs, provenance)

    assert "target-tuned engineering measurements" in report
    assert "original CodeT5 tokenizer for both input and output" in report
    assert "Edit x CodeT5 interaction" in report
    assert "T5Gemma2 uses its numeric-character encoding" in report
    assert "prompt audit found no truncation" in report
    assert "Matched DRM dataset tree SHA-256" in report


def test_consolidator_rejects_native_tokenizer_contract_drift(tmp_path: Path) -> None:
    runs_root = _make_run_tree(tmp_path)
    root = runs_root / RUN_NAMES["native"]
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    summary["tokenizer_contract"] = "mixed"
    _write_json(root / "summary.json", summary)

    with pytest.raises(ValueError, match="tokenizer contract"):
        _load_run("native", runs_root)
