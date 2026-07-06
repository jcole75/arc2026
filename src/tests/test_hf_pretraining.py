from __future__ import annotations

from pathlib import Path
import random

import pytest

from modules.hf_pretraining import load_hf_pretraining_records

try:  # pragma: no cover - optional dependency for tests
    import datasets  # noqa: F401
except Exception:  # pragma: no cover - skip tests when package missing
    datasets = None

pytestmark = pytest.mark.skipif(datasets is None, reason="datasets package unavailable")


FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "hf_pretrain"


def _fixture(path: str) -> str:
    return str(FIXTURE_DIR / path)


def test_hf_pretraining_arc_json_without_augs():
    cfg = {
        "enabled": True,
        "dataset_name": "json",
        "split": "train",
        "arc_source": "arc_json",
        "non_arc_fraction": 0.0,
        "streaming": False,
        "arc_json": {
            "dataset_name": "json",
            "data_files": {"train": _fixture("arc_tasks.jsonl")},
            "apply_augs": False,
        },
    }
    records, meta = load_hf_pretraining_records(cfg, record_limit=3, rng=random.Random(0))
    assert len(records) == 3
    assert meta["partition_counts"]["arc_json"] == 3
    prompts = {rec["prompt"] for rec in records}
    # Ensure prompts follow standard format
    assert any("solve: train" in prompt for prompt in prompts)


def test_hf_pretraining_arc_json_with_simple_augs():
    cfg = {
        "enabled": True,
        "dataset_name": "json",
        "split": "train",
        "arc_source": "arc_json",
        "non_arc_fraction": 0.0,
        "streaming": False,
        "arc_json": {
            "dataset_name": "json",
            "data_files": {"train": _fixture("arc_tasks.jsonl")},
            "apply_augs": True,
            "variants_per_task": 2,
        },
    }
    records, meta = load_hf_pretraining_records(cfg, record_limit=2, rng=random.Random(1))
    assert len(records) == 2
    assert meta["partition_counts"]["arc_json"] == 2
    # Confirm metadata reflects augmentation flag
    assert all(rec.get("metadata", {}).get("apply_augs") for rec in records)


def test_hf_pretraining_arc_json_digits_holdout_prompt():
    cfg = {
        "enabled": True,
        "dataset_name": "json",
        "split": "train",
        "arc_source": "arc_json",
        "non_arc_fraction": 0.0,
        "streaming": False,
        "arc_json": {
            "dataset_name": "json",
            "data_files": {"train": _fixture("arc_tasks.jsonl")},
            "apply_augs": False,
            "prompt_format": "digits_holdout",
        },
    }
    records, meta = load_hf_pretraining_records(cfg, record_limit=1, rng=random.Random(0))
    assert len(records) == 1
    assert meta["partition_counts"]["arc_json"] == 1
    assert "solve: train" not in records[0]["prompt"]
    assert records[0]["prompt"].endswith("=")
    assert ";" in records[0]["prompt"]
    assert records[0]["correct_answer"].strip()


def test_hf_pretraining_digits_snake_fraction_applies_to_final_records():
    cfg = {
        "enabled": True,
        "dataset_name": "json",
        "split": "train",
        "arc_source": "arc_json",
        "non_arc_fraction": 0.0,
        "streaming": False,
        "snake_fraction": 0.5,
        "arc_json": {
            "dataset_name": "json",
            "data_files": {"train": _fixture("arc_tasks.jsonl")},
            "apply_augs": False,
            "prompt_format": "digits_holdout",
            "train_pairs_as_tests": True,
            "holdouts_per_row": "all",
            "holdout_strategy": "all",
        },
    }

    records, meta = load_hf_pretraining_records(cfg, record_limit=4, rng=random.Random(0))

    assert len(records) == 4
    assert meta["digits_snake_fraction"] == 0.5
    assert meta["digits_snake_requested"] == 2
    assert meta["digits_snake_applied"] == 2
    assert sum(1 for rec in records if rec.get("metadata", {}).get("snake_encoded")) == 2


def test_hf_pretraining_mindsai_and_non_arc_mix():
    cfg = {
        "enabled": True,
        "dataset_name": "csv",
        "split": "train",
        "arc_source": "arc_mindsai",
        "non_arc_fraction": 0.5,
        "streaming": False,
        "arc_mindsai": {
            "dataset_name": "csv",
            "data_files": {"train": _fixture("arc_mindsai.csv")},
        },
        "non_arc_mindsai": {
            "dataset_name": "csv",
            "data_files": {"train": _fixture("non_arc_mindsai.csv")},
        },
    }
    records, meta = load_hf_pretraining_records(cfg, record_limit=4, rng=random.Random(2))
    assert len(records) == 4
    counts = meta["partition_counts"]
    assert counts["arc_mindsai"] == 2
    assert counts["non_arc_mindsai"] == 2
    assert any("What is 1+1" in rec["prompt"] or "What is 1+1" in rec["correct_answer"] for rec in records)
