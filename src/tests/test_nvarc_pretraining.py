from __future__ import annotations

import gzip
import importlib
import json
from pathlib import Path

import pytest

from modules.grid_utils import grid_to_string, makeprompt, output_prefix
from modules.nvarc_pretraining import (
    convert_messages_to_pretraining_record,
    convert_nvarc_augmented_corpus,
)

try:  # pragma: no cover - optional dependency for tests
    from datasets import Dataset
except Exception:  # pragma: no cover - skip tests when package missing
    Dataset = None


def test_convert_messages_to_pretraining_record_uses_last_pair_as_holdout():
    messages = [
        {"role": "user", "content": "12\n34"},
        {"role": "assistant", "content": "43\n21"},
        {"role": "user", "content": "56\n78"},
        {"role": "assistant", "content": "65\n87"},
    ]

    record = convert_messages_to_pretraining_record(messages)

    task = {
        "train": [{"input": [[1, 2], [3, 4]], "output": [[4, 3], [2, 1]]}],
        "test": [{"input": [[5, 6], [7, 8]]}],
    }
    expected_target_grid = [[6, 5], [8, 7]]

    assert record["prompt"] == makeprompt(task).rstrip() + " "
    assert record["correct_answer"] == (
        " " + output_prefix(expected_target_grid) + grid_to_string(expected_target_grid) + "."
    )
    assert record["metadata"]["holdout_mode"] == "last"
    assert record["metadata"]["num_train_pairs"] == 1


@pytest.mark.skipif(Dataset is None, reason="datasets package unavailable")
def test_convert_nvarc_augmented_corpus_writes_jsonl_gz(tmp_path: Path):
    input_root = tmp_path / "nvarc_augmented"
    subset_dir = input_root / "grids_v15" / "arc2_training"
    subset_dir.mkdir(parents=True, exist_ok=True)

    ds = Dataset.from_list(
        [
            {
                "puzzle_name": "puzzle_a",
                "messages": [
                    {"role": "user", "content": "12\n34"},
                    {"role": "assistant", "content": "43\n21"},
                    {"role": "user", "content": "56\n78"},
                    {"role": "assistant", "content": "65\n87"},
                ],
            }
        ]
    )
    ds.save_to_disk(str(subset_dir))

    output_dir = tmp_path / "converted"
    summary = convert_nvarc_augmented_corpus(
        input_root,
        output_dir,
        subsets=["arc2_training"],
    )

    shard_path = output_dir / "arc2_training.jsonl.gz"
    assert shard_path.exists()
    assert summary["total_rows_written"] == 1

    with gzip.open(shard_path, "rt", encoding="utf-8") as handle:
        row = json.loads(handle.readline())

    assert row["puzzle_name"] == "puzzle_a"
    assert row["source_subset"] == "arc2_training"
    assert row["prompt"].startswith("solve: train")
    assert row["correct_answer"].startswith(" ")


def test_codet5_small_nvarc_pretrain_config_uses_converted_corpus(monkeypatch):
    monkeypatch.delenv("ARC_CODET5_SMALL_MODEL_PATH", raising=False)
    monkeypatch.delenv("CODET5_SMALL_MODEL_PATH", raising=False)
    monkeypatch.delenv("NVARC_CODET5_PRETRAIN_DIR", raising=False)
    monkeypatch.delenv("NVARC_CODET5_PRETRAIN_SUBDIR", raising=False)

    module = importlib.import_module("src.modules.config.model_configs.codet5_small_nvarc_pretrain")
    module = importlib.reload(module)

    assert module.MODEL_CONFIG["training"]["pretrain_dir"] == "data/pretraining/nvarc_augmented_codet5"
    assert module.MODEL_CONFIG["training"]["pretraining_subdir"] == "codet5_small_nvarc_augmented"
    assert module.MODEL_CONFIG["general"]["prompt_format"] == "legacy"
    assert module.MODEL_PATH in {
        "Salesforce/codet5-small",
        "/kaggle/input/codet5-small",
        "/kaggle/input/codet5_small",
    }


def test_t5gemma2_270m_nvarc_pretrain_config_uses_legacy_file(monkeypatch):
    monkeypatch.delenv("T5GEMMA2_270M_MODEL_PATH", raising=False)
    monkeypatch.delenv("T5GEMMA2_270M_NVARC_PRETRAIN_FILE", raising=False)
    monkeypatch.delenv("T5GEMMA2_270M_NVARC_PRETRAIN_SAMPLE_MODE", raising=False)
    monkeypatch.delenv("T5GEMMA2_270M_NVARC_PRETRAIN_SUBDIR", raising=False)

    module = importlib.import_module("src.modules.config.model_configs.t5gemma2_270m_nvarc_pretrain")
    module = importlib.reload(module)

    training_cfg = module.MODEL_CONFIG["training"]
    inference_cfg = module.MODEL_CONFIG["inference"]
    assert module.MODEL_PATH == "google/t5gemma-2-270m-270m"
    assert module.MODEL_CONFIG["general"]["prompt_format"] == "legacy"
    assert training_cfg["pretrain_dir"] is None
    assert training_cfg["pretrain_file"] == "data/pretraining/nvarc_augmented_codet5/nvarc_training.jsonl.gz"
    assert training_cfg["pretraining_sample_mode"] == "reservoir"
    assert training_cfg["save_adapter_only"] is True
    assert inference_cfg["generation_use_cache"] is False
