from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.audit_sdrl_protocol import audit_sdrl_protocol


def _fixture(tmp_path: Path, *, test_set_mode: bool = False) -> dict[str, Path]:
    paths = {
        name: tmp_path / name
        for name in ("source.yaml", "checkpoint", "trainer.py", "model.py", "launcher.sh")
    }
    paths["source.yaml"].write_text("arch: {}\n")
    paths["checkpoint"].write_bytes(b"checkpoint")
    paths["trainer.py"].write_text(
        "def main():\n"
        "    create_dataloader(config, 'train', test_set_mode="
        f"{test_set_mode!r})\n"
    )
    paths["model.py"].write_text("MODEL = True\n")
    paths["launcher.sh"].write_text("#!/bin/sh\n")
    data = tmp_path / "data"
    data.mkdir()
    (data / "eval_suite_manifest.json").write_text(
        json.dumps(
            {
                "version": "drm-arc2-checkpoint-eval-suite-v1",
                "num_aug": 0,
                "seed": 626262,
                "task_groups": {
                    "arc2_holdout30": {
                        "query_outputs": 50,
                        "support_pairs": 94,
                        "tasks": 30,
                    }
                },
            }
        )
    )
    (data / "test_puzzles.json").write_text("{}\n")
    paths["data"] = data
    return paths


def test_sdrl_protocol_records_lineage_compute_and_loader_contract(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    result = audit_sdrl_protocol(
        source_config=paths["source.yaml"],
        source_checkpoint=paths["checkpoint"],
        data_root=paths["data"],
        trainer_source=paths["trainer.py"],
        model_source=paths["model.py"],
        launcher=paths["launcher.sh"],
    )

    assert result["status"] == "pass"
    assert result["training_loader_contract"] == {
        "split": "train",
        "test_set_mode": False,
    }
    assert result["query_labels_used_for_training"] is False
    assert result["minimum_model_forwards_per_update"] == {
        "reward_only32": 34,
        "distill_only32": 34,
        "joint_sdrl32": 35,
    }
    assert all(len(value) == 64 for value in result["sha256"].values())


def test_sdrl_protocol_rejects_query_loader(tmp_path: Path) -> None:
    paths = _fixture(tmp_path, test_set_mode=True)
    with pytest.raises(ValueError, match="test_set_mode=False"):
        audit_sdrl_protocol(
            source_config=paths["source.yaml"],
            source_checkpoint=paths["checkpoint"],
            data_root=paths["data"],
            trainer_source=paths["trainer.py"],
            model_source=paths["model.py"],
            launcher=paths["launcher.sh"],
        )
