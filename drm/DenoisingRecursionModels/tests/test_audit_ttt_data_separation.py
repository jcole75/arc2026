from pathlib import Path

import numpy as np
import pytest

from scripts.audit_ttt_data_separation import audit_ttt_data_separation


def _write_dataset(root: Path) -> None:
    for split, rows in (("train", 3), ("test", 2)):
        directory = root / split
        directory.mkdir(parents=True)
        np.save(directory / "all__inputs.npy", np.zeros((rows, 9), dtype=np.uint8))
        np.save(directory / "all__labels.npy", np.ones((rows, 9), dtype=np.uint8))
        (directory / "dataset.json").write_text("{}\n", encoding="utf-8")


def _write_finetune(path: Path, *, split: str) -> None:
    path.write_text(
        "def main():\n"
        "    train_loader, metadata = create_dataloader(\n"
        f"        config, split={split!r}, rank=0, world_size=1,\n"
        "        test_set_mode=False, epochs_per_iter=1, global_batch_size=1)\n"
        "    return train_loader, metadata\n",
        encoding="utf-8",
    )


def test_audit_proves_train_only_loader_and_reports_rows(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    source = tmp_path / "finetune_checkpoint.py"
    _write_dataset(data_root)
    _write_finetune(source, split="train")

    result = audit_ttt_data_separation(
        finetune_source=source,
        data_root=data_root,
    )

    assert result["status"] == "pass"
    assert result["adaptation_split"] == "train"
    assert result["adaptation_test_set_mode"] is False
    assert result["train_rows"] == 3
    assert result["test_query_rows"] == 2
    assert result["query_labels_loaded_by_adaptation"] is False


def test_audit_rejects_test_split_loader(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    source = tmp_path / "finetune_checkpoint.py"
    _write_dataset(data_root)
    _write_finetune(source, split="test")

    with pytest.raises(ValueError, match="split='train'"):
        audit_ttt_data_separation(
            finetune_source=source,
            data_root=data_root,
        )
