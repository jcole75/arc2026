from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dataset.common import PuzzleDatasetMetadata
from finetune_checkpoint import _apply_stage_overrides, _estimated_total_steps, _parse_args
from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig


def _write_three_pair_tasks(path: Path) -> None:
    train = path / "train"
    train.mkdir(parents=True)
    # Three tasks with three support pairs apiece. Distinct scalar tokens make
    # task locality and held-row exclusion easy to verify.
    inputs = np.repeat(np.arange(2, 11, dtype=np.uint8)[:, None], 900, axis=1)
    labels = inputs.copy()
    np.save(train / "all__inputs.npy", inputs)
    np.save(train / "all__labels.npy", labels)
    np.save(train / "all__puzzle_identifiers.npy", np.array([1, 2, 3], np.int32))
    np.save(train / "all__puzzle_indices.npy", np.array([0, 3, 6, 9], np.int32))
    np.save(train / "all__group_indices.npy", np.array([0, 1, 2, 3], np.int32))
    metadata = PuzzleDatasetMetadata(
        pad_id=0,
        ignore_label_id=0,
        blank_identifier_id=0,
        vocab_size=13,
        seq_len=900,
        mask_token_id=12,
        num_puzzle_identifiers=4,
        total_groups=3,
        mean_puzzle_examples=3.0,
        total_puzzles=3,
        sets=["all"],
    )
    (train / "dataset.json").write_text(json.dumps(metadata.model_dump()))


def test_online_ttt_keeps_complete_tasks_and_builds_true_leave_one_out(
    tmp_path: Path,
) -> None:
    _write_three_pair_tasks(tmp_path)
    dataset = PuzzleDataset(PuzzleDatasetConfig(
        seed=7,
        dataset_paths=[str(tmp_path)],
        global_batch_size=5,
        test_set_mode=False,
        epochs_per_iter=1,
        rank=0,
        num_replicas=1,
        support_context=True,
        online_train_steps=4,
        support_complete_puzzles=True,
    ))

    batches = list(dataset)
    assert len(batches) == 4
    for _set_name, batch, effective_batch in batches:
        # A three-pair task cannot be partially filled with a second task in a
        # five-row batch; it is retained intact and padded after collation.
        assert effective_batch == 3
        assert batch["support_mask"][:effective_batch].sum(dim=1).tolist() == [2, 2, 2]
        identifiers = batch["puzzle_identifiers"][:effective_batch]
        assert identifiers.unique().numel() == 1
        for row in range(effective_batch):
            own = int(batch["inputs"][row, 0])
            peers = batch["support_inputs"][
                row, batch["support_mask"][row].bool(), 0
            ].tolist()
            assert own not in peers
            assert len(peers) == 2


def test_online_ttt_rejects_partial_puzzle_sampler(tmp_path: Path) -> None:
    _write_three_pair_tasks(tmp_path)
    dataset = PuzzleDataset(PuzzleDatasetConfig(
        seed=7,
        dataset_paths=[str(tmp_path)],
        global_batch_size=5,
        test_set_mode=False,
        epochs_per_iter=1,
        rank=0,
        num_replicas=1,
        support_context=True,
        online_train_steps=1,
        support_complete_puzzles=False,
    ))
    with pytest.raises(ValueError, match="support_complete_puzzles"):
        next(iter(dataset))


def _args(tmp_path: Path, **updates: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "checkpoint": tmp_path / "source",
        "output_dir": tmp_path / "out",
        "data_path": None,
        "adapt_epochs": None,
        "max_steps": None,
        "online_steps": 250,
    }
    values.update(updates)
    return SimpleNamespace(**values)


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        epochs=300_000,
        max_steps=None,
        online_train_steps=None,
        support_complete_puzzles=False,
        augment_train=True,
        support_context=True,
        freeze_weights=True,
        ema=False,
        ema_rate=0.0,
        save_optimizer_state=True,
    )


def test_online_steps_are_not_encoded_as_repeated_epochs(tmp_path: Path) -> None:
    config = _config()
    _apply_stage_overrides(config, _args(tmp_path))

    assert config.epochs == 1
    assert config.max_steps == 250
    assert config.online_train_steps == 250
    assert config.support_complete_puzzles is True
    assert _estimated_total_steps(config, SimpleNamespace()) == 250


def test_online_steps_fail_closed_on_epoch_or_step_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        _apply_stage_overrides(
            _config(), _args(tmp_path, adapt_epochs=3)
        )
    with pytest.raises(ValueError, match="must equal"):
        _apply_stage_overrides(
            _config(), _args(tmp_path, max_steps=249)
        )


def test_online_steps_cli_is_explicit() -> None:
    args = _parse_args([
        "--checkpoint", "source",
        "--output-dir", "out",
        "--online-steps", "5000",
    ])
    assert args.online_steps == 5000
    assert args.adapt_epochs is None
