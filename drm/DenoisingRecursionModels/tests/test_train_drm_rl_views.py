from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from puzzle_dataset import _decode_arc_sequence, _encode_arc_grid
import train_drm_rl
from train_drm_rl import _augment_prompt_views, _trim_padded_prompt_batch


def test_augmented_prompt_views_keep_query_and_support_valid() -> None:
    grid = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    encoded = _encode_arc_grid(grid, 0, 0).astype(np.int32)
    labels = encoded.copy()
    labels[labels == 0] = -100
    batch = {
        "inputs": torch.from_numpy(encoded[None]),
        "labels": torch.from_numpy(labels[None]),
        "puzzle_identifiers": torch.tensor([7], dtype=torch.int32),
        "support_inputs": torch.from_numpy(encoded[None, None]),
        "support_labels": torch.from_numpy(encoded[None, None]),
        "support_mask": torch.tensor([[1]], dtype=torch.int32),
    }
    result = _augment_prompt_views(
        batch,
        views=2,
        rng=np.random.Generator(np.random.Philox(123)),
    )
    assert result["inputs"].shape == (2, 900)
    assert result["support_inputs"].shape == (2, 1, 900)
    assert result["puzzle_identifiers"].tolist() == [7, 7]
    for view in range(2):
        query = _decode_arc_sequence(result["inputs"][view].numpy())
        support = _decode_arc_sequence(result["support_inputs"][view, 0].numpy())
        assert query.shape == support.shape
        assert np.array_equal(query, support)
        assert (result["labels"][view] == -100).any()


def test_online_complete_group_padding_is_trimmed_before_view_augmentation() -> None:
    grid = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    encoded = _encode_arc_grid(grid, 0, 0).astype(np.int32)
    labels = encoded.copy()
    labels[labels == 0] = -100
    batch = {
        "inputs": torch.from_numpy(np.stack([encoded, encoded, np.zeros(900, np.int32)])),
        "labels": torch.from_numpy(np.stack([labels, labels, np.full(900, -100, np.int32)])),
        "puzzle_identifiers": torch.tensor([7, 7, 0], dtype=torch.int32),
        "support_inputs": torch.from_numpy(
            np.stack([encoded, encoded, np.zeros(900, np.int32)])[:, None]
        ),
        "support_labels": torch.from_numpy(
            np.stack([encoded, encoded, np.zeros(900, np.int32)])[:, None]
        ),
        "support_mask": torch.tensor([[1], [1], [0]], dtype=torch.int32),
    }

    trimmed = _trim_padded_prompt_batch(batch, effective_batch=2)
    assert trimmed["inputs"].shape == (2, 900)
    augmented = _augment_prompt_views(
        trimmed,
        views=2,
        rng=np.random.Generator(np.random.Philox(999)),
    )
    assert augmented["inputs"].shape == (4, 900)
    assert all(
        _decode_arc_sequence(row.numpy()).shape == (2, 2)
        for row in augmented["inputs"]
    )


def test_row_aligned_views_preserve_output_rows_and_valid_mask() -> None:
    grid = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)
    encoded = _encode_arc_grid(grid, 0, 0).astype(np.int32)
    labels = encoded.copy()
    labels[labels == 0] = -100
    batch = {
        "inputs": torch.from_numpy(encoded[None]),
        "labels": torch.from_numpy(labels[None]),
        "puzzle_identifiers": torch.tensor([7], dtype=torch.int32),
        "support_inputs": torch.from_numpy(encoded[None, None]),
        "support_labels": torch.from_numpy(encoded[None, None]),
        "support_mask": torch.tensor([[1]], dtype=torch.int32),
    }

    result = _augment_prompt_views(
        batch,
        views=8,
        rng=np.random.Generator(np.random.Philox(456)),
        mode="row_aligned",
    )

    valid_masks = result["labels"] != -100
    assert torch.equal(valid_masks, valid_masks[:1].expand_as(valid_masks))
    for view in range(8):
        query = _decode_arc_sequence(result["inputs"][view].numpy())
        support = _decode_arc_sequence(result["support_inputs"][view, 0].numpy())
        assert query.shape == (2, 3)
        assert np.array_equal(query, support)


def test_row_aligned_views_request_only_row_preserving_augmentations(
    monkeypatch,
) -> None:
    grid = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)
    encoded = _encode_arc_grid(grid, 0, 0).astype(np.int32)
    labels = encoded.copy()
    labels[labels == 0] = -100
    batch = {
        "inputs": torch.from_numpy(encoded[None]),
        "labels": torch.from_numpy(labels[None]),
        "puzzle_identifiers": torch.tensor([7], dtype=torch.int32),
    }
    calls: list[dict[str, object]] = []

    def record_augmentation(inputs, labels, puzzle_indices, rng, **kwargs):
        del puzzle_indices, rng
        calls.append(kwargs)
        return inputs.copy(), labels.copy()

    monkeypatch.setattr(train_drm_rl, "augment_arc_batch", record_augmentation)
    _augment_prompt_views(
        batch,
        views=3,
        rng=np.random.Generator(np.random.Philox(789)),
        mode="row_aligned",
    )

    assert len(calls) == 3
    assert all(call["dihedral"] is True for call in calls)
    assert all(call["color"] is True for call in calls)
    assert all(call["translate"] is False for call in calls)
    assert all(call["dihedral_ids"] == (0, 4) for call in calls)


def test_load_config_clears_mixture_weights_for_one_data_path(
    tmp_path: Path, monkeypatch,
) -> None:
    source = tmp_path / "source.yaml"
    source.write_text(
        "data_paths: [a, b, c]\n"
        "data_paths_test: []\n"
        "data_sampling_weights: [0.8, 0.15, 0.05]\n"
        "augment_train: true\n",
        encoding="utf-8",
    )
    data = tmp_path / "arc2"
    monkeypatch.setattr(train_drm_rl, "PretrainConfig", lambda **raw: raw)
    args = Namespace(
        source_config=str(source),
        run_name="single",
        prompt_batch_size=4,
        steps=100,
        learning_rate=1e-6,
        load_checkpoint="step_25000",
        output_dir=str(tmp_path / "out"),
        checkpoint_interval=100,
        checkpoint_keep=1,
        wandb_project="test",
        seed=7,
        augmentation_views=4,
        data_path=str(data),
    )

    config = train_drm_rl._load_config(args)

    assert config["data_paths"] == [str(data.resolve())]
    assert config["data_sampling_weights"] is None


def test_load_config_can_override_rl_optimizer(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source.yaml"
    source.write_text("optimizer: adam_atan2\naugment_train: false\n", encoding="utf-8")
    monkeypatch.setattr(train_drm_rl, "PretrainConfig", lambda **raw: raw)
    args = Namespace(
        source_config=str(source),
        run_name="adamw",
        prompt_batch_size=4,
        steps=25,
        learning_rate=1e-6,
        optimizer="adamw",
        load_checkpoint="step_5000",
        output_dir=str(tmp_path / "out"),
        checkpoint_interval=25,
        checkpoint_keep=1,
        wandb_project="test",
        seed=7,
        augmentation_views=2,
        data_path=None,
    )

    config = train_drm_rl._load_config(args)

    assert config["optimizer"] == "adamw"


def test_load_config_can_override_rollout_horizon_without_erasing_mixture(
    tmp_path: Path, monkeypatch,
) -> None:
    source = tmp_path / "source.yaml"
    source.write_text(
        "data_paths: [a, b, c]\n"
        "data_sampling_weights: [0.8, 0.15, 0.05]\n"
        "augment_train: false\n"
        "arch:\n  diffusion_num_inference_steps: 16\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(train_drm_rl, "PretrainConfig", lambda **raw: raw)
    args = Namespace(
        source_config=str(source),
        run_name="horizon32",
        prompt_batch_size=4,
        steps=25,
        learning_rate=1e-6,
        load_checkpoint="step_5000",
        output_dir=str(tmp_path / "out"),
        checkpoint_interval=25,
        checkpoint_keep=1,
        wandb_project="test",
        seed=7,
        augmentation_views=1,
        data_path=None,
        rollout_inference_steps=32,
    )

    config = train_drm_rl._load_config(args)

    assert config["arch"]["diffusion_num_inference_steps"] == 32
    assert config["data_sampling_weights"] == [0.8, 0.15, 0.05]
