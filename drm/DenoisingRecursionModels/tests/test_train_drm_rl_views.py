from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from puzzle_dataset import _decode_arc_sequence, _encode_arc_grid
import train_drm_rl
from train_drm_rl import _augment_prompt_views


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
