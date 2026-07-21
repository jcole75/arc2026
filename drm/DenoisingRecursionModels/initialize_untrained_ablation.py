#!/usr/bin/env python3
"""Create matched zero-pretraining DRM checkpoints for a task-state ablation.

The learned-ID and support-encoder models receive identical shared trunk,
token-embedding, recurrent-state, and output-head tensors.  Only the
architecture-specific task-state component differs.  The checkpoints contain
no optimizer state and record zero training steps.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

from hydra import compose, initialize, initialize_config_dir
import torch
import yaml

from pretrain import create_dataloader, create_model, load_synced_config


FORMAT_VERSION = 1
CHECKPOINT_FORMAT_VERSION = 2


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--global-batch-size", type=int, default=128)
    parser.add_argument("--config-path", default="configs")
    parser.add_argument("--id-config-name", default="cfg_pretrain_80_15_5")
    parser.add_argument("--support-config-name", default="cfg_pretrain_support_idfree")
    return parser.parse_args(argv)


def _compose_config(
    config_path: str,
    config_name: str,
    *,
    data_path: Path,
    seed: int,
    global_batch_size: int,
):
    path = Path(config_path)
    context = (
        initialize_config_dir(config_dir=str(path.resolve()), version_base=None)
        if path.is_absolute()
        else initialize(config_path=config_path, version_base=None)
    )
    with context:
        hydra_config = compose(
            config_name=config_name,
            overrides=[
                f"data_paths=[{data_path.resolve()}]",
                "data_paths_test=[]",
                f"seed={seed}",
                f"global_batch_size={global_batch_size}",
                "load_checkpoint=null",
                "checkpoint_path=null",
                "run_name=null",
            ],
        )
    return load_synced_config(hydra_config, rank=0, world_size=1)


def _shared_state_keys(
    id_state: Mapping[str, torch.Tensor],
    support_state: Mapping[str, torch.Tensor],
) -> list[str]:
    """Return architecture-independent tensors that must start identically."""
    return sorted(
        key
        for key, value in id_state.items()
        if key in support_state
        and value.shape == support_state[key].shape
        and ".puzzle_emb." not in key
        and ".support_encoder." not in key
    )


def _copy_shared_state(
    id_state: Mapping[str, torch.Tensor],
    support_state: Mapping[str, torch.Tensor],
) -> list[str]:
    keys = _shared_state_keys(id_state, support_state)
    if not keys:
        raise RuntimeError("learned-ID and support models have no matching shared tensors")
    with torch.no_grad():
        for key in keys:
            support_state[key].copy_(id_state[key])
    return keys


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    torch.save(dict(payload), temporary)
    os.replace(temporary, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _checkpoint_payload(
    *,
    model_state_dict: Mapping[str, torch.Tensor],
    config: Any,
    architecture: str,
    seed: int,
    shared_state_keys: list[str],
) -> dict[str, Any]:
    return {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "stage": "untrained_initialization",
        "step": 0,
        "total_steps": 0,
        "model_state_dict": dict(model_state_dict),
        "optimizer_state_dicts": [],
        "config": config.model_dump(),
        "initialization": {
            "format_version": FORMAT_VERSION,
            "architecture": architecture,
            "seed": seed,
            "optimizer_steps": 0,
            "pretraining_examples": 0,
            "shared_initialization": True,
            "shared_state_key_count": len(shared_state_keys),
        },
    }


def _assert_architecture_state(
    id_state: Mapping[str, torch.Tensor],
    support_state: Mapping[str, torch.Tensor],
    shared_keys: list[str],
) -> None:
    puzzle_keys = [key for key in id_state if key.endswith(".puzzle_emb.weights")]
    support_keys = [key for key in support_state if ".support_encoder." in key]
    if len(puzzle_keys) != 1:
        raise RuntimeError(f"expected one learned-ID puzzle table, found {puzzle_keys}")
    if not support_keys:
        raise RuntimeError("support checkpoint has no support-encoder tensors")
    if any(".puzzle_emb." in key for key in support_state):
        raise RuntimeError("support checkpoint unexpectedly contains a puzzle-embedding table")
    if torch.count_nonzero(id_state[puzzle_keys[0]]).item() != 0:
        raise RuntimeError("untrained learned-ID puzzle table is not zero initialized")
    for key in shared_keys:
        if not torch.equal(id_state[key], support_state[key]):
            raise RuntimeError(f"shared initialization mismatch: {key}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("matched DRM initialization requires a CUDA device")
    if args.global_batch_size <= 0:
        raise ValueError("--global-batch-size must be positive")

    data_path = args.data_path.resolve()
    metadata_path = data_path / "train" / "dataset.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    output_root = args.output_root.resolve()
    id_dir = output_root / "id_embed"
    support_dir = output_root / "support_idfree"
    id_checkpoint = id_dir / "step_0"
    support_checkpoint = support_dir / "step_0"
    if id_checkpoint.exists() or support_checkpoint.exists():
        raise FileExistsError(
            "refusing to overwrite an existing untrained checkpoint; "
            f"found {id_checkpoint if id_checkpoint.exists() else support_checkpoint}"
        )

    # Avoid compiling a model that will never execute a training step.
    os.environ["DISABLE_COMPILE"] = "1"
    id_config = _compose_config(
        args.config_path,
        args.id_config_name,
        data_path=data_path,
        seed=args.seed,
        global_batch_size=args.global_batch_size,
    )
    support_config = _compose_config(
        args.config_path,
        args.support_config_name,
        data_path=data_path,
        seed=args.seed,
        global_batch_size=args.global_batch_size,
    )
    if int(id_config.arch.puzzle_emb_ndim) <= 0 or id_config.support_context:
        raise ValueError("learned-ID config does not define the expected task table")
    if int(support_config.arch.puzzle_emb_ndim) != 0 or not support_config.support_context:
        raise ValueError("support config does not define the expected ID-free encoder")

    loader, metadata = create_dataloader(
        id_config,
        split="train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=args.global_batch_size,
    )
    del loader

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    id_model, id_optimizers, _id_lrs, _id_source = create_model(
        id_config,
        metadata,
        rank=0,
        world_size=1,
    )
    id_state = id_model.state_dict()

    # Reset the seed for a deterministic architecture-specific initialization,
    # then overwrite every compatible shared tensor from the learned-ID model.
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    support_model, support_optimizers, _support_lrs, _support_source = create_model(
        support_config,
        metadata,
        rank=0,
        world_size=1,
    )
    support_state = support_model.state_dict()
    shared_keys = _copy_shared_state(id_state, support_state)
    _assert_architecture_state(id_state, support_state, shared_keys)

    id_payload = _checkpoint_payload(
        model_state_dict=id_state,
        config=id_config,
        architecture="learned_id_embedding",
        seed=args.seed,
        shared_state_keys=shared_keys,
    )
    support_payload = _checkpoint_payload(
        model_state_dict=support_state,
        config=support_config,
        architecture="support_encoder_idfree",
        seed=args.seed,
        shared_state_keys=shared_keys,
    )
    _atomic_torch_save(id_payload, id_checkpoint)
    _atomic_torch_save(support_payload, support_checkpoint)
    _atomic_write_text(
        id_dir / "all_config.yaml",
        yaml.safe_dump(id_config.model_dump(), sort_keys=True),
    )
    _atomic_write_text(
        support_dir / "all_config.yaml",
        yaml.safe_dump(support_config.model_dump(), sort_keys=True),
    )
    manifest = {
        "format_version": FORMAT_VERSION,
        "seed": args.seed,
        "data_path": str(data_path),
        "optimizer_steps": 0,
        "pretraining_examples": 0,
        "shared_initialization": True,
        "shared_state_key_count": len(shared_keys),
        "id_checkpoint": str(id_checkpoint),
        "support_checkpoint": str(support_checkpoint),
        "id_puzzle_embedding_initialization": "zeros",
    }
    _atomic_write_text(
        output_root / "initialization_manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))

    # Keep optimizer objects alive until serialization finishes, then release
    # the entire initialization graph before returning the GPU to the queue.
    del id_optimizers, support_optimizers, id_model, support_model
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())

