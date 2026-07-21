#!/usr/bin/env python3
"""Create matched zero-pretraining checkpoints for support-encoder variants."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

from hydra import compose, initialize, initialize_config_dir
from omegaconf import DictConfig, ListConfig, OmegaConf
import torch
import yaml

from pretrain import create_dataloader, create_model, load_synced_config


FORMAT_VERSION = 1
CHECKPOINT_FORMAT_VERSION = 2


def _plain_value(value: Any) -> Any:
    """Convert Hydra containers nested in Pydantic extras to plain Python."""
    if isinstance(value, (DictConfig, ListConfig)):
        return _plain_value(OmegaConf.to_container(value, resolve=True))
    if isinstance(value, Mapping):
        return {str(key): _plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _variant(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("variant must be NAME=CONFIG")
    name, config = value.split("=", 1)
    if not name or not config:
        raise argparse.ArgumentTypeError("variant must be NAME=CONFIG")
    return name, config


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--variant",
        action="append",
        type=_variant,
        required=True,
        help="Named support architecture as NAME=CONFIG; first is the baseline.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--global-batch-size", type=int, default=64)
    parser.add_argument("--config-path", default="configs")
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


def matching_state_keys(
    baseline: Mapping[str, torch.Tensor],
    candidate: Mapping[str, torch.Tensor],
) -> list[str]:
    return sorted(
        key
        for key, value in baseline.items()
        if key in candidate and value.shape == candidate[key].shape
    )


def copy_matching_state(
    baseline: Mapping[str, torch.Tensor],
    candidate: Mapping[str, torch.Tensor],
) -> list[str]:
    keys = matching_state_keys(baseline, candidate)
    if not keys:
        raise RuntimeError("variant has no tensors matching the baseline")
    with torch.no_grad():
        for key in keys:
            candidate[key].copy_(baseline[key])
    return keys


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    torch.save(dict(payload), temporary)
    os.replace(temporary, path)


def _atomic_write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(contents, encoding="utf-8")
    os.replace(temporary, path)


def _checkpoint_payload(
    *,
    model_state_dict: Mapping[str, torch.Tensor],
    config: Any,
    name: str,
    config_name: str,
    seed: int,
    copied_keys: list[str],
    baseline_name: str,
) -> dict[str, Any]:
    return {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "stage": "untrained_support_variant_initialization",
        "step": 0,
        "total_steps": 0,
        "model_state_dict": dict(model_state_dict),
        "optimizer_state_dicts": [],
        "config": _plain_value(config.model_dump()),
        "initialization": {
            "format_version": FORMAT_VERSION,
            "architecture": name,
            "config_name": config_name,
            "seed": seed,
            "optimizer_steps": 0,
            "pretraining_examples": 0,
            "baseline_variant": baseline_name,
            "copied_tensor_count": len(copied_keys),
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("DRM initialization requires a CUDA device")
    if args.global_batch_size <= 0:
        raise ValueError("--global-batch-size must be positive")
    data_path = args.data_path.resolve()
    if not (data_path / "train" / "dataset.json").is_file():
        raise FileNotFoundError(data_path / "train" / "dataset.json")
    output_root = args.output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite {output_root}")

    os.environ["DISABLE_COMPILE"] = "1"
    configs = [
        (
            name,
            config_name,
            _compose_config(
                args.config_path,
                config_name,
                data_path=data_path,
                seed=args.seed,
                global_batch_size=args.global_batch_size,
            ),
        )
        for name, config_name in args.variant
    ]
    baseline_name, _baseline_config_name, baseline_config = configs[0]
    if any(
        int(config.arch.puzzle_emb_ndim) != 0 or not config.support_context
        for _name, _config_name, config in configs
    ):
        raise ValueError("all variants must use the ID-free support encoder")

    loader, metadata = create_dataloader(
        baseline_config,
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
    baseline_model, baseline_optimizers, _lrs, _source = create_model(
        baseline_config,
        metadata,
        rank=0,
        world_size=1,
    )
    baseline_state = baseline_model.state_dict()
    manifest: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "seed": args.seed,
        "data_path": str(data_path),
        "optimizer_steps": 0,
        "pretraining_examples": 0,
        "baseline_variant": baseline_name,
        "variants": {},
    }

    for index, (name, config_name, config) in enumerate(configs):
        if index == 0:
            model = baseline_model
            optimizers = baseline_optimizers
            state = baseline_state
            copied_keys = list(state)
        else:
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            model, optimizers, _lrs, _source = create_model(
                config,
                metadata,
                rank=0,
                world_size=1,
            )
            state = model.state_dict()
            copied_keys = copy_matching_state(baseline_state, state)

        directory = output_root / name
        checkpoint = directory / "step_0"
        payload = _checkpoint_payload(
            model_state_dict=state,
            config=config,
            name=name,
            config_name=config_name,
            seed=args.seed,
            copied_keys=copied_keys,
            baseline_name=baseline_name,
        )
        _atomic_torch_save(payload, checkpoint)
        _atomic_write(
            directory / "all_config.yaml",
            yaml.safe_dump(_plain_value(config.model_dump()), sort_keys=True),
        )
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        manifest["variants"][name] = {
            "config_name": config_name,
            "checkpoint": str(checkpoint),
            "dense_parameters": parameter_count,
            "copied_tensor_count": len(copied_keys),
            "variant_tensor_count": len(state) - len(copied_keys),
        }
        if index > 0:
            del model, optimizers
            torch.cuda.empty_cache()

    _atomic_write(
        output_root / "initialization_manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    del baseline_model, baseline_optimizers
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
