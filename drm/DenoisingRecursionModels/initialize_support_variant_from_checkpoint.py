#!/usr/bin/env python3
"""Add a support-model component while preserving every source tensor.

Zero-pretraining sources remain the safe default.  Passing
``--allow-pretrained`` explicitly permits deriving a function-preserving
architecture variant from a pretrained checkpoint while retaining its source
step and discarding optimizer state that is no longer architecture-compatible.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

from hydra import compose, initialize, initialize_config_dir
from omegaconf import OmegaConf
import torch
import yaml

from initialize_untrained_support_variants import matching_state_keys
from pretrain import (
    _upgrade_legacy_checkpoint_keys,
    create_dataloader,
    create_model,
    load_synced_config,
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--variant-name", required=True)
    parser.add_argument("--config-path", default="configs")
    parser.add_argument("--global-batch-size", type=int, default=64)
    parser.add_argument(
        "--allow-pretrained",
        action="store_true",
        help="Permit a source checkpoint whose step/total_steps are nonzero.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Initialization seed override; otherwise read it from source metadata.",
    )
    return parser.parse_args()


def _compose(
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
                f"data_paths=[{data_path}]",
                "data_paths_test=[]",
                f"seed={seed}",
                f"global_batch_size={global_batch_size}",
                "load_checkpoint=null",
                "checkpoint_path=null",
                "run_name=null",
            ],
        )
    return load_synced_config(hydra_config, rank=0, world_size=1)


def source_tensors_preserved(
    source: Mapping[str, torch.Tensor],
    candidate: Mapping[str, torch.Tensor],
) -> bool:
    return all(
        key in candidate
        and value.shape == candidate[key].shape
        and torch.equal(value.detach().cpu(), candidate[key].detach().cpu())
        for key, value in source.items()
    )


DIFFMAP_CONV_SUFFIX = "support_encoder.pair_encoder.0.weight"


def copy_identity_preserving_state(
    source: Mapping[str, torch.Tensor],
    candidate: Mapping[str, torch.Tensor],
) -> tuple[list[str], list[str]]:
    """Copy source tensors, allowing diffmap's first conv to gain zeroed channels."""
    copied = matching_state_keys(source, candidate)
    expanded: list[str] = []
    with torch.no_grad():
        for key in copied:
            candidate[key].copy_(source[key])
        for key, value in source.items():
            if key in copied or key not in candidate:
                continue
            target = candidate[key]
            if (
                key.endswith(DIFFMAP_CONV_SUFFIX)
                and value.ndim == 4
                and target.ndim == 4
                and value.shape[0] == target.shape[0]
                and value.shape[2:] == target.shape[2:]
                and value.shape[1] < target.shape[1]
            ):
                target.zero_()
                target[:, : value.shape[1]].copy_(value)
                expanded.append(key)
    return sorted(copied + expanded), sorted(expanded)


def source_function_preserved(
    source: Mapping[str, torch.Tensor],
    candidate: Mapping[str, torch.Tensor],
    expanded_keys: list[str],
) -> bool:
    expanded = set(expanded_keys)
    for key, value in source.items():
        if key not in candidate:
            return False
        target = candidate[key]
        if key not in expanded:
            if value.shape != target.shape or not torch.equal(
                value.detach().cpu(), target.detach().cpu()
            ):
                return False
            continue
        if (
            value.ndim != 4
            or target.ndim != 4
            or value.shape[0] != target.shape[0]
            or value.shape[2:] != target.shape[2:]
            or value.shape[1] >= target.shape[1]
            or not torch.equal(
                value.detach().cpu(),
                target[:, : value.shape[1]].detach().cpu(),
            )
            or torch.count_nonzero(target[:, value.shape[1] :]).item() != 0
        ):
            return False
    return True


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


def _plain_data(value: Any) -> Any:
    """Convert Hydra/Pydantic containers into JSON/YAML-safe Python values."""
    if OmegaConf.is_config(value):
        return _plain_data(OmegaConf.to_container(value, resolve=True))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _plain_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_data(item) for item in value]
    return value


def _source_seed(
    payload: Mapping[str, Any],
    checkpoint: Path,
    override: int | None,
) -> int:
    if override is not None:
        return int(override)
    initialization = payload.get("initialization")
    if isinstance(initialization, Mapping) and "seed" in initialization:
        return int(initialization["seed"])
    embedded_config = payload.get("config")
    if isinstance(embedded_config, Mapping) and "seed" in embedded_config:
        return int(embedded_config["seed"])
    for path in (
        checkpoint.parent / "all_config.yaml",
        checkpoint.parent / "config.yaml",
    ):
        if not path.is_file():
            continue
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(config, Mapping) and "seed" in config:
            return int(config["seed"])
    raise ValueError("source seed is unavailable; pass --seed explicitly")


def main() -> int:
    args = _args()
    source_checkpoint = args.source_checkpoint.resolve()
    data_path = args.data_path.resolve()
    output_dir = args.output_dir.resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("DRM variant initialization requires CUDA")
    if not source_checkpoint.is_file():
        raise FileNotFoundError(source_checkpoint)
    if not (data_path / "train" / "dataset.json").is_file():
        raise FileNotFoundError(data_path / "train" / "dataset.json")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")

    source_payload = torch.load(
        source_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    source_step = int(source_payload["step"])
    source_total_steps = int(source_payload["total_steps"])
    is_pretrained = source_step != 0 or source_total_steps != 0
    if is_pretrained and not args.allow_pretrained:
        raise ValueError(
            "source is pretrained; pass --allow-pretrained to acknowledge "
            "architecture transfer and optimizer-state reset"
        )
    if source_step < 0 or source_total_steps < source_step:
        raise ValueError(
            f"invalid source progress: step={source_step} "
            f"total_steps={source_total_steps}"
        )
    seed = _source_seed(source_payload, source_checkpoint, args.seed)
    config = _compose(
        args.config_path,
        args.config_name,
        data_path=data_path,
        seed=seed,
        global_batch_size=args.global_batch_size,
    )

    os.environ["DISABLE_COMPILE"] = "1"
    loader, metadata = create_dataloader(
        config,
        split="train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=args.global_batch_size,
    )
    del loader
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, optimizers, _lrs, _source = create_model(
        config,
        metadata,
        rank=0,
        world_size=1,
    )
    candidate_state = model.state_dict()
    source_state = _upgrade_legacy_checkpoint_keys(
        dict(source_payload["model_state_dict"]),
        model,
    )
    copied_keys, expanded_keys = copy_identity_preserving_state(
        source_state,
        candidate_state,
    )
    if len(copied_keys) != len(source_state):
        missing = sorted(set(source_state).difference(copied_keys))
        raise ValueError(f"candidate does not preserve source tensors: {missing[:5]}")
    if not source_function_preserved(source_state, candidate_state, expanded_keys):
        raise AssertionError("source tensor preservation check failed")

    config_payload = _plain_data(config.model_dump())
    checkpoint = output_dir / f"step_{source_step}"
    source_initialization = source_payload.get("initialization")
    pretraining_examples = (
        source_initialization.get("pretraining_examples")
        if isinstance(source_initialization, Mapping)
        else None
    )
    payload = {
        "format_version": 2,
        "stage": (
            "pretrained_support_variant_initialization"
            if is_pretrained
            else "untrained_support_variant_initialization"
        ),
        "step": source_step,
        "total_steps": source_total_steps,
        "model_state_dict": dict(candidate_state),
        "optimizer_state_dicts": [],
        "config": config_payload,
        "initialization": {
            "format_version": 1,
            "architecture": args.variant_name,
            "config_name": args.config_name,
            "seed": seed,
            "optimizer_steps": source_step,
            "pretraining_examples": pretraining_examples,
            "parent_checkpoint": str(source_checkpoint),
            "parent_stage": source_payload.get("stage"),
            "parent_total_steps": source_total_steps,
            "copied_tensor_count": len(copied_keys),
            "expanded_zero_channel_tensors": expanded_keys,
            "variant_tensor_count": len(candidate_state) - len(copied_keys),
            "optimizer_state_reset": is_pretrained,
        },
    }
    _atomic_torch_save(payload, checkpoint)
    _atomic_write(
        output_dir / "all_config.yaml",
        yaml.safe_dump(config_payload, sort_keys=True),
    )
    manifest = {
        "format_version": 1,
        "variant": args.variant_name,
        "config_name": args.config_name,
        "checkpoint": str(checkpoint),
        "parent_checkpoint": str(source_checkpoint),
        "seed": seed,
        "optimizer_steps": source_step,
        "source_total_steps": source_total_steps,
        "pretraining_examples": pretraining_examples,
        "optimizer_state_reset": is_pretrained,
        "dense_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "copied_tensor_count": len(copied_keys),
        "expanded_zero_channel_tensors": expanded_keys,
        "variant_tensor_count": len(candidate_state) - len(copied_keys),
    }
    _atomic_write(
        output_dir / "initialization_manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    del model, optimizers
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
