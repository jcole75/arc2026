#!/usr/bin/env python3
"""Append a zero-output CodeT5 residual while preserving a DRM checkpoint."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

from hydra import compose, initialize
from omegaconf import DictConfig, ListConfig, OmegaConf
from pretrain import create_dataloader, create_model, load_synced_config
import torch
import yaml


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument(
        "--config-name",
        default="cfg_local_arc1_easy_support_w1280_codet5_residual_eval",
    )
    parser.add_argument("--codet5-model-path", type=Path, required=True)
    parser.add_argument(
        "--source-config",
        type=Path,
        help="Resolved all_config.yaml for name-safe optimizer-state preservation",
    )
    parser.add_argument(
        "--preserve-optimizer-state",
        action="store_true",
        help="Remap inherited optimizer buffers by canonical parameter name",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--encoder-layer-indices",
        default="",
        help="Comma-separated T5 encoder block indices to retain",
    )
    return parser.parse_args()


def _plain(value: Any) -> Any:
    if isinstance(value, (DictConfig, ListConfig)):
        return _plain(OmegaConf.to_container(value, resolve=True))
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _canonical_key(key: str) -> str:
    for prefix in ("_orig_mod.model.", "model.", "_orig_mod."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _appended_module_kind(canonical_key: str) -> str | None:
    """Classify audited function-preserving parameters absent from the source."""

    if ".support_codet5_encoder." in f".{canonical_key}":
        return "support_encoder"
    if ".support_edit_logit_prior." in f".{canonical_key}":
        return "edit_prior"
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_weight_artifacts(model_path: Path) -> list[Path]:
    """Return all local weight artifacts used by a support transformer."""

    for name in ("model.safetensors", "pytorch_model.bin"):
        candidate = model_path / name
        if candidate.is_file():
            return [candidate]
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        names = sorted(set(payload.get("weight_map", {}).values()))
        artifacts = [model_path / name for name in names]
        if names and all(path.is_file() for path in artifacts):
            return artifacts
    raise FileNotFoundError(
        f"no complete model weight set under {model_path}"
    )


def _weight_set_sha256(
    artifacts: list[Path], checksums: dict[str, str]
) -> str:
    if len(artifacts) == 1:
        return checksums[artifacts[0].name]
    digest = hashlib.sha256()
    for artifact in artifacts:
        digest.update(artifact.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(checksums[artifact.name].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _atomic_write(path: Path, contents: str) -> None:
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(contents, encoding="utf-8")
    os.replace(temporary, path)


def _optimizer_parameter_names(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> list[list[str]]:
    names_by_id = {
        id(parameter): _canonical_key(name)
        for name, parameter in model.named_parameters()
    }
    groups: list[list[str]] = []
    seen: set[str] = set()
    for group in optimizer.param_groups:
        names: list[str] = []
        for parameter in group["params"]:
            name = names_by_id.get(id(parameter))
            if name is None:
                raise ValueError("optimizer contains a parameter absent from named_parameters")
            if name in seen:
                raise ValueError(f"optimizer parameter appears more than once: {name}")
            seen.add(name)
            names.append(name)
        groups.append(names)
    return groups


def remap_optimizer_state_by_name(  # noqa: PLR0912
    saved_state: dict[str, Any],
    source_group_names: list[list[str]],
    target_optimizer: torch.optim.Optimizer,
    target_group_names: list[list[str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Copy inherited optimizer buffers by name and leave new states empty."""

    saved_groups = saved_state.get("param_groups")
    target_template = target_optimizer.state_dict()
    target_groups = target_template.get("param_groups")
    if not isinstance(saved_groups, list) or not isinstance(target_groups, list):
        raise ValueError("optimizer state lacks parameter groups")
    if not (
        len(saved_groups)
        == len(source_group_names)
        == len(target_groups)
        == len(target_group_names)
    ):
        raise ValueError("optimizer group counts differ during name remap")

    source_ids_by_name: dict[str, int] = {}
    target_ids_by_name: dict[str, int] = {}
    target_parameters_by_name: dict[str, torch.nn.Parameter] = {}
    for group_index, (saved_group, source_names) in enumerate(
        zip(saved_groups, source_group_names, strict=False)
    ):
        saved_ids = list(saved_group.get("params", ()))
        if len(saved_ids) != len(source_names):
            raise ValueError(
                f"saved optimizer group {group_index} does not match source names"
            )
        for name, parameter_id in zip(source_names, saved_ids, strict=False):
            if name in source_ids_by_name:
                raise ValueError(f"duplicate source optimizer parameter name: {name}")
            source_ids_by_name[name] = int(parameter_id)
    for group_index, (target_group, target_names, live_group) in enumerate(
        zip(target_groups, target_group_names, target_optimizer.param_groups, strict=False)
    ):
        target_ids = list(target_group.get("params", ()))
        live_parameters = list(live_group["params"])
        if not (len(target_ids) == len(target_names) == len(live_parameters)):
            raise ValueError(
                f"target optimizer group {group_index} does not match target names"
            )
        for name, parameter_id, parameter in zip(
            target_names, target_ids, live_parameters, strict=False
        ):
            if name in target_ids_by_name:
                raise ValueError(f"duplicate target optimizer parameter name: {name}")
            target_ids_by_name[name] = int(parameter_id)
            target_parameters_by_name[name] = parameter

    missing = sorted(set(source_ids_by_name).difference(target_ids_by_name))
    if missing:
        raise KeyError(f"target optimizer lost inherited parameters: {missing}")
    saved_buffers = saved_state.get("state")
    if not isinstance(saved_buffers, dict):
        raise ValueError("saved optimizer state lacks state buffers")
    remapped_buffers: dict[int, Any] = {}
    stateful_names: list[str] = []
    for name, source_id in source_ids_by_name.items():
        if source_id not in saved_buffers:
            continue
        target_id = target_ids_by_name[name]
        parameter = target_parameters_by_name[name]
        entry = copy.deepcopy(saved_buffers[source_id])
        for buffer_name, value in entry.items():
            if (
                isinstance(value, torch.Tensor)
                and value.ndim > 0
                and tuple(value.shape) != tuple(parameter.shape)
            ):
                raise ValueError(
                    f"optimizer buffer shape mismatch for {name}.{buffer_name}: "
                    f"saved={tuple(value.shape)} target={tuple(parameter.shape)}"
                )
        remapped_buffers[target_id] = entry
        stateful_names.append(name)

    remapped_groups: list[dict[str, Any]] = []
    for saved_group, target_group in zip(saved_groups, target_groups, strict=False):
        group = copy.deepcopy(saved_group)
        group["params"] = list(target_group["params"])
        remapped_groups.append(group)
    new_names = sorted(set(target_ids_by_name).difference(source_ids_by_name))
    report = {
        "inherited_optimizer_parameter_count": len(source_ids_by_name),
        "inherited_optimizer_state_count": len(stateful_names),
        "new_optimizer_parameter_count": len(new_names),
        "new_optimizer_parameters_with_empty_state": new_names,
        "inherited_optimizer_state_names": sorted(stateful_names),
    }
    return {"state": remapped_buffers, "param_groups": remapped_groups}, report


def _source_config_for_conversion(
    path: Path,
    *,
    data_path: Path,
) -> Any:
    raw = OmegaConf.load(path)
    raw.data_paths = [str(data_path)]
    raw.data_paths_test = []
    # Conversion only needs metadata from one representative pool. Historical
    # pretraining configs may retain three-way mixture weights, which are
    # invalid after replacing their path list with this single pool.
    raw.data_sampling_weights = None
    raw.global_batch_size = 4
    raw.load_checkpoint = None
    raw.checkpoint_path = None
    raw.run_name = None
    return load_synced_config(raw, rank=0, world_size=1)


def _target_config_overrides(
    *,
    data_path: Path,
    codet5_path: Path,
    seed: int,
    encoder_layer_indices: tuple[int, ...] = (),
) -> list[str]:
    """Make any training mixture config valid for one-pool conversion."""
    overrides = [
        f"data_paths=[{data_path}]",
        "data_paths_test=[]",
        "++data_sampling_weights=null",
        f"arch.support_codet5_model_path={codet5_path}",
        f"seed={seed}",
        "global_batch_size=4",
        "load_checkpoint=null",
        "checkpoint_path=null",
        "run_name=null",
    ]
    if encoder_layer_indices:
        encoded = ",".join(str(index) for index in encoder_layer_indices)
        overrides.extend(
            [
                "arch.support_codet5_encoder_layer_limit=0",
                f"arch.support_codet5_encoder_layer_indices=[{encoded}]",
            ]
        )
    return overrides


def main() -> int:  # noqa: PLR0912, PLR0915
    args = _parse_args()
    source = args.source.resolve()
    output_root = args.output_root.resolve()
    data_path = args.data_path.resolve()
    codet5_path = args.codet5_model_path.resolve()
    encoder_layer_indices = tuple(
        int(value.strip())
        for value in args.encoder_layer_indices.split(",")
        if value.strip()
    )
    encoder_weights = _model_weight_artifacts(codet5_path)
    encoder_weight_sha256s = {
        path.name: _sha256(path) for path in encoder_weights
    }
    encoder_weight_sha256 = _weight_set_sha256(
        encoder_weights, encoder_weight_sha256s
    )
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite {output_root}")
    for path in (
        source,
        data_path / "train" / "dataset.json",
        codet5_path / "config.json",
        codet5_path / "tokenizer.json",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    os.environ["DISABLE_COMPILE"] = "1"
    os.environ["DRM_CODET5_MODEL_PATH"] = str(codet5_path)
    with initialize(config_path="configs", version_base=None):
        hydra_config = compose(
            config_name=args.config_name,
            overrides=_target_config_overrides(
                data_path=data_path,
                codet5_path=codet5_path,
                seed=args.seed,
                encoder_layer_indices=encoder_layer_indices,
            ),
        )
    config = load_synced_config(hydra_config, rank=0, world_size=1)
    if config.arch.support_encoder_type != "conv_codet5":
        raise ValueError("conversion config must use conv_codet5")
    if not config.arch.support_codet5_zero_init_output:
        raise ValueError("conversion requires a zero-output CodeT5 adapter")

    loader, metadata = create_dataloader(
        config,
        split="train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=4,
    )
    del loader
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model, optimizers, _lrs, _payload = create_model(
        config,
        metadata,
        rank=0,
        world_size=1,
    )
    if len(optimizers) != 1:
        raise ValueError("CodeT5 conversion expects one dense optimizer")
    target_optimizer = optimizers[0]
    target_optimizer_names = _optimizer_parameter_names(model, target_optimizer)

    source_payload = torch.load(source, map_location="cpu", weights_only=False)
    source_state = source_payload["model_state_dict"]
    source_by_canonical = {
        _canonical_key(key): (key, value) for key, value in source_state.items()
    }
    if len(source_by_canonical) != len(source_state):
        raise ValueError("source checkpoint has duplicate canonical tensor names")

    merged: dict[str, torch.Tensor] = {}
    copied: list[dict[str, Any]] = []
    appended: list[dict[str, Any]] = []
    for target_key, target_value in model.state_dict().items():
        canonical = _canonical_key(target_key)
        source_entry = source_by_canonical.get(canonical)
        if source_entry is not None:
            source_key, source_value = source_entry
            if source_value.shape != target_value.shape:
                raise ValueError(
                    f"shape mismatch for {canonical}: "
                    f"source={tuple(source_value.shape)} target={tuple(target_value.shape)}"
                )
            merged[target_key] = source_value.detach().cpu().clone()
            copied.append(
                {
                    "canonical_name": canonical,
                    "source_name": source_key,
                    "target_name": target_key,
                    "shape": list(source_value.shape),
                }
            )
        elif (module_kind := _appended_module_kind(canonical)) is not None:
            merged[target_key] = target_value.detach().cpu().clone()
            appended.append(
                {
                    "canonical_name": canonical,
                    "target_name": target_key,
                    "shape": list(target_value.shape),
                    "module_kind": module_kind,
                }
            )
        else:
            raise KeyError(f"unexpected non-inherited target tensor: {target_key}")

    copied_canonical = {item["canonical_name"] for item in copied}
    missing_source = sorted(set(source_by_canonical).difference(copied_canonical))
    if missing_source:
        raise KeyError(f"source tensors were not preserved: {missing_source}")
    if len(copied) != len(source_state):
        raise AssertionError("not every source tensor was copied")

    final_weight = next(
        value
        for key, value in merged.items()
        if _canonical_key(key).endswith(
            "core.support_codet5_encoder.project.3.weight"
        )
    )
    final_bias = next(
        value
        for key, value in merged.items()
        if _canonical_key(key).endswith(
            "core.support_codet5_encoder.project.3.bias"
        )
    )
    if torch.count_nonzero(final_weight) or torch.count_nonzero(final_bias):
        raise AssertionError("CodeT5 residual output projection is not exactly zero")

    edit_prior_tensors = {
        _canonical_key(key): value
        for key, value in merged.items()
        if _appended_module_kind(_canonical_key(key)) == "edit_prior"
    }
    if bool(getattr(config.arch, "dense_edit_logit_prior", False)):
        required_suffixes = (
            "core.support_edit_logit_prior.gate_weight",
            "core.support_edit_logit_prior.gate_bias",
        )
        for suffix in required_suffixes:
            value = next(
                (
                    tensor
                    for name, tensor in edit_prior_tensors.items()
                    if name.endswith(suffix)
                ),
                None,
            )
            if value is None:
                raise AssertionError(f"missing edit-prior tensor: {suffix}")
            if torch.count_nonzero(value):
                raise AssertionError(f"edit-prior tensor is not exactly zero: {suffix}")
    elif edit_prior_tensors:
        raise AssertionError("edit-prior tensors exist while the feature is disabled")

    appended_counts = {
        kind: sum(item["module_kind"] == kind for item in appended)
        for kind in ("support_encoder", "edit_prior")
    }

    optimizer_states: list[dict[str, Any]] = []
    optimizer_remap: dict[str, Any] | None = None
    if args.preserve_optimizer_state:
        saved_optimizers = source_payload.get("optimizer_state_dicts")
        if not isinstance(saved_optimizers, list) or len(saved_optimizers) != 1:
            raise ValueError("source checkpoint lacks one optimizer state")
        source_config_path = (
            args.source_config.resolve()
            if args.source_config is not None
            else source.parent / "all_config.yaml"
        )
        if not source_config_path.is_file():
            raise FileNotFoundError(source_config_path)
        source_config = _source_config_for_conversion(
            source_config_path, data_path=data_path
        )
        source_model, source_optimizers, _source_lrs, _source_payload = create_model(
            source_config,
            metadata,
            rank=0,
            world_size=1,
        )
        if len(source_optimizers) != 1:
            raise ValueError("source conversion expects one dense optimizer")
        source_optimizer_names = _optimizer_parameter_names(
            source_model, source_optimizers[0]
        )
        optimizer_state, optimizer_remap = remap_optimizer_state_by_name(
            saved_optimizers[0],
            source_optimizer_names,
            target_optimizer,
            target_optimizer_names,
        )
        optimizer_states = [optimizer_state]
        del source_model, source_optimizers

    model.load_state_dict(merged, strict=True)
    total_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    frozen_encoder_parameter_count = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if ".support_codet5_encoder.encoder." in f".{_canonical_key(name)}"
    )
    support_projection_parameter_count = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if any(
            fragment in f".{_canonical_key(name)}"
            for fragment in (
                ".support_codet5_encoder.project.",
                ".support_codet5_encoder.no_support",
            )
        )
    )
    output_root.mkdir(parents=True)
    checkpoint = output_root / f"step_{int(source_payload['step'])}"
    temporary = checkpoint.with_name(f"{checkpoint.name}.tmp-{os.getpid()}")
    config_payload = _plain(config.model_dump())
    torch.save(
        {
            "format_version": 2,
            "stage": "codet5_zero_residual_conversion",
            "step": int(source_payload["step"]),
            "total_steps": int(source_payload.get("total_steps", source_payload["step"])),
            "model_state_dict": merged,
            "optimizer_state_dicts": optimizer_states,
            "config": config_payload,
            "conversion": {
                "source_checkpoint": str(source),
                "source_sha256": _sha256(source),
                "codet5_model_path": str(codet5_path),
                "codet5_model_weights": [str(path) for path in encoder_weights],
                "codet5_model_weight_sha256s": encoder_weight_sha256s,
                "codet5_model_sha256": encoder_weight_sha256,
                "encoder_layer_limit": int(
                    config.arch.support_codet5_encoder_layer_limit
                ),
                "encoder_layer_indices": list(
                    config.arch.support_codet5_encoder_layer_indices
                ),
                "seed": args.seed,
                "copied_source_tensor_count": len(copied),
                "appended_codet5_tensor_count": appended_counts["support_encoder"],
                "appended_edit_prior_tensor_count": appended_counts["edit_prior"],
                "appended_tensor_count": len(appended),
                "total_parameter_count": total_parameter_count,
                "trainable_parameter_count": trainable_parameter_count,
                "frozen_encoder_parameter_count": frozen_encoder_parameter_count,
                "support_projection_parameter_count": support_projection_parameter_count,
                "legacy_tensors_byte_preserved": True,
                "initial_codet5_residual_exactly_zero": True,
                "initial_edit_prior_exactly_zero": bool(edit_prior_tensors),
                "optimizer_state_preserved_by_name": bool(
                    args.preserve_optimizer_state
                ),
                "optimizer_state_remap": optimizer_remap,
            },
        },
        temporary,
    )
    os.replace(temporary, checkpoint)
    _atomic_write(
        output_root / "all_config.yaml",
        yaml.safe_dump(config_payload, sort_keys=True),
    )
    manifest = {
        "format_version": 1,
        "stage": "codet5_zero_residual_conversion",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "source_checkpoint": str(source),
        "source_sha256": _sha256(source),
        "codet5_model_path": str(codet5_path),
        "codet5_model_weights": [str(path) for path in encoder_weights],
        "codet5_model_weight_sha256s": encoder_weight_sha256s,
        "codet5_model_sha256": encoder_weight_sha256,
        "encoder_layer_limit": int(config.arch.support_codet5_encoder_layer_limit),
        "encoder_layer_indices": list(
            config.arch.support_codet5_encoder_layer_indices
        ),
        "copied_source_tensor_count": len(copied),
        "appended_codet5_tensor_count": appended_counts["support_encoder"],
        "appended_edit_prior_tensor_count": appended_counts["edit_prior"],
        "appended_tensor_count": len(appended),
        "total_parameter_count": total_parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "frozen_encoder_parameter_count": frozen_encoder_parameter_count,
        "support_projection_parameter_count": support_projection_parameter_count,
        "legacy_tensors_byte_preserved": True,
        "initial_codet5_residual_exactly_zero": True,
        "initial_edit_prior_exactly_zero": bool(edit_prior_tensors),
        "optimizer_state_preserved_by_name": bool(args.preserve_optimizer_state),
        "optimizer_state_remap": optimizer_remap,
    }
    _atomic_write(
        output_root / "conversion_manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
