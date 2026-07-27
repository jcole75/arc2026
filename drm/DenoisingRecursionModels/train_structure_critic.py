#!/usr/bin/env python3
"""Train only the support-conditioned basic-structure critic.

The recurrent generator and support encoder are frozen. Training labels come
from leave-one-out support examples in the selected ARC training tasks; held-
out query labels are never inputs to this stage.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

from hydra import compose, initialize, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import torch

from models.grid_features.basic_structure_auxiliary import basic_structure_loss
from pretrain import _get_base_model, create_dataloader, create_model, load_synced_config


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _parse_snapshot_steps(value: str, max_steps: int) -> list[int]:
    parsed = sorted({int(item) for item in value.split(",") if item.strip()})
    if any(step <= 0 or step > max_steps for step in parsed):
        raise ValueError("snapshot steps must be within 1..max_steps")
    if max_steps not in parsed:
        parsed.append(max_steps)
    return sorted(parsed)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-path", default="configs")
    parser.add_argument(
        "--config-name",
        default="cfg_local_arc1_smallest20_xs_support_eval_basicstructure",
    )
    parser.add_argument("--max-steps", type=_positive_int, default=1000)
    parser.add_argument("--global-batch-size", type=_positive_int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--ema-rate", type=float, default=0.99)
    parser.add_argument("--snapshot-steps", default="100,500,1000")
    parser.add_argument("--log-every", type=_positive_int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _jsonable(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return _jsonable(OmegaConf.to_container(value, resolve=True))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.ndim == 0 else value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _compose_config(args: argparse.Namespace):
    config_path = Path(args.config_path)
    context = (
        initialize_config_dir(config_dir=str(config_path.resolve()), version_base=None)
        if config_path.is_absolute()
        else initialize(config_path=args.config_path, version_base=None)
    )
    with context:
        hydra_config = compose(
            config_name=args.config_name,
            overrides=[
                f"data_paths=[{args.data_path.resolve()}]",
                f"data_paths_test=[{args.data_path.resolve()}]",
                f"global_batch_size={args.global_batch_size}",
                f"seed={args.seed}",
                f"load_checkpoint={args.checkpoint.resolve()}",
                "resume_checkpoint_state=false",
                "+disable_compile=true",
            ],
        )
    return load_synced_config(hydra_config, rank=0, world_size=1)


def _ema_update(
    shadow: dict[str, torch.Tensor],
    predictor: torch.nn.Module,
    rate: float,
) -> None:
    with torch.no_grad():
        for name, parameter in predictor.named_parameters():
            shadow[name].lerp_(parameter.detach(), 1.0 - rate)


def _snapshot_state(
    model: torch.nn.Module,
    predictor_prefix: str,
    ema: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    state = {}
    for name, value in model.state_dict().items():
        critic_name = name.removeprefix(predictor_prefix)
        source = (
            ema[critic_name]
            if name.startswith(predictor_prefix) and critic_name in ema
            else value
        )
        state[name] = source.detach().cpu().clone()
    return state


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


def main() -> int:
    args = _args()
    if not torch.cuda.is_available():
        raise RuntimeError("structure-critic training requires CUDA")
    if not 0.0 <= args.ema_rate < 1.0:
        raise ValueError("ema-rate must be in [0, 1)")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        raise ValueError("invalid optimizer hyperparameters")
    checkpoint = args.checkpoint.resolve()
    data_path = args.data_path.resolve()
    output_dir = args.output_dir.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not (data_path / "train" / "dataset.json").is_file():
        raise FileNotFoundError(data_path / "train" / "dataset.json")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    snapshot_steps = _parse_snapshot_steps(args.snapshot_steps, args.max_steps)

    os.environ.setdefault("DRM_ALLOW_ADAMW_FALLBACK", "1")
    os.environ["DISABLE_COMPILE"] = "1"
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    config = _compose_config(args)
    train_loader, metadata = create_dataloader(
        config,
        split="train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        # Small suites can yield fewer than one optimizer batch per nominal
        # epoch after grouping. Provision a conservative horizon and stop at
        # max_steps below instead of silently under-training low-support tasks.
        epochs_per_iter=max(2000, args.max_steps * 2),
        global_batch_size=args.global_batch_size,
    )
    model, unused_optimizers, _unused_lrs, _payload = create_model(
        config,
        metadata,
        rank=0,
        world_size=1,
    )
    del unused_optimizers, _unused_lrs, _payload
    base_model = _get_base_model(model)
    core = getattr(base_model, "core", None)
    predictor = getattr(core, "basic_structure_predictor", None)
    if predictor is None:
        raise RuntimeError("configured model has no basic-structure predictor")

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in predictor.parameters():
        parameter.requires_grad_(True)
    trainable_names = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if not trainable_names or any("basic_structure_predictor" not in name for name in trainable_names):
        raise AssertionError("only basic-structure predictor parameters may be trainable")

    predictor_prefix = next(
        name[: name.index("basic_structure_predictor") + len("basic_structure_predictor") + 1]
        for name in model.state_dict()
        if "basic_structure_predictor" in name
    )
    frozen_initial = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if "basic_structure_predictor" not in name
    }
    optimizer = torch.optim.AdamW(
        predictor.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    ema = {
        name: parameter.detach().clone()
        for name, parameter in predictor.named_parameters()
    }

    model.eval()
    predictor.train()
    started = time.monotonic()
    history: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    step = 0
    for _set_name, batch, effective_batch_size in train_loader:
        if step >= args.max_steps:
            break
        step += 1
        batch = {key: value.cuda() for key, value in batch.items()}
        with torch.no_grad():
            task_prefix = core.encode_task(batch)
            if task_prefix is None:
                task_vector = torch.zeros(
                    batch["inputs"].shape[0],
                    base_model.config.hidden_size,
                    device=batch["inputs"].device,
                    dtype=core.forward_dtype,
                )
            else:
                task_vector = task_prefix[:, 0].detach()

        predictions = predictor(batch["inputs"], task_vector)
        loss, diagnostics = basic_structure_loss(
            predictions,
            batch["inputs"],
            batch["labels"],
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
        optimizer.step()
        _ema_update(ema, predictor, args.ema_rate)

        row = {
            "step": step,
            "loss": float(loss.detach()),
            "gradient_norm": float(gradient_norm),
            "effective_batch_size": int(effective_batch_size),
            **{name: float(value) for name, value in diagnostics.items()},
        }
        if step == 1 or step % args.log_every == 0 or step in snapshot_steps:
            history.append(row)
            print(
                "[critic] "
                f"step={step}/{args.max_steps} loss={row['loss']:.6f} "
                f"dimension_accuracy={row['structure_dimension_accuracy']:.4f} "
                f"palette_accuracy={row['structure_palette_accuracy']:.4f}",
                flush=True,
            )

        if step in snapshot_steps:
            snapshot = output_dir / f"step_{step}"
            state = _snapshot_state(model, predictor_prefix, ema)
            payload = {
                "format_version": 2,
                "stage": "frozen_support_conditioned_structure_critic",
                "step": step,
                "total_steps": args.max_steps,
                "model_state_dict": state,
                "optimizer_state_dicts": [],
                "config": _jsonable(config.model_dump()),
                "generator_source_checkpoint": str(checkpoint),
                "critic_training": {
                    "query_labels_used": False,
                    "generator_frozen": True,
                    "support_encoder_frozen": True,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "ema_rate": args.ema_rate,
                    "global_batch_size": args.global_batch_size,
                    "seed": args.seed,
                },
            }
            _atomic_torch_save(payload, snapshot)
            snapshots.append({"step": step, "checkpoint": str(snapshot)})
            del state, payload

    if step != args.max_steps:
        raise RuntimeError(f"training loader ended at step {step}/{args.max_steps}")
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    final_state = model.state_dict()
    changed_frozen = [
        name
        for name, initial in frozen_initial.items()
        if not torch.equal(initial, final_state[name].detach().cpu())
    ]
    if changed_frozen:
        raise AssertionError(f"frozen generator tensors changed: {changed_frozen[:5]}")

    report = {
        "format_version": 1,
        "stage": "frozen_support_conditioned_structure_critic",
        "source_checkpoint": str(checkpoint),
        "data_path": str(data_path),
        "optimizer_steps": step,
        "training_examples": step * args.global_batch_size,
        "elapsed_seconds": elapsed,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / (1024**3),
        "generator_tensors_preserved": True,
        "query_labels_used": False,
        "trainable_parameters": sum(parameter.numel() for parameter in predictor.parameters()),
        "snapshots": snapshots,
        "history": history,
    }
    _atomic_write(
        output_dir / "critic_training_report.json",
        json.dumps(report, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
