
#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import List, Optional

import numpy as np
import torch
import torch.distributed as dist
from hydra import compose, initialize, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from pretrain import (
    PretrainConfig,
    TrainState,
    create_dataloader,
    create_evaluators,
    create_model,
    evaluate,
    load_synced_config,
)
from models.inference_perturbations import apply_fixed_recurrent_parameter_noise


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run evaluation for a checkpoint using the same pipeline as training."
    )
    parser.add_argument(
        "--config-path",
        default="configs",
        help="Directory that contains the Hydra config (default: %(default)s).",
    )
    parser.add_argument(
        "--config-name",
        default="cfg_pretrain",
        help="Config name to compose (default: %(default)s).",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "test"],
        help="Dataset split to evaluate. Use 'train' to evaluate on the training split (default: %(default)s).",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint path to load. Overrides config.load_checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for saving evaluation artifacts (metrics, submissions, predictions). "
        "Overrides config.checkpoint_path. Defaults to the config value.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Override the step number associated with the checkpoint for logging and artifact naming.",
    )
    parser.add_argument(
        "--skip-evaluators",
        action="store_true",
        help="Skip custom evaluators (e.g., ARC submission generation).",
    )
    parser.add_argument(
        "--parameter-noise-relative-std",
        type=float,
        default=0.0,
        help=(
            "Inference-only Gaussian parameter noise, scaled by each recurrent "
            "transformer matrix's RMS and held fixed for the whole evaluation."
        ),
    )
    parser.add_argument(
        "--parameter-noise-seed",
        type=int,
        default=None,
        help=(
            "Seed for fixed recurrent parameter noise. Defaults to the composed "
            "evaluation seed."
        ),
    )

    known_args, hydra_overrides = parser.parse_known_args()
    setattr(known_args, "hydra_overrides", hydra_overrides)
    return known_args


def _compose_config(args: argparse.Namespace) -> DictConfig:
    config_path = Path(args.config_path)
    context = (
        initialize_config_dir(config_dir=str(config_path), version_base=None)
        if config_path.is_absolute()
        else initialize(config_path=args.config_path, version_base=None)
    )
    with context:
        return compose(config_name=args.config_name, overrides=args.hydra_overrides)


def _ensure_distributed() -> tuple[int, int, Optional[dist.ProcessGroup]]:
    rank = 0
    world_size = 1
    cpu_group = None

    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

        cpu_group = dist.new_group(backend="gloo")
        assert dist.get_rank(cpu_group) == rank and dist.get_world_size(cpu_group) == world_size

    return rank, world_size, cpu_group


def _infer_step(checkpoint_path: str) -> Optional[int]:
    base = os.path.basename(checkpoint_path.rstrip(os.sep))
    if base.startswith("step_"):
        try:
            return int(base.split("_")[-1])
        except ValueError:
            return None
    return None


def _create_eval_model(config, model_metadata, *, rank: int, world_size: int):
    model, _optimizers, _optimizer_lrs, checkpoint_payload = create_model(
        config,
        model_metadata,
        rank=rank,
        world_size=world_size,
    )
    del checkpoint_payload
    return model


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.ndim == 0 else value.tolist()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def main() -> int:
    args = _parse_args()
    hydra_config = _compose_config(args)

    rank, world_size, cpu_group = _ensure_distributed()

    config = load_synced_config(hydra_config, rank=rank, world_size=world_size)

    if args.checkpoint is not None:
        config.load_checkpoint = args.checkpoint
    if config.load_checkpoint is None:
        raise ValueError("No checkpoint provided. Use --checkpoint or set load_checkpoint=<path> in the config overrides.")

    if args.output_dir is not None:
        config.checkpoint_path = os.path.abspath(args.output_dir)
        # evaluate() derives artifact paths from run_name before falling back to
        # checkpoint_path.  load_synced_config() may already have generated a
        # random run name, so pin both fields to the requested destination.
        config.run_name = config.checkpoint_path
    elif config.checkpoint_path is None:
        ckpt_name = os.path.splitext(os.path.basename(config.load_checkpoint))[0]
        config.checkpoint_path = os.path.join("checkpoints", "eval", ckpt_name)

    os.makedirs(config.checkpoint_path, exist_ok=True)

    torch.random.manual_seed(config.seed + rank)

    try:
        eval_loader, eval_metadata = create_dataloader(
            config,
            split=args.split,
            rank=rank,
            world_size=world_size,
            test_set_mode=True,
            epochs_per_iter=1,
            global_batch_size=config.global_batch_size,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to create dataloader for split='{args.split}': {exc}") from exc

    # Build model shapes from train metadata, matching training-time create_model behavior.
    # Fallback to eval metadata when train split is unavailable.
    model_metadata = eval_metadata
    try:
        _train_loader, train_metadata = create_dataloader(
            config,
            split="train",
            rank=rank,
            world_size=world_size,
            test_set_mode=False,
            epochs_per_iter=1,
            global_batch_size=config.global_batch_size,
        )
        model_metadata = train_metadata
        del _train_loader
    except Exception as exc:
        if rank == 0:
            print(
                "Warning: could not load train metadata for model construction; "
                f"falling back to eval metadata ({exc})."
            )

    evaluators: List[object] = []
    if not args.skip_evaluators:
        try:
            evaluators = create_evaluators(config, eval_metadata)
        except Exception as exc:
            if rank == 0:
                print(f"Warning: failed to instantiate evaluators ({exc}); continuing without them.")

    step = args.step
    if step is None:
        step = _infer_step(config.load_checkpoint) or 0

    model = _create_eval_model(
        config,
        model_metadata,
        rank=rank,
        world_size=world_size,
    )
    parameter_noise_seed = (
        (
            config.eval_seed
            if config.eval_seed is not None
            else config.seed + step
        )
        if args.parameter_noise_seed is None
        else args.parameter_noise_seed
    )
    parameter_noise = apply_fixed_recurrent_parameter_noise(
        model,
        relative_std=args.parameter_noise_relative_std,
        seed=parameter_noise_seed,
    )
    model.eval()

    # Model construction initializes every parameter before loading the
    # checkpoint.  Architectures with different amounts of inactive storage
    # (for example, a routed bank and its exact compacted expert) therefore
    # consume different RNG amounts unless evaluation is reseeded here.  Keep
    # denoising randomness a property of the evaluation seed, not parameter
    # count, so functionally identical deployments can be compared exactly.
    torch.random.manual_seed(config.seed + rank)

    train_state = TrainState(
        model=model,
        optimizers=[],
        optimizer_lrs=[],
        carry=None,
        step=step,
        total_steps=step,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    evaluation_started = time.monotonic()
    metrics = evaluate(
        config=config,
        train_state=train_state,
        eval_loader=eval_loader,
        eval_metadata=eval_metadata,
        evaluators=evaluators,
        rank=rank,
        world_size=world_size,
        cpu_group=cpu_group,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    evaluation_seconds = time.monotonic() - evaluation_started
    benchmark = {
        "evaluation_seconds": evaluation_seconds,
        "parameter_noise": parameter_noise,
    }
    if config.structure_critic_checkpoints:
        benchmark.update(
            {
                "structure_critic_members": len(config.structure_critic_checkpoints),
                "shared_generator_pass": True,
            }
        )
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        benchmark.update(
            {
                "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / (1024**3),
                "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / (1024**3),
            }
        )

    if rank == 0:
        if metrics:
            print("Evaluation metrics:")
            for key, value in metrics.items():
                if isinstance(value, dict):
                    for inner_key, inner_value in value.items():
                        print(f"  {key}/{inner_key}: {inner_value}")
                else:
                    print(f"  {key}: {value}")
        else:
            print("Evaluation completed but no metrics were produced.")
        report_dir = os.path.join(config.checkpoint_path, f"step_{step}")
        os.makedirs(report_dir, exist_ok=True)
        with open(os.path.join(report_dir, "metrics.json"), "w", encoding="utf-8") as handle:
            json.dump(
                _jsonable(
                    {
                        "checkpoint": config.load_checkpoint,
                        "step": step,
                        "split": args.split,
                        "metrics": metrics,
                        "benchmark": benchmark,
                    }
                ),
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")

    if dist.is_initialized():
        dist.destroy_process_group()

    return 0


if __name__ == "__main__":
    sys.exit(main())
