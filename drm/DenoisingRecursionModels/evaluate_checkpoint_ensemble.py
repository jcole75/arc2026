
#!/usr/bin/env python3

import argparse
import json
import os
import sys
from typing import List, Optional

import numpy as np
import torch
import torch.distributed as dist
from hydra import compose, initialize
from omegaconf import DictConfig

from pretrain import (
    TrainState,
    create_dataloader,
    create_evaluators,
    create_model,
    evaluate,
    load_synced_config,
    query_labels_available_for_data_paths,
)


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
        "--checkpoint-list",
        nargs="+",
        required=True,
        help=(
            "One or more checkpoint paths to ensemble. "
            "Evaluation runs sequentially over these checkpoints while reusing evaluator state."
        ),
    )
    parser.add_argument(
        "--data-path-list",
        nargs="+",
        default=None,
        help=(
            "Optional dataset path per checkpoint. This permits disjoint-view "
            "ensembles while preserving one shared evaluator candidate pool."
        ),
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

    known_args, hydra_overrides = parser.parse_known_args()
    setattr(known_args, "hydra_overrides", hydra_overrides)
    return known_args


def _compose_config(args: argparse.Namespace) -> DictConfig:
    with initialize(config_path=args.config_path, version_base=None):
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

def _normalize_checkpoint_list(values: List[str]) -> List[str]:
    checkpoints: List[str] = []
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                checkpoints.append(part)

    if not checkpoints:
        raise ValueError("Empty --checkpoint-list.")

    return checkpoints


def _normalize_data_path_list(values: Optional[List[str]]) -> Optional[List[str]]:
    if values is None:
        return None
    paths: List[str] = []
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                paths.append(os.path.abspath(part))
    if not paths:
        raise ValueError("Empty --data-path-list.")
    return paths

def _infer_step(checkpoint_path: str) -> Optional[int]:
    base = os.path.basename(checkpoint_path.rstrip(os.sep))
    if base.startswith("step_"):
        try:
            return int(base.split("_")[-1])
        except ValueError:
            return None
    return None


def _resolve_checkpoint_step(
    checkpoint_path: str,
    *,
    override: Optional[int],
    checkpoint_count: int,
) -> int:
    if override is not None:
        if checkpoint_count != 1:
            raise ValueError("--step is only supported for a single checkpoint")
        return override
    inferred = _infer_step(checkpoint_path)
    if inferred is None:
        raise ValueError(
            f"Could not infer step from checkpoint path: {checkpoint_path}. "
            "Provide --step for a single checkpoint."
        )
    return inferred


def _create_evaluators_or_raise(config, eval_metadata) -> List[object]:
    try:
        return create_evaluators(config, eval_metadata)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to instantiate evaluators: {exc}"
        ) from exc


def _rebind_evaluators(
    evaluators: List[object], data_path: str, eval_metadata
) -> None:
    for evaluator in evaluators:
        rebind = getattr(evaluator, "rebind_data_path", None)
        if not callable(rebind):
            raise TypeError(
                f"evaluator {type(evaluator).__name__} cannot rebind a data path"
            )
        rebind(data_path, eval_metadata)


def _print_metrics(title: str, metrics: Optional[dict]) -> None:
    print(f"\n{title}", flush=True)

    if not metrics:
        print("  No metrics produced.", flush=True)
        return

    for key, value in metrics.items():
        if isinstance(value, dict):
            for inner_key, inner_value in value.items():
                print(f"  {key}/{inner_key}: {inner_value}", flush=True)
        else:
            print(f"  {key}: {value}", flush=True)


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


def _create_eval_model(config, model_metadata, *, rank: int, world_size: int):
    model, _optimizers, _optimizer_lrs, checkpoint_payload = create_model(
        config,
        model_metadata,
        rank=rank,
        world_size=world_size,
    )
    del checkpoint_payload
    return model


def main() -> int:
    args = _parse_args()
    hydra_config = _compose_config(args)

    rank, world_size, cpu_group = _ensure_distributed()

    config = load_synced_config(hydra_config, rank=rank, world_size=world_size)

    checkpoint_list = _normalize_checkpoint_list(args.checkpoint_list)
    data_path_list = _normalize_data_path_list(args.data_path_list)
    if data_path_list is not None:
        if len(data_path_list) != len(checkpoint_list):
            raise ValueError(
                "--data-path-list must contain exactly one path per checkpoint"
            )
        config.data_paths = [data_path_list[0]]
        config.data_paths_test = [data_path_list[0]]

    if args.output_dir is not None:
        config.checkpoint_path = os.path.abspath(args.output_dir)
        # Keep evaluator submissions/metrics under --output-dir even when
        # load_synced_config() generated a random run name.
        config.run_name = config.checkpoint_path
    elif config.checkpoint_path is None:
        first_ckpt_name = os.path.splitext(os.path.basename(checkpoint_list[0]))[0]
        last_ckpt_name = os.path.splitext(os.path.basename(checkpoint_list[-1]))[0]
        config.checkpoint_path = os.path.join(
            "checkpoints",
            "eval_ensemble",
            f"{first_ckpt_name}_to_{last_ckpt_name}",
        )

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
        evaluators = _create_evaluators_or_raise(config, eval_metadata)

    query_labels_available = (
        query_labels_available_for_data_paths(
            config.data_paths_test or config.data_paths
        )
        if args.split == "test"
        else True
    )

    metrics = None
    last_step = 0

    for ensemble_idx, checkpoint_path in enumerate(checkpoint_list):
        if data_path_list is not None and ensemble_idx > 0:
            config.data_paths = [data_path_list[ensemble_idx]]
            config.data_paths_test = [data_path_list[ensemble_idx]]
            eval_loader, current_eval_metadata = create_dataloader(
                config,
                split=args.split,
                rank=rank,
                world_size=world_size,
                test_set_mode=True,
                epochs_per_iter=1,
                global_batch_size=config.global_batch_size,
            )
            if (
                current_eval_metadata.blank_identifier_id
                != eval_metadata.blank_identifier_id
            ):
                raise ValueError(
                    "per-checkpoint datasets have incompatible identifier metadata"
                )
            current_query_labels_available = (
                query_labels_available_for_data_paths(
                    [data_path_list[ensemble_idx]]
                )
                if args.split == "test"
                else True
            )
            if current_query_labels_available != query_labels_available:
                raise ValueError(
                    "per-checkpoint datasets change query-label availability"
                )
            if evaluators:
                _rebind_evaluators(
                    evaluators,
                    data_path_list[ensemble_idx],
                    current_eval_metadata,
                )
            eval_metadata = current_eval_metadata
            current_model_metadata = current_eval_metadata
            try:
                _train_loader, current_train_metadata = create_dataloader(
                    config,
                    split="train",
                    rank=rank,
                    world_size=world_size,
                    test_set_mode=False,
                    epochs_per_iter=1,
                    global_batch_size=config.global_batch_size,
                )
                current_model_metadata = current_train_metadata
                del _train_loader
            except Exception as exc:
                if rank == 0:
                    print(
                        "Warning: could not load train metadata for rebound "
                        "model construction; falling back to eval metadata "
                        f"({exc})."
                    )
            model_metadata = current_model_metadata

        step = _resolve_checkpoint_step(
            checkpoint_path,
            override=args.step,
            checkpoint_count=len(checkpoint_list),
        )
        last_step = step

        if rank == 0:
            print(
                f"\nEvaluating checkpoint "
                f"{ensemble_idx + 1}/{len(checkpoint_list)}: {checkpoint_path} "
                f"(step={step})"
            )

        config.load_checkpoint = checkpoint_path

        model = _create_eval_model(
            config,
            model_metadata,
            rank=rank,
            world_size=world_size,
        )
        model.eval()

        train_state = TrainState(
            model=model,
            optimizers=[],
            optimizer_lrs=[],
            carry=None,
            step=step,
            total_steps=step,
        )

        metrics = evaluate(
            config=config,
            train_state=train_state,
            eval_loader=eval_loader,
            eval_metadata=eval_metadata,
            evaluators=evaluators,
            rank=rank,
            world_size=world_size,
            cpu_group=cpu_group,
            query_labels_available=query_labels_available,
        )

        if rank == 0:
            _print_metrics(
                f"Ensemble metrics after checkpoint "
                f"{ensemble_idx + 1}/{len(checkpoint_list)}: {checkpoint_path} "
                f"(step={step})",
                metrics,
            )

        # Free this checkpoint before loading the next one
        del train_state
        del model
        torch.cuda.empty_cache()

    if rank == 0:
        if metrics:
            _print_metrics("Final ensemble metrics:", metrics)
        else:
            print("Evaluation completed but no final metrics were produced.")
        report_dir = os.path.join(config.checkpoint_path, f"step_{last_step}")
        os.makedirs(report_dir, exist_ok=True)
        with open(os.path.join(report_dir, "ensemble_metrics.json"), "w", encoding="utf-8") as handle:
            json.dump(
                _jsonable(
                    {
                        "checkpoints": checkpoint_list,
                        "checkpoint_count": len(checkpoint_list),
                        "data_paths": data_path_list,
                        "split": args.split,
                        "query_labels_available": query_labels_available,
                        "metrics": metrics,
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
