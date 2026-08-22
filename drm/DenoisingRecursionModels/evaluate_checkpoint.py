
#!/usr/bin/env python3

import argparse
import hashlib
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
from models.inference_perturbations import apply_fixed_recurrent_parameter_noise
from models.inference_weight_noise_schedule import CleanTailWeightNoiseSchedule
from models.drm_rl import (
    load_prism_quality_head_checkpoint,
    load_revocable_scheduler_checkpoint,
    load_xflow_step_policy_checkpoint,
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
    parser.add_argument(
        "--revocable-scheduler-checkpoint",
        default=None,
        help=(
            "Standalone frozen-DRM remasking-policy checkpoint. Its recorded "
            "source SHA-256 must match --checkpoint."
        ),
    )
    parser.add_argument(
        "--xflow-policy-checkpoint",
        default=None,
        help=(
            "Standalone frozen-DRM x-flow step-size policy checkpoint. Its "
            "recorded source SHA-256 must match --checkpoint."
        ),
    )
    parser.add_argument(
        "--prism-quality-head-checkpoint",
        default=None,
        help=(
            "Standalone frozen-DRM PRISM scalar-quality head. Its recorded "
            "source SHA-256 must match --checkpoint."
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


def _optional_drm_inference_metadata(arch: object) -> dict[str, object]:
    """Describe optional DRM inference features for historical configs.

    ``ArchConfig`` permits stage-local extension keys. Checkpoints/configs
    written before a feature was introduced therefore legitimately omit that
    attribute. Runtime model construction supplies its dataclass default; the
    report writer must apply the same default instead of crashing after an
    otherwise complete evaluation.
    """

    return {
        "drm_iddm": {
            "enabled": bool(getattr(arch, "diffusion_inference_iddm", False)),
            "lambda": float(
                getattr(arch, "diffusion_inference_iddm_lambda", 1.0)
            ),
            "transition": "hard_goal_stay_absorbing_mask_prior_flip",
        },
        "drm_running_confidence_remasking": {
            "enabled": bool(
                getattr(
                    arch,
                    "diffusion_inference_running_confidence_remasking",
                    False,
                )
            ),
            "state": "last_fill_token_and_confidence",
            "revocation": "global_lowest_running_confidence",
        },
        "drm_spatial_frontier": {
            "enabled": bool(
                getattr(
                    arch,
                    "diffusion_inference_spatial_frontier",
                    False,
                )
            ),
            "seed": "confidence_maxima_per_8_connected_predicted_component",
            "frontier": "minimum_chebyshev_radius_then_confidence",
            "cardinality": "historical_fixed_mask_schedule",
            "augmentation_symmetry": "D4_translation_and_color_permutation_equivariant",
        },
        "drm_stability_weighted_decoding": {
            "enabled": bool(
                getattr(
                    arch,
                    "diffusion_inference_stability_weighted_decoding",
                    False,
                )
            ),
            "penalty": float(
                getattr(arch, "diffusion_inference_stability_penalty", 5.0)
            ),
            "divergence": "KL(previous_clean_distribution||current_clean_distribution)",
            "score": "confidence*exp(-penalty*divergence)",
        },
        "drm_time_annealed_perturbation_sampling": {
            "enabled": bool(
                getattr(
                    arch,
                    "diffusion_inference_time_annealed_perturbation",
                    False,
                )
            ),
            "maximum_scale": float(
                getattr(arch, "diffusion_inference_taps_maximum_scale", 0.2)
            ),
            "mixing_coefficient": float(
                getattr(
                    arch,
                    "diffusion_inference_taps_mixing_coefficient",
                    0.9,
                )
            ),
            "start_remaining_fraction": float(
                getattr(
                    arch,
                    "diffusion_inference_taps_start_remaining_fraction",
                    0.9,
                )
            ),
            "end_remaining_fraction": float(
                getattr(
                    arch,
                    "diffusion_inference_taps_end_remaining_fraction",
                    0.3,
                )
            ),
            "schedule": str(
                getattr(arch, "diffusion_inference_taps_schedule", "cosine")
            ),
            "quality_guards": (
                "per_example_mean_std_rescale_and_per_token_norm_projection"
            ),
        },
    }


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


def _create_evaluators_or_raise(config, eval_metadata) -> List[object]:
    try:
        return create_evaluators(config, eval_metadata)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to instantiate evaluators: {exc}"
        ) from exc


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _base_model(wrapped_model: torch.nn.Module) -> torch.nn.Module:
    model = getattr(wrapped_model, "_orig_mod", wrapped_model)
    model = getattr(model, "model", model)
    if not hasattr(model, "set_revocable_scheduler"):
        raise TypeError("evaluation model does not support a revocable scheduler")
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


def _atomic_write_json(path: str | Path, payload) -> None:
    """Publish one complete JSON artifact or preserve the prior artifact."""
    destination = Path(path)
    temporary = destination.with_name(
        destination.name + f".tmp-{os.getpid()}"
    )
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(
                _jsonable(payload),
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    args = _parse_args()
    if (
        args.revocable_scheduler_checkpoint is not None
        and args.xflow_policy_checkpoint is not None
    ):
        raise ValueError("revocable and x-flow scheduler checkpoints are exclusive")
    if (
        args.prism_quality_head_checkpoint is not None
        and args.xflow_policy_checkpoint is not None
    ):
        raise ValueError("PRISM refinement and x-flow decoding are exclusive")
    hydra_config = _compose_config(args)

    rank, world_size, cpu_group = _ensure_distributed()

    config = load_synced_config(hydra_config, rank=rank, world_size=world_size)

    if (
        args.parameter_noise_relative_std > 0
        and config.eval_drm_recurrent_weight_noise_relative_std > 0
    ):
        raise ValueError(
            "fixed whole-rollout parameter noise and scheduled inference "
            "weight noise are mutually exclusive"
        )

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
        evaluators = _create_evaluators_or_raise(config, eval_metadata)

    query_labels_available = (
        query_labels_available_for_data_paths(
            config.data_paths_test or config.data_paths
        )
        if args.split == "test"
        else True
    )

    step = args.step
    if step is None:
        step = _infer_step(config.load_checkpoint) or 0

    model = _create_eval_model(
        config,
        model_metadata,
        rank=rank,
        world_size=world_size,
    )
    scheduler_head = None
    scheduler_payload = None
    scheduler_report = {"enabled": False}
    if args.revocable_scheduler_checkpoint is not None:
        scheduler_path = Path(args.revocable_scheduler_checkpoint).resolve()
        scheduler_head, scheduler_payload = load_revocable_scheduler_checkpoint(
            scheduler_path,
            map_location="cpu",
        )
        source_sha256 = _sha256(config.load_checkpoint)
        if scheduler_payload["source_checkpoint_sha256"] != source_sha256:
            raise ValueError(
                "revocable scheduler source SHA-256 does not match evaluated DRM"
            )
        scheduler_report = {
            "enabled": True,
            "checkpoint": str(scheduler_path),
            "checkpoint_sha256": _sha256(scheduler_path),
            "source_checkpoint_sha256": source_sha256,
            "feature_schema": scheduler_payload["feature_schema"],
            "policy_semantics": scheduler_payload["policy_semantics"],
            "scheduler_config": scheduler_payload["scheduler_config"],
        }
    xflow_policy = None
    xflow_policy_report = {"enabled": False}
    if args.xflow_policy_checkpoint is not None:
        if not config.eval_drm_xflow:
            raise ValueError("an x-flow policy checkpoint requires eval_drm_xflow=true")
        xflow_path = Path(args.xflow_policy_checkpoint).resolve()
        xflow_policy, xflow_payload = load_xflow_step_policy_checkpoint(
            xflow_path,
            map_location="cpu",
        )
        source_sha256 = _sha256(config.load_checkpoint)
        if xflow_payload["source_checkpoint_sha256"] != source_sha256:
            raise ValueError(
                "x-flow policy source SHA-256 does not match evaluated DRM"
            )
        policy_interpolation = xflow_payload["policy_config"].get(
            "interpolation",
            "linear",
        )
        if policy_interpolation != config.eval_drm_xflow_interpolation:
            raise ValueError(
                "x-flow policy interpolation does not match evaluated decoder"
            )
        xflow_policy_report = {
            "enabled": True,
            "checkpoint": str(xflow_path),
            "checkpoint_sha256": _sha256(xflow_path),
            "source_checkpoint_sha256": source_sha256,
            "feature_schema": xflow_payload["feature_schema"],
            "policy_semantics": xflow_payload["policy_semantics"],
            "policy_config": xflow_payload["policy_config"],
        }
    prism_quality_head = None
    prism_quality_report = {"enabled": False}
    scheduler_requires_quality = bool(
        scheduler_payload is not None
        and scheduler_payload.get("feature_schema", [])
        and scheduler_payload["feature_schema"][-1]
        == "remedi_confidence_probability"
    )
    if args.prism_quality_head_checkpoint is not None:
        if (
            config.eval_drm_refinement_mask_mode not in {
                "prism_quality",
                "stochastic_prism_quality",
            }
            and not scheduler_requires_quality
        ):
            raise ValueError(
                "a quality checkpoint requires a PRISM refinement mode or a "
                "RemeDi-prior scheduler"
            )
        prism_path = Path(args.prism_quality_head_checkpoint).resolve()
        prism_quality_head, prism_payload = load_prism_quality_head_checkpoint(
            prism_path,
            map_location="cpu",
        )
        source_sha256 = _sha256(config.load_checkpoint)
        if prism_payload["source_checkpoint_sha256"] != source_sha256:
            raise ValueError(
                "PRISM quality source SHA-256 does not match evaluated DRM"
            )
        prism_checkpoint_sha256 = _sha256(prism_path)
        if (
            scheduler_requires_quality
            and prism_checkpoint_sha256
            != scheduler_payload["quality_head_checkpoint_sha256"]
        ):
            raise ValueError(
                "RemeDi scheduler quality-head SHA-256 does not match evaluation"
            )
        prism_quality_report = {
            "enabled": True,
            "checkpoint": str(prism_path),
            "checkpoint_sha256": prism_checkpoint_sha256,
            "source_checkpoint_sha256": source_sha256,
            "quality_target": prism_payload["quality_target"],
            "quality_head_config": prism_payload["quality_head_config"],
            "used_by_revocable_scheduler": scheduler_requires_quality,
        }
    elif scheduler_requires_quality:
        raise ValueError(
            "RemeDi-prior scheduler requires --prism-quality-head-checkpoint"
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
    if scheduler_head is not None:
        base_model = _base_model(model)
        scheduler_device = next(base_model.parameters()).device
        base_model.set_revocable_scheduler(scheduler_head.to(scheduler_device))
    if xflow_policy is not None:
        base_model = _base_model(model)
        policy_device = next(base_model.parameters()).device
        base_model.set_xflow_step_policy(xflow_policy.to(policy_device))
    if prism_quality_head is not None:
        base_model = _base_model(model)
        quality_device = next(base_model.parameters()).device
        base_model.set_prism_quality_head(
            prism_quality_head.to(quality_device)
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
        query_labels_available=query_labels_available,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    evaluation_seconds = time.monotonic() - evaluation_started
    benchmark = {
        "evaluation_seconds": evaluation_seconds,
        "query_labels_available": query_labels_available,
        "parameter_noise": parameter_noise,
        "scheduled_recurrent_weight_noise": (
            CleanTailWeightNoiseSchedule(
                relative_std=float(
                    config.eval_drm_recurrent_weight_noise_relative_std
                ),
                seed=int(
                    config.eval_drm_recurrent_weight_noise_seed
                    if config.eval_drm_recurrent_weight_noise_seed is not None
                    else (
                        config.eval_seed
                        if config.eval_seed is not None
                        else config.seed + step
                    )
                ),
                hold_calls=int(config.eval_drm_recurrent_weight_noise_hold_calls),
                anneal_calls=int(
                    config.eval_drm_recurrent_weight_noise_anneal_calls
                ),
                total_calls=(
                    int(config.arch.diffusion_num_inference_steps)
                    * (1 + int(config.eval_drm_refinement_passes))
                    + int(config.eval_drm_refinement_score_pass)
                ),
                scope=str(config.eval_drm_recurrent_weight_noise_scope),
            ).as_dict()
            if config.eval_drm_recurrent_weight_noise_relative_std > 0
            else {"enabled": False}
        ),
        "revocable_scheduler": scheduler_report,
        "xflow_step_policy": xflow_policy_report,
        "prism_quality_head": prism_quality_report,
        "diffusion_num_inference_steps": int(
            config.arch.diffusion_num_inference_steps
        ),
        "drm_refinement": {
            "passes": int(config.eval_drm_refinement_passes),
            "initial_mask_fraction": float(
                config.eval_drm_refinement_initial_mask_fraction
            ),
            "mask_mode": str(config.eval_drm_refinement_mask_mode),
            "score_pass": bool(config.eval_drm_refinement_score_pass),
            "sampling_temperature": float(
                config.eval_drm_refinement_sampling_temperature
            ),
            "total_model_calls_per_view": int(
                config.arch.diffusion_num_inference_steps
            )
            * (1 + int(config.eval_drm_refinement_passes))
                + int(config.eval_drm_refinement_score_pass),
        },
        **_optional_drm_inference_metadata(config.arch),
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
        _atomic_write_json(
            os.path.join(report_dir, "metrics.json"),
            {
                "checkpoint": config.load_checkpoint,
                "step": step,
                "split": args.split,
                "metrics": metrics,
                "benchmark": benchmark,
            },
        )

    if dist.is_initialized():
        dist.destroy_process_group()

    return 0


if __name__ == "__main__":
    sys.exit(main())
