#!/usr/bin/env python3
"""Run a fresh DRM ARC fine-tuning stage from a source checkpoint.

This stage intentionally stops after writing the EMA-adapted checkpoint.  Run
``evaluate_checkpoint.py`` (or the checkpoint-ensemble evaluator) separately
so AIRV aggregation remains reproducible and restartable.

Full-weight adaptation remains the default.  A repeatable
``--trainable-parameter-substring`` option supports mechanism-only warm-up
stages while preserving the same checkpoint, EMA, timing, and reporting path.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any


try:
    import resource
except ImportError:  # Windows does not provide the Unix resource module.
    resource = None  # type: ignore[assignment]

from hydra import compose, initialize, initialize_config_dir
from models.ema import EMAHelper
import numpy as np
from drm_optimizers import make_dense_optimizer
from pretrain import (
    TrainState,
    _get_base_model,
    create_dataloader,
    create_model,
    load_synced_config,
    train_batch,
)
import torch
import wandb
import yaml


REPORT_FORMAT_VERSION = 1
ADAPTED_CHECKPOINT_FORMAT_VERSION = 2
PAPER_EMA_RATE = 0.999
TRAINING_STATE_FORMAT_VERSION = 3


def _enable_deterministic_cuda(*, sdpa_backend: str = "math") -> dict[str, Any]:
    """Select deterministic CUDA kernels for reproducible TTT updates.

    The default SDPA backend may use nondeterministic fused backward kernels.
    Tiny gradient differences are enough to send full-weight ARC adaptation
    down a different trajectory, even when the seed, checkpoint, and batches
    are identical.  Deterministic TTT therefore uses the math SDPA backend and
    PyTorch's strict deterministic-algorithm checks.
    """

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if sdpa_backend not in {"math", "flash"}:
        raise ValueError("deterministic SDPA backend must be 'math' or 'flash'")
    torch.backends.cuda.enable_flash_sdp(sdpa_backend == "flash")
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(sdpa_backend == "math")
    return {
        "enabled": True,
        "sdpa_backend": sdpa_backend,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "flash_sdp": bool(torch.backends.cuda.flash_sdp_enabled()),
        "mem_efficient_sdp": bool(
            torch.backends.cuda.mem_efficient_sdp_enabled()
        ),
        "math_sdp": bool(torch.backends.cuda.math_sdp_enabled()),
        "strict_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
    }


@dataclass
class DataloaderResumeProgress:
    """Mutable accounting for deterministic dataloader prefix regeneration."""

    requested_batches: int
    skipped_batches: int = 0
    completed_chunks: int = 0


class _LogicalBatchMicrobatchLoader:
    """Slice fully materialized logical batches into optimizer microbatches.

    ARC batch construction is semantic: the configured batch size controls
    task-family packing, online augmentation, and leave-one-out support
    context.  Building several small dataloader batches and accumulating their
    gradients therefore does *not* reproduce one larger optimizer batch.  This
    adapter keeps the underlying loader at the logical optimizer batch size
    and slices only after those dataset-side operations are complete.
    """

    def __init__(
        self,
        dataloader: Any,
        *,
        microbatch_size: int,
        accumulation_steps: int,
    ) -> None:
        self._dataloader = dataloader
        self._microbatch_size = int(microbatch_size)
        self._accumulation_steps = int(accumulation_steps)
        self.logical_batch_size = self._microbatch_size * self._accumulation_steps
        if self._microbatch_size <= 0 or self._accumulation_steps <= 0:
            raise ValueError("microbatch size and accumulation steps must be positive")

    def __iter__(self) -> Iterator[tuple[str, dict[str, Any], int]]:
        for set_name, logical_batch, effective_batch_size in self._dataloader:
            if int(effective_batch_size) != self.logical_batch_size:
                raise ValueError(
                    "logical training batch is not full: "
                    f"expected={self.logical_batch_size} "
                    f"actual={effective_batch_size}"
                )
            leading_sizes = {
                int(value.shape[0])
                for value in logical_batch.values()
                if hasattr(value, "shape") and len(value.shape) > 0
            }
            if leading_sizes != {self.logical_batch_size}:
                raise ValueError(
                    "logical training tensors do not share the optimizer batch "
                    f"dimension: expected={self.logical_batch_size} "
                    f"actual={sorted(leading_sizes)}"
                )
            for accumulation_index in range(self._accumulation_steps):
                start = accumulation_index * self._microbatch_size
                end = start + self._microbatch_size
                yield (
                    set_name,
                    {key: value[start:end] for key, value in logical_batch.items()},
                    self._microbatch_size,
                )


class _DeferredOptimizer:
    """Expose an optimizer while deferring its step and gradient reset."""

    def __init__(self, optimizer: Any):
        self._optimizer = optimizer

    @property
    def param_groups(self):
        return self._optimizer.param_groups

    def step(self, *args, **kwargs):
        return None

    def zero_grad(self, *args, **kwargs):
        return None

    def __getattr__(self, name: str):
        return getattr(self._optimizer, name)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _ema_rate(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed < 1.0:
        raise argparse.ArgumentTypeError("must be in [0, 1)")
    return parsed


def _is_measured_update(*, current_step: int, timing_start_step: int) -> bool:
    """Return whether the next optimizer update belongs to the timing window."""

    return current_step >= timing_start_step


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Source pretrained checkpoint.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for the adapted EMA checkpoint and JSON report.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Override both data_paths and data_paths_test in the composed config.",
    )
    parser.add_argument("--config-path", default="configs")
    parser.add_argument("--config-name", default="cfg_full_ttt_airv_eval")
    parser.add_argument(
        "--adapt-epochs",
        type=_positive_int,
        default=None,
        help="Override the paper-scale 300,000 adaptation epochs.",
    )
    parser.add_argument(
        "--max-steps",
        type=_positive_int,
        default=None,
        help="Stop after this many fresh-stage optimizer steps.",
    )
    parser.add_argument(
        "--online-steps",
        type=_positive_int,
        default=None,
        help=(
            "Run this many dynamic-online TTT updates with complete task groups "
            "and leave-one-support-pair-out context. This is a step budget, not "
            "multiple epochs over materialized augmented records."
        ),
    )
    parser.add_argument(
        "--timing-warmup-steps",
        type=_nonnegative_int,
        default=0,
        help=(
            "Exclude this many invocation-local optimizer updates from the "
            "synchronized throughput timing window."
        ),
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=_positive_int,
        default=1,
        help=(
            "Accumulate this many dataloader microbatches before each optimizer "
            "update. LR, EMA, checkpoint, and max-step schedules remain indexed "
            "by optimizer update."
        ),
    )
    parser.add_argument(
        "--record-step-timings",
        action="store_true",
        help=(
            "Record asynchronous CUDA-event durations for every measured "
            "optimizer update; intended for short throughput screens."
        ),
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help=(
            "Require deterministic CUDA training kernels and disable fused "
            "SDPA backends. Intended for reproducible full-weight TTT."
        ),
    )
    parser.add_argument(
        "--deterministic-sdpa-backend",
        choices=("math", "flash"),
        default="math",
        help=(
            "Attention backend used with --deterministic. Math is the strict "
            "fallback; flash retains the historical forward path when its "
            "backward is accepted by PyTorch's deterministic checks."
        ),
    )
    parser.add_argument("--log-every", type=_positive_int, default=25)
    parser.add_argument(
        "--ema-rate",
        type=_ema_rate,
        default=PAPER_EMA_RATE,
        help=(
            "EMA decay for the adapted inference checkpoint. The paper default "
            "is 0.999; shorter architecture screens may use a faster decay."
        ),
    )
    parser.add_argument(
        "--checkpoint-every",
        type=_positive_int,
        default=1000,
        help="Write a resumable model/optimizer/EMA snapshot every N steps.",
    )
    parser.add_argument(
        "--recovery-keep",
        type=_positive_int,
        default=2,
        help="Number of periodic recovery snapshots to retain.",
    )
    parser.add_argument(
        "--ema-snapshot-every",
        type=_positive_int,
        default=None,
        help="Preserve an EMA inference checkpoint every N steps before the final step.",
    )
    parser.add_argument(
        "--ema-snapshot-steps",
        type=_positive_int,
        nargs="*",
        default=None,
        help="Preserve EMA inference checkpoints at these exact optimizer steps.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume from output-dir/latest_training_state.json when present, "
            "including the exact deterministic training-batch position."
        ),
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Explicit resumable training-state checkpoint.",
    )
    parser.add_argument(
        "--trainable-parameter-substring",
        action="append",
        default=[],
        help=(
            "Train only parameters whose names contain this text; may be "
            "repeated. By default every model parameter is trainable."
        ),
    )
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default="disabled",
    )
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-run-id", default=None)
    known, hydra_overrides = parser.parse_known_args(argv)
    known.hydra_overrides = hydra_overrides
    return known


def _compose_config(args: argparse.Namespace):
    config_path = Path(args.config_path)
    if config_path.is_absolute():
        with initialize_config_dir(config_dir=str(config_path), version_base=None):
            return compose(config_name=args.config_name, overrides=args.hydra_overrides)
    with initialize(config_path=args.config_path, version_base=None):
        return compose(config_name=args.config_name, overrides=args.hydra_overrides)


def _restrict_trainable_parameters(
    model: torch.nn.Module,
    substrings: Sequence[str],
) -> list[str]:
    """Freeze all parameters except names matching at least one substring."""

    if not substrings:
        return [name for name, _parameter in model.named_parameters()]
    if any(not substring for substring in substrings):
        raise ValueError("trainable parameter substrings cannot be empty")

    matched = {substring: False for substring in substrings}
    selected: list[str] = []
    for name, parameter in model.named_parameters():
        trainable = False
        for substring in substrings:
            if substring in name:
                matched[substring] = True
                trainable = True
        parameter.requires_grad_(trainable)
        if trainable:
            selected.append(name)
    missing = [substring for substring, found in matched.items() if not found]
    if missing:
        raise ValueError(
            "trainable parameter substring(s) matched no parameters: "
            + ", ".join(missing)
        )
    if not selected:
        raise ValueError("selective fine-tuning selected no parameters")
    return selected


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.ndim == 0 else value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_jsonable(item) for item in value]
    return value


def _checkpoint_step(payload: Any, checkpoint: Path) -> int:
    if isinstance(payload, Mapping) and "step" in payload:
        return int(payload["step"])
    if checkpoint.name.startswith("step_"):
        try:
            return int(checkpoint.name.removeprefix("step_"))
        except ValueError:
            pass
    return 0


def _source_config(
    checkpoint: Path,
    payload: Any,
) -> tuple[dict[str, Any] | None, Path | None]:
    if isinstance(payload, Mapping) and isinstance(payload.get("config"), Mapping):
        return dict(payload["config"]), None

    candidates = (
        checkpoint.parent / "all_config.yaml",
        checkpoint.parent / "config.yaml",
        checkpoint.with_suffix(checkpoint.suffix + ".yaml"),
    )
    for candidate in candidates:
        if not candidate.is_file():
            continue
        with candidate.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if isinstance(loaded, Mapping):
            return dict(loaded), candidate.resolve()
    return None, None


def _apply_stage_overrides(config: Any, args: argparse.Namespace) -> None:
    checkpoint = args.checkpoint.resolve()
    output_dir = args.output_dir.resolve()
    config.load_checkpoint = str(checkpoint)
    config.checkpoint_path = str(output_dir)
    config.run_name = output_dir.name

    if args.data_path is not None:
        data_path = str(args.data_path.resolve())
        config.data_paths = [data_path]
        config.data_paths_test = [data_path]
    if args.adapt_epochs is not None:
        config.epochs = args.adapt_epochs
    if args.max_steps is not None:
        config.max_steps = args.max_steps
    online_steps = getattr(args, "online_steps", None)
    if online_steps is not None:
        if args.adapt_epochs is not None:
            raise ValueError("--online-steps and --adapt-epochs are mutually exclusive")
        if args.max_steps is not None and args.max_steps != online_steps:
            raise ValueError("--max-steps must equal --online-steps when both are set")
        config.epochs = 1
        config.max_steps = online_steps
        config.online_train_steps = online_steps
        config.support_complete_puzzles = True
        if not config.augment_train:
            raise ValueError("--online-steps requires augment_train=true")
        if not config.support_context:
            raise ValueError("--online-steps requires support_context=true")

    # These are semantic invariants of the full paper-style adaptation stage,
    # not optional tuning knobs for this runner.
    config.freeze_weights = False
    config.ema = True
    config.ema_rate = getattr(args, "ema_rate", PAPER_EMA_RATE)
    # The final checkpoint is explicitly an EMA inference artifact.  Source
    # optimizer state is ignored and no fresh optimizer state is serialized.
    config.save_optimizer_state = False


def _estimated_total_steps(
    config: Any,
    train_metadata: Any,
    *,
    gradient_accumulation_steps: int = 1,
) -> int:
    online_train_steps = getattr(config, "online_train_steps", None)
    if online_train_steps is not None:
        return int(online_train_steps)
    steps = int(
        config.epochs
        * train_metadata.total_groups
        * train_metadata.mean_puzzle_examples
        / (config.global_batch_size * gradient_accumulation_steps)
    )
    if config.max_steps is not None:
        steps = min(steps, int(config.max_steps))
    return steps


def _run_accumulation_microbatch(
    config: Any,
    train_state: TrainState,
    batch: Any,
    *,
    optimizer_batch_size: int,
    apply_optimizer_update: bool,
) -> Mapping[str, Any] | None:
    """Run one microbatch while indexing schedules by optimizer update.

    ``train_batch`` owns the model-specific forward/backward path and advances
    ``TrainState.step`` internally. For non-final microbatches we expose proxy
    optimizers whose step/zero_grad calls are no-ops, then restore the update
    counter. The final microbatch sees the real optimizers and commits the one
    effective-batch update. This preserves the exact batch-mean gradient while
    avoiding a second model implementation in this entrypoint.
    """

    if apply_optimizer_update:
        return train_batch(
            config,
            train_state,
            batch,
            optimizer_batch_size,
            rank=0,
            world_size=1,
        )

    previous_step = train_state.step
    real_optimizers = train_state.optimizers
    train_state.optimizers = [
        _DeferredOptimizer(optimizer) for optimizer in real_optimizers
    ]
    try:
        metrics = train_batch(
            config,
            train_state,
            batch,
            optimizer_batch_size,
            rank=0,
            world_size=1,
        )
    finally:
        train_state.optimizers = real_optimizers
    if train_state.step != previous_step + 1:
        raise RuntimeError("deferred microbatch did not advance exactly one temporary step")
    train_state.step = previous_step
    return metrics


def _merge_accumulation_metrics(
    rows: Sequence[Mapping[str, Any]],
    microbatch_examples: Sequence[int],
) -> dict[str, Any]:
    """Combine microbatch diagnostics into one optimizer-update record."""

    if not rows:
        return {}
    if len(rows) != len(microbatch_examples):
        raise ValueError("metric rows and microbatch example counts differ")
    total_examples = sum(microbatch_examples)
    if total_examples <= 0:
        raise ValueError("accumulated example count must be positive")
    keys = set.intersection(*(set(row) for row in rows))
    merged: dict[str, Any] = {}
    for key in sorted(keys):
        values = [row[key] for row in rows]
        if key == "train/lr":
            merged[key] = values[-1]
        elif key.endswith("loss"):
            merged[key] = sum(values)
        else:
            merged[key] = sum(
                value * count / total_examples
                for value, count in zip(values, microbatch_examples, strict=True)
            )
    return merged


def _epoch_chunk_size(epochs: int, eval_interval: int | None) -> int:
    """Choose a bounded chunk that exactly divides the requested epoch count."""
    if eval_interval is None or eval_interval <= 0:
        return epochs
    if epochs <= eval_interval:
        return epochs
    return math.gcd(epochs, int(eval_interval))


def _fresh_train_state(
    model: torch.nn.Module,
    optimizers: list[Any],
    optimizer_lrs: list[float],
    total_steps: int,
) -> TrainState:
    # Deliberately do not consult source checkpoint step or optimizer payload.
    return TrainState(
        model=model,
        optimizers=optimizers,
        optimizer_lrs=optimizer_lrs,
        carry=None,
        step=0,
        total_steps=total_steps,
    )


def _atomic_write_text(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(contents, encoding="utf-8")
    os.replace(temporary, path)


def _resolve_resume_state(args: argparse.Namespace, output_dir: Path) -> Path | None:
    if args.resume_from is not None:
        path = args.resume_from.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    if not args.resume:
        return None
    latest_path = output_dir / "latest_training_state.json"
    if not latest_path.is_file():
        return None
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    path = output_dir / latest["checkpoint"]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def _resume_dataloader_position(
    payload: Mapping[str, Any],
) -> tuple[int, str]:
    """Return the saved dataloader offset and the checkpoint field providing it.

    Format-v1 recovery states predate an explicit dataloader field. Fine-tuning
    consumes exactly one dataloader batch per optimizer step, so their saved
    step is an exact backward-compatible offset.
    """
    if "dataloader_batches_consumed" in payload:
        raw_offset = payload["dataloader_batches_consumed"]
        source = "dataloader_batches_consumed"
    else:
        raw_offset = payload.get("step", 0)
        source = "step_legacy_fallback"
    try:
        offset = int(raw_offset)
    except (TypeError, ValueError) as error:
        raise ValueError("resume checkpoint has an invalid dataloader offset") from error
    if offset < 0:
        raise ValueError("resume checkpoint dataloader offset cannot be negative")
    if source == "dataloader_batches_consumed":
        try:
            checkpoint_step = int(payload.get("step", 0))
        except (TypeError, ValueError) as error:
            raise ValueError("resume checkpoint has an invalid optimizer step") from error
        accumulation_steps = int(payload.get("gradient_accumulation_steps", 1))
        if accumulation_steps <= 0:
            raise ValueError("resume checkpoint has invalid gradient accumulation")
        if offset != checkpoint_step * accumulation_steps:
            raise ValueError(
                "resume checkpoint dataloader offset does not match optimizer "
                "step and gradient accumulation"
            )
    return offset, source


def _iter_dataloader_chunks_from_offset(
    dataloader: Any,
    *,
    total_chunks: int,
    progress: DataloaderResumeProgress,
) -> Iterator[tuple[int, Iterator[Any]]]:
    """Yield chunk iterators after discarding a deterministic batch prefix.

    Iterating the same loader repeatedly is significant: ``PuzzleDataset``
    advances its deterministic epoch/chunk seed on each iterator. This helper
    therefore skips across chunk boundaries instead of flattening or rebuilding
    a single iterator.
    """
    if total_chunks < 0:
        raise ValueError("total_chunks cannot be negative")
    if progress.requested_batches < 0:
        raise ValueError("requested_batches cannot be negative")

    for chunk_index in range(total_chunks):
        chunk_iterator = iter(dataloader)
        while progress.skipped_batches < progress.requested_batches:
            try:
                next(chunk_iterator)
            except StopIteration:
                progress.completed_chunks = chunk_index + 1
                break
            progress.skipped_batches += 1

        if progress.skipped_batches < progress.requested_batches:
            continue

        yield chunk_index, chunk_iterator
        progress.completed_chunks = chunk_index + 1

    if progress.skipped_batches < progress.requested_batches:
        raise RuntimeError(
            "resume dataloader offset exceeds the deterministic training stream: "
            f"requested={progress.requested_batches} "
            f"available={progress.skipped_batches}"
        )


def _save_training_state_atomic(
    output_dir: Path,
    train_state: TrainState,
    ema_helper: EMAHelper,
    *,
    source_checkpoint: Path,
    effective_config: Mapping[str, Any],
    recent_metrics: Mapping[str, Any],
    keep: int,
    gradient_accumulation_steps: int = 1,
) -> Path:
    """Save all state required to continue the optimizer step schedule."""
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = f"training_state_step_{train_state.step}.pt"
    checkpoint_path = output_dir / checkpoint_name
    temporary_path = output_dir / f".{checkpoint_name}.tmp-{os.getpid()}"
    payload = {
        "format_version": TRAINING_STATE_FORMAT_VERSION,
        "stage": "full_weight_ttt_training_state",
        "step": train_state.step,
        "total_steps": train_state.total_steps,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "dataloader_batches_consumed": (
            train_state.step * gradient_accumulation_steps
        ),
        "source_checkpoint": str(source_checkpoint),
        "model_state_dict": dict(train_state.model.state_dict()),
        "optimizer_state_dicts": [
            optimizer.state_dict() for optimizer in train_state.optimizers
        ],
        "ema_state_dict": dict(ema_helper.state_dict()),
        "cpu_rng_state": torch.random.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
        "config": _jsonable(effective_config),
        "recent_metrics": _jsonable(recent_metrics),
    }
    torch.save(payload, temporary_path)
    os.replace(temporary_path, checkpoint_path)
    _atomic_write_text(
        output_dir / "latest_training_state.json",
        json.dumps(
            {
                "checkpoint": checkpoint_name,
                "step": train_state.step,
                "total_steps": train_state.total_steps,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "dataloader_batches_consumed": (
                    train_state.step * gradient_accumulation_steps
                ),
                "source_checkpoint": str(source_checkpoint),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )
    checkpoints = sorted(
        output_dir.glob("training_state_step_*.pt"),
        key=lambda path: int(path.stem.removeprefix("training_state_step_")),
    )
    for stale in checkpoints[:-keep]:
        stale.unlink()
    return checkpoint_path


def _restore_training_state(
    payload: Mapping[str, Any],
    train_state: TrainState,
    ema_helper: EMAHelper,
    *,
    source_checkpoint: Path,
) -> None:
    if payload.get("stage") != "full_weight_ttt_training_state":
        raise ValueError("resume checkpoint is not a full-weight TTT training state")
    if payload.get("source_checkpoint") != str(source_checkpoint):
        raise ValueError("resume checkpoint has a different source checkpoint")
    previous_target = int(payload.get("total_steps", -1))
    if train_state.total_steps < previous_target:
        raise ValueError("resume cannot shrink the previous total-step target")
    if train_state.total_steps < int(payload.get("step", -1)):
        raise ValueError("resume target is below the checkpoint step")
    optimizer_states = payload.get("optimizer_state_dicts")
    if not isinstance(optimizer_states, Sequence):
        raise ValueError("resume checkpoint has no optimizer states")
    if len(optimizer_states) != len(train_state.optimizers):
        raise ValueError("resume checkpoint optimizer count does not match")
    for optimizer, state_dict in zip(
        train_state.optimizers,
        optimizer_states,
        strict=True,
    ):
        optimizer.load_state_dict(state_dict)
    ema_state = payload.get("ema_state_dict")
    if not isinstance(ema_state, Mapping):
        raise ValueError("resume checkpoint has no EMA state")
    ema_helper.load_state_dict(dict(ema_state))
    train_state.step = int(payload["step"])
    train_state.carry = None
    cpu_rng_state = payload.get("cpu_rng_state")
    if isinstance(cpu_rng_state, torch.Tensor):
        torch.random.set_rng_state(cpu_rng_state.cpu())
    cuda_rng_states = payload.get("cuda_rng_state_all")
    if isinstance(cuda_rng_states, Sequence):
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in cuda_rng_states]
        )


def _save_ema_checkpoint_atomic(
    output_dir: Path,
    train_state: TrainState,
    *,
    source_checkpoint: Path,
    source_step: int,
    ema_rate: float,
    effective_config: Mapping[str, Any],
    model_state_dict: Mapping[str, torch.Tensor] | None = None,
    adapt_epoch_boundary: int | None = None,
    is_final: bool = True,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = f"step_{train_state.step}"
    checkpoint_path = output_dir / checkpoint_name
    temporary_path = output_dir / f"{checkpoint_name}.tmp-{os.getpid()}"
    payload = {
        "format_version": ADAPTED_CHECKPOINT_FORMAT_VERSION,
        "stage": "full_weight_ttt",
        "step": train_state.step,
        "total_steps": train_state.total_steps,
        "model_state_dict": (
            dict(model_state_dict)
            if model_state_dict is not None
            else train_state.model.state_dict()
        ),
        "source_checkpoint": str(source_checkpoint),
        "source_step": source_step,
        "ema": True,
        "ema_rate": ema_rate,
        "adapt_epoch_boundary": adapt_epoch_boundary,
        "is_final": is_final,
        "config": _jsonable(effective_config),
    }
    torch.save(payload, temporary_path)
    os.replace(temporary_path, checkpoint_path)
    _atomic_write_text(
        output_dir / "latest_checkpoint.json",
        json.dumps(
            {
                "checkpoint": checkpoint_name,
                "step": train_state.step,
                "total_steps": train_state.total_steps,
                "stage": "full_weight_ttt",
                "ema": True,
                "ema_rate": ema_rate,
                "adapt_epoch_boundary": adapt_epoch_boundary,
                "is_final": is_final,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )
    return checkpoint_path


def _ema_model_state_dict(
    model: torch.nn.Module,
    ema_helper: EMAHelper,
) -> dict[str, torch.Tensor]:
    """Return EMA parameters plus current buffers without mutating ``model``."""
    current_state = model.state_dict()
    # ``state_dict`` retains every path to a tied Parameter, whereas
    # ``named_parameters`` and EMA intentionally retain only its canonical
    # name. Map aliases back to that canonical EMA tensor so a saved tied
    # checkpoint cannot mix EMA and live copies of the same weight.
    parameter_names_by_id: dict[int, list[str]] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        parameter_names_by_id.setdefault(id(parameter), []).append(name)
    ema_aliases: dict[str, torch.Tensor] = {}
    for names in parameter_names_by_id.values():
        ema_value = next(
            (ema_helper.shadow[name] for name in names if name in ema_helper.shadow),
            None,
        )
        if ema_value is not None:
            ema_aliases.update({name: ema_value for name in names})
    missing_parameters = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and name not in ema_helper.shadow
    ]
    if missing_parameters:
        raise RuntimeError(
            "EMA shadow is missing model parameters: " + ", ".join(missing_parameters[:5])
        )
    return {
        name: ema_aliases.get(name, ema_helper.shadow.get(name, value))
        for name, value in current_state.items()
    }


def _complete_ema_shadow(
    model: torch.nn.Module,
    ema_helper: EMAHelper,
) -> None:
    """Include frozen parameters as immutable entries in an EMA checkpoint."""

    for name, parameter in model.named_parameters():
        if name not in ema_helper.shadow:
            ema_helper.shadow[name] = parameter.detach().clone()


def _is_interval_boundary(completed_epochs: int, eval_interval: int | None) -> bool:
    return bool(
        eval_interval is not None
        and eval_interval > 0
        and completed_epochs > 0
        and completed_epochs % eval_interval == 0
    )


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _memory_report() -> dict[str, Any]:
    report: dict[str, Any] = {}
    if resource is not None:
        report["host_max_rss_gib"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
        )
    else:
        try:
            import psutil

            memory = psutil.Process().memory_info()
            peak_bytes = getattr(memory, "peak_wset", memory.rss)
            report["host_max_rss_gib"] = peak_bytes / (1024**3)
        except ImportError:
            report["host_max_rss_gib"] = None
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(device)
        report.update(
            {
                "cuda_device": device,
                "cuda_device_name": properties.name,
                "cuda_total_memory_gib": properties.total_memory / (1024**3),
                "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / (1024**3),
                "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / (1024**3),
                "cuda_allocated_at_report_gib": torch.cuda.memory_allocated(device) / (1024**3),
                "cuda_reserved_at_report_gib": torch.cuda.memory_reserved(device) / (1024**3),
            }
        )
    return report


def _metric_float(metrics: Mapping[str, Any], key: str) -> float:
    value = metrics.get(key, float("nan"))
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().item()
    if isinstance(value, np.generic):
        value = value.item()
    return float(value)


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0912, PLR0915
    args = _parse_args(argv)
    deterministic_cuda = (
        _enable_deterministic_cuda(
            sdpa_backend=args.deterministic_sdpa_backend
        )
        if args.deterministic
        else {
            "enabled": False,
            "strict_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()
            ),
        }
    )
    source_checkpoint = args.checkpoint.resolve()
    output_dir = args.output_dir.resolve()
    if not source_checkpoint.is_file():
        raise FileNotFoundError(source_checkpoint)
    if not torch.cuda.is_available():
        raise RuntimeError("Full-weight DRM fine-tuning requires a CUDA device")

    started = time.monotonic()
    hydra_config = _compose_config(args)
    config = load_synced_config(hydra_config, rank=0, world_size=1)
    _apply_stage_overrides(config, args)
    resume_checkpoint = _resolve_resume_state(args, output_dir)
    if resume_checkpoint is not None:
        # Build and tie the model from the recovery weights before optimizers
        # are constructed. Loading afterward would replace tied Parameters and
        # leave optimizer parameter references stale.
        config.load_checkpoint = str(resume_checkpoint)
    if config.epochs <= 0:
        raise ValueError("adaptation epochs must be positive")
    if config.global_batch_size <= 0:
        raise ValueError("global_batch_size must be positive")
    if not len(config.data_paths):
        raise ValueError("At least one training data path is required")
    for data_path_string in config.data_paths:
        dataset_metadata = Path(data_path_string) / "train" / "dataset.json"
        if not dataset_metadata.is_file():
            raise FileNotFoundError(dataset_metadata)

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    torch.cuda.reset_peak_memory_stats()

    gradient_accumulation_steps = args.gradient_accumulation_steps
    optimizer_batch_size = config.global_batch_size * gradient_accumulation_steps
    chunk_epochs = _epoch_chunk_size(config.epochs, config.eval_interval)
    logical_train_loader, train_metadata = create_dataloader(
        config,
        split="train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=chunk_epochs,
        global_batch_size=optimizer_batch_size,
    )
    train_loader = _LogicalBatchMicrobatchLoader(
        logical_train_loader,
        microbatch_size=config.global_batch_size,
        accumulation_steps=gradient_accumulation_steps,
    )
    total_steps = _estimated_total_steps(
        config,
        train_metadata,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    if total_steps <= 0:
        raise ValueError(
            "The requested adaptation produces zero full optimizer batches; "
            "increase --adapt-epochs or reduce global_batch_size"
        )

    setup_started = time.monotonic()
    model, optimizers, optimizer_lrs, loaded_payload = create_model(
        config,
        train_metadata,
        rank=0,
        world_size=1,
    )
    trainable_parameter_names = _restrict_trainable_parameters(
        model,
        args.trainable_parameter_substring,
    )
    selective_stage = bool(args.trainable_parameter_substring)
    if selective_stage:
        if int(getattr(config.arch, "puzzle_emb_ndim", 0)) != 0:
            raise ValueError(
                "selective fine-tuning currently requires puzzle_emb_ndim=0"
            )
        # ``create_model`` constructs the ordinary full-model optimizer.  The
        # requires-grad mask must be applied after checkpoint loading, so
        # rebuild the dense optimizer over only the selected parameters.
        del optimizers, optimizer_lrs
        optimizers = [
            make_dense_optimizer(
                model,
                optimizer_name=config.optimizer,
                lr=config.lr,
                betas=(config.beta1, config.beta2),
                weight_decay=config.weight_decay,
                muon_lr=config.muon_lr,
                muon_momentum=config.muon_momentum,
            )
        ]
        optimizer_lrs = [config.lr]
    optimizer_description = [
        {
            "class": type(optimizer).__name__,
            "backend": getattr(optimizer, "backend", None),
            "parameter_groups": [
                {
                    "parameter_count": sum(
                        parameter.numel() for parameter in group["params"]
                    ),
                    "use_muon": group.get("use_muon"),
                    "lr_scale": float(group.get("_drm_lr_scale", 1.0)),
                }
                for group in optimizer.param_groups
            ],
        }
        for optimizer in optimizers
    ]
    _cuda_sync()
    setup_seconds = time.monotonic() - setup_started
    resume_payload = loaded_payload if resume_checkpoint is not None else None
    source_payload = (
        torch.load(source_checkpoint, map_location="cpu", weights_only=False)
        if resume_checkpoint is not None
        else loaded_payload
    )
    source_step = _checkpoint_step(source_payload, source_checkpoint)
    source_config, source_config_path = _source_config(source_checkpoint, source_payload)
    source_optimizer_count = 0
    if isinstance(source_payload, Mapping):
        optimizer_states = source_payload.get("optimizer_state_dicts")
        if isinstance(optimizer_states, (list, tuple)):
            source_optimizer_count = len(optimizer_states)
    source_payload_format_version = (
        source_payload.get("format_version") if isinstance(source_payload, Mapping) else None
    )
    source_total_steps = (
        source_payload.get("total_steps") if isinstance(source_payload, Mapping) else None
    )
    # The source payload was mapped to CUDA by the shared checkpoint loader.
    # Release ignored optimizer tensors before the first adaptation batch.
    del source_payload
    if resume_checkpoint is None:
        del loaded_payload
    torch.cuda.empty_cache()

    if config.freeze_weights:
        raise AssertionError("full-weight adaptation cannot run with freeze_weights=true")
    frozen_parameter_names = [
        name for name, parameter in model.named_parameters() if not parameter.requires_grad
    ]
    allowed_frozen_codet5 = (
        str(getattr(config.arch, "support_encoder_type", "conv"))
        in {"codet5", "conv_codet5"}
        and bool(getattr(config.arch, "support_codet5_freeze", False))
        and all(
            (
                ".support_encoder.encoder." in name
                or ".support_codet5_encoder.encoder." in name
            )
            for name in frozen_parameter_names
        )
    )
    if frozen_parameter_names and not allowed_frozen_codet5 and not selective_stage:
        raise RuntimeError(
            "Full-weight adaptation found frozen model parameters: "
            + ", ".join(frozen_parameter_names[:5])
        )
    if getattr(config.arch, "puzzle_emb_ndim", 0) and len(optimizers) < 2:
        raise RuntimeError("Full-weight adaptation requires both puzzle-embedding and model optimizers")

    # The checkpoint loader initializes resized unseen task embeddings from the
    # mean real pretraining embedding.  Keep the blank/padding row neutral.
    base_model = _get_base_model(model)
    puzzle_embedding = getattr(base_model, "puzzle_emb", None)
    if puzzle_embedding is not None:
        with torch.no_grad():
            puzzle_embedding.weights[train_metadata.blank_identifier_id].zero_()

    train_state = _fresh_train_state(
        model=model,
        optimizers=list(optimizers),
        optimizer_lrs=list(optimizer_lrs),
        total_steps=total_steps,
    )
    ema_helper = EMAHelper(mu=config.ema_rate)
    ema_helper.register(train_state.model)
    _complete_ema_shadow(train_state.model, ema_helper)
    resumed_from_step = 0
    resume_dataloader_batches = 0
    resume_dataloader_position_source: str | None = None
    resume_cpu_rng_state: torch.Tensor | None = None
    resume_cuda_rng_states: list[torch.Tensor] | None = None
    if resume_payload is not None:
        if not isinstance(resume_payload, Mapping):
            raise ValueError("resume checkpoint payload must be a mapping")
        (
            resume_dataloader_batches,
            resume_dataloader_position_source,
        ) = _resume_dataloader_position(resume_payload)
        saved_accumulation = int(
            resume_payload.get("gradient_accumulation_steps", 1)
        )
        if saved_accumulation != args.gradient_accumulation_steps:
            raise ValueError(
                "resume gradient accumulation differs from the checkpoint: "
                f"saved={saved_accumulation} "
                f"requested={args.gradient_accumulation_steps}"
            )
        _restore_training_state(
            resume_payload,
            train_state,
            ema_helper,
            source_checkpoint=source_checkpoint,
        )
        resumed_from_step = train_state.step
        # Data-prefix regeneration starts workers and may consume the parent
        # process's RNG while constructing DataLoader iterators. Restore these
        # checkpoint RNG states immediately before the first unskipped batch.
        resume_cpu_rng_state = torch.random.get_rng_state().clone()
        resume_cuda_rng_states = [
            state.clone() for state in torch.cuda.get_rng_state_all()
        ]
        del resume_payload, loaded_payload
        torch.cuda.empty_cache()
    timing_start_step = resumed_from_step + args.timing_warmup_steps
    if timing_start_step >= train_state.total_steps:
        raise ValueError(
            "timing warmup must leave at least one measured optimizer update: "
            f"start={resumed_from_step} warmup={args.timing_warmup_steps} "
            f"target={train_state.total_steps}"
        )
    # The effective stage config records the original source; recovery state is
    # recorded separately in the report and W&B metadata.
    config.load_checkpoint = str(source_checkpoint)
    effective_config = config.model_dump()

    print(
        "[finetune] "
        f"{'resumed' if resume_checkpoint is not None else 'fresh'} "
        f"{'selective' if selective_stage else 'full-weight'} stage "
        f"source_step={source_step} fresh_step={train_state.step} target_steps={total_steps} "
        f"dataloader_skip={resume_dataloader_batches} "
        f"epochs={config.epochs} online_steps={getattr(config, 'online_train_steps', None)} "
        f"complete_puzzles={getattr(config, 'support_complete_puzzles', False)} "
        f"microbatch={config.global_batch_size} "
        f"gradient_accumulation={args.gradient_accumulation_steps} "
        f"optimizer_batch={config.global_batch_size * args.gradient_accumulation_steps} "
        f"ema={config.ema_rate} "
        f"optimizer={config.optimizer} backend="
        f"{','.join(str(item['backend']) for item in optimizer_description)}",
        flush=True,
    )
    wandb_run = None
    if args.wandb_mode != "disabled":
        wandb_project = args.wandb_project or config.project_name
        wandb_name = args.wandb_run_name or config.run_name
        wandb_run = wandb.init(
            project=wandb_project,
            name=wandb_name,
            id=args.wandb_run_id,
            resume="allow" if args.wandb_run_id else None,
            mode=args.wandb_mode,
            config={
                "adaptation": _jsonable(effective_config),
                "source_checkpoint": str(source_checkpoint),
                "resume_checkpoint": (
                    str(resume_checkpoint) if resume_checkpoint is not None else None
                ),
                "checkpoint_every": args.checkpoint_every,
            },
            settings=wandb.Settings(_disable_stats=True),
        )
        wandb_run.log(
            {
                "run/trainable_parameters": sum(
                    parameter.numel()
                    for parameter in train_state.model.parameters()
                    if parameter.requires_grad
                ),
                "run/resumed_from_step": resumed_from_step,
                "run/dataloader_batches_to_skip": resume_dataloader_batches,
            },
            step=train_state.step,
        )
        print(f"[finetune] W&B online run={wandb_run.url}", flush=True)
    _cuda_sync()
    train_started = time.monotonic()
    timing_started = (
        train_started if args.timing_warmup_steps == 0 else None
    )
    timing_finished: float | None = None
    timing_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    invocation_effective_examples = 0
    measured_effective_examples = 0
    recent_metrics: dict[str, Any] = {}
    started_chunks = 0
    completed_chunks = 0
    completed_epochs = 0
    snapshot_save_seconds = 0.0
    snapshots: list[dict[str, Any]] = []
    recovery_snapshots: list[dict[str, Any]] = []
    explicit_ema_snapshot_steps = set(args.ema_snapshot_steps or ())
    total_chunks = config.epochs // chunk_epochs
    dataloader_resume_progress = DataloaderResumeProgress(
        requested_batches=resume_dataloader_batches
    )
    accumulation_index = 0
    accumulation_metric_rows: list[Mapping[str, Any]] = []
    accumulation_example_counts: list[int] = []
    step_timing_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
    measure_this_update = False
    resume_rng_restored = resume_checkpoint is None
    train_state.model.train()
    for chunk_index, chunk_iterator in _iter_dataloader_chunks_from_offset(
        train_loader,
        total_chunks=total_chunks,
        progress=dataloader_resume_progress,
    ):
        completed_chunks = max(
            completed_chunks,
            dataloader_resume_progress.completed_chunks,
        )
        completed_epochs = completed_chunks * chunk_epochs
        if not resume_rng_restored:
            if resume_cpu_rng_state is None or resume_cuda_rng_states is None:
                raise AssertionError("resume RNG state was not captured")
            torch.random.set_rng_state(resume_cpu_rng_state)
            torch.cuda.set_rng_state_all(resume_cuda_rng_states)
            resume_rng_restored = True
            print(
                "[finetune] resumed dataloader positioned "
                f"skipped_batches={dataloader_resume_progress.skipped_batches} "
                f"offset_source={resume_dataloader_position_source}",
                flush=True,
            )
        if train_state.step >= train_state.total_steps:
            break
        started_chunks = chunk_index + 1
        print(
            f"[finetune] epoch_chunk={started_chunks}/{total_chunks} "
            f"epochs_per_chunk={chunk_epochs} step={train_state.step}/{train_state.total_steps}",
            flush=True,
        )
        chunk_exhausted = True
        for set_name, batch, effective_global_batch_size in chunk_iterator:
            if train_state.step >= train_state.total_steps and accumulation_index == 0:
                chunk_exhausted = False
                break
            if accumulation_index == 0:
                measure_this_update = _is_measured_update(
                    current_step=train_state.step,
                    timing_start_step=timing_start_step,
                )
                step_timing_events = None
                if args.record_step_timings and measure_this_update:
                    step_timing_events = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    step_timing_events[0].record()
            apply_optimizer_update = (
                accumulation_index + 1 == gradient_accumulation_steps
            )
            microbatch_metrics = _run_accumulation_microbatch(
                config,
                train_state,
                batch,
                optimizer_batch_size=optimizer_batch_size,
                apply_optimizer_update=apply_optimizer_update,
            )
            invocation_effective_examples += int(effective_global_batch_size)
            if measure_this_update:
                measured_effective_examples += int(effective_global_batch_size)
            if microbatch_metrics is not None:
                accumulation_metric_rows.append(microbatch_metrics)
                accumulation_example_counts.append(int(effective_global_batch_size))
            accumulation_index += 1
            if not apply_optimizer_update:
                continue
            if accumulation_index != gradient_accumulation_steps:
                raise AssertionError("optimizer update ended at a partial accumulation")
            accumulation_index = 0
            metrics = _merge_accumulation_metrics(
                accumulation_metric_rows,
                accumulation_example_counts,
            )
            accumulation_metric_rows = []
            accumulation_example_counts = []
            ema_helper.update(train_state.model)
            if step_timing_events is not None:
                step_timing_events[1].record()
                timing_events.append(step_timing_events)
                step_timing_events = None
            if train_state.step == train_state.total_steps:
                # End at the exact final measured update, before final metric
                # logging or a for-loop fetch of one unused dataloader batch.
                _cuda_sync()
                timing_finished = time.monotonic()
            if metrics is not None:
                recent_metrics = metrics
                if wandb_run is not None:
                    wandb_run.log(_jsonable(metrics), step=train_state.step)
            if train_state.step == 1 or train_state.step % args.log_every == 0:
                router_summary = ""
                if "train/router_entropy" in recent_metrics:
                    routed_choice_count = int(
                        getattr(config.arch, "routed_num_experts", 0)
                    )
                    if (
                        getattr(config.arch, "routed_execution_mode", "single")
                        == "top2_adapters"
                    ):
                        routed_choice_count = math.comb(
                            routed_choice_count, 2
                        )
                    route_fractions = [
                        _metric_float(
                            recent_metrics,
                            f"train/router_route_{expert_index}_count",
                        )
                        for expert_index in range(routed_choice_count)
                    ]
                    router_summary = (
                        f" router_entropy={_metric_float(recent_metrics, 'train/router_entropy'):.4f}"
                        f" router_selected_p={_metric_float(recent_metrics, 'train/router_selected_probability'):.4f}"
                        " route_fractions="
                        + ",".join(f"{fraction:.3f}" for fraction in route_fractions)
                    )
                    if "train/router_supervision_loss" in recent_metrics:
                        router_summary += (
                            f" router_supervision={_metric_float(recent_metrics, 'train/router_supervision_loss'):.5f}"
                            " router_oracle_gap="
                            f"{_metric_float(recent_metrics, 'train/router_tournament_oracle_gap'):.5f}"
                        )
                print(
                    f"[finetune] set={set_name} step={train_state.step}/{train_state.total_steps} "
                    f"lm_loss={_metric_float(recent_metrics, 'train/lm_loss'):.6f} "
                    f"accuracy={_metric_float(recent_metrics, 'train/accuracy'):.6f} "
                    f"lr={_metric_float(recent_metrics, 'train/lr'):.8g}"
                    f"{router_summary}",
                    flush=True,
                )
            if train_state.step % args.checkpoint_every == 0:
                recovery_started = time.monotonic()
                recovery_checkpoint = _save_training_state_atomic(
                    output_dir,
                    train_state,
                    ema_helper,
                    source_checkpoint=source_checkpoint,
                    effective_config=effective_config,
                    recent_metrics=recent_metrics,
                    keep=args.recovery_keep,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                )
                _cuda_sync()
                recovery_seconds = time.monotonic() - recovery_started
                recovery_snapshots.append(
                    {
                        "checkpoint": str(recovery_checkpoint),
                        "optimizer_step": train_state.step,
                        "save_seconds": recovery_seconds,
                    }
                )
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "run/recovery_checkpoint_step": train_state.step,
                            "run/recovery_checkpoint_seconds": recovery_seconds,
                        },
                        step=train_state.step,
                    )
                print(
                    f"[finetune] recovery checkpoint={recovery_checkpoint} "
                    f"save_seconds={recovery_seconds:.3f}",
                    flush=True,
                )
            if (
                train_state.step < train_state.total_steps
                and (
                    train_state.step in explicit_ema_snapshot_steps
                    or (args.ema_snapshot_every is not None
                        and train_state.step % args.ema_snapshot_every == 0)
                )
            ):
                interval_save_started = time.monotonic()
                ema_state_dict = _ema_model_state_dict(train_state.model, ema_helper)
                interval_checkpoint = _save_ema_checkpoint_atomic(
                    output_dir,
                    train_state,
                    source_checkpoint=source_checkpoint,
                    source_step=source_step,
                    ema_rate=config.ema_rate,
                    effective_config=effective_config,
                    model_state_dict=ema_state_dict,
                    adapt_epoch_boundary=None,
                    is_final=False,
                )
                del ema_state_dict
                _cuda_sync()
                interval_save_seconds = time.monotonic() - interval_save_started
                snapshot_save_seconds += interval_save_seconds
                snapshots.append(
                    {
                        "checkpoint": str(interval_checkpoint),
                        "optimizer_step": train_state.step,
                        "invocation_effective_examples": invocation_effective_examples,
                        "adapt_epoch_boundary": None,
                        "is_eval_interval_boundary": False,
                        "is_final": False,
                        "ema": True,
                        "save_seconds": interval_save_seconds,
                    }
                )
                print(
                    f"[finetune] EMA step snapshot step={train_state.step} "
                    f"checkpoint={interval_checkpoint}",
                    flush=True,
                )
            if (
                timing_started is None
                and train_state.step == timing_start_step
            ):
                # Start after all warmup-step logging/snapshots. The window
                # includes subsequent dataloader waits and the full measured
                # optimizer updates without per-update synchronization.
                _cuda_sync()
                timing_started = time.monotonic()
        if not chunk_exhausted:
            break

        completed_chunks = chunk_index + 1
        completed_epochs = completed_chunks * chunk_epochs
        if (
            accumulation_index == 0
            and _is_interval_boundary(completed_epochs, config.eval_interval)
        ):
            interval_save_started = time.monotonic()
            ema_state_dict = _ema_model_state_dict(train_state.model, ema_helper)
            interval_checkpoint = _save_ema_checkpoint_atomic(
                output_dir,
                train_state,
                source_checkpoint=source_checkpoint,
                source_step=source_step,
                ema_rate=config.ema_rate,
                effective_config=effective_config,
                model_state_dict=ema_state_dict,
                adapt_epoch_boundary=completed_epochs,
                is_final=False,
            )
            del ema_state_dict
            _cuda_sync()
            interval_save_seconds = time.monotonic() - interval_save_started
            snapshot_save_seconds += interval_save_seconds
            snapshots.append(
                {
                    "checkpoint": str(interval_checkpoint),
                    "optimizer_step": train_state.step,
                    "invocation_effective_examples": invocation_effective_examples,
                    "adapt_epoch_boundary": completed_epochs,
                    "is_eval_interval_boundary": True,
                    "is_final": False,
                    "ema": True,
                    "save_seconds": interval_save_seconds,
                }
            )
            print(
                f"[finetune] EMA interval snapshot epoch={completed_epochs} "
                f"step={train_state.step} checkpoint={interval_checkpoint}",
                flush=True,
            )
    completed_chunks = max(
        completed_chunks,
        dataloader_resume_progress.completed_chunks,
    )
    started_chunks = max(started_chunks, completed_chunks)
    completed_epochs = completed_chunks * chunk_epochs
    if accumulation_index != 0:
        raise RuntimeError(
            "training stream ended with a partial gradient accumulation: "
            f"microbatches={accumulation_index}/{gradient_accumulation_steps}"
        )
    _cuda_sync()
    training_finished = time.monotonic()
    training_seconds = training_finished - train_started
    if timing_started is None:
        raise RuntimeError(
            "training ended before the throughput timing window began"
        )
    measured_optimizer_steps = train_state.step - timing_start_step
    if measured_optimizer_steps <= 0:
        raise RuntimeError(
            "training produced no optimizer updates in the timing window"
        )
    if timing_finished is None:
        # This is reachable only when the epoch stream ends before its
        # estimated target. Preserve a usable, synchronized partial window.
        timing_finished = training_finished
    measured_training_seconds = timing_finished - timing_started
    cuda_step_samples_ms = [
        float(start_event.elapsed_time(end_event))
        for start_event, end_event in timing_events
    ]
    if (
        args.record_step_timings
        and len(cuda_step_samples_ms) != measured_optimizer_steps
    ):
        raise RuntimeError(
            "CUDA step-timing sample count does not match measured updates: "
            f"samples={len(cuda_step_samples_ms)} "
            f"measured={measured_optimizer_steps}"
        )
    cuda_step_median_ms = (
        float(np.median(cuda_step_samples_ms))
        if cuda_step_samples_ms
        else None
    )
    cuda_step_p90_ms = (
        float(np.percentile(cuda_step_samples_ms, 90))
        if cuda_step_samples_ms
        else None
    )
    if train_state.step == 0:
        raise RuntimeError("Full-weight adaptation produced zero optimizer steps")
    if train_state.step < train_state.total_steps:
        print(
            "[finetune] warning: epoch budget ended before the estimated target; "
            f"completed={train_state.step} estimated={train_state.total_steps}",
            flush=True,
        )
        train_state.total_steps = train_state.step

    # Materialize the official EMA shadow without replacing the live training
    # parameters. Sparse puzzle-embedding weights are buffers and therefore use
    # their latest adapted values, matching the released EMA helper.
    save_started = time.monotonic()
    train_state.model.eval()
    ema_state_dict = _ema_model_state_dict(train_state.model, ema_helper)
    final_epoch_boundary = completed_epochs if completed_chunks == total_chunks else None
    adapted_checkpoint = _save_ema_checkpoint_atomic(
        output_dir,
        train_state,
        source_checkpoint=source_checkpoint,
        source_step=source_step,
        ema_rate=config.ema_rate,
        effective_config=effective_config,
        model_state_dict=ema_state_dict,
        adapt_epoch_boundary=final_epoch_boundary,
        is_final=True,
    )
    del ema_state_dict
    _atomic_write_text(
        output_dir / "all_config.yaml",
        yaml.safe_dump(_jsonable(effective_config), sort_keys=True),
    )
    _cuda_sync()
    save_seconds = time.monotonic() - save_started
    snapshot_save_seconds += save_seconds

    final_snapshot = {
        "checkpoint": str(adapted_checkpoint),
        "optimizer_step": train_state.step,
        "invocation_effective_examples": invocation_effective_examples,
        "adapt_epoch_boundary": final_epoch_boundary,
        "is_eval_interval_boundary": (
            final_epoch_boundary is not None
            and _is_interval_boundary(final_epoch_boundary, config.eval_interval)
        ),
        "is_final": True,
        "ema": True,
        "save_seconds": save_seconds,
    }
    if snapshots and snapshots[-1]["checkpoint"] == str(adapted_checkpoint):
        snapshots[-1] = final_snapshot
    else:
        snapshots.append(final_snapshot)

    source_payload_summary = {
        "format_version": source_payload_format_version,
        "total_steps": source_total_steps,
        "optimizer_state_count": source_optimizer_count,
        "optimizer_state_ignored": True,
    }
    report = {
        "format_version": REPORT_FORMAT_VERSION,
        "stage": (
            "selective_weight_ttt" if selective_stage else "full_weight_ttt"
        ),
        "deterministic_cuda": deterministic_cuda,
        "source": {
            "checkpoint": str(source_checkpoint),
            "checkpoint_bytes": source_checkpoint.stat().st_size,
            "step": source_step,
            "payload": source_payload_summary,
            "config_path": str(source_config_path) if source_config_path is not None else None,
            "config": source_config,
        },
        "adaptation": {
            "checkpoint": str(adapted_checkpoint),
            "fresh_stage_initial_step": resumed_from_step,
            "optimizer_steps": train_state.step,
            "invocation_optimizer_steps": train_state.step - resumed_from_step,
            "estimated_target_steps": total_steps,
            "adapt_epochs": config.epochs,
            "online_train_steps": getattr(config, "online_train_steps", None),
            "support_complete_puzzles": getattr(
                config, "support_complete_puzzles", False
            ),
            "started_epoch_chunks": started_chunks,
            "completed_epoch_chunks": completed_chunks,
            "completed_epoch_boundary": completed_epochs,
            "epochs_per_chunk": chunk_epochs,
            "global_batch_size": config.global_batch_size,
            "microbatch_size": config.global_batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "optimizer_batch_size": optimizer_batch_size,
            "logical_dataloader_batch_size": optimizer_batch_size,
            "optimizer_count": len(train_state.optimizers),
            "optimizers": optimizer_description,
            "trainable_parameter_count": sum(
                parameter.numel() for parameter in train_state.model.parameters() if parameter.requires_grad
            ),
            "trainable_parameter_substrings": list(
                args.trainable_parameter_substring
            ),
            "trainable_parameter_names": (
                trainable_parameter_names if selective_stage else None
            ),
            "all_model_parameters_trainable": not frozen_parameter_names,
            "ema": {
                "enabled": True,
                "rate": config.ema_rate,
                "materialized_for_snapshots": True,
                "live_model_mutated_for_snapshots": False,
            },
            "snapshots": snapshots,
            "recovery_snapshots": recovery_snapshots,
            "dataloader_batches_consumed": (
                train_state.step * gradient_accumulation_steps
            ),
            "logical_dataloader_batches_consumed": train_state.step,
            "invocation_effective_examples": invocation_effective_examples,
            "last_train_metrics": recent_metrics,
            "config": effective_config,
        },
        "timing_window": {
            "warmup_optimizer_steps": args.timing_warmup_steps,
            "start_optimizer_step": timing_start_step,
            "measured_optimizer_steps": measured_optimizer_steps,
            "measured_effective_examples": measured_effective_examples,
            "seconds": measured_training_seconds,
            "steps_per_second": (
                measured_optimizer_steps / measured_training_seconds
            ),
            "examples_per_second": (
                measured_effective_examples / measured_training_seconds
            ),
            "includes_dataloader_wait": True,
            "includes_interval_saves": True,
            "synchronized_at_boundaries": True,
            "cuda_step_samples_ms": cuda_step_samples_ms,
            "cuda_step_median_ms": cuda_step_median_ms,
            "cuda_step_p90_ms": cuda_step_p90_ms,
            "cuda_step_sample_scope": (
                "train_batch_plus_ema_excludes_dataloader_wait"
                if cuda_step_samples_ms
                else None
            ),
        },
        "resume": {
            "enabled": bool(args.resume or args.resume_from is not None),
            "checkpoint": (
                str(resume_checkpoint) if resume_checkpoint is not None else None
            ),
            "resumed_from_step": resumed_from_step,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "dataloader_position_source": resume_dataloader_position_source,
            "dataloader_batches_requested": resume_dataloader_batches,
            "dataloader_batches_skipped": (
                dataloader_resume_progress.skipped_batches
            ),
            "dataloader_position_exact": (
                dataloader_resume_progress.skipped_batches
                == resume_dataloader_batches
            ),
        },
        "wandb": {
            "mode": args.wandb_mode,
            "project": args.wandb_project or config.project_name,
            "run_name": args.wandb_run_name or config.run_name,
            "run_id": wandb_run.id if wandb_run is not None else None,
            "url": wandb_run.url if wandb_run is not None else None,
        },
        "runtime_seconds": {
            "setup_and_checkpoint_load": setup_seconds,
            "training_loop_including_interval_saves": training_seconds,
            "measured_training_window": measured_training_seconds,
            "all_snapshot_saves": snapshot_save_seconds,
            "final_ema_and_atomic_save": save_seconds,
            "total": time.monotonic() - started,
        },
        "memory": _memory_report(),
        "airv_evaluation_run": False,
    }
    report_path = output_dir / "finetune_report.json"
    _atomic_write_text(
        report_path,
        json.dumps(_jsonable(report), indent=2, sort_keys=True) + "\n",
    )
    print(f"[finetune] EMA checkpoint={adapted_checkpoint}", flush=True)
    print(f"[finetune] report={report_path}", flush=True)
    print(
        "[finetune] AIRV was not run; pass this checkpoint to "
        "evaluate_checkpoint.py or evaluate_checkpoint_ensemble.py.",
        flush=True,
    )
    if wandb_run is not None:
        wandb_run.log(
            {
                "run/training_complete": 1,
                "run/training_seconds": training_seconds,
                "run/measured_training_seconds": measured_training_seconds,
                "run/measured_steps_per_second": (
                    measured_optimizer_steps / measured_training_seconds
                ),
                "run/measured_examples_per_second": (
                    measured_effective_examples
                    / measured_training_seconds
                ),
                "run/cuda_peak_allocated_gib": report["memory"].get(
                    "cuda_peak_allocated_gib"
                ),
                "run/cuda_peak_reserved_gib": report["memory"].get(
                    "cuda_peak_reserved_gib"
                ),
            },
            step=train_state.step,
        )
        wandb.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
