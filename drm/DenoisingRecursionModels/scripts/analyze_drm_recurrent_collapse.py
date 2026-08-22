#!/usr/bin/env python3
"""Measure call-level representation collapse in a recurrent DRM checkpoint.

DRM reuses a small bank of physical transformer layers, so comparing layer
weights (as in an untied deep transformer) is not informative.  This script
instead records the output of every physical Layer invocation during one core
forward pass and measures whether successive recurrent states become low-rank,
outlier-dominated, or nearly identical.

The diagnostic is label-informed and support/train-only: labels are used only
to construct controlled partially masked decoder states.  It is not an ARC
evaluation metric and must not be used for model selection on query labels.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import hashlib
import json
import math
from pathlib import Path

from models.losses import IGNORE_LABEL_ID
from models.recursive_reasoning.rm import Layer
from pretrain import PretrainConfig, _get_base_model, create_dataloader, init_train_state
import torch
from train_drm_rl import _batch_stream
import yaml


def deterministic_activation_sample(
    activation: torch.Tensor,
    *,
    max_rows: int,
    max_features: int,
) -> torch.Tensor:
    """Return an evenly spaced, float32 CPU sketch of a [B,T,H] activation."""

    if activation.ndim != 3:
        raise ValueError("layer activation must have shape [batch,tokens,hidden]")
    if max_rows <= 1 or max_features <= 1:
        raise ValueError("activation sketch dimensions must exceed one")
    rows = activation.detach().reshape(-1, activation.shape[-1])
    row_count = min(max_rows, rows.shape[0])
    feature_count = min(max_features, rows.shape[1])
    row_indices = torch.linspace(
        0,
        rows.shape[0] - 1,
        steps=row_count,
        device=rows.device,
    ).round().to(torch.long).unique()
    feature_indices = torch.linspace(
        0,
        rows.shape[1] - 1,
        steps=feature_count,
        device=rows.device,
    ).round().to(torch.long).unique()
    return rows.index_select(0, row_indices).index_select(
        1, feature_indices
    ).to(device="cpu", dtype=torch.float32)


def activation_spectrum_metrics(activation: torch.Tensor) -> dict[str, float | int]:
    """Compute scale, rank, and feature-outlier metrics for one activation."""

    if activation.ndim != 2:
        raise ValueError("activation sketch must have shape [rows,features]")
    if min(activation.shape) <= 1:
        raise ValueError("activation sketch must contain multiple rows and features")
    x = activation.to(torch.float64)
    if not bool(torch.isfinite(x).all()):
        raise ValueError("activation sketch contains non-finite values")
    centered = x - x.mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered)
    energy = singular_values.square()
    total_energy = energy.sum()
    raw_rms = x.square().mean().sqrt()
    feature_rms = x.square().mean(dim=0).sqrt()
    median_feature_rms = feature_rms.median().clamp_min(1e-30)
    if float(total_energy) <= 0:
        return {
            "rows": int(x.shape[0]),
            "features": int(x.shape[1]),
            "rms": float(raw_rms),
            "effective_rank": 0.0,
            "stable_rank": 0.0,
            "rank_90pct": 0,
            "rank_99pct": 0,
            "top1_energy_fraction": 0.0,
            "top5_energy_fraction": 0.0,
            "max_to_median_feature_rms": float(feature_rms.max() / median_feature_rms),
        }
    fractions = energy / total_energy
    entropy = -(fractions * fractions.clamp_min(1e-30).log()).sum()
    cumulative = fractions.cumsum(dim=0)

    def rank_at(fraction: float) -> int:
        return int(torch.searchsorted(cumulative, fraction).item()) + 1

    return {
        "rows": int(x.shape[0]),
        "features": int(x.shape[1]),
        "rms": float(raw_rms),
        "effective_rank": float(entropy.exp()),
        "stable_rank": float(total_energy / energy[0].clamp_min(1e-30)),
        "rank_90pct": rank_at(0.90),
        "rank_99pct": rank_at(0.99),
        "top1_energy_fraction": float(fractions[0]),
        "top5_energy_fraction": float(fractions[:5].sum()),
        "max_to_median_feature_rms": float(feature_rms.max() / median_feature_rms),
    }


def linear_cka(left: torch.Tensor, right: torch.Tensor) -> float:
    """Centered linear CKA between two matched activation sketches."""

    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("CKA inputs must have the same [rows,features] shape")
    x = left.to(torch.float64) - left.to(torch.float64).mean(dim=0, keepdim=True)
    y = right.to(torch.float64) - right.to(torch.float64).mean(dim=0, keepdim=True)
    cross = x.T @ y
    x_self = x.T @ x
    y_self = y.T @ y
    denominator = torch.linalg.matrix_norm(x_self) * torch.linalg.matrix_norm(y_self)
    if float(denominator) <= 0:
        return 1.0 if bool(torch.equal(x, y)) else 0.0
    return float(cross.square().sum() / denominator)


def transition_metrics(left: torch.Tensor, right: torch.Tensor) -> dict[str, float]:
    """Similarity and update magnitude between successive layer calls."""

    if left.shape != right.shape:
        raise ValueError("successive activation sketches must have equal shapes")
    x = left.to(torch.float64)
    y = right.to(torch.float64)
    relative_update = (y - x).square().mean().sqrt() / x.square().mean().sqrt().clamp_min(1e-30)
    row_cosine = torch.nn.functional.cosine_similarity(x, y, dim=-1).mean()
    return {
        "linear_cka": linear_cka(left, right),
        "relative_update_rms": float(relative_update),
        "mean_row_cosine": float(row_cosine),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_mask_ratios(values: Iterable[float]) -> tuple[float, ...]:
    ratios = tuple(float(value) for value in values)
    if not ratios or any(not math.isfinite(value) or not 0 <= value <= 1 for value in ratios):
        raise ValueError("mask ratios must be finite values in [0,1]")
    return ratios


def _load_config(args: argparse.Namespace) -> PretrainConfig:
    raw = yaml.safe_load(args.source_config.read_text(encoding="utf-8"))
    raw.update(
        {
            "global_batch_size": args.batch_size,
            "epochs": 1,
            "max_steps": 1,
            "load_checkpoint": str(args.checkpoint),
            "resume_checkpoint_state": False,
            "checkpoint_path": str(args.output.parent / "unused_checkpoints"),
            "save_optimizer_state": False,
            "disable_compile": True,
            "augment_train": False,
            "eval_interval": None,
            "evaluators": [],
            "data_paths": [str(args.data.resolve())],
            "data_paths_test": [str(args.data.resolve())],
            "data_sampling_weights": None,
            "support_aux_loss": "none",
            "support_aux_weight": 0.0,
            "seed": args.seed,
        }
    )
    return PretrainConfig(**raw)


class LayerCallCollector:
    """Capture deterministic sketches from every physical Layer invocation."""

    def __init__(self, *, max_rows: int, max_features: int) -> None:
        self.max_rows = max_rows
        self.max_features = max_features
        self.state = ""
        self.calls: list[dict[str, object]] = []
        self._physical_counts: dict[str, int] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def attach(self, model: torch.nn.Module) -> None:
        selected = [(name, module) for name, module in model.named_modules() if isinstance(module, Layer)]
        if not selected:
            raise RuntimeError("checkpoint model contains no recurrent Layer modules")
        for name, module in selected:
            self._handles.append(module.register_forward_hook(self._hook(name)))

    def _hook(self, name: str):
        def capture(_module, _inputs, output):
            if not isinstance(output, torch.Tensor):
                raise TypeError("recurrent Layer hook expected a tensor output")
            physical_index = self._physical_counts.get(name, 0)
            self._physical_counts[name] = physical_index + 1
            self.calls.append(
                {
                    "state": self.state,
                    "global_call_index": len(self.calls),
                    "physical_layer": name,
                    "physical_call_index": physical_index,
                    "activation": deterministic_activation_sample(
                        output,
                        max_rows=self.max_rows,
                        max_features=self.max_features,
                    ),
                }
            )

        return capture

    def reset_state(self, state: str) -> None:
        self.state = state
        self._physical_counts = {}

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def _controlled_tokens(
    labels: torch.Tensor,
    *,
    mask_ratio: float,
    mask_token_id: int,
    generator: torch.Generator,
) -> torch.Tensor:
    valid = labels != IGNORE_LABEL_ID
    safe = torch.where(valid, labels, torch.zeros_like(labels))
    noise = torch.rand(labels.shape, device=labels.device, generator=generator)
    mask = (noise < mask_ratio) & valid
    return torch.where(mask, torch.full_like(safe, mask_token_id), safe)


def _summarize_calls(calls: list[dict[str, object]]) -> dict[str, object]:
    by_state: dict[str, list[dict[str, object]]] = {}
    for call in calls:
        by_state.setdefault(str(call["state"]), []).append(call)
    states: dict[str, object] = {}
    for state, state_calls in by_state.items():
        call_rows = []
        transitions = []
        for index, call in enumerate(state_calls):
            activation = call["activation"]
            assert isinstance(activation, torch.Tensor)
            call_rows.append(
                {
                    key: value
                    for key, value in call.items()
                    if key != "activation"
                }
                | activation_spectrum_metrics(activation)
            )
            if index:
                previous = state_calls[index - 1]["activation"]
                assert isinstance(previous, torch.Tensor)
                transitions.append(
                    {
                        "from_global_call_index": state_calls[index - 1]["global_call_index"],
                        "to_global_call_index": call["global_call_index"],
                        "from_physical_layer": state_calls[index - 1]["physical_layer"],
                        "to_physical_layer": call["physical_layer"],
                    }
                    | transition_metrics(previous, activation)
                )
        states[state] = {"calls": call_rows, "successive_transitions": transitions}
    return states


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True, help="Resolved all_config.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Support/train dataset only")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--mask-ratios", type=float, nargs="+", default=(1.0, 0.5, 0.1))
    parser.add_argument("--max-rows", type=int, default=256)
    parser.add_argument("--max-features", type=int, default=512)
    parser.add_argument("--seed", type=int, default=826101)
    parser.add_argument("--expected-checkpoint-sha256")
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = _parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")
    ratios = _parse_mask_ratios(args.mask_ratios)
    checkpoint_sha = _sha256(args.checkpoint)
    if args.expected_checkpoint_sha256 and checkpoint_sha != args.expected_checkpoint_sha256:
        raise ValueError("checkpoint SHA-256 mismatch")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    config = _load_config(args)
    loader, metadata = create_dataloader(
        config,
        "train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=args.batch_size,
    )
    train_state = init_train_state(config, metadata, rank=0, world_size=1)
    train_state.model.requires_grad_(False).eval()
    base_model = _get_base_model(train_state.model)
    _set_name, batch, _effective = next(_batch_stream(loader))
    batch = {key: value.cuda() for key, value in batch.items()}
    collector = LayerCallCollector(max_rows=args.max_rows, max_features=args.max_features)
    collector.attach(base_model.core.recurrent_block)
    generator = torch.Generator(device="cuda")
    generator.manual_seed(args.seed + 1)
    try:
        for ratio in ratios:
            state_name = f"mask_ratio_{ratio:.4f}"
            collector.reset_state(state_name)
            initial = base_model.initial_carry(batch)
            tokens = _controlled_tokens(
                batch["labels"],
                mask_ratio=ratio,
                mask_token_id=int(base_model.config.mask_token_id),
                generator=generator,
            )
            train_timesteps = int(base_model.core.masking_scheduler.num_train_timesteps)
            carry = base_model.initialize_drm_refinement_carry(
                initial,
                tokens,
                initial_timestep=max(1, round(ratio * train_timesteps)),
                mask_token_id=int(base_model.config.mask_token_id),
            )
            base_model(carry=carry, batch=batch)
    finally:
        collector.close()
    result = {
        "diagnostic": "DRM recurrent call-level representation collapse",
        "interpretation": (
            "A shared physical layer is expected in DRM. Evidence of collapse would instead be "
            "low effective/stable rank, concentrated singular energy or feature RMS, and "
            "successive-call CKA near one with a vanishing relative update."
        ),
        "selection_status": "label-informed support/train diagnostic; not deployable ARC evaluation",
        "query_labels_loaded": False,
        "dynamic_online_augmentation": False,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_sha,
        "source_config": str(args.source_config.resolve()),
        "data": str(args.data.resolve()),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "mask_ratios": list(ratios),
        "activation_sketch": {"max_rows": args.max_rows, "max_features": args.max_features},
        "states": _summarize_calls(collector.calls),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "states": len(result["states"])}, sort_keys=True))


if __name__ == "__main__":
    main()
