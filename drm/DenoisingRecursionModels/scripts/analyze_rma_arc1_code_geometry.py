#!/usr/bin/env python3
"""Measure per-task ARC-1 memory-code diversity across RMA checkpoints."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

from models.losses import ACTLossHeadV2  # noqa: E402
from models.recursive_reasoning.rm import RecursiveReasoningModel  # noqa: E402
from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig  # noqa: E402


DEFAULT_CHECKPOINTS = {
    "m0_source": (
        ROOT
        / "checkpoints"
        / "rma_arc1_smallest20_heads8_seed42"
        / "m0_joint"
        / "joint"
        / "step_800"
    ),
    "compute_control": (
        ROOT
        / "checkpoints"
        / "rma_arc1_alignment_seed42"
        / "compute_control"
        / "step_400"
    ),
    "aligned": (
        ROOT
        / "checkpoints"
        / "rma_arc1_alignment_seed42"
        / "aligned"
        / "step_400"
    ),
}


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "arc1_smallest20_aug32_interleaved",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT
            / "results"
            / "rma_arc1_alignment_seed42"
            / "code_geometry.json"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        nargs=2,
        metavar=("NAME", "PATH"),
        default=[],
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser.parse_args(argv)


def summarize_code_geometry(
    code: torch.Tensor,
    top_indices: torch.Tensor,
    top_weights: torch.Tensor,
) -> dict[str, Any]:
    """Return addressing and matrix-rank diagnostics for task codes."""

    if code.ndim != 2:
        raise ValueError("code must have shape (tasks, atoms)")
    if top_indices.shape != top_weights.shape:
        raise ValueError("top indices and weights must have equal shapes")
    if top_indices.shape[0] != code.shape[0]:
        raise ValueError("selection batch must match code tasks")
    task_count, atom_count = code.shape
    normalized = torch.nn.functional.normalize(
        code.to(torch.float32),
        dim=-1,
    )
    cosine = normalized @ normalized.transpose(0, 1)
    off_diagonal = cosine[~torch.eye(task_count, dtype=torch.bool)]
    centered = code.to(torch.float32) - code.to(torch.float32).mean(
        dim=0,
        keepdim=True,
    )
    singular_values = torch.linalg.svdvals(centered)
    energy = singular_values.square()
    effective_rank = (
        energy.sum().square() / energy.square().sum().clamp_min(1e-12)
    )
    probabilities = top_weights.to(torch.float32)
    entropy = -(
        probabilities * probabilities.clamp_min(1e-9).log()
    ).sum(dim=-1)
    load = torch.zeros(atom_count, dtype=torch.float32)
    load.scatter_add_(
        0,
        top_indices.cpu().reshape(-1),
        probabilities.cpu().reshape(-1),
    )
    load /= task_count
    top1 = top_indices[:, 0].cpu().tolist()
    signatures = [
        tuple(sorted(int(index) for index in row))
        for row in top_indices.cpu().tolist()
    ]
    return {
        "tasks": task_count,
        "atoms": atom_count,
        "code_rms": float(code.to(torch.float32).square().mean().sqrt()),
        "off_diagonal_cosine_mean": float(off_diagonal.mean()),
        "off_diagonal_cosine_std": float(off_diagonal.std()),
        "centered_effective_rank": float(effective_rank),
        "centered_singular_values": [
            float(value) for value in singular_values.cpu()
        ],
        "selection_effective_atoms": float(entropy.exp().mean()),
        "selection_top_weight": float(probabilities.max(dim=-1).values.mean()),
        "unique_top1_atoms": len(set(top1)),
        "top1_counts": {
            str(atom): count for atom, count in sorted(Counter(top1).items())
        },
        "unique_topk_signatures": len(set(signatures)),
        "atom_load": [float(value) for value in load],
    }


def _first_task_batch(
    data_path: Path,
) -> tuple[dict[str, torch.Tensor], list[str], dict[str, Any]]:
    metadata = json.loads(
        (data_path / "test" / "dataset.json").read_text(encoding="utf-8")
    )
    tasks = list(
        json.loads(
            (data_path / "test_puzzles.json").read_text(encoding="utf-8")
        )
    )
    if len(tasks) < 2:
        raise ValueError("code geometry requires at least two ARC tasks")
    batch_size = max(64, len(tasks))
    dataset = PuzzleDataset(
        PuzzleDatasetConfig(
            seed=42,
            dataset_paths=[str(data_path)],
            global_batch_size=batch_size,
            test_set_mode=True,
            epochs_per_iter=1,
            rank=0,
            num_replicas=1,
            support_context=True,
            support_max_examples=8,
        ),
        split="test",
    )
    _set_name, batch, valid_count = next(iter(dataset))
    if valid_count < len(tasks):
        raise ValueError("first interleaved batch does not contain every task")
    return (
        {name: value[: len(tasks)] for name, value in batch.items()},
        [name.split("::", 1)[-1] for name in tasks],
        metadata,
    )


def _checkpoint_codes(
    checkpoint: Path,
    batch: dict[str, torch.Tensor],
    metadata: dict[str, Any],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    architecture = dict(payload["config"]["arch"])
    loss = architecture.pop("loss")
    architecture.pop("name")
    architecture.update(
        {
            "batch_size": batch["inputs"].shape[0],
            "seq_len": int(metadata["seq_len"]),
            "num_puzzle_identifiers": int(
                metadata["num_puzzle_identifiers"]
            ),
            "vocab_size": int(metadata["vocab_size"]),
            "mask_token_id": int(metadata["mask_token_id"]),
        }
    )
    model = ACTLossHeadV2(
        RecursiveReasoningModel(architecture),
        loss_type=loss["loss_type"],
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device).eval()
    device_batch = {name: value.to(device) for name, value in batch.items()}
    with torch.inference_mode():
        task_prefix = model.model.core.encode_task(device_batch)
        if task_prefix is None:
            raise RuntimeError("checkpoint produced no support task prefix")
        memory = model.model.core.refinement_memory_atoms
        code = memory.initialize_code(task_prefix[:, 0])
        top_indices, top_weights = memory._selection(code)
    return code.cpu(), top_indices.cpu(), top_weights.cpu()


def _checkpoint_comparison(
    first: dict[str, torch.Tensor],
    second: dict[str, torch.Tensor],
) -> dict[str, Any]:
    first_code = first["code"].to(torch.float32)
    second_code = second["code"].to(torch.float32)
    corresponding_cosine = torch.nn.functional.cosine_similarity(
        first_code,
        second_code,
        dim=-1,
    )
    first_top = first["top_indices"]
    second_top = second["top_indices"]
    jaccards = []
    for first_row, second_row in zip(first_top.tolist(), second_top.tolist()):
        first_set = set(first_row)
        second_set = set(second_row)
        jaccards.append(len(first_set & second_set) / len(first_set | second_set))
    return {
        "corresponding_code_cosine_mean": float(corresponding_cosine.mean()),
        "top1_same_fraction": float(
            (first_top[:, 0] == second_top[:, 0]).to(torch.float32).mean()
        ),
        "topk_jaccard_mean": float(np.mean(jaccards)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    data_path = args.data.resolve()
    output_path = args.output.resolve()
    checkpoints = (
        {name: Path(path).resolve() for name, path in args.checkpoint}
        if args.checkpoint
        else {name: path.resolve() for name, path in DEFAULT_CHECKPOINTS.items()}
    )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA code analysis requested but no GPU is available")
    device = torch.device(args.device)
    batch, task_ids, metadata = _first_task_batch(data_path)
    tensors: dict[str, dict[str, torch.Tensor]] = {}
    summaries: dict[str, Any] = {}
    for name, checkpoint in checkpoints.items():
        code, top_indices, top_weights = _checkpoint_codes(
            checkpoint,
            batch,
            metadata,
            device=device,
        )
        tensors[name] = {
            "code": code,
            "top_indices": top_indices,
            "top_weights": top_weights,
        }
        summaries[name] = {
            "checkpoint": str(checkpoint),
            "geometry": summarize_code_geometry(
                code,
                top_indices,
                top_weights,
            ),
            "tasks": {
                task_id: {
                    "top_indices": [int(value) for value in indices],
                    "top_weights": [float(value) for value in weights],
                }
                for task_id, indices, weights in zip(
                    task_ids,
                    top_indices.tolist(),
                    top_weights.tolist(),
                )
            },
        }
    comparisons = {}
    names = list(tensors)
    for second_index in range(1, len(names)):
        for first_index in range(second_index):
            first = names[first_index]
            second = names[second_index]
            comparisons[f"{second}_vs_{first}"] = _checkpoint_comparison(
                tensors[second],
                tensors[first],
            )
    payload = {
        "format_version": 1,
        "experiment": "rma_arc1_code_geometry",
        "data": str(data_path),
        "task_ids": task_ids,
        "checkpoints": summaries,
        "comparisons": comparisons,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"[rma-code] output={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
