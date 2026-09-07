#!/usr/bin/env python3
"""Groupwise input-only TTT with fresh low-rank IDs and a frozen projection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import torch
from torch import nn

import nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split as evaluator


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ProjectedGroupwisePromptEmbedding(nn.Module):
    """Fresh per-task and per-task/view low-rank rows under a frozen projection."""

    projection_weight: torch.Tensor | None = None

    def __init__(
        self,
        *,
        tasks: int,
        views: int,
        virtual_tokens: int,
        token_dim: int,
        mode: str,
    ) -> None:
        super().__init__()
        weight = self.projection_weight
        if weight is None:
            raise RuntimeError("conditioning projection was not loaded")
        if weight.ndim != 2:
            raise ValueError("conditioning projection must be a matrix")
        output_dim, id_dim = weight.shape
        if output_dim != virtual_tokens * token_dim:
            raise ValueError("conditioning projection output does not match prompt dimensions")
        if min(tasks, views, virtual_tokens, token_dim, id_dim) < 1:
            raise ValueError("prompt dimensions must be positive")
        self.tasks = tasks
        self.views = views
        self.virtual_tokens = virtual_tokens
        self.token_dim = token_dim
        self.task = nn.Parameter(torch.zeros(tasks, id_dim))
        self.augmentation = nn.Parameter(torch.zeros(tasks, views, id_dim))
        self.projection = nn.Linear(id_dim, output_dim, bias=False)
        with torch.no_grad():
            self.projection.weight.copy_(weight.float())
        self.projection.requires_grad_(False)
        self.mode = mode
        if mode == "shared":
            self.augmentation.requires_grad_(False)
        elif mode == "flat":
            self.task.requires_grad_(False)
        elif mode != "factorized":
            raise ValueError(f"unknown prompt mode: {mode}")

    def forward(self, indices: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        del indices
        task_index = torch.div(task_ids, self.views, rounding_mode="floor")
        view_index = torch.remainder(task_ids, self.views)
        if torch.any(task_index < 0) or torch.any(task_index >= self.tasks):
            raise IndexError("composite task/view ID is out of range")
        shared = self.task.index_select(0, task_index)
        residual = self.augmentation[task_index, view_index]
        combined = residual if self.mode == "flat" else shared + residual
        return self.projection(combined).reshape(int(task_ids.shape[0]), self.virtual_tokens, self.token_dim)


def load_projection(path: Path) -> torch.Tensor:
    state: Any = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or "projection.weight" not in state:
        raise ValueError("conditioning checkpoint lacks projection.weight")
    weight = state["projection.weight"]
    if not isinstance(weight, torch.Tensor):
        raise TypeError("conditioning projection is not a tensor")
    return weight.detach().float().cpu()


def extract_run_dir(arguments: list[str]) -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-dir", type=Path, required=True)
    known, _ = parser.parse_known_args(arguments)
    return known.run_dir.resolve()


def add_projection_receipt(run_dir: Path, checkpoint: Path, base_evaluator: Path, wrapper: Path) -> None:
    additions = {
        "groupwise_conditioning_schema": "fresh-projected-task-view-ids-v1",
        "conditioning_checkpoint": str(checkpoint),
        "conditioning_checkpoint_sha256": sha256(checkpoint),
        "conditioning_reuse_contract": (
            "reuse frozen projection only; create fresh zero low-rank task and "
            "task/view rows for every evaluation group"
        ),
        "conditioning_projection_trainable": False,
        "base_groupwise_evaluator_sha256": sha256(base_evaluator),
        "projected_groupwise_wrapper_sha256": sha256(wrapper),
    }
    for name in ("config.json", "result.json"):
        path = run_dir / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key, value in additions.items():
            if key in payload and payload[key] != value:
                raise ValueError(f"projection receipt drift in {name}: {key}")
            payload[key] = value
        evaluator.atomic_json(path, payload)


def main() -> int:
    wrapper_parser = argparse.ArgumentParser(add_help=False)
    wrapper_parser.add_argument("--conditioning-checkpoint", type=Path, required=True)
    known, remaining = wrapper_parser.parse_known_args()
    checkpoint = known.conditioning_checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    run_dir = extract_run_dir(remaining)
    ProjectedGroupwisePromptEmbedding.projection_weight = load_projection(checkpoint)
    evaluator.GroupwisePromptEmbedding = ProjectedGroupwisePromptEmbedding
    sys.argv = [sys.argv[0], *remaining]
    try:
        status = evaluator.main()
        if status != 0:
            return status
        # The underlying evaluator seals its native artifacts first. Hide that
        # marker while binding the projection-only receipt so observers never
        # see a projected run as complete with unbound config/result files.
        (run_dir / "COMPLETE").unlink(missing_ok=True)
        add_projection_receipt(
            run_dir,
            checkpoint,
            Path(evaluator.__file__).resolve(),
            Path(__file__).resolve(),
        )
        (run_dir / "COMPLETE").touch()
        return 0
    except Exception as exc:
        (run_dir / "COMPLETE").unlink(missing_ok=True)
        (run_dir / "FAILED").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
