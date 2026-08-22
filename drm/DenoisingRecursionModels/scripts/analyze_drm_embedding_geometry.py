#!/usr/bin/env python3
"""Audit ARC label-embedding geometry relevant to soft-state interpolation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch


LABEL_EMBEDDING_SUFFIX = "embed_tokens_labels.embedding_weight"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(values: torch.Tensor) -> dict[str, float]:
    values = values.detach().to(torch.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(unbiased=False)),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
    }


def embedding_geometry(
    embedding: torch.Tensor,
    *,
    color_start: int = 2,
    color_count: int = 10,
    mask_token_id: int = 12,
) -> dict[str, Any]:
    """Summarize norm and angular geometry for ARC colors and MASK."""

    if embedding.ndim != 2:
        raise ValueError("label embedding must have shape [vocabulary, hidden]")
    if color_count < 2:
        raise ValueError("embedding geometry requires at least two colors")
    color_stop = color_start + color_count
    if color_start < 0 or color_stop > embedding.shape[0]:
        raise ValueError("ARC color token range is outside the vocabulary")
    if not 0 <= mask_token_id < embedding.shape[0]:
        raise ValueError("MASK token is outside the vocabulary")
    if color_start <= mask_token_id < color_stop:
        raise ValueError("MASK token must not overlap ARC colors")

    weight = embedding.detach().to(torch.float64)
    colors = weight[color_start:color_stop]
    mask = weight[mask_token_id]
    color_norms = colors.norm(dim=-1)
    mask_norm = mask.norm()
    if float(mask_norm) <= 0 or bool((color_norms <= 0).any()):
        raise ValueError("MASK and color embeddings must have positive norm")

    color_directions = torch.nn.functional.normalize(colors, dim=-1)
    mask_direction = torch.nn.functional.normalize(mask, dim=-1)
    mask_color_cosine = color_directions @ mask_direction
    mask_color_angles = torch.rad2deg(
        torch.acos(mask_color_cosine.clamp(-1.0, 1.0))
    )
    color_cosine = color_directions @ color_directions.T
    upper = torch.triu_indices(color_count, color_count, offset=1)
    color_pair_angles = torch.rad2deg(
        torch.acos(color_cosine[upper[0], upper[1]].clamp(-1.0, 1.0))
    )

    norm_summary = _summary(color_norms)
    norm_summary["coefficient_of_variation"] = (
        norm_summary["std"] / norm_summary["mean"]
    )
    return {
        "vocabulary_size": int(weight.shape[0]),
        "hidden_size": int(weight.shape[1]),
        "color_token_ids": list(range(color_start, color_stop)),
        "mask_token_id": mask_token_id,
        "mask_norm": float(mask_norm),
        "color_norm": norm_summary,
        "mask_color_angle_degrees": _summary(mask_color_angles),
        "color_pair_angle_degrees": _summary(color_pair_angles),
        "mask_color_cosine": _summary(mask_color_cosine),
    }


def load_checkpoint_geometry(path: Path) -> tuple[dict[str, Any], torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(
        payload.get("model_state_dict"), dict
    ):
        raise ValueError(f"checkpoint has no model_state_dict: {path}")
    state = payload["model_state_dict"]
    keys = [key for key in state if key.endswith(LABEL_EMBEDDING_SUFFIX)]
    if len(keys) != 1:
        raise ValueError(
            f"expected exactly one label embedding in {path}, found {keys}"
        )
    embedding = state[keys[0]].detach().cpu()
    report = embedding_geometry(embedding)
    report.update(
        {
            "checkpoint": str(path.resolve()),
            "checkpoint_sha256": _sha256(path),
            "checkpoint_bytes": path.stat().st_size,
            "checkpoint_step": int(payload.get("step", -1)),
            "embedding_key": keys[0],
        }
    )
    return report, embedding


def _parse_checkpoint(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("checkpoint must be LABEL=PATH")
    label, raw_path = value.split("=", 1)
    if not label:
        raise argparse.ArgumentTypeError("checkpoint label must be nonempty")
    path = Path(raw_path)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"checkpoint is not a file: {path}")
    return label, path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        action="append",
        type=_parse_checkpoint,
        required=True,
        help="Checkpoint as LABEL=PATH; repeat to compare checkpoints.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    labels = [label for label, _ in args.checkpoint]
    if len(labels) != len(set(labels)):
        raise ValueError("checkpoint labels must be unique")

    checkpoints: dict[str, dict[str, Any]] = {}
    embeddings: dict[str, torch.Tensor] = {}
    for label, path in args.checkpoint:
        checkpoints[label], embeddings[label] = load_checkpoint_geometry(path)

    comparisons: dict[str, dict[str, float]] = {}
    if len(labels) > 1:
        reference = embeddings[labels[0]].to(torch.float64)
        for label in labels[1:]:
            candidate = embeddings[label].to(torch.float64)
            if candidate.shape != reference.shape:
                raise ValueError("compared label embeddings must have equal shape")
            cosine = torch.nn.functional.cosine_similarity(
                reference,
                candidate,
                dim=-1,
            )
            comparisons[f"{labels[0]}_vs_{label}"] = {
                "all_token_cosine_mean": float(cosine.mean()),
                "all_token_cosine_minimum": float(cosine.min()),
                "embedding_update_l2": float((candidate - reference).norm()),
                "embedding_reference_l2": float(reference.norm()),
                "relative_embedding_update_l2": float(
                    (candidate - reference).norm() / reference.norm()
                ),
            }

    result = {
        "schema_version": 1,
        "purpose": (
            "test whether DRM label embeddings occupy a near-constant-norm "
            "hyperspherical regime where raw linear interpolation may be "
            "geometrically mismatched"
        ),
        "paper": "https://arxiv.org/abs/2608.06529",
        "checkpoints": checkpoints,
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
