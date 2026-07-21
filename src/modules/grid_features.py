"""Shared ARC output-feature targets, prediction heads, and candidate scoring.

The extractor in this module is deliberately the single source of truth for
training targets and candidate-side features.  It does not infer a background
colour and all spatial summaries are padded to the fixed MVP canvas.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, fields
import json
import math
import os
from typing import Any

import numpy as np


MAX_GRID_SIZE = 30
NUM_COLORS = 10
TOP_K_COMPONENTS = 4
COUNT_CLASS_OVERFLOW = 16
COUNT_NUM_CLASSES = COUNT_CLASS_OVERFLOW + 1

GRID_FEATURE_HEAD_FILENAME = "grid_feature_head.pt"
GRID_FEATURE_CONFIG_FILENAME = "grid_feature_head_config.json"


def _resolve_model_hidden_size(model: Any) -> int | None:
    """Find the encoder/decoder width through PEFT and wrapper layers."""
    pending: list[Any] = [model]
    visited: set[int] = set()
    while pending:
        current = pending.pop(0)
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))

        config = getattr(current, "config", None)
        config_queue: list[Any] = [config]
        config_visited: set[int] = set()
        while config_queue:
            config_obj = config_queue.pop(0)
            if config_obj is None or id(config_obj) in config_visited:
                continue
            config_visited.add(id(config_obj))
            for attr in ("d_model", "hidden_size"):
                value = config_obj.get(attr) if isinstance(config_obj, Mapping) else getattr(config_obj, attr, None)
                if value is not None:
                    try:
                        return int(value)
                    except (TypeError, ValueError):
                        pass
            for attr in ("encoder", "decoder", "text_config", "model_config", "vision_config"):
                nested = config_obj.get(attr) if isinstance(config_obj, Mapping) else getattr(config_obj, attr, None)
                if nested is not None:
                    config_queue.append(nested)

        get_base_model = getattr(current, "get_base_model", None)
        if callable(get_base_model):
            with suppress(Exception):
                pending.append(get_base_model())
        for attr in ("base_model", "model", "module"):
            nested = getattr(current, attr, None)
            if nested is not None and not callable(nested):
                pending.append(nested)
    return None


FEATURE_FAMILY_NAMES = (
    "dimensions",
    "palette_color_mass",
    "aligned_edits",
    "projections",
    "components_topology",
    "regularity",
)


@dataclass
class GridFeatureTargets:
    """Fixed-shape, serializable targets for one input/output pair."""

    # Canvas
    output_height: int
    output_width: int

    # Color
    palette_present: np.ndarray
    color_mass: np.ndarray
    num_colors: int

    # Input-output edits
    same_size: bool
    change_mask: np.ndarray
    change_mask_valid: np.ndarray
    transition_matrix: np.ndarray
    aligned_edits_available: bool

    # Spatial projections
    row_color_mass: np.ndarray
    column_color_mass: np.ndarray
    valid_rows: np.ndarray
    valid_columns: np.ndarray

    # Components and topology
    component_count_4: np.ndarray
    component_count_8: np.ndarray
    top_component_area_fraction: np.ndarray
    hole_count: np.ndarray

    # Regularity
    symmetry_error: np.ndarray
    symmetry_available: np.ndarray
    num_unique_rows: int
    num_unique_columns: int
    horizontal_period: int
    vertical_period: int

    def as_dict(self) -> dict[str, Any]:
        """Return values suitable for a HuggingFace Dataset or JSON."""
        result: dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, np.ndarray):
                result[field.name] = value.tolist()
            elif isinstance(value, np.generic):
                result[field.name] = value.item()
            else:
                result[field.name] = value
        return result

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> GridFeatureTargets:
        """Rehydrate targets from a Dataset row or a plain mapping."""
        converted: dict[str, Any] = {}
        array_fields = {
            "palette_present": bool,
            "color_mass": float,
            "change_mask": bool,
            "change_mask_valid": bool,
            "transition_matrix": float,
            "row_color_mass": float,
            "column_color_mass": float,
            "valid_rows": bool,
            "valid_columns": bool,
            "component_count_4": int,
            "component_count_8": int,
            "top_component_area_fraction": float,
            "hole_count": int,
            "symmetry_error": float,
            "symmetry_available": bool,
        }
        for field in fields(cls):
            value = values.get(field.name)
            if field.name in array_fields:
                converted[field.name] = np.asarray(value, dtype=array_fields[field.name])
            elif field.name in {
                "output_height",
                "output_width",
                "num_colors",
                "num_unique_rows",
                "num_unique_columns",
                "horizontal_period",
                "vertical_period",
            }:
                converted[field.name] = int(value)
            else:
                converted[field.name] = bool(value)
        return cls(**converted)


GRID_FEATURE_COLUMNS = frozenset(field.name for field in fields(GridFeatureTargets))


def _coerce_grid(grid: Any, *, name: str) -> np.ndarray:
    if isinstance(grid, np.ndarray):
        array = grid
    elif isinstance(grid, (list, tuple)):
        try:
            array = np.asarray(grid)
        except Exception as exc:  # pragma: no cover - defensive numpy path
            raise ValueError(f"{name} could not be converted to an array") from exc
    else:
        raise ValueError(f"{name} must be a non-empty rectangular grid")
    if array.ndim != 2 or array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError(f"{name} must be a non-empty rectangular grid")
    if array.shape[0] > MAX_GRID_SIZE or array.shape[1] > MAX_GRID_SIZE:
        raise ValueError(
            f"{name} exceeds MAX_GRID_SIZE={MAX_GRID_SIZE}: shape={tuple(array.shape)}"
        )
    try:
        numeric = array.astype(np.int64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain integer colours") from exc
    try:
        if not np.array_equal(array, numeric):
            raise ValueError(f"{name} must contain integer colours")
    except TypeError as exc:
        raise ValueError(f"{name} must contain integer colours") from exc
    if np.any(numeric < 0) or np.any(numeric >= NUM_COLORS):
        raise ValueError(f"{name} colours must be in [0, {NUM_COLORS - 1}]")
    return np.asarray(numeric, dtype=np.int64)


def _component_areas(mask: np.ndarray, connectivity: int) -> tuple[list[int], list[bool]]:
    """Return component areas and boundary-touch flags for a boolean mask."""
    if connectivity == 4:
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    elif connectivity == 8:
        offsets = tuple(
            (dr, dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if dr or dc
        )
    else:  # pragma: no cover - internal callers use 4 or 8
        raise ValueError("connectivity must be 4 or 8")

    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    areas: list[int] = []
    touches: list[bool] = []
    for row in range(height):
        for col in range(width):
            if not bool(mask[row, col]) or visited[row, col]:
                continue
            queue: deque[tuple[int, int]] = deque([(row, col)])
            visited[row, col] = True
            area = 0
            touches_boundary = False
            while queue:
                cur_row, cur_col = queue.popleft()
                area += 1
                if (
                    cur_row == 0
                    or cur_col == 0
                    or cur_row == height - 1
                    or cur_col == width - 1
                ):
                    touches_boundary = True
                for dr, dc in offsets:
                    next_row, next_col = cur_row + dr, cur_col + dc
                    if not (0 <= next_row < height and 0 <= next_col < width):
                        continue
                    if bool(mask[next_row, next_col]) and not visited[next_row, next_col]:
                        visited[next_row, next_col] = True
                        queue.append((next_row, next_col))
            areas.append(area)
            touches.append(touches_boundary)
    return areas, touches


def _smallest_period(values: Sequence[tuple[int, ...]]) -> int:
    length = len(values)
    if length <= 1:
        return max(1, length)
    for period in range(1, length + 1):
        if all(values[index] == values[index % period] for index in range(length)):
            return period
    return length


def _symmetry_errors(output: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    area = float(output.size)
    transforms: list[np.ndarray] = [
        np.flipud(output),
        np.fliplr(output),
        np.rot90(output, 2),
    ]
    available = [True, True, True]
    if output.shape[0] == output.shape[1]:
        # Main-diagonal reflection is transpose; anti-diagonal reflection is
        # transpose after a 180-degree rotation.
        transforms.extend([output.T, np.rot90(output, 2).T])
        available.extend([True, True])
    else:
        transforms.extend([np.zeros_like(output), np.zeros_like(output)])
        available.extend([False, False])
    errors = np.asarray(
        [float(np.not_equal(output, transformed).sum()) / area for transformed in transforms],
        dtype=np.float32,
    )
    return errors, np.asarray(available, dtype=bool)


def extract_features(input_grid: Any, output_grid: Any) -> GridFeatureTargets:
    """Extract the six MVP feature families from one input/output pair."""
    source = _coerce_grid(input_grid, name="input_grid")
    output = _coerce_grid(output_grid, name="output_grid")
    output_height, output_width = (int(output.shape[0]), int(output.shape[1]))
    output_area = float(output.size)

    palette_present = np.zeros(NUM_COLORS, dtype=bool)
    color_mass = np.zeros(NUM_COLORS, dtype=np.float32)
    output_counts = np.bincount(output.reshape(-1), minlength=NUM_COLORS)
    palette_present[output_counts > 0] = True
    color_mass[:] = output_counts.astype(np.float32) / output_area
    num_colors = int(np.count_nonzero(output_counts))

    row_color_mass = np.zeros((MAX_GRID_SIZE, NUM_COLORS), dtype=np.float32)
    for row in range(output_height):
        row_counts = np.bincount(output[row], minlength=NUM_COLORS)
        row_color_mass[row] = row_counts.astype(np.float32) / float(output_width)
    column_color_mass = np.zeros((MAX_GRID_SIZE, NUM_COLORS), dtype=np.float32)
    for col in range(output_width):
        col_counts = np.bincount(output[:, col], minlength=NUM_COLORS)
        column_color_mass[col] = col_counts.astype(np.float32) / float(output_height)
    valid_rows = np.zeros(MAX_GRID_SIZE, dtype=bool)
    valid_rows[:output_height] = True
    valid_columns = np.zeros(MAX_GRID_SIZE, dtype=bool)
    valid_columns[:output_width] = True

    component_count_4 = np.zeros(NUM_COLORS, dtype=np.int64)
    component_count_8 = np.zeros(NUM_COLORS, dtype=np.int64)
    top_component_area_fraction = np.zeros((NUM_COLORS, TOP_K_COMPONENTS), dtype=np.float32)
    hole_count = np.zeros(NUM_COLORS, dtype=np.int64)
    for colour in range(NUM_COLORS):
        colour_mask = output == colour
        areas_4, _touches_4 = _component_areas(colour_mask, 4)
        areas_8, _touches_8 = _component_areas(colour_mask, 8)
        component_count_4[colour] = len(areas_4)
        component_count_8[colour] = len(areas_8)
        for index, area in enumerate(sorted(areas_4, reverse=True)[:TOP_K_COMPONENTS]):
            top_component_area_fraction[colour, index] = float(area) / output_area
        _hole_areas, hole_touches = _component_areas(~colour_mask, 8)
        hole_count[colour] = int(sum(not touches for touches in hole_touches))

    same_size = bool(source.shape == output.shape)
    change_mask = np.zeros((MAX_GRID_SIZE, MAX_GRID_SIZE), dtype=bool)
    change_mask_valid = np.zeros((MAX_GRID_SIZE, MAX_GRID_SIZE), dtype=bool)
    transition_matrix = np.zeros((NUM_COLORS, NUM_COLORS), dtype=np.float32)
    aligned_edits_available = same_size
    if same_size:
        change_mask[:output_height, :output_width] = source != output
        change_mask_valid[:output_height, :output_width] = True
        np.add.at(transition_matrix, (source.reshape(-1), output.reshape(-1)), 1.0)
        transition_matrix /= float(source.size)

    symmetry_error, symmetry_available = _symmetry_errors(output)
    row_values = [tuple(int(value) for value in row) for row in output]
    column_values = [tuple(int(value) for value in output[:, col]) for col in range(output_width)]

    return GridFeatureTargets(
        output_height=output_height,
        output_width=output_width,
        palette_present=palette_present,
        color_mass=color_mass,
        num_colors=num_colors,
        same_size=same_size,
        change_mask=change_mask,
        change_mask_valid=change_mask_valid,
        transition_matrix=transition_matrix,
        aligned_edits_available=aligned_edits_available,
        row_color_mass=row_color_mass,
        column_color_mass=column_color_mass,
        valid_rows=valid_rows,
        valid_columns=valid_columns,
        component_count_4=component_count_4,
        component_count_8=component_count_8,
        top_component_area_fraction=top_component_area_fraction,
        hole_count=hole_count,
        symmetry_error=symmetry_error,
        symmetry_available=symmetry_available,
        num_unique_rows=len(set(row_values)),
        num_unique_columns=len(set(column_values)),
        horizontal_period=_smallest_period(row_values),
        vertical_period=_smallest_period(column_values),
    )


extract_grid_features = extract_features
extract_feature_targets = extract_features
extract_grid_feature_targets = extract_features


def build_grid_feature_metadata(input_grid: Any, target_grid: Any) -> dict[str, Any]:
    """Build Dataset-compatible feature columns from a pair of grids."""
    return extract_features(input_grid, target_grid).as_dict()


def compact_count_class(count: int) -> int:
    """Map a component/hole count to the 0..15, 16+ categorical target."""
    return min(COUNT_CLASS_OVERFLOW, max(0, int(count)))


def compact_count_classes(values: Any) -> np.ndarray:
    return np.minimum(COUNT_CLASS_OVERFLOW, np.maximum(0, np.asarray(values, dtype=np.int64)))


def _safe_probability_vector(value: Any, classes: int) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size != classes or not np.all(np.isfinite(array)):
        return None
    if np.any(array < 0.0) or float(array.sum()) <= 0.0:
        shifted = array - float(np.max(array))
        exp = np.exp(np.clip(shifted, -60.0, 60.0))
        total = float(exp.sum())
        return exp / total if total > 0.0 else None
    total = float(array.sum())
    return array / total


def _softmax_probability_vector(value: Any, classes: int) -> np.ndarray | None:
    array = _numpy_array(value, dtype=np.float64).reshape(-1)
    if array.size != classes or not np.all(np.isfinite(array)):
        return None
    shifted = array - float(np.max(array))
    exp = np.exp(np.clip(shifted, -60.0, 60.0))
    total = float(exp.sum())
    return exp / total if total > 0.0 else None


def _prediction_value(predicted: Any, *names: str) -> Any:
    if isinstance(predicted, GridFeaturePredictions):
        predicted = predicted.values
    if isinstance(predicted, Mapping):
        for name in names:
            if name in predicted:
                return predicted[name]
    return None


def _numpy_array(value: Any, *, dtype: Any = None) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


@dataclass
class GridFeaturePredictions:
    """Decoded feature-head outputs used by the scorer."""

    values: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return dict(self.values)

    def __getitem__(self, key: str) -> Any:
        return self.values[key]


def _probabilities_from_output(raw: Mapping[str, Any], name: str, classes: int) -> np.ndarray:
    logits = _numpy_array(raw[name], dtype=np.float64)
    logits = logits.reshape(-1, classes)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(np.clip(shifted, -60.0, 60.0))
    probs = exp / np.clip(exp.sum(axis=-1, keepdims=True), 1e-12, None)
    return probs


def decode_feature_head_outputs(raw_outputs: Mapping[str, Any]) -> GridFeaturePredictions:
    """Convert raw torch/numpy head outputs to scorer-friendly probabilities."""
    decoded: dict[str, Any] = {}

    def sigmoid(name: str, output_name: str | None = None) -> None:
        value = _numpy_array(raw_outputs[name], dtype=np.float64)
        decoded[output_name or name.replace("_logits", "_probs")] = 1.0 / (1.0 + np.exp(-np.clip(value, -60.0, 60.0)))

    for name, classes in (
        ("output_height_logits", MAX_GRID_SIZE),
        ("output_width_logits", MAX_GRID_SIZE),
        ("num_colors_logits", NUM_COLORS),
        ("num_unique_rows_logits", MAX_GRID_SIZE),
        ("num_unique_columns_logits", MAX_GRID_SIZE),
        ("horizontal_period_logits", MAX_GRID_SIZE),
        ("vertical_period_logits", MAX_GRID_SIZE),
    ):
        if name in raw_outputs:
            decoded[name.replace("_logits", "_probs")] = _probabilities_from_output(raw_outputs, name, classes)
    for name in (
        "palette_logits",
        "same_size_logits",
        "change_mask_logits",
    ):
        if name in raw_outputs:
            sigmoid(name)
    for name in ("component_count_4_logits", "component_count_8_logits", "hole_count_logits"):
        if name in raw_outputs:
            value = _numpy_array(raw_outputs[name], dtype=np.float64)
            shifted = value - np.max(value, axis=-1, keepdims=True)
            exp = np.exp(np.clip(shifted, -60.0, 60.0))
            decoded[name.replace("_logits", "_probs")] = exp / np.clip(exp.sum(axis=-1, keepdims=True), 1e-12, None)
    for name in ("color_mass", "transition_matrix"):
        if name in raw_outputs:
            value = _numpy_array(raw_outputs[name], dtype=np.float64)
            flat = value.reshape(value.shape[0], -1) if value.ndim > 1 else value.reshape(1, -1)
            shifted = flat - np.max(flat, axis=-1, keepdims=True)
            exp = np.exp(np.clip(shifted, -60.0, 60.0))
            normalized = exp / np.clip(exp.sum(axis=-1, keepdims=True), 1e-12, None)
            decoded[name] = normalized.reshape(value.shape if value.ndim > 1 else (normalized.shape[-1],))
    for name in (
        "row_color_mass",
        "column_color_mass",
        "top_component_area_fraction",
        "symmetry_error",
    ):
        if name in raw_outputs:
            value = _numpy_array(raw_outputs[name], dtype=np.float64)
            decoded[name] = 1.0 / (1.0 + np.exp(-np.clip(value, -60.0, 60.0)))
    for key, value in raw_outputs.items():
        if key not in decoded and not key.endswith("_logits"):
            decoded[key] = _numpy_array(value) if hasattr(value, "shape") else value
    return GridFeaturePredictions(decoded)


try:  # torch is optional for feature extraction and scoring
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover - exercised only in numpy-only installs
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


if nn is not None:

    class GridFeatureHead(nn.Module):
        """Sequence-level auxiliary head for the six feature families."""

        def __init__(self, hidden_size: int, head_dim: int = 256, dropout: float = 0.0):
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.head_dim = max(1, int(head_dim))
            self.dropout = float(dropout)
            self.trunk = nn.Sequential(
                nn.LayerNorm(self.hidden_size),
                nn.Linear(self.hidden_size, self.head_dim),
                nn.GELU(),
                nn.Dropout(self.dropout),
            )
            self.heads = nn.ModuleDict(
                {
                    "output_height_logits": nn.Linear(self.head_dim, MAX_GRID_SIZE),
                    "output_width_logits": nn.Linear(self.head_dim, MAX_GRID_SIZE),
                    "palette_logits": nn.Linear(self.head_dim, NUM_COLORS),
                    "color_mass": nn.Linear(self.head_dim, NUM_COLORS),
                    "num_colors_logits": nn.Linear(self.head_dim, NUM_COLORS),
                    "same_size_logits": nn.Linear(self.head_dim, 1),
                    "change_mask_logits": nn.Linear(self.head_dim, MAX_GRID_SIZE * MAX_GRID_SIZE),
                    "transition_matrix": nn.Linear(self.head_dim, NUM_COLORS * NUM_COLORS),
                    "row_color_mass": nn.Linear(self.head_dim, MAX_GRID_SIZE * NUM_COLORS),
                    "column_color_mass": nn.Linear(self.head_dim, MAX_GRID_SIZE * NUM_COLORS),
                    "component_count_4_logits": nn.Linear(self.head_dim, NUM_COLORS * COUNT_NUM_CLASSES),
                    "component_count_8_logits": nn.Linear(self.head_dim, NUM_COLORS * COUNT_NUM_CLASSES),
                    "top_component_area_fraction": nn.Linear(self.head_dim, NUM_COLORS * TOP_K_COMPONENTS),
                    "hole_count_logits": nn.Linear(self.head_dim, NUM_COLORS * COUNT_NUM_CLASSES),
                    "symmetry_error": nn.Linear(self.head_dim, 5),
                    "num_unique_rows_logits": nn.Linear(self.head_dim, MAX_GRID_SIZE),
                    "num_unique_columns_logits": nn.Linear(self.head_dim, MAX_GRID_SIZE),
                    "horizontal_period_logits": nn.Linear(self.head_dim, MAX_GRID_SIZE),
                    "vertical_period_logits": nn.Linear(self.head_dim, MAX_GRID_SIZE),
                }
            )

        @staticmethod
        def _pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
            if hidden_states.ndim == 2:
                return hidden_states
            if hidden_states.ndim != 3:
                raise ValueError(f"Expected hidden states [B,L,D] or [B,D], got {tuple(hidden_states.shape)}")
            if attention_mask is None:
                return hidden_states.mean(dim=1)
            mask = attention_mask.to(dtype=hidden_states.dtype, device=hidden_states.device).unsqueeze(-1)
            return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            hidden_states = hidden_states.to(dtype=self.trunk[0].weight.dtype)
            pooled = self._pool(hidden_states, attention_mask)
            trunk = self.trunk(pooled)
            outputs = {name: head(trunk) for name, head in self.heads.items()}
            outputs["same_size_logits"] = outputs["same_size_logits"].squeeze(-1)
            outputs["change_mask_logits"] = outputs["change_mask_logits"].reshape(
                -1, MAX_GRID_SIZE, MAX_GRID_SIZE
            )
            outputs["transition_matrix"] = outputs["transition_matrix"].reshape(-1, NUM_COLORS, NUM_COLORS)
            outputs["row_color_mass"] = outputs["row_color_mass"].reshape(-1, MAX_GRID_SIZE, NUM_COLORS)
            outputs["column_color_mass"] = outputs["column_color_mass"].reshape(-1, MAX_GRID_SIZE, NUM_COLORS)
            for key in ("component_count_4_logits", "component_count_8_logits", "hole_count_logits"):
                outputs[key] = outputs[key].reshape(-1, NUM_COLORS, COUNT_NUM_CLASSES)
            outputs["top_component_area_fraction"] = outputs["top_component_area_fraction"].reshape(
                -1, NUM_COLORS, TOP_K_COMPONENTS
            )
            return outputs


else:  # pragma: no cover - only used when torch is not installed

    class GridFeatureHead:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError("GridFeatureHead requires PyTorch")


def attach_grid_feature_head(
    model: Any,
    *,
    head_dim: int = 256,
    dropout: float = 0.0,
    checkpoint_path: str | None = None,
) -> GridFeatureHead:
    existing = getattr(model, "grid_feature_head", None)
    if isinstance(existing, GridFeatureHead):
        return existing
    hidden_size = _resolve_model_hidden_size(model)
    if hidden_size is None:
        raise ValueError("Grid feature head requires a reachable model config with d_model or hidden_size.")
    head = GridFeatureHead(int(hidden_size), head_dim=head_dim, dropout=dropout)
    try:
        parameter = next(model.parameters())
        head.to(device=parameter.device)
    except (StopIteration, AttributeError):
        pass
    model.grid_feature_head = head
    if checkpoint_path:
        load_grid_feature_head(checkpoint_path, model)
    return head


def load_grid_feature_head(directory: str, model: Any) -> bool:
    if torch is None:
        return False
    path = os.path.join(str(directory), GRID_FEATURE_HEAD_FILENAME)
    head = getattr(model, "grid_feature_head", None)
    if not isinstance(head, GridFeatureHead) or not os.path.isfile(path):
        return False
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # pragma: no cover - older torch compatibility
        state = torch.load(path, map_location="cpu")
    head.load_state_dict(state, strict=True)
    try:
        parameter = next(model.parameters())
        head.to(device=parameter.device)
    except (StopIteration, AttributeError):
        pass
    return True


def save_grid_feature_head(directory: str, model: Any) -> str | None:
    if torch is None:
        return None
    head = getattr(model, "grid_feature_head", None)
    if not isinstance(head, GridFeatureHead):
        return None
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, GRID_FEATURE_HEAD_FILENAME)
    torch.save({name: tensor.detach().cpu() for name, tensor in head.state_dict().items()}, path)
    with open(os.path.join(directory, GRID_FEATURE_CONFIG_FILENAME), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "hidden_size": head.hidden_size,
                "head_dim": head.head_dim,
                "dropout": head.dropout,
                "max_grid_size": MAX_GRID_SIZE,
                "num_colors": NUM_COLORS,
                "top_k_components": TOP_K_COMPONENTS,
                "weight_sharing": False,
            },
            handle,
            indent=2,
            sort_keys=True,
        )
    return path


def _target_tensor(targets: Mapping[str, Any], name: str, device: Any, dtype: Any = None) -> Any:
    if torch is None or name not in targets or targets[name] is None:
        return None
    value = targets[name]
    value = (
        torch.as_tensor(value, device=device)
        if not isinstance(value, torch.Tensor)
        else value.to(device=device)
    )
    if dtype is not None:
        value = value.to(dtype=dtype)
    return value


DEFAULT_GRID_FEATURE_LOSS_WEIGHTS = {
    "dimensions": 1.0,
    "palette_color_mass": 1.0,
    "aligned_edits": 1.0,
    "projections": 0.6,
    "components_topology": 0.8,
    "regularity": 0.35,
}


def grid_feature_loss(  # noqa: PLR0912, PLR0915
    raw_outputs: Mapping[str, Any],
    targets: Mapping[str, Any],
    *,
    family_weights: Mapping[str, float] | None = None,
    return_breakdown: bool = False,
) -> Any:
    """Compute masked multi-task loss for a feature-head batch."""
    if torch is None or F is None:
        return None
    weights = dict(DEFAULT_GRID_FEATURE_LOSS_WEIGHTS)
    if family_weights:
        weights.update({str(key): float(value) for key, value in family_weights.items()})
    first = raw_outputs.get("output_height_logits")
    if first is None:
        return None
    device = first.device
    terms: dict[str, torch.Tensor] = {}

    def add(name: str, value: torch.Tensor | None) -> None:
        if value is not None and torch.isfinite(value):
            terms[name] = value

    def categorical(output_name: str, target_name: str, offset: int = 0) -> torch.Tensor | None:
        output = raw_outputs.get(output_name)
        target = _target_tensor(targets, target_name, device, torch.long)
        if output is None or target is None:
            return None
        target = target.reshape(-1) - int(offset)
        target = target.clamp(0, output.shape[-1] - 1)
        return F.cross_entropy(output.reshape(-1, output.shape[-1]), target)

    add("output_height", categorical("output_height_logits", "output_height", offset=1))
    add("output_width", categorical("output_width_logits", "output_width", offset=1))
    add("num_colors", categorical("num_colors_logits", "num_colors", offset=1))
    add("num_unique_rows", categorical("num_unique_rows_logits", "num_unique_rows", offset=1))
    add("num_unique_columns", categorical("num_unique_columns_logits", "num_unique_columns", offset=1))
    add("horizontal_period", categorical("horizontal_period_logits", "horizontal_period", offset=1))
    add("vertical_period", categorical("vertical_period_logits", "vertical_period", offset=1))

    palette = _target_tensor(targets, "palette_present", device, torch.float32)
    if palette is not None and raw_outputs.get("palette_logits") is not None:
        add("palette_present", F.binary_cross_entropy_with_logits(raw_outputs["palette_logits"], palette))
    same_size = _target_tensor(targets, "same_size", device, torch.float32)
    if same_size is not None and raw_outputs.get("same_size_logits") is not None:
        add("same_size", F.binary_cross_entropy_with_logits(raw_outputs["same_size_logits"], same_size.reshape(-1)))

    color_mass = _target_tensor(targets, "color_mass", device, torch.float32)
    if color_mass is not None and raw_outputs.get("color_mass") is not None:
        add("color_mass", F.smooth_l1_loss(F.softmax(raw_outputs["color_mass"], dim=-1), color_mass))

    aligned = _target_tensor(targets, "aligned_edits_available", device, torch.bool)
    if aligned is not None:
        aligned_flat = aligned.reshape(-1)
        change_target = _target_tensor(targets, "change_mask", device, torch.float32)
        change_valid = _target_tensor(targets, "change_mask_valid", device, torch.bool)
        change_logits = raw_outputs.get("change_mask_logits")
        if change_target is not None and change_valid is not None and change_logits is not None:
            valid = change_valid & aligned_flat.reshape(-1, 1, 1)
            if bool(valid.any()):
                selected_logits = change_logits[valid]
                selected_target = change_target[valid]
                bce = F.binary_cross_entropy_with_logits(selected_logits, selected_target)
                probs = torch.sigmoid(change_logits)
                intersection = (probs * change_target * valid).sum()
                denom = (probs * valid).sum() + (change_target * valid).sum()
                dice = 1.0 - (2.0 * intersection + 1.0) / (denom + 1.0)
                add("change_mask", bce + dice)
        transition_target = _target_tensor(targets, "transition_matrix", device, torch.float32)
        transition_output = raw_outputs.get("transition_matrix")
        if transition_target is not None and transition_output is not None and bool(aligned_flat.any()):
            add(
                "transition_matrix",
                F.smooth_l1_loss(
                    F.softmax(transition_output.reshape(-1, NUM_COLORS * NUM_COLORS), dim=-1)[aligned_flat],
                    transition_target.reshape(-1, NUM_COLORS * NUM_COLORS)[aligned_flat],
                ),
            )

    valid_rows = _target_tensor(targets, "valid_rows", device, torch.bool)
    row_target = _target_tensor(targets, "row_color_mass", device, torch.float32)
    row_output = raw_outputs.get("row_color_mass")
    if valid_rows is not None and row_target is not None and row_output is not None and bool(valid_rows.any()):
        add("row_color_mass", F.smooth_l1_loss(torch.sigmoid(row_output)[valid_rows], row_target[valid_rows]))
    valid_columns = _target_tensor(targets, "valid_columns", device, torch.bool)
    column_target = _target_tensor(targets, "column_color_mass", device, torch.float32)
    column_output = raw_outputs.get("column_color_mass")
    if (
        valid_columns is not None
        and column_target is not None
        and column_output is not None
        and bool(valid_columns.any())
    ):
        add(
            "column_color_mass",
            F.smooth_l1_loss(torch.sigmoid(column_output)[valid_columns], column_target[valid_columns]),
        )

    for output_name, target_name in (
        ("component_count_4_logits", "component_count_4"),
        ("component_count_8_logits", "component_count_8"),
        ("hole_count_logits", "hole_count"),
    ):
        target = _target_tensor(targets, target_name, device, torch.long)
        output = raw_outputs.get(output_name)
        if target is not None and output is not None:
            target = target.clamp(0, COUNT_CLASS_OVERFLOW)
            add(output_name, F.cross_entropy(output.reshape(-1, COUNT_NUM_CLASSES), target.reshape(-1)))
    area_target = _target_tensor(targets, "top_component_area_fraction", device, torch.float32)
    area_output = raw_outputs.get("top_component_area_fraction")
    if area_target is not None and area_output is not None:
        add("top_component_area_fraction", F.smooth_l1_loss(torch.sigmoid(area_output), area_target))

    symmetry_target = _target_tensor(targets, "symmetry_error", device, torch.float32)
    symmetry_available = _target_tensor(targets, "symmetry_available", device, torch.bool)
    symmetry_output = raw_outputs.get("symmetry_error")
    if (
        symmetry_target is not None
        and symmetry_available is not None
        and symmetry_output is not None
        and bool(symmetry_available.any())
    ):
        add(
            "symmetry_error",
            F.smooth_l1_loss(
                torch.sigmoid(symmetry_output)[symmetry_available],
                symmetry_target[symmetry_available],
            ),
        )

    family_terms: dict[str, list[torch.Tensor]] = {name: [] for name in FEATURE_FAMILY_NAMES}
    for name, value in terms.items():
        if name in {"output_height", "output_width"}:
            family_terms["dimensions"].append(value)
        elif name in {"palette_present", "color_mass", "num_colors"}:
            family_terms["palette_color_mass"].append(value)
        elif name in {"same_size", "change_mask", "transition_matrix"}:
            family_terms["aligned_edits"].append(value)
        elif name in {"row_color_mass", "column_color_mass"}:
            family_terms["projections"].append(value)
        elif name in {
            "component_count_4_logits",
            "component_count_8_logits",
            "hole_count_logits",
            "top_component_area_fraction",
        }:
            family_terms["components_topology"].append(value)
        else:
            family_terms["regularity"].append(value)
    family_losses: dict[str, torch.Tensor] = {}
    for family, values in family_terms.items():
        if values and float(weights.get(family, 0.0)) > 0.0:
            family_losses[family] = torch.stack(values).mean()
    if not family_losses:
        return None
    total = sum(float(weights.get(family, 1.0)) * value for family, value in family_losses.items())
    if return_breakdown:
        return total, family_losses
    return total


def predict_grid_features(model: Any, input_ids: Any, attention_mask: Any | None = None) -> GridFeaturePredictions:
    """Predict features from the encoder/prompt, before candidate generation."""
    if torch is None:
        raise ImportError("predict_grid_features requires PyTorch")
    base_model = getattr(model, "module", model)
    head = getattr(base_model, "grid_feature_head", None)
    if not isinstance(head, GridFeatureHead):
        raise ValueError("Model has no attached grid_feature_head")
    get_encoder = getattr(base_model, "get_encoder", None)
    if not callable(get_encoder):
        raise ValueError("Grid feature prediction requires an encoder-decoder model")
    encoder = get_encoder()
    if not callable(encoder):
        raise ValueError("Grid feature prediction requires a callable encoder")
    with torch.no_grad():
        encoder_outputs = encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        hidden = getattr(encoder_outputs, "last_hidden_state", None)
        if hidden is None:
            hidden = encoder_outputs[0]
        raw = head(hidden, attention_mask=attention_mask)
    raw_cpu = {key: value.detach().float().cpu().numpy() for key, value in raw.items()}
    decoded = decode_feature_head_outputs(raw_cpu).values
    if input_ids.shape[0] == 1:
        return GridFeaturePredictions({key: _first_batch(value) for key, value in decoded.items()})
    return GridFeaturePredictions(decoded)


def _first_batch(value: Any) -> Any:
    array = np.asarray(value)
    if array.ndim > 0 and array.shape[0] == 1:
        return array[0]
    return value


@dataclass(frozen=True)
class GridFeatureScoreWeights:
    """Initial ranking weights, ordered by the requested MVP priority."""

    dimensions: float = 4.0
    change_mask: float = 3.0
    palette: float = 2.5
    transition_matrix: float = 2.5
    components_topology: float = 1.8
    color_mass: float = 1.0
    projections: float = 1.0
    regularity: float = 0.5


@dataclass(frozen=True)
class GridFeatureCalibration:
    """Per-family error scales estimated from held-out validation examples."""

    scales: Mapping[str, float]

    @classmethod
    def from_errors(cls, errors: Mapping[str, Sequence[float]], floor: float = 1e-3) -> GridFeatureCalibration:
        scales: dict[str, float] = {}
        for family, values in errors.items():
            finite = np.asarray([float(value) for value in values if math.isfinite(float(value))], dtype=np.float64)
            if finite.size:
                # A robust 90th percentile avoids one pathological task setting
                # the scale for every other task.
                scales[str(family)] = max(float(floor), float(np.percentile(finite, 90)))
        return cls(scales)

    def normalize(self, family: str, error: float) -> float:
        return float(error) / max(float(self.scales.get(family, 1.0)), 1e-6)


def dimension_support(
    height_probabilities: Any,
    width_probabilities: Any,
    *,
    mass: float = 0.995,
) -> set[tuple[int, int]]:
    """Return the smallest independent (H,W) support containing ``mass``."""
    height = _safe_probability_vector(height_probabilities, MAX_GRID_SIZE)
    width = _safe_probability_vector(width_probabilities, MAX_GRID_SIZE)
    if height is None or width is None:
        return set()
    target_mass = min(1.0, max(0.0, float(mass)))
    if target_mass <= 0.0:
        return set()
    joint = np.outer(height, width)
    order = np.argsort(joint.reshape(-1))[::-1]
    support: set[tuple[int, int]] = set()
    cumulative = 0.0
    for flat_index in order:
        row, col = np.unravel_index(int(flat_index), joint.shape)
        support.add((int(row) + 1, int(col) + 1))
        cumulative += float(joint[row, col])
        if cumulative >= target_mass:
            break
    return support


def predicted_dimension_support(predicted: Any, *, mass: float = 0.995) -> set[tuple[int, int]]:
    height = _prediction_value(predicted, "output_height_probs")
    width = _prediction_value(predicted, "output_width_probs")
    if height is None:
        height = _softmax_probability_vector(
            _prediction_value(predicted, "output_height_logits"),
            MAX_GRID_SIZE,
        )
    if width is None:
        width = _softmax_probability_vector(
            _prediction_value(predicted, "output_width_logits"),
            MAX_GRID_SIZE,
        )
    return dimension_support(height, width, mass=mass)


def _candidate_grid(candidate: Any) -> Any:
    if isinstance(candidate, Mapping):
        for key in ("grid", "candidate_grid", "final_decoded_grid", "output"):
            if key in candidate:
                return candidate[key]
    return candidate


def filter_candidates_by_dimensions(
    candidates: Sequence[Any],
    predicted: Any,
    *,
    mass: float = 0.995,
    fallback_if_empty: bool = True,
) -> list[Any]:
    """Apply the only hard MVP filter: calibrated output dimensions."""
    support = predicted_dimension_support(predicted, mass=mass)
    if not support:
        return list(candidates)
    retained = []
    for candidate in candidates:
        grid = _candidate_grid(candidate)
        try:
            shape = (len(grid), len(grid[0]))
        except (TypeError, IndexError):
            continue
        if shape in support:
            retained.append(candidate)
    if not retained and fallback_if_empty:
        return list(candidates)
    return retained


retain_dimension_candidates = filter_candidates_by_dimensions


def _binary_cross_entropy(probability: Any, target: Any) -> float:
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(target, dtype=np.float64)
    return float(np.mean(-(y * np.log(p) + (1.0 - y) * np.log1p(-p))))


def _l1(a: Any, b: Any, mask: Any | None = None) -> float:
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if mask is not None:
        valid = np.broadcast_to(np.asarray(mask, dtype=bool), left.shape)
        if not bool(valid.any()):
            return 0.0
        left, right = left[valid], right[valid]
    return float(np.mean(np.abs(left - right))) if left.size else 0.0


def _categorical_nll(
    predicted: Any,
    target: int,
    *,
    offset: int = 0,
    logits: bool = False,
) -> float | None:
    classes = _numpy_array(predicted).size
    probs = (
        _softmax_probability_vector(predicted, classes)
        if logits
        else _safe_probability_vector(predicted, classes)
    )
    if probs is None:
        return None
    index = int(target) - int(offset)
    if not 0 <= index < probs.size:
        return None
    return -math.log(max(float(probs[index]), 1e-8))


def _count_nll(predicted: Any, target: int, *, logits: bool = False) -> float | None:
    return _categorical_nll(predicted, compact_count_class(target), logits=logits)


def _score_details(  # noqa: PLR0912
    input_grid: Any,
    candidate_grid: Any,
    predicted: Any,
    *,
    weights: GridFeatureScoreWeights,
    calibration: GridFeatureCalibration | None,
) -> dict[str, float]:
    candidate = extract_features(input_grid, candidate_grid)
    prediction = predicted.values if isinstance(predicted, GridFeaturePredictions) else predicted
    details: dict[str, float] = {}

    height_probs = _prediction_value(prediction, "output_height_probs")
    width_probs = _prediction_value(prediction, "output_width_probs")
    height_logits = _prediction_value(prediction, "output_height_logits")
    width_logits = _prediction_value(prediction, "output_width_logits")
    if (height_probs is not None or height_logits is not None) and (
        width_probs is not None or width_logits is not None
    ):
        height_nll = _categorical_nll(
            height_probs if height_probs is not None else height_logits,
            candidate.output_height,
            offset=1,
            logits=height_probs is None,
        )
        width_nll = _categorical_nll(
            width_probs if width_probs is not None else width_logits,
            candidate.output_width,
            offset=1,
            logits=width_probs is None,
        )
        if height_nll is not None and width_nll is not None:
            details["dimensions"] = height_nll + width_nll

    palette_probs = _prediction_value(prediction, "palette_present_probs", "palette_probs")
    if palette_probs is not None:
        details["palette"] = _binary_cross_entropy(palette_probs, candidate.palette_present)
    mass = _prediction_value(prediction, "color_mass")
    if mass is not None:
        details["color_mass"] = _l1(mass, candidate.color_mass)
    num_colors = _prediction_value(prediction, "num_colors_probs", "num_colors_logits")
    if num_colors is not None:
        value = _categorical_nll(
            num_colors,
            candidate.num_colors,
            offset=1,
            logits=_prediction_value(prediction, "num_colors_probs") is None,
        )
        if value is not None:
            details["num_colors"] = value

    same_size = _prediction_value(prediction, "same_size_probs", "same_size_prob")
    if same_size is not None:
        details["same_size"] = _binary_cross_entropy(same_size, candidate.same_size)
    if candidate.aligned_edits_available:
        change = _prediction_value(prediction, "change_mask_probs", "change_mask_prob")
        if change is not None:
            change_array = np.asarray(change, dtype=np.float64).reshape(MAX_GRID_SIZE, MAX_GRID_SIZE)
            valid = candidate.change_mask_valid
            bce = _binary_cross_entropy(change_array[valid], candidate.change_mask[valid])
            target = candidate.change_mask.astype(np.float64)
            probabilities = np.clip(change_array, 0.0, 1.0)
            intersection = float((probabilities * target * valid).sum())
            denom = float((probabilities * valid).sum() + (target * valid).sum())
            dice = 1.0 - (2.0 * intersection + 1.0) / (denom + 1.0)
            details["change_mask"] = bce + dice
        transition = _prediction_value(prediction, "transition_matrix")
        if transition is not None:
            details["transition_matrix"] = _l1(transition, candidate.transition_matrix)

    rows = _prediction_value(prediction, "row_color_mass")
    if rows is not None:
        details["projections_rows"] = _l1(rows, candidate.row_color_mass, candidate.valid_rows[:, None])
    columns = _prediction_value(prediction, "column_color_mass")
    if columns is not None:
        details["projections_columns"] = _l1(
            columns,
            candidate.column_color_mass,
            candidate.valid_columns[:, None],
        )

    component_errors: list[float] = []
    for output_name, target_values in (
        ("component_count_4_probs", candidate.component_count_4),
        ("component_count_8_probs", candidate.component_count_8),
        ("hole_count_probs", candidate.hole_count),
    ):
        probabilities = _prediction_value(prediction, output_name)
        if probabilities is None:
            logits_name = output_name.replace("_probs", "_logits")
            probabilities = _prediction_value(prediction, logits_name)
        if probabilities is not None:
            array = np.asarray(probabilities)
            is_logits = _prediction_value(prediction, output_name) is None
            if array.ndim == 2:
                array = array[None, ...]
            for colour, target in enumerate(np.asarray(target_values).reshape(-1)):
                if colour >= array.shape[0] and array.shape[0] == 1:
                    row = array[0, colour]
                elif colour < array.shape[0]:
                    row = array[colour]
                else:
                    break
                value = _count_nll(row, int(target), logits=is_logits)
                if value is not None:
                    component_errors.append(value)
    if component_errors:
        details["components_topology"] = float(np.mean(component_errors))
    areas = _prediction_value(prediction, "top_component_area_fraction")
    if areas is not None:
        details["component_areas"] = _l1(areas, candidate.top_component_area_fraction)

    symmetry = _prediction_value(prediction, "symmetry_error")
    if symmetry is not None:
        details["symmetry"] = _l1(symmetry, candidate.symmetry_error, candidate.symmetry_available)
    for name, target in (
        ("num_unique_rows_probs", candidate.num_unique_rows),
        ("num_unique_columns_probs", candidate.num_unique_columns),
        ("horizontal_period_probs", candidate.horizontal_period),
        ("vertical_period_probs", candidate.vertical_period),
    ):
        probabilities = _prediction_value(prediction, name, name.replace("_probs", "_logits"))
        if probabilities is not None:
            value = _categorical_nll(
                probabilities,
                target,
                offset=1,
                logits=_prediction_value(prediction, name) is None,
            )
            if value is not None:
                details[name.replace("_probs", "")] = value
    return details


def score_grid_candidate_detailed(
    input_grid: Any,
    candidate_grid: Any,
    predicted: Any,
    *,
    generator_log_probability: float = 0.0,
    weights: GridFeatureScoreWeights | None = None,
    calibration: GridFeatureCalibration | None = None,
    hard_dimensions: bool = False,
    dimension_mass: float = 0.995,
) -> dict[str, Any]:
    """Score one candidate and expose family errors for validation/ablation."""
    weights = weights or GridFeatureScoreWeights()
    if hard_dimensions:
        support = predicted_dimension_support(predicted, mass=dimension_mass)
        try:
            shape = (len(candidate_grid), len(candidate_grid[0]))
        except (TypeError, IndexError):
            return {"score": float("-inf"), "errors": {}}
        if support and shape not in support:
            return {"score": float("-inf"), "errors": {"dimensions": float("inf")}}
    errors = _score_details(input_grid, candidate_grid, predicted, weights=weights, calibration=calibration)
    family_errors: dict[str, float] = {
        "dimensions": float(errors.get("dimensions", 0.0)),
        "palette": float(errors.get("palette", 0.0)) + float(errors.get("num_colors", 0.0)),
        "change_mask": float(errors.get("change_mask", 0.0)) + float(errors.get("same_size", 0.0)),
        "transition_matrix": float(errors.get("transition_matrix", 0.0)),
        "components_topology": float(errors.get("components_topology", 0.0))
        + float(errors.get("component_areas", 0.0)),
        "color_mass": float(errors.get("color_mass", 0.0)),
        "projections": float(errors.get("projections_rows", 0.0))
        + float(errors.get("projections_columns", 0.0)),
        "regularity": sum(
            float(errors.get(name, 0.0))
            for name in ("symmetry", "num_unique_rows", "num_unique_columns", "horizontal_period", "vertical_period")
        ),
    }
    normalized = {
        family: calibration.normalize(family, error) if calibration is not None else error
        for family, error in family_errors.items()
    }
    score = float(generator_log_probability)
    score -= weights.dimensions * normalized["dimensions"]
    score -= weights.palette * normalized["palette"]
    score -= weights.change_mask * normalized["change_mask"]
    score -= weights.transition_matrix * normalized["transition_matrix"]
    score -= weights.components_topology * normalized["components_topology"]
    score -= weights.color_mass * normalized["color_mass"]
    score -= weights.projections * normalized["projections"]
    score -= weights.regularity * normalized["regularity"]
    return {"score": score, "errors": family_errors, "normalized_errors": normalized}


def score_grid_candidate(
    input_grid: Any,
    candidate_grid: Any,
    predicted: Any,
    **kwargs: Any,
) -> float:
    """Return the scalar candidate score used for feature reranking."""
    return float(score_grid_candidate_detailed(input_grid, candidate_grid, predicted, **kwargs)["score"])


score_candidate = score_grid_candidate
score_candidate_features = score_grid_candidate


def rank_grid_candidates(
    input_grid: Any,
    candidates: Sequence[Any],
    predicted: Any,
    *,
    dimension_mass: float = 0.995,
    hard_dimensions: bool = True,
    weights: GridFeatureScoreWeights | None = None,
    calibration: GridFeatureCalibration | None = None,
    generator_log_probabilities: Sequence[float] | None = None,
) -> list[Any]:
    """Dimension-filter then softly rerank candidate grids/dicts."""
    indexed_pool = list(enumerate(candidates))
    if hard_dimensions:
        support = predicted_dimension_support(predicted, mass=dimension_mass)
        if support:
            retained: list[tuple[int, Any]] = []
            for index, candidate in indexed_pool:
                grid = _candidate_grid(candidate)
                try:
                    shape = (len(grid), len(grid[0]))
                except (TypeError, IndexError):
                    continue
                if shape in support:
                    retained.append((index, candidate))
            if retained:
                indexed_pool = retained
    scores: list[tuple[float, int, Any]] = []
    for original_index, candidate in indexed_pool:
        grid = _candidate_grid(candidate)
        log_probability = (
            float(generator_log_probabilities[original_index])
            if generator_log_probabilities is not None and original_index < len(generator_log_probabilities)
            else 0.0
        )
        try:
            score = score_grid_candidate(
                input_grid,
                grid,
                predicted,
                generator_log_probability=log_probability,
                weights=weights,
                calibration=calibration,
                hard_dimensions=False,
            )
        except (TypeError, ValueError, IndexError):
            score = float("-inf")
        scores.append((score, original_index, candidate))
    scores.sort(key=lambda item: (-item[0], item[1]))
    return [candidate for _score, _index, candidate in scores]


__all__ = [
    "COUNT_CLASS_OVERFLOW",
    "COUNT_NUM_CLASSES",
    "FEATURE_FAMILY_NAMES",
    "GRID_FEATURE_COLUMNS",
    "GRID_FEATURE_CONFIG_FILENAME",
    "GRID_FEATURE_HEAD_FILENAME",
    "MAX_GRID_SIZE",
    "NUM_COLORS",
    "TOP_K_COMPONENTS",
    "GridFeatureCalibration",
    "GridFeatureHead",
    "GridFeaturePredictions",
    "GridFeatureScoreWeights",
    "GridFeatureTargets",
    "attach_grid_feature_head",
    "build_grid_feature_metadata",
    "compact_count_class",
    "compact_count_classes",
    "decode_feature_head_outputs",
    "dimension_support",
    "extract_feature_targets",
    "extract_features",
    "extract_grid_feature_targets",
    "extract_grid_features",
    "filter_candidates_by_dimensions",
    "grid_feature_loss",
    "load_grid_feature_head",
    "predict_grid_features",
    "predicted_dimension_support",
    "rank_grid_candidates",
    "retain_dimension_candidates",
    "save_grid_feature_head",
    "score_candidate",
    "score_candidate_features",
    "score_grid_candidate",
    "score_grid_candidate_detailed",
]
