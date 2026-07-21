"""Auxiliary input/output difference-map supervision for seq2seq ARC models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
import json
import os
from typing import Any

import torch
import torch.nn as nn


DIFFERENCE_MAP_LABELS_COLUMN = "difference_map_labels"
DIFFERENCE_MAP_TARGETS_COLUMN = "difference_map_target_values"
DIFFERENCE_MAP_COLUMNS = frozenset(
    {DIFFERENCE_MAP_LABELS_COLUMN, DIFFERENCE_MAP_TARGETS_COLUMN}
)
DIFFERENCE_MAP_HEAD_FILENAME = "difference_map_head.pt"
DIFFERENCE_MAP_CONFIG_FILENAME = "difference_map_head_config.json"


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


def _rectangular_grid(grid: Any) -> list[list[int]] | None:
    if not isinstance(grid, (list, tuple)) or not grid:
        return None
    rows: list[list[int]] = []
    width: int | None = None
    for raw_row in grid:
        if not isinstance(raw_row, (list, tuple)) or not raw_row:
            return None
        try:
            row = [int(value) for value in raw_row]
        except (TypeError, ValueError):
            return None
        if width is None:
            width = len(row)
        elif len(row) != width:
            return None
        if any(value < 0 or value > 9 for value in row):
            return None
        rows.append(row)
    return rows


def build_difference_map_metadata(input_grid: Any, target_grid: Any) -> dict[str, list[int]]:
    """Return flattened binary change labels when input and output shapes align."""
    source = _rectangular_grid(input_grid)
    target = _rectangular_grid(target_grid)
    if source is None or target is None:
        return {
            DIFFERENCE_MAP_LABELS_COLUMN: [],
            DIFFERENCE_MAP_TARGETS_COLUMN: [],
        }
    if len(source) != len(target) or len(source[0]) != len(target[0]):
        return {
            DIFFERENCE_MAP_LABELS_COLUMN: [],
            DIFFERENCE_MAP_TARGETS_COLUMN: [],
        }
    return {
        DIFFERENCE_MAP_LABELS_COLUMN: [
            int(source_value != target_value)
            for source_row, target_row in zip(source, target, strict=True)
            for source_value, target_value in zip(source_row, target_row, strict=True)
        ],
        DIFFERENCE_MAP_TARGETS_COLUMN: [value for row in target for value in row],
    }


def _target_cell_character_positions(target_text: str, target_values: Sequence[int]) -> list[int] | None:
    values = [int(value) for value in target_values]
    if not values or any(value < 0 or value > 9 for value in values):
        return None
    digit_positions = [(idx, int(char)) for idx, char in enumerate(str(target_text)) if char.isdigit()]
    if len(digit_positions) < len(values):
        return None

    # Dimensions and labels may contain digits before the grid. The grid serialization is
    # the last matching run of cell values in every supported ARC prompt style.
    starts = [
        start
        for start in range(len(digit_positions) - len(values) + 1)
        if [value for _, value in digit_positions[start : start + len(values)]] == values
    ]
    if not starts:
        return None
    start = starts[-1]
    return [position for position, _ in digit_positions[start : start + len(values)]]


def token_aligned_difference_labels(
    tokenizer,
    target_text: str,
    target_token_ids: Sequence[int],
    target_values: Sequence[int],
    difference_labels: Sequence[int],
    *,
    max_length: int,
) -> list[int]:
    """Align one binary label per output cell to decoder token positions."""
    token_ids = [int(token_id) for token_id in target_token_ids]
    ignored = [-100] * len(token_ids)
    values = [int(value) for value in target_values]
    labels = [int(value) for value in difference_labels]
    if not values or len(values) != len(labels) or any(value not in {0, 1} for value in labels):
        return ignored
    positions = _target_cell_character_positions(str(target_text), values)
    if positions is None:
        return ignored
    try:
        encoded = tokenizer(
            str(target_text),
            max_length=max(1, int(max_length)),
            truncation=True,
            padding=False,
            return_offsets_mapping=True,
        )
        encoded_ids = [int(token_id) for token_id in encoded["input_ids"]]
        offsets = list(encoded["offset_mapping"])
    except Exception:
        return ignored
    if encoded_ids != token_ids or len(offsets) != len(token_ids):
        return ignored

    position_to_label = dict(zip(positions, labels, strict=True))
    aligned = list(ignored)
    for token_idx, raw_offset in enumerate(offsets):
        try:
            start, end = int(raw_offset[0]), int(raw_offset[1])
        except (TypeError, ValueError, IndexError):
            continue
        covered = [label for position, label in position_to_label.items() if start <= position < end]
        if len(covered) == 1:
            aligned[token_idx] = covered[0]
    return aligned


class DifferenceMapHead(nn.Module):
    """Independent binary classifier over decoder hidden states."""

    def __init__(self, hidden_size: int, head_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        hidden_size = int(hidden_size)
        head_dim = max(1, int(head_dim))
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.dropout = float(dropout)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, head_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(head_dim, 1),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.to(dtype=self.net[0].weight.dtype)
        return self.net(hidden_states).squeeze(-1)


def attach_difference_map_head(
    model,
    *,
    head_dim: int = 128,
    dropout: float = 0.0,
    checkpoint_path: str | None = None,
) -> DifferenceMapHead:
    existing = getattr(model, "difference_map_head", None)
    if isinstance(existing, DifferenceMapHead):
        return existing
    hidden_size = _resolve_model_hidden_size(model)
    if hidden_size is None:
        raise ValueError("Difference-map head requires a reachable model config with d_model or hidden_size.")
    head = DifferenceMapHead(int(hidden_size), head_dim=head_dim, dropout=dropout)
    try:
        parameter = next(model.parameters())
        head.to(device=parameter.device)
    except (StopIteration, AttributeError):
        pass
    model.difference_map_head = head
    if checkpoint_path:
        load_difference_map_head(checkpoint_path, model)
    return head


def load_difference_map_head(directory: str, model) -> bool:
    path = os.path.join(str(directory), DIFFERENCE_MAP_HEAD_FILENAME)
    head = getattr(model, "difference_map_head", None)
    if not isinstance(head, DifferenceMapHead) or not os.path.isfile(path):
        return False
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # pragma: no cover - older torch compatibility
        state = torch.load(path, map_location="cpu")
    head.load_state_dict(state, strict=True)
    return True


def save_difference_map_head(directory: str, model) -> str | None:
    head = getattr(model, "difference_map_head", None)
    if not isinstance(head, DifferenceMapHead):
        return None
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, DIFFERENCE_MAP_HEAD_FILENAME)
    state = {name: tensor.detach().cpu() for name, tensor in head.state_dict().items()}
    torch.save(state, path)
    config_path = os.path.join(directory, DIFFERENCE_MAP_CONFIG_FILENAME)
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "hidden_size": head.hidden_size,
                "head_dim": head.head_dim,
                "dropout": head.dropout,
                "weight_sharing": False,
            },
            handle,
            indent=2,
            sort_keys=True,
        )
    return path
