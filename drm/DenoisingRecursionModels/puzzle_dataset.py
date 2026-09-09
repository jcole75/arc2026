import os
import json
import math
from typing import Tuple, List, Dict, Literal, Optional, Sequence
import numpy as np
import pydantic

import torch
from torch.utils.data import IterableDataset, get_worker_info

from models.losses import IGNORE_LABEL_ID
from dataset.common import PuzzleDatasetMetadata, dihedral_transform

def _sample_batch(rng: np.random.Generator, group_order: np.ndarray, puzzle_indices: np.ndarray, group_indices: np.ndarray, start_index: int, global_batch_size: int):
    # Pack examples into a full batch
    batch = []
    batch_puzzle_indices = []
    current_size = 0

    while (start_index < group_order.size) and (current_size < global_batch_size):
        # Pick a group and a puzzle from that group
        group_id = group_order[start_index]
        puzzle_id = rng.integers(group_indices[group_id], group_indices[group_id + 1])
        start_index += 1

        # Get range of the puzzle
        puzzle_start = puzzle_indices[puzzle_id]
        puzzle_size = int(puzzle_indices[puzzle_id + 1] - puzzle_start)

        append_size = min(puzzle_size, global_batch_size - current_size)

        # Put into batch
        batch_puzzle_indices.append(np.full(append_size, puzzle_id, dtype=np.int32))
        batch.append(puzzle_start + rng.choice(puzzle_size, append_size, replace=False))

        current_size += append_size

    return start_index, np.concatenate(batch), np.concatenate(batch_puzzle_indices)


def allocate_weighted_batch_sizes(
    total: int,
    family_weights: Sequence[float],
    mean_examples: Sequence[float],
) -> list[int]:
    """Allocate example slots while preserving family-level source weights.

    A family draw contributes a source-dependent number of examples. Allocating
    batch slots proportional to ``family_weight * mean_examples`` therefore
    preserves the requested family mixture in expectation while still mixing
    every source inside each optimizer batch.
    """
    if total <= 0 or len(family_weights) != len(mean_examples) or not family_weights:
        raise ValueError("invalid weighted batch allocation inputs")
    scores = [
        max(0.0, float(weight)) * max(0.0, float(mean))
        for weight, mean in zip(family_weights, mean_examples)
    ]
    score_sum = sum(scores)
    if score_sum <= 0:
        raise ValueError("weighted batch allocation has no positive source")
    exact = [total * score / score_sum for score in scores]
    counts = [int(value) for value in exact]
    order = sorted(
        range(len(scores)),
        key=lambda index: (exact[index] - counts[index], scores[index], -index),
        reverse=True,
    )
    for index in order[: total - sum(counts)]:
        counts[index] += 1
    return counts


class _CyclingGroupSampler:
    """Uniformly cycle through fresh permutations of one source pool."""

    def __init__(self, rng: np.random.Generator, group_count: int):
        if group_count <= 0:
            raise ValueError("a weighted source pool has no groups")
        self.rng = rng
        self.group_count = int(group_count)
        self.order = np.empty(0, dtype=np.int32)
        self.position = 0

    def _next_group(self) -> int:
        if self.position >= self.order.size:
            base = np.arange(self.group_count, dtype=np.int32)
            self.order = self.rng.permutation(base)
            self.position = 0
        group = int(self.order[self.position])
        self.position += 1
        return group

    def sample_examples(
        self,
        puzzle_indices: np.ndarray,
        group_indices: np.ndarray,
        count: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        batch: list[np.ndarray] = []
        batch_puzzles: list[np.ndarray] = []
        current_size = 0
        while current_size < count:
            group_id = self._next_group()
            puzzle_id = int(
                self.rng.integers(group_indices[group_id], group_indices[group_id + 1])
            )
            puzzle_start = int(puzzle_indices[puzzle_id])
            puzzle_size = int(puzzle_indices[puzzle_id + 1] - puzzle_start)
            append_size = min(puzzle_size, count - current_size)
            batch_puzzles.append(np.full(append_size, puzzle_id, dtype=np.int32))
            batch.append(
                puzzle_start
                + self.rng.choice(puzzle_size, append_size, replace=False).astype(
                    np.int64, copy=False
                )
            )
            current_size += append_size
        return np.concatenate(batch), np.concatenate(batch_puzzles)


class PuzzleDatasetConfig(pydantic.BaseModel):
    seed: int
    dataset_paths: List[str]
    max_tasks_per_set: Optional[int] = None
    global_batch_size: int
    test_set_mode: bool
    epochs_per_iter: int  # Batch X epochs in an iteration to reduce overhead.
    rank: int
    num_replicas: int
    augment_train: bool = False
    augment_dihedral: bool = True
    augment_color: bool = True
    augment_color_include_black: bool = False
    augment_color_balanced: bool = False
    augment_translate: bool = True
    support_context: bool = False
    support_max_examples: int = 8
    support_text_context: bool = False
    support_text_model_path: Optional[str] = None
    support_text_max_length: int = 3200
    support_text_prompt_format: str = "legacy"
    support_text_truncation_side: Literal["left", "right"] = "right"
    support_aux_views: bool = False
    support_aux_max_examples: int = 4
    data_sampling_weights: Optional[List[float]] = None
    data_sampling_weight_unit: Literal["family", "example"] = "family"
    data_seed_offset: int = 0
    # Optional step-budgeted online stream used by ARC TTT. Every visit draws
    # fresh augmentation parameters; it is not an epoch count over stored
    # augmented records.
    online_train_steps: Optional[int] = None
    # Keep every selected puzzle's support pairs in one optimizer batch so
    # each target row receives the complete leave-one-pair-out context.
    support_complete_puzzles: bool = False


ARC_GRID_SIZE = 30


def build_base_task_identifier_mapping(
    identifier_lists: Sequence[Sequence[str]],
    identifier_offsets: Sequence[int],
    total_identifiers: int,
) -> np.ndarray:
    """Map variant puzzle identifiers to dataset-local base task families."""

    if len(identifier_lists) != len(identifier_offsets):
        raise ValueError("identifier lists and offsets must have matching lengths")
    mapping = np.zeros(total_identifiers, dtype=np.int32)
    next_base_identifier = 1
    for names, offset in zip(identifier_lists, identifier_offsets, strict=True):
        local_base_identifiers: Dict[str, int] = {}
        for local_identifier, name in enumerate(names):
            if local_identifier == 0:
                continue
            base_name = str(name).split("|||", 1)[0]
            if base_name not in local_base_identifiers:
                local_base_identifiers[base_name] = next_base_identifier
                next_base_identifier += 1
            mapping[local_identifier + offset] = local_base_identifiers[base_name]
    return mapping


def _decode_arc_sequence(sequence: np.ndarray) -> np.ndarray:
    """Recover a variable-size color grid from DRM's padded token sequence."""
    canvas = np.asarray(sequence).reshape(ARC_GRID_SIZE, ARC_GRID_SIZE)
    valid = canvas >= 2
    if not valid.any():
        raise ValueError("ARC sequence contains no grid cells")
    rows, columns = np.where(valid)
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(columns.min()), int(columns.max()) + 1
    cropped = canvas[r0:r1, c0:c1]
    if not np.all(cropped >= 2):
        raise ValueError("ARC sequence has a non-rectangular valid-cell region")
    return (cropped - 2).astype(np.uint8, copy=False)


def _encode_arc_grid(grid: np.ndarray, pad_r: int, pad_c: int) -> np.ndarray:
    height, width = grid.shape
    if pad_r + height > ARC_GRID_SIZE or pad_c + width > ARC_GRID_SIZE:
        raise ValueError("translated ARC grid does not fit the 30x30 canvas")
    canvas = np.zeros((ARC_GRID_SIZE, ARC_GRID_SIZE), dtype=np.uint8)
    canvas[pad_r:pad_r + height, pad_c:pad_c + width] = grid + 2
    eos_row = pad_r + height
    eos_column = pad_c + width
    if eos_row < ARC_GRID_SIZE:
        canvas[eos_row, pad_c:eos_column] = 1
    if eos_column < ARC_GRID_SIZE:
        canvas[pad_r:eos_row, eos_column] = 1
    return canvas.reshape(-1)


def augment_arc_batch(
    inputs: np.ndarray,
    labels: np.ndarray,
    puzzle_indices: np.ndarray,
    rng: np.random.Generator,
    *,
    dihedral: bool = True,
    color: bool = True,
    translate: bool = True,
    dihedral_ids: Sequence[int] | None = None,
    color_include_black: bool = False,
    balanced_color_state: Optional[dict[int, dict[str, object]]] = None,
    color_balance_keys: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one consistent symbol/spatial view per family in a batch.

    D4 and color mappings are shared by examples from the same family. The
    translation offset may vary by pair, matching the upstream ARC builder.
    """
    if dihedral_ids is not None:
        if not dihedral or not dihedral_ids:
            raise ValueError("dihedral_ids requires a nonempty dihedral transform set")
        if any(transform_id not in range(8) for transform_id in dihedral_ids):
            raise ValueError("dihedral transform ids must be in [0, 7]")
    output_inputs = np.asarray(inputs).copy()
    output_labels = np.asarray(labels).copy()
    if color_balance_keys is not None and len(color_balance_keys) != len(inputs):
        raise ValueError("color_balance_keys must have one key per batch row")
    for puzzle_index in np.unique(puzzle_indices):
        item_indices = np.flatnonzero(puzzle_indices == puzzle_index)
        balance_key = int(puzzle_index)
        if color_balance_keys is not None:
            keys = np.unique(np.asarray(color_balance_keys)[item_indices])
            if keys.size != 1:
                raise ValueError("one puzzle cannot have multiple color-balance keys")
            balance_key = int(keys[0])
        if dihedral_ids is not None:
            transform_id = int(rng.choice(dihedral_ids))
        else:
            transform_id = int(rng.integers(0, 8)) if dihedral else 0
        mapping = np.arange(10, dtype=np.uint8)
        if color:
            if balanced_color_state is not None:
                if not color_include_black:
                    raise ValueError(
                        "balanced full-palette colors require color_include_black"
                    )
                state = balanced_color_state.get(balance_key)
                if state is None or int(state["position"]) >= 10:
                    state = {
                        "base": rng.permutation(np.arange(10, dtype=np.uint8)),
                        "shifts": rng.permutation(np.arange(10, dtype=np.uint8)),
                        "position": 0,
                    }
                    balanced_color_state[balance_key] = state
                position = int(state["position"])
                shift = int(np.asarray(state["shifts"])[position])
                mapping = (
                    np.asarray(state["base"], dtype=np.uint8) + shift
                ) % 10
                state["position"] = position + 1
            elif color_include_black:
                mapping = rng.permutation(np.arange(10, dtype=np.uint8))
            else:
                mapping[1:] = rng.permutation(np.arange(1, 10, dtype=np.uint8))
        for item_index in item_indices:
            input_grid = _decode_arc_sequence(output_inputs[item_index])
            label_grid = _decode_arc_sequence(output_labels[item_index])
            input_grid = dihedral_transform(mapping[input_grid], transform_id)
            label_grid = dihedral_transform(mapping[label_grid], transform_id)
            max_height = max(input_grid.shape[0], label_grid.shape[0])
            max_width = max(input_grid.shape[1], label_grid.shape[1])
            if translate:
                pad_r = int(rng.integers(0, ARC_GRID_SIZE - max_height + 1))
                pad_c = int(rng.integers(0, ARC_GRID_SIZE - max_width + 1))
            else:
                pad_r = pad_c = 0
            output_inputs[item_index] = _encode_arc_grid(input_grid, pad_r, pad_c)
            output_labels[item_index] = _encode_arc_grid(label_grid, pad_r, pad_c)
    return output_inputs, output_labels

class PuzzleDataset(IterableDataset):
    def __init__(self, config: PuzzleDatasetConfig, split: str = "train"):
        super().__init__()
        self.config = config
        self.split = split
        if config.augment_color_balanced and not (
            config.augment_train and config.augment_color and config.augment_color_include_black
        ):
            raise ValueError(
                "augment_color_balanced requires train augmentation, color, and black"
            )
        self._balanced_color_state: Optional[dict[int, dict[str, object]]] = (
            {} if config.augment_color_balanced else None
        )

        # Merge multiple metadata
        prev_seq_len = None
        prev_vocab_size = None
        prev_pad_id = None
        prev_mask_token_id = None
        prev_ignore_label_id = None
        prev_blank_identifier_id = None
        prev_sets = None
        mean_puzzle_examples = 0
        total_puzzles = 0
        total_groups = 0
        num_identifiers = 1
        identifier_offset = 0
        self._identifier_offsets: list[int] = []
        self._dataset_mean_examples: list[float] = []
        if config.data_sampling_weights is not None:
            if len(config.data_sampling_weights) != len(config.dataset_paths):
                raise ValueError(
                    "data_sampling_weights must match the number of dataset_paths"
                )
            if sum(max(0.0, float(value)) for value in config.data_sampling_weights) <= 0:
                raise ValueError("data_sampling_weights must contain a positive value")
        for dataset_path in config.dataset_paths:
            current_metadata = self._load_metadata(dataset_path)
            if prev_seq_len is None:
                prev_seq_len = current_metadata.seq_len
                prev_vocab_size = current_metadata.vocab_size
                prev_pad_id = current_metadata.pad_id
                prev_mask_token_id = current_metadata.mask_token_id
                prev_ignore_label_id = current_metadata.ignore_label_id
                prev_blank_identifier_id = current_metadata.blank_identifier_id
                prev_sets = current_metadata.sets
            else:
                assert prev_seq_len == current_metadata.seq_len
                assert prev_vocab_size == current_metadata.vocab_size
                assert prev_pad_id == current_metadata.pad_id
                assert prev_mask_token_id == current_metadata.mask_token_id
                assert prev_ignore_label_id == current_metadata.ignore_label_id
                assert prev_blank_identifier_id == current_metadata.blank_identifier_id
                assert prev_sets == current_metadata.sets
            if self.config.max_tasks_per_set is None:
                current_total_puzzles = current_metadata.total_puzzles
                current_total_groups = current_metadata.total_groups
                current_total_examples = current_metadata.mean_puzzle_examples * current_metadata.total_puzzles
            else:
                current_total_puzzles = 0
                current_total_groups = 0
                current_total_examples = 0.0
                for set_name in current_metadata.sets:
                    truncated_puzzles, truncated_groups, truncated_examples = self._load_truncated_counts(dataset_path, set_name)
                    current_total_puzzles += truncated_puzzles
                    current_total_groups += truncated_groups
                    current_total_examples += truncated_examples

            mean_puzzle_examples += current_total_examples
            total_puzzles += current_total_puzzles
            total_groups += current_total_groups
            self._identifier_offsets.append(identifier_offset)
            identifier_offset += current_metadata.num_puzzle_identifiers - 1
            num_identifiers += current_metadata.num_puzzle_identifiers - 1
            self._dataset_mean_examples.append(
                current_total_examples / current_total_puzzles
                if current_total_puzzles > 0
                else 0.0
            )
        mean_puzzle_examples = mean_puzzle_examples / total_puzzles if total_puzzles > 0 else 0.0

        # ARC builders may assign distinct identifiers to several augmented
        # query variants of one base task (suffixes follow ``|||``). Keep a
        # compact base-task mapping so objectives can group true task families
        # rather than individual puzzle variants.
        identifier_lists = []
        for dataset_path in config.dataset_paths:
            identifiers_path = os.path.join(dataset_path, "identifiers.json")
            if os.path.isfile(identifiers_path):
                with open(identifiers_path, "r", encoding="utf-8") as handle:
                    identifier_lists.append(json.load(handle))
            else:
                identifier_count = self._load_metadata(
                    dataset_path
                ).num_puzzle_identifiers
                identifier_lists.append(
                    ["<blank>"]
                    + [f"identifier:{index}" for index in range(1, identifier_count)]
                )
        self._base_task_identifier_by_identifier = (
            build_base_task_identifier_mapping(
                identifier_lists,
                self._identifier_offsets,
                num_identifiers,
            )
        )

        self.metadata = PuzzleDatasetMetadata(
            seq_len=prev_seq_len,
            vocab_size=prev_vocab_size,
            pad_id=prev_pad_id,
            mask_token_id=prev_mask_token_id,
            ignore_label_id=prev_ignore_label_id,
            blank_identifier_id=prev_blank_identifier_id,
            num_puzzle_identifiers=num_identifiers,
            total_groups=total_groups,
            mean_puzzle_examples=mean_puzzle_examples,
            total_puzzles=total_puzzles,
            sets=prev_sets
        )
        if self.config.rank == 0 and self.config.max_tasks_per_set is not None:
            print(
                "[data] Restricting each loaded set to the first "
                f"{self.config.max_tasks_per_set} puzzle(s)/task(s) for fast debugging."
            )

        # Checks
        assert self.config.global_batch_size % self.config.num_replicas == 0, f"Global batch size {self.config.global_batch_size} must be multiples of nodes {self.config.num_replicas}."
        self.local_batch_size = self.config.global_batch_size // self.config.num_replicas

        # State
        self._data = None
        self._support_data = None
        self._data_sampling_weights: Dict[str, float] = {}
        self._data_mean_examples: Dict[str, float] = {}
        self._puzzle_offsets: Dict[str, int] = {}
        self._iters = 0
        self._support_text_tokenizer = None
        self._support_text_pad_id = 0
        if config.support_text_context:
            if not config.support_context:
                raise ValueError("support_text_context requires support_context")
            if not config.support_text_model_path:
                raise ValueError("support_text_context requires a model path")
            if config.support_text_max_length <= 0:
                raise ValueError("support_text_max_length must be positive")
            if config.support_text_truncation_side not in {"left", "right"}:
                raise ValueError(
                    "support_text_truncation_side must be 'left' or 'right'"
                )
        if config.data_sampling_weights is not None and len(self.metadata.sets) != 1:
            raise ValueError(
                "weighted multi-pool sampling currently requires one set per dataset"
            )

    def _load_metadata(self, dataset_path) -> PuzzleDatasetMetadata:
        with open(os.path.join(dataset_path, self.split, "dataset.json"), "r") as f:
            return PuzzleDatasetMetadata(**json.load(f))

    def _load_truncated_counts(self, dataset_path: str, set_name: str) -> Tuple[int, int, float]:
        puzzle_indices = np.load(os.path.join(dataset_path, self.split, f"{set_name}__puzzle_indices.npy"), mmap_mode="r")
        group_indices = np.load(os.path.join(dataset_path, self.split, f"{set_name}__group_indices.npy"), mmap_mode="r")
        num_puzzles = min(self.config.max_tasks_per_set or 0, len(puzzle_indices) - 1)
        if num_puzzles <= 0:
            return 0, 0, 0.0

        truncated_groups = int(np.searchsorted(group_indices, num_puzzles, side="right") - 1)
        if truncated_groups < len(group_indices) - 1 and group_indices[truncated_groups] != num_puzzles:
            truncated_groups += 1
        truncated_examples = float(puzzle_indices[num_puzzles])
        return num_puzzles, truncated_groups, truncated_examples

    def _truncate_loaded_dataset(self, dataset: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if self.config.max_tasks_per_set is None:
            return dataset

        num_puzzles = min(self.config.max_tasks_per_set, len(dataset["puzzle_indices"]) - 1)
        if num_puzzles <= 0:
            return {
                "inputs": dataset["inputs"][:0],
                "labels": dataset["labels"][:0],
                "puzzle_identifiers": dataset["puzzle_identifiers"][:0],
                "puzzle_indices": dataset["puzzle_indices"][:1],
                "group_indices": dataset["group_indices"][:1],
            }

        max_examples = int(dataset["puzzle_indices"][num_puzzles])
        group_indices = dataset["group_indices"]
        truncated_group_count = int(np.searchsorted(group_indices, num_puzzles, side="right") - 1)
        truncated_group_indices = np.asarray(group_indices[:truncated_group_count + 1], dtype=np.int32)
        if truncated_group_indices[-1] != num_puzzles:
            truncated_group_indices = np.concatenate(
                [truncated_group_indices, np.array([num_puzzles], dtype=np.int32)]
            )

        return {
            "inputs": dataset["inputs"][:max_examples],
            "labels": dataset["labels"][:max_examples],
            "puzzle_identifiers": np.asarray(dataset["puzzle_identifiers"][:num_puzzles], dtype=np.int32),
            "puzzle_indices": np.asarray(dataset["puzzle_indices"][:num_puzzles + 1], dtype=np.int32),
            "group_indices": truncated_group_indices,
        }

    def _lazy_load_dataset(self):
        if self._data is not None:
            return

        field_mmap_modes = {
            "inputs": "r",
            "labels": "r",

            # Keep indices in memory
            "puzzle_identifiers": None,
            "puzzle_indices": None,
            "group_indices": None
        }

        # Load data
        self._data = {}
        self._support_data = {}
        puzzle_offset = 0
        for set_name in self.metadata.sets: # Load subset
            for i, dataset_path in enumerate(self.config.dataset_paths):
                if i > 0:
                    set_name_ = set_name + str(i)
                else:
                    set_name_ = set_name
                loaded = {
                    field_name: np.load(os.path.join(dataset_path, self.split, f"{set_name}__{field_name}.npy"), mmap_mode=mmap_mode)
                    for field_name, mmap_mode in field_mmap_modes.items()
                }
                loaded = self._truncate_loaded_dataset(loaded)
                loaded["puzzle_identifiers"] = np.asarray(
                    loaded["puzzle_identifiers"], dtype=np.int32
                ) + int(self._identifier_offsets[i])
                self._data[set_name_] = loaded
                self._puzzle_offsets[set_name_] = puzzle_offset
                puzzle_offset += len(loaded["puzzle_indices"]) - 1
                if self.config.data_sampling_weights is not None:
                    self._data_sampling_weights[set_name_] = float(
                        self.config.data_sampling_weights[i]
                    )
                    self._data_mean_examples[set_name_] = float(
                        self._dataset_mean_examples[i]
                    )

                if self.config.support_context and self.split != "train":
                    support_dir = os.path.join(dataset_path, "train")
                    if not os.path.isdir(support_dir):
                        raise FileNotFoundError(
                            f"support_context requires a companion train split: {support_dir}"
                        )
                    support = {
                        field_name: np.load(
                            os.path.join(support_dir, f"{set_name}__{field_name}.npy"),
                            mmap_mode=mmap_mode,
                        )
                        for field_name, mmap_mode in field_mmap_modes.items()
                    }
                    support = self._truncate_loaded_dataset(support)
                    support["puzzle_identifiers"] = np.asarray(
                        support["puzzle_identifiers"], dtype=np.int32
                    ) + int(self._identifier_offsets[i])
                    identifier_to_puzzle = {
                        int(identifier): puzzle_index
                        for puzzle_index, identifier in enumerate(support["puzzle_identifiers"])
                    }
                    self._support_data[set_name_] = (support, identifier_to_puzzle)

    def _support_context_from_batch(
        self,
        inputs: np.ndarray,
        labels: np.ndarray,
        puzzle_indices: np.ndarray,
        *,
        max_examples: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
        prefix: str = "support_",
    ) -> Dict[str, np.ndarray]:
        """Build leave-one-out demonstrations from the transformed train batch."""
        batch_size, seq_len = inputs.shape
        if max_examples is None:
            max_examples = self.config.support_max_examples
        support_inputs = np.zeros((batch_size, max_examples, seq_len), dtype=inputs.dtype)
        support_labels = np.zeros((batch_size, max_examples, seq_len), dtype=labels.dtype)
        support_mask = np.zeros((batch_size, max_examples), dtype=np.bool_)

        for row in range(batch_size):
            peers = np.flatnonzero(puzzle_indices == puzzle_indices[row])
            peers = peers[peers != row]
            if rng is not None and peers.size > 1:
                peers = rng.permutation(peers)
            peers = peers[:max_examples]
            count = peers.size
            if count:
                support_inputs[row, :count] = inputs[peers]
                support_labels[row, :count] = labels[peers]
                support_mask[row, :count] = True
        return {
            f"{prefix}inputs": support_inputs,
            f"{prefix}labels": support_labels,
            f"{prefix}mask": support_mask,
        }

    def _support_context_for_identifiers(
        self,
        set_name: str,
        identifiers: np.ndarray,
        seq_len: int,
    ) -> Dict[str, np.ndarray]:
        """Attach train demonstrations to held-out test/query examples."""
        support_dataset, identifier_to_puzzle = self._support_data[set_name]
        max_examples = self.config.support_max_examples
        batch_size = identifiers.size
        support_inputs = np.zeros((batch_size, max_examples, seq_len), dtype=np.uint8)
        support_labels = np.zeros((batch_size, max_examples, seq_len), dtype=np.uint8)
        support_mask = np.zeros((batch_size, max_examples), dtype=np.bool_)

        for row, identifier in enumerate(identifiers):
            puzzle_index = identifier_to_puzzle.get(int(identifier))
            if puzzle_index is None:
                continue
            start = int(support_dataset["puzzle_indices"][puzzle_index])
            end = min(
                int(support_dataset["puzzle_indices"][puzzle_index + 1]),
                start + max_examples,
            )
            count = end - start
            if count:
                support_inputs[row, :count] = support_dataset["inputs"][start:end]
                support_labels[row, :count] = support_dataset["labels"][start:end]
                support_mask[row, :count] = True
        return {
            "support_inputs": support_inputs,
            "support_labels": support_labels,
            "support_mask": support_mask,
        }

    def _attach_support_text_context(
        self,
        raw_batch: Dict[str, np.ndarray],
    ) -> None:
        """Serialize and tokenize support demonstrations after augmentation."""

        if not self.config.support_text_context:
            return
        from models.codet5_support import (
            build_original_encoder_support_prompt,
            load_original_support_tokenizer,
            tokenize_codet5_support_prompts,
        )

        prompts = [
            build_original_encoder_support_prompt(
                raw_batch["support_inputs"][row],
                raw_batch["support_labels"][row],
                raw_batch["support_mask"][row],
                raw_batch["inputs"][row],
                prompt_format=self.config.support_text_prompt_format,
            )
            for row in range(raw_batch["inputs"].shape[0])
        ]
        if self._support_text_tokenizer is None:
            self._support_text_tokenizer = load_original_support_tokenizer(
                str(self.config.support_text_model_path)
            )
        input_ids, attention_mask, pad_token_id = tokenize_codet5_support_prompts(
            prompts,
            model_path=str(self.config.support_text_model_path),
            max_length=self.config.support_text_max_length,
            prompt_format=self.config.support_text_prompt_format,
            truncation_side=self.config.support_text_truncation_side,
            tokenizer=self._support_text_tokenizer,
        )
        self._support_text_pad_id = pad_token_id
        raw_batch["support_text_input_ids"] = input_ids
        raw_batch["support_text_attention_mask"] = attention_mask

    def _support_context_for_training_rows(
        self,
        dataset: Dict[str, np.ndarray],
        row_indices: np.ndarray,
        puzzle_indices: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Build deterministic full-pool leave-one-out support for train eval."""
        max_examples = self.config.support_max_examples
        batch_size = row_indices.size
        seq_len = dataset["inputs"].shape[1]
        support_inputs = np.zeros(
            (batch_size, max_examples, seq_len), dtype=dataset["inputs"].dtype
        )
        support_labels = np.zeros(
            (batch_size, max_examples, seq_len), dtype=dataset["labels"].dtype
        )
        support_mask = np.zeros((batch_size, max_examples), dtype=np.bool_)
        for output_row, (row_index, puzzle_index) in enumerate(
            zip(row_indices, puzzle_indices)
        ):
            start = int(dataset["puzzle_indices"][puzzle_index])
            end = int(dataset["puzzle_indices"][puzzle_index + 1])
            peers = np.arange(start, end, dtype=np.int64)
            peers = peers[peers != row_index][:max_examples]
            count = peers.size
            if count:
                support_inputs[output_row, :count] = dataset["inputs"][peers]
                support_labels[output_row, :count] = dataset["labels"][peers]
                support_mask[output_row, :count] = True
        return {
            "support_inputs": support_inputs,
            "support_labels": support_labels,
            "support_mask": support_mask,
        }

    def _collate_batch(self, batch):
        # Convert dtype
        batch = {k: v.astype(np.int32) for k, v in batch.items()}

        # Convert ignore label IDs
        if self.metadata.ignore_label_id is not None:
            label_padding_mask = (
                batch["labels"] == self.metadata.ignore_label_id
            )
            batch["label_padding_mask"] = label_padding_mask
            batch["labels"][label_padding_mask] = IGNORE_LABEL_ID

        # Pad
        if batch["puzzle_identifiers"].size < self.local_batch_size:
            pad_size = self.local_batch_size - batch["puzzle_identifiers"].size
            pad_values = {
                "inputs": self.metadata.pad_id,
                "labels": IGNORE_LABEL_ID,
                "label_padding_mask": False,
                "puzzle_identifiers": self.metadata.blank_identifier_id,
                "base_task_identifiers": self.metadata.blank_identifier_id,
                "support_inputs": self.metadata.pad_id,
                "support_labels": self.metadata.pad_id,
                "support_mask": False,
                "support_aux_a_inputs": self.metadata.pad_id,
                "support_aux_a_labels": self.metadata.pad_id,
                "support_aux_a_mask": False,
                "support_aux_b_inputs": self.metadata.pad_id,
                "support_aux_b_labels": self.metadata.pad_id,
                "support_aux_b_mask": False,
                "support_text_input_ids": self._support_text_pad_id,
                "support_text_attention_mask": 0,
            }
            batch = {k: np.pad(v, ((0, pad_size), ) + ((0, 0), ) * (v.ndim - 1), constant_values=pad_values[k]) for k, v in batch.items()}

        # To tensor
        return {k: torch.from_numpy(v) for k, v in batch.items()}

    # def _collate_batch(self, batch):
    #     # Convert dtype
    #     batch = {k: v.astype(np.int32) for k, v in batch.items()}

    #     # 🔹 Keep a copy of the unmasked labels (0–11 intact)
    #     batch["labels_raw"] = batch["labels"].copy()

    #     # Convert ignore label IDs (mask PAD=0 -> -100)
    #     if self.metadata.ignore_label_id is not None:
    #         batch["labels"][batch["labels"] == self.metadata.ignore_label_id] = IGNORE_LABEL_ID

    #     # Pad
    #     if batch["puzzle_identifiers"].size < self.local_batch_size:
    #         pad_size = self.local_batch_size - batch["puzzle_identifiers"].size
    #         pad_values = {
    #             "inputs": self.metadata.pad_id,
    #             "labels": IGNORE_LABEL_ID,
    #             "labels_raw": self.metadata.pad_id,  # 🔹 keep raw padded as 0, not -100
    #             "puzzle_identifiers": self.metadata.blank_identifier_id
    #         }
    #         batch = {
    #             k: np.pad(v, ((0, pad_size),) + ((0, 0),) * (v.ndim - 1), constant_values=pad_values[k])
    #             for k, v in batch.items()
    #         }

    #     # To tensor
    #     return {k: torch.from_numpy(v) for k, v in batch.items()}

    def _iter_test(self):
        for set_i, (set_name, dataset) in enumerate(self._data.items()):  # type: ignore
            total_examples = len(dataset["inputs"])

            # Load examples one by one
            start_index = 0
            while start_index < total_examples:
                # Compute indices
                end_index = min(total_examples, start_index + self.config.global_batch_size)

                local_start = start_index + self.config.rank * self.local_batch_size
                local_end   = min(start_index + (self.config.rank + 1) * self.local_batch_size, end_index)

                # Get batch of examples, and also puzzle IDs
                puzzle_indices = []
                puzzle_index = np.searchsorted(dataset["puzzle_indices"], local_start, side="right") - 1
                for i in range(local_start, local_end):
                    while puzzle_index + 1 < len(dataset["puzzle_indices"]) and i >= dataset["puzzle_indices"][puzzle_index + 1]:
                        puzzle_index += 1

                    puzzle_indices.append(puzzle_index)

                identifiers = dataset["puzzle_identifiers"][puzzle_indices]
                raw_batch = {
                    "inputs": dataset["inputs"][local_start: local_end],
                    "labels": dataset["labels"][local_start: local_end],
                    "puzzle_identifiers": identifiers,
                }
                if self.config.support_context:
                    if self.split == "train":
                        raw_batch.update(
                            self._support_context_for_training_rows(
                                dataset,
                                np.arange(local_start, local_end),
                                np.asarray(puzzle_indices),
                            )
                        )
                    else:
                        raw_batch.update(
                            self._support_context_for_identifiers(
                                set_name, identifiers, dataset["inputs"].shape[1]
                            )
                        )
                    self._attach_support_text_context(raw_batch)
                batch = self._collate_batch(raw_batch)

                yield set_name, batch, end_index - start_index

                # Advance to next batch
                start_index += self.config.global_batch_size

    def _prepare_train_batch(
        self,
        base_inputs: np.ndarray,
        base_labels: np.ndarray,
        batch_puzzle_indices: np.ndarray,
        puzzle_identifiers: np.ndarray,
        rng: np.random.Generator,
        aux_rng: np.random.Generator,
    ) -> Dict[str, torch.Tensor]:
        batch_inputs: np.ndarray = base_inputs
        batch_labels: np.ndarray = base_labels
        if self.config.augment_train:
            batch_inputs, batch_labels = augment_arc_batch(
                base_inputs,
                base_labels,
            batch_puzzle_indices,
            rng,
                dihedral=self.config.augment_dihedral,
            color=self.config.augment_color,
            translate=self.config.augment_translate,
            color_include_black=self.config.augment_color_include_black,
            balanced_color_state=self._balanced_color_state,
            color_balance_keys=puzzle_identifiers,
        )
        raw_batch = {
            "inputs": batch_inputs,
            "labels": batch_labels,
            "puzzle_identifiers": puzzle_identifiers,
            "base_task_identifiers": (
                self._base_task_identifier_by_identifier[puzzle_identifiers]
            ),
        }
        if self.config.support_context:
            raw_batch.update(
                self._support_context_from_batch(
                    batch_inputs, batch_labels, batch_puzzle_indices
                )
            )
            self._attach_support_text_context(raw_batch)
        if self.config.support_aux_views:
            # Preserve the task's D4/color frame in both positives.
            # Independent translations and independently sampled
            # leave-one-out subsets test support-state stability without
            # forcing directional/color-specific rule state to vanish.
            aux_a_inputs, aux_a_labels = augment_arc_batch(
                batch_inputs,
                batch_labels,
                batch_puzzle_indices,
                aux_rng,
                dihedral=False,
                color=False,
                translate=self.config.augment_translate,
            )
            aux_b_inputs, aux_b_labels = augment_arc_batch(
                batch_inputs,
                batch_labels,
                batch_puzzle_indices,
                aux_rng,
                dihedral=False,
                color=False,
                translate=self.config.augment_translate,
            )
            raw_batch.update(
                self._support_context_from_batch(
                    aux_a_inputs,
                    aux_a_labels,
                    batch_puzzle_indices,
                    max_examples=self.config.support_aux_max_examples,
                    rng=aux_rng,
                    prefix="support_aux_a_",
                )
            )
            raw_batch.update(
                self._support_context_from_batch(
                    aux_b_inputs,
                    aux_b_labels,
                    batch_puzzle_indices,
                    max_examples=self.config.support_aux_max_examples,
                    rng=aux_rng,
                    prefix="support_aux_b_",
                )
            )
        return self._collate_batch(raw_batch)

    def _iter_weighted_train(self):
        """Mix source pools using family-draw or direct example-slot weights."""
        self._iters += 1
        seed = self.config.seed + self.config.data_seed_offset + self._iters
        rng = np.random.Generator(np.random.Philox(seed=seed))
        aux_rng = np.random.Generator(
            np.random.Philox(seed=seed + 10_000_019)
        )
        entries = list(self._data.items())  # type: ignore[union-attr]
        family_weights = [self._data_sampling_weights[name] for name, _ in entries]
        mean_examples = [self._data_mean_examples[name] for name, _ in entries]
        allocation_means = (
            mean_examples
            if self.config.data_sampling_weight_unit == "family"
            else [1.0] * len(mean_examples)
        )
        example_quotas = allocate_weighted_batch_sizes(
            self.config.global_batch_size,
            family_weights,
            allocation_means,
        )
        normalized_weight_sum = sum(max(0.0, value) for value in family_weights)
        weighted_mean_examples = sum(
            max(0.0, weight) * mean
            for weight, mean in zip(family_weights, mean_examples)
        ) / normalized_weight_sum
        batches_per_epoch = math.ceil(
            self.metadata.total_groups
            * weighted_mean_examples
            / self.config.global_batch_size
        )
        total_batches = batches_per_epoch * self.config.epochs_per_iter
        samplers = [
            _CyclingGroupSampler(rng, dataset["group_indices"].size - 1)
            for _, dataset in entries
        ]

        for _ in range(total_batches):
            input_chunks: list[np.ndarray] = []
            label_chunks: list[np.ndarray] = []
            puzzle_chunks: list[np.ndarray] = []
            identifier_chunks: list[np.ndarray] = []
            for (set_name, dataset), sampler, quota in zip(
                entries, samplers, example_quotas
            ):
                if quota == 0:
                    continue
                batch_indices, batch_puzzles = sampler.sample_examples(
                    dataset["puzzle_indices"], dataset["group_indices"], quota
                )
                input_chunks.append(np.asarray(dataset["inputs"][batch_indices]))
                label_chunks.append(np.asarray(dataset["labels"][batch_indices]))
                puzzle_chunks.append(
                    batch_puzzles + int(self._puzzle_offsets[set_name])
                )
                identifier_chunks.append(dataset["puzzle_identifiers"][batch_puzzles])

            base_inputs = np.concatenate(input_chunks)
            base_labels = np.concatenate(label_chunks)
            batch_puzzles = np.concatenate(puzzle_chunks)
            identifiers = np.concatenate(identifier_chunks)
            order = rng.permutation(self.config.global_batch_size)
            base_inputs = base_inputs[order]
            base_labels = base_labels[order]
            batch_puzzles = batch_puzzles[order]
            identifiers = identifiers[order]

            local_slice = slice(
                self.config.rank * self.local_batch_size,
                (self.config.rank + 1) * self.local_batch_size,
            )
            yield "weighted", self._prepare_train_batch(
                base_inputs[local_slice],
                base_labels[local_slice],
                batch_puzzles[local_slice],
                identifiers[local_slice],
                rng,
                aux_rng,
            ), self.config.global_batch_size

    def _iter_train(self):
        for set_name, dataset in self._data.items():  # type: ignore
            # Increase epoch count
            self._iters += 1

            # Randomly shuffle groups
            rng = np.random.Generator(np.random.Philox(seed=self.config.seed + self._iters))
            # Keep auxiliary-view randomness isolated so enabling the loss does
            # not change the group order or the main DRM augmentations.
            aux_rng = np.random.Generator(
                np.random.Philox(seed=self.config.seed + self._iters + 10_000_019)
            )

            group_order = np.concatenate([rng.permutation(dataset["group_indices"].size - 1) for _i in range(self.config.epochs_per_iter)])
            start_index = 0

            while start_index < group_order.size:
                start_index, batch_indices, batch_puzzle_indices = _sample_batch(
                    rng,
                    group_order=group_order,
                    puzzle_indices=dataset["puzzle_indices"],
                    group_indices=dataset["group_indices"],
                    start_index=start_index,
                    global_batch_size=self.config.global_batch_size,
                )

                # Select current rank and collate
                global_effective_batch_size = batch_puzzle_indices.size  # Global effective batch size, excluding pads

                # Drop last batch
                if global_effective_batch_size < self.config.global_batch_size:
                    break

                batch_indices        = batch_indices       [self.config.rank * self.local_batch_size: (self.config.rank + 1) * self.local_batch_size]
                batch_puzzle_indices = batch_puzzle_indices[self.config.rank * self.local_batch_size: (self.config.rank + 1) * self.local_batch_size]
                batch = self._prepare_train_batch(
                    np.asarray(dataset["inputs"][batch_indices]),
                    np.asarray(dataset["labels"][batch_indices]),
                    batch_puzzle_indices,
                    dataset["puzzle_identifiers"][batch_puzzle_indices],
                    rng,
                    aux_rng,
                )

                yield set_name, batch, global_effective_batch_size

    def _iter_online_complete_puzzles(self):
        """Yield a fixed number of fresh, complete-puzzle TTT batches.

        A puzzle is never split at a batch boundary. Consequently every row
        produced by ``_support_context_from_batch`` sees all other support
        pairs for its task. Groups are reshuffled after complete coverage and
        augmentation is sampled only after packing, so every revisit is a
        newly generated online view rather than another epoch over stored
        augmented examples.
        """
        if self.config.online_train_steps is None:
            raise AssertionError("online_train_steps is required")
        if self.config.online_train_steps <= 0:
            raise ValueError("online_train_steps must be positive")
        if not self.config.support_context:
            raise ValueError("complete-puzzle online TTT requires support_context")
        if self.config.num_replicas != 1 or self.config.rank != 0:
            raise ValueError("complete-puzzle online TTT currently requires one rank")
        if len(self._data) != 1:  # type: ignore[arg-type]
            raise ValueError("complete-puzzle online TTT requires one merged dataset set")

        self._iters += 1
        seed = self.config.seed + self.config.data_seed_offset + self._iters
        rng = np.random.Generator(np.random.Philox(seed=seed))
        aux_rng = np.random.Generator(np.random.Philox(seed=seed + 10_000_019))
        set_name, dataset = next(iter(self._data.items()))  # type: ignore[union-attr]
        group_count = int(dataset["group_indices"].size - 1)
        group_order = np.empty(0, dtype=np.int32)
        group_position = 0
        pending: tuple[int, np.ndarray] | None = None

        def next_complete_puzzle() -> tuple[int, np.ndarray]:
            nonlocal group_order, group_position
            if group_position >= group_order.size:
                group_order = rng.permutation(group_count).astype(np.int32, copy=False)
                group_position = 0
            group_id = int(group_order[group_position])
            group_position += 1
            puzzle_id = int(rng.integers(
                dataset["group_indices"][group_id],
                dataset["group_indices"][group_id + 1],
            ))
            start = int(dataset["puzzle_indices"][puzzle_id])
            end = int(dataset["puzzle_indices"][puzzle_id + 1])
            indices = np.arange(start, end, dtype=np.int64)
            if indices.size > self.config.global_batch_size:
                raise ValueError(
                    "one ARC support group exceeds global_batch_size: "
                    f"puzzle={puzzle_id} examples={indices.size} "
                    f"batch={self.config.global_batch_size}"
                )
            return puzzle_id, indices

        for _ in range(self.config.online_train_steps):
            batch_indices: list[np.ndarray] = []
            batch_puzzles: list[np.ndarray] = []
            current_size = 0
            while current_size < self.config.global_batch_size:
                candidate = pending if pending is not None else next_complete_puzzle()
                pending = None
                puzzle_id, indices = candidate
                if current_size and current_size + indices.size > self.config.global_batch_size:
                    pending = candidate
                    break
                batch_indices.append(indices)
                batch_puzzles.append(
                    np.full(indices.size, puzzle_id, dtype=np.int32)
                )
                current_size += int(indices.size)
                if current_size == self.config.global_batch_size:
                    break

            selected = np.concatenate(batch_indices)
            puzzle_ids = np.concatenate(batch_puzzles)
            order = rng.permutation(current_size)
            selected = selected[order]
            puzzle_ids = puzzle_ids[order]
            batch = self._prepare_train_batch(
                np.asarray(dataset["inputs"][selected]),
                np.asarray(dataset["labels"][selected]),
                puzzle_ids,
                dataset["puzzle_identifiers"][puzzle_ids],
                rng,
                aux_rng,
            )
            yield set_name, batch, current_size

    def __iter__(self):
        worker_info = get_worker_info()
        assert worker_info is None or worker_info.num_workers == 1, "Multithreaded data loading is not currently supported."

        self._lazy_load_dataset()

        # Iterate using specified mode
        if self.config.test_set_mode:
            yield from self._iter_test()
        elif self.config.online_train_steps is not None:
            if not self.config.support_complete_puzzles:
                raise ValueError(
                    "online_train_steps requires support_complete_puzzles=true"
                )
            yield from self._iter_online_complete_puzzles()
        elif self.config.data_sampling_weights is not None:
            yield from self._iter_weighted_train()
        else:
            yield from self._iter_train()
