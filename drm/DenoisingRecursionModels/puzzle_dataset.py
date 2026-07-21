import os
import json
from typing import Tuple, List, Dict, Optional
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
    augment_translate: bool = True
    support_context: bool = False
    support_max_examples: int = 8
    support_aux_views: bool = False
    support_aux_max_examples: int = 4


ARC_GRID_SIZE = 30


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
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one consistent symbol/spatial view per family in a batch.

    D4 and color mappings are shared by examples from the same family. The
    translation offset may vary by pair, matching the upstream ARC builder.
    """
    output_inputs = np.asarray(inputs).copy()
    output_labels = np.asarray(labels).copy()
    for puzzle_index in np.unique(puzzle_indices):
        transform_id = int(rng.integers(0, 8)) if dihedral else 0
        mapping = np.arange(10, dtype=np.uint8)
        if color:
            mapping[1:] = rng.permutation(np.arange(1, 10, dtype=np.uint8))
        for item_index in np.flatnonzero(puzzle_indices == puzzle_index):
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

        # Merge multiple metadata
        prev_seq_len = None
        prev_vocab_size = None
        prev_pad_id = None
        prev_mask_token_id = None
        prev_ignore_label_id = None
        prev_blank_identifier_id = None
        prev_sets = None
        prev_num_identifiers = None
        mean_puzzle_examples = 0
        total_puzzles = 0
        total_groups = 0
        num_identifiers = 0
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
                prev_num_identifiers = current_metadata.num_puzzle_identifiers
            else:
                assert prev_seq_len == current_metadata.seq_len
                assert prev_vocab_size == current_metadata.vocab_size
                assert prev_pad_id == current_metadata.pad_id
                assert prev_mask_token_id == current_metadata.mask_token_id
                assert prev_ignore_label_id == current_metadata.ignore_label_id
                assert prev_blank_identifier_id == current_metadata.blank_identifier_id
                assert prev_sets == current_metadata.sets
                assert prev_num_identifiers == current_metadata.num_puzzle_identifiers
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
            num_identifiers += current_metadata.num_puzzle_identifiers
        mean_puzzle_examples = mean_puzzle_examples / total_puzzles if total_puzzles > 0 else 0.0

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
        self._iters = 0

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
                self._data[set_name_] = self._truncate_loaded_dataset(loaded)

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


    def _collate_batch(self, batch):
        # Convert dtype
        batch = {k: v.astype(np.int32) for k, v in batch.items()}

        # Convert ignore label IDs
        if self.metadata.ignore_label_id is not None:
            batch["labels"][batch["labels"] == self.metadata.ignore_label_id] = IGNORE_LABEL_ID

        # Pad
        if batch["puzzle_identifiers"].size < self.local_batch_size:
            pad_size = self.local_batch_size - batch["puzzle_identifiers"].size
            pad_values = {
                "inputs": self.metadata.pad_id,
                "labels": IGNORE_LABEL_ID,
                "puzzle_identifiers": self.metadata.blank_identifier_id,
                "support_inputs": self.metadata.pad_id,
                "support_labels": self.metadata.pad_id,
                "support_mask": False,
                "support_aux_a_inputs": self.metadata.pad_id,
                "support_aux_a_labels": self.metadata.pad_id,
                "support_aux_a_mask": False,
                "support_aux_b_inputs": self.metadata.pad_id,
                "support_aux_b_labels": self.metadata.pad_id,
                "support_aux_b_mask": False,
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
                    raw_batch.update(
                        self._support_context_for_identifiers(
                            set_name, identifiers, dataset["inputs"].shape[1]
                        )
                    )
                batch = self._collate_batch(raw_batch)

                yield set_name, batch, end_index - start_index
                
                # Advance to next batch
                start_index += self.config.global_batch_size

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
                batch_inputs = dataset["inputs"][batch_indices]
                batch_labels = dataset["labels"][batch_indices]
                base_inputs = np.asarray(batch_inputs)
                base_labels = np.asarray(batch_labels)
                if self.config.augment_train:
                    batch_inputs, batch_labels = augment_arc_batch(
                        base_inputs,
                        base_labels,
                        batch_puzzle_indices,
                        rng,
                        dihedral=self.config.augment_dihedral,
                        color=self.config.augment_color,
                        translate=self.config.augment_translate,
                    )
                raw_batch = {
                    "inputs": batch_inputs,
                    "labels": batch_labels,
                    "puzzle_identifiers": dataset["puzzle_identifiers"][batch_puzzle_indices],
                }
                if self.config.support_context:
                    raw_batch.update(
                        self._support_context_from_batch(
                            batch_inputs, batch_labels, batch_puzzle_indices
                        )
                    )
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
                batch = self._collate_batch(raw_batch)

                yield set_name, batch, global_effective_batch_size
                
    def __iter__(self):
        worker_info = get_worker_info()
        assert worker_info is None or worker_info.num_workers == 1, "Multithreaded data loading is not currently supported."
        
        self._lazy_load_dataset()
        
        # Iterate using specified mode
        if self.config.test_set_mode:
            yield from self._iter_test()
        else:
            yield from self._iter_train()
