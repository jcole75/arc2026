from typing import Any, List, Literal, Tuple, Dict
from dataclasses import dataclass
import os
import json
import hashlib
import numpy as np

from argdantic import ArgParser
from pydantic import BaseModel

from dataset.common import PuzzleDatasetMetadata, dihedral_transform, inverse_dihedral_transform


cli = ArgParser()


class DataProcessConfig(BaseModel):
    input_file_prefix: str
    output_dir: str
    subsets: List[str]
    test_set_name: str
    test_set_name2: str = "your_test_set"
    seed: int = 42
    num_aug: int = 1000
    puzzle_identifiers_start: int = 1 # start > 1 to handle multiple datasets
    augmentation_rng_mode: Literal["legacy_global", "per_puzzle_v1"] = "legacy_global"
    color_permutation_mode: Literal[
        "black_fixed_random", "full_palette_balanced"
    ] = "black_fixed_random"
    # Preserve the historical builder behavior by default.  Experiments that
    # need top-left-aligned source examples can disable the one-time serialized
    # translation and still opt into fresh online translation during training.
    translate_train_serialization: bool = True

ARCMaxGridSize = 30
ARCAugmentRetriesFactor = 5

PuzzleIdSeparator = "|||"


@dataclass
class ARCPuzzle:
    id: str
    examples: List[Tuple[np.ndarray, np.ndarray]]


def arc_grid_to_np(grid: List[List[int]]):
    arr = np.array(grid)

    # Shape check
    assert arr.ndim == 2
    assert arr.shape[0] <= ARCMaxGridSize and arr.shape[1] <= ARCMaxGridSize
    # Element check
    assert np.all((arr >= 0) & (arr <= 9))
    return arr.astype(np.uint8)


def np_grid_to_seq_translational_augment(
    inp: np.ndarray,
    out: np.ndarray,
    do_translation: bool,
    rng: Any = None,
):
    # PAD: 0, <eos>: 1, digits: 2 ... 11
    # Compute random top-left pad
    if do_translation:
        rng = np.random if rng is None else rng
        pad_r = rng.randint(0, ARCMaxGridSize - max(inp.shape[0], out.shape[0]) + 1)
        pad_c = rng.randint(0, ARCMaxGridSize - max(inp.shape[1], out.shape[1]) + 1)
    else:
        pad_r = pad_c = 0

    # Pad grid
    result = []
    for grid in [inp, out]:
        nrow, ncol = grid.shape
        grid = np.pad(grid + 2, ((pad_r, ARCMaxGridSize - pad_r - nrow), (pad_c, ARCMaxGridSize - pad_c - ncol)), constant_values=0)

        # Add <eos>
        eos_row, eos_col = pad_r + nrow, pad_c + ncol
        if eos_row < ARCMaxGridSize:
            grid[eos_row, pad_c:eos_col] = 1
        if eos_col < ARCMaxGridSize:
            grid[pad_r:eos_row, eos_col] = 1

        result.append(grid.flatten())

    return result


def grid_hash(grid: np.ndarray):
    assert grid.ndim == 2
    assert grid.dtype == np.uint8

    buffer = [x.to_bytes(1, byteorder='big') for x in grid.shape]
    buffer.append(grid.tobytes())

    return hashlib.sha256(b"".join(buffer)).hexdigest()


def puzzle_hash(puzzle: dict):
    # Hash the puzzle for checking equivalence
    hashes = []
    for example_type, example in puzzle.items():
        for input, label in example.examples:
            hashes.append(f"{grid_hash(input)}|{grid_hash(label)}")

    hashes.sort()
    return hashlib.sha256("|".join(hashes).encode()).hexdigest()


def _balanced_full_palette_mappings(rng: Any):
    """Yield 0..9 permutations in blocks with exactly balanced destinations.

    The unaugmented identity view is external to this generator.  Its first
    nine mappings complete that identity into one balanced ten-view block.
    Every later block contains ten mappings.  Consequently each source color
    reaches every destination exactly once per complete block, regardless of
    the source grid's color histogram.
    """

    rng = np.random if rng is None else rng
    colors = np.arange(10, dtype=np.uint8)
    for shift in rng.permutation(np.arange(1, 10, dtype=np.uint8)):
        yield (colors + int(shift)) % 10
    while True:
        base = rng.permutation(colors)
        for shift in rng.permutation(colors):
            yield (base + int(shift)) % 10


def aug(name: str, rng: Any = None, *, color_mapping: np.ndarray | None = None):
    # Augment plan
    rng = np.random if rng is None else rng
    trans_id = rng.randint(0, 8)
    if color_mapping is None:
        mapping = np.concatenate([np.arange(0, 1, dtype=np.uint8), rng.permutation(np.arange(1, 10, dtype=np.uint8))])  # Permute colors, Excluding "0" (black)
    else:
        mapping = np.asarray(color_mapping, dtype=np.uint8)
        if mapping.shape != (10,) or set(mapping.tolist()) != set(range(10)):
            raise ValueError("ARC color mapping must be a permutation of 0..9")

    name_with_aug_repr = f"{name}{PuzzleIdSeparator}t{trans_id}{PuzzleIdSeparator}{''.join(str(x) for x in mapping)}"

    def _map_grid(grid: np.ndarray):
        return dihedral_transform(mapping[grid], trans_id)

    return name_with_aug_repr, _map_grid


def inverse_aug(name: str):
    # Inverse the "aug" function
    if PuzzleIdSeparator not in name:
        return name, lambda x: x

    trans_id, perm = name.split(PuzzleIdSeparator)[-2:]
    trans_id = int(trans_id[1:])  # Remove "t" letter
    inv_perm = np.argsort(list(perm)).astype(np.uint8)

    def _map_grid(grid: np.ndarray):
        return inv_perm[inverse_dihedral_transform(grid, trans_id)]

    return name.split(PuzzleIdSeparator)[0], _map_grid


def parse_aug_spec(name: str) -> Tuple[str, int, np.ndarray]:
    """Parse one ARC D4/color augmentation identifier.

    The returned color mapping is canonical-color -> augmented-color.  An
    unaugmented identifier receives the identity transform and color mapping.
    """

    if PuzzleIdSeparator not in name:
        return name, 0, np.arange(10, dtype=np.uint8)
    parts = name.split(PuzzleIdSeparator)
    if len(parts) < 3 or not parts[-2].startswith("t"):
        raise ValueError(f"invalid ARC augmentation identifier: {name!r}")
    try:
        transform_id = int(parts[-2][1:])
    except ValueError as exc:
        raise ValueError(f"invalid ARC transform id: {parts[-2]!r}") from exc
    if not 0 <= transform_id < 8:
        raise ValueError(f"ARC transform id must be in [0, 7], got {transform_id}")
    encoded_mapping = parts[-1]
    if len(encoded_mapping) != 10 or not encoded_mapping.isdigit():
        raise ValueError(f"invalid ARC color mapping: {encoded_mapping!r}")
    mapping = np.fromiter((int(value) for value in encoded_mapping), dtype=np.uint8)
    if set(mapping.tolist()) != set(range(10)):
        raise ValueError("ARC color mapping must be a permutation of 0..9")
    return PuzzleIdSeparator.join(parts[:-2]), transform_id, mapping


def _dihedral_spatial(array: np.ndarray, transform_id: int) -> np.ndarray:
    """Apply a D4 transform over the first two axes of an N-D array."""

    if not 0 <= transform_id < 8:
        raise ValueError(f"ARC transform id must be in [0, 7], got {transform_id}")
    if transform_id == 0:
        return array
    if transform_id in (1, 2, 3):
        return np.rot90(array, k=transform_id, axes=(0, 1))
    if transform_id == 4:
        return np.flip(array, axis=1)
    if transform_id == 5:
        return np.flip(array, axis=0)
    if transform_id == 6:
        return np.swapaxes(array, 0, 1)
    return np.flip(np.rot90(array, k=1, axes=(0, 1)), axis=1)


def _inverse_dihedral_spatial(array: np.ndarray, transform_id: int) -> np.ndarray:
    """Invert a D4 transform over the first two axes of an N-D array."""

    inverse_id = (0, 3, 2, 1, 4, 5, 6, 7)[transform_id]
    return _dihedral_spatial(array, inverse_id)


def inverse_aug_content_logits(
    name: str,
    logits: np.ndarray,
    *,
    color_token_offset: int = 2,
    num_colors: int = 10,
) -> Tuple[str, np.ndarray]:
    """Map shape-conditioned augmented ARC logits into the canonical frame.

    ``logits`` must already be cropped to a concrete output-shape hypothesis.
    This function intentionally does not rotate the padded 30x30 canvas: ARC
    augmentation transforms the variable-size content first and only then
    adds top-left EOS/PAD boundaries, so full-canvas logits are not D4
    equivariant when a rotation swaps height and width.
    """

    if logits.ndim != 3:
        raise ValueError("ARC content logits must have shape [height, width, vocab]")
    if num_colors != 10:
        raise ValueError("ARC augmentation identifiers encode exactly 10 colors")
    if color_token_offset < 0 or logits.shape[-1] < color_token_offset + num_colors:
        raise ValueError("ARC content logits do not contain all color-token channels")
    original_name, transform_id, mapping = parse_aug_spec(name)
    spatial = _inverse_dihedral_spatial(np.asarray(logits), transform_id)
    canonical = spatial.copy()
    for canonical_color, augmented_color in enumerate(mapping.tolist()):
        canonical[..., color_token_offset + canonical_color] = spatial[
            ..., color_token_offset + augmented_color
        ]
    return original_name, canonical


def convert_single_arc_puzzle(
    results: dict,
    name: str,
    puzzle: dict,
    aug_count: int,
    dest_mapping: Dict[str, Tuple[str, str]],
    *,
    augmentation_rng: Any = None,
    color_permutation_mode: str = "black_fixed_random",
):
    # Convert
    dests = set(dest_mapping.values())
    converted = {dest: ARCPuzzle(name, []) for dest in dests}
    for example_type, examples in puzzle.items():
        # Map to target split
        dest = dest_mapping[example_type]
        converted[dest].examples.extend([(arc_grid_to_np(example["input"]), arc_grid_to_np(example["output"])) for example in examples])

    group = [converted]

    # Augment
    if aug_count > 0:
        hashes = {puzzle_hash(converted)}
        balanced_mappings = (
            _balanced_full_palette_mappings(augmentation_rng)
            if color_permutation_mode == "full_palette_balanced"
            else None
        )

        for _trial in range(ARCAugmentRetriesFactor * aug_count):
            aug_name, _map_grid = aug(
                name,
                rng=augmentation_rng,
                color_mapping=(
                    next(balanced_mappings) if balanced_mappings is not None else None
                ),
            )

            # Check duplicate
            augmented = {dest: ARCPuzzle(aug_name, [(_map_grid(input), _map_grid(label)) for (input, label) in puzzle.examples]) for dest, puzzle in converted.items()}
            h = puzzle_hash(augmented)
            if h not in hashes:
                hashes.add(h)
                group.append(augmented)

            if len(group) >= aug_count + 1:
                break

        if len(group) < aug_count + 1:
            print (f"[Puzzle {name}] augmentation not full, only {len(group)}")

    # Append
    for dest in dests:
        # Convert the examples
        dest_split, dest_set = dest

        results.setdefault(dest_split, {})
        results[dest_split].setdefault(dest_set, [])
        results[dest_split][dest_set].append([converted[dest] for converted in group])


def load_puzzles_arcagi(config: DataProcessConfig):
    train_examples_dest = ("train", "all")
    test_examples_map = {
        config.test_set_name: [(1.0, ("test", "all"))],
        config.test_set_name2: [(1.0, ("test", "all"))],
        "_default": [(1.0, ("train", "all"))]
    }

    test_puzzles = {}
    results = {}

    total_puzzles = 0
    for subset_name in config.subsets:
        # Load all puzzles in this subset
        with open(f"{config.input_file_prefix}_{subset_name}_challenges.json", "r") as f:
            puzzles = json.load(f)

        sols_filename = f"{config.input_file_prefix}_{subset_name}_solutions.json"
        if os.path.isfile(sols_filename):
            with open(sols_filename, "r") as f:
                sols = json.load(f)

                for puzzle_id in puzzles.keys():
                    for idx, sol_grid in enumerate(sols[puzzle_id]):
                        puzzles[puzzle_id]["test"][idx]["output"] = sol_grid
        else:
            # Fill with dummy
            print (f"{subset_name} solutions not found, filling with dummy")

            for puzzle_id, puzzle in puzzles.items():
                for example in puzzle["test"]:
                    example.setdefault("output", [[0]])

        # Shuffle puzzles
        puzzles = list(puzzles.items())
        np.random.shuffle(puzzles)

        # Assign by fraction
        for idx, (name, puzzle) in enumerate(puzzles):
            fraction = idx / len(puzzles)
            test_examples_dest = None
            for f, dest in test_examples_map.get(subset_name, test_examples_map["_default"]):
                if fraction < f:
                    test_examples_dest = dest
                    break

            assert test_examples_dest is not None

            if test_examples_dest[0] == "test":
                test_puzzles[name] = puzzle

            augmentation_rng = None
            if config.augmentation_rng_mode == "per_puzzle_v1":
                seed_material = f"arc-augmentation-v1\0{config.seed}\0{subset_name}\0{name}"
                puzzle_seed = int.from_bytes(
                    hashlib.sha256(seed_material.encode()).digest()[:4], "big"
                )
                augmentation_rng = np.random.RandomState(puzzle_seed)
            convert_single_arc_puzzle(
                results,
                name,
                puzzle,
                config.num_aug,
                {"train": train_examples_dest, "test": test_examples_dest},
                augmentation_rng=augmentation_rng,
                color_permutation_mode=config.color_permutation_mode,
            )
            total_puzzles += 1

    print (f"Total puzzles: {total_puzzles}")
    return results, test_puzzles


def convert_dataset(config: DataProcessConfig):
    np.random.seed(config.seed)

    # Read dataset
    data, test_puzzles = load_puzzles_arcagi(config)

    # Map global puzzle identifiers
    num_identifiers = config.puzzle_identifiers_start  # 0 is blank, start at 1
    identifier_map = {}
    for split_name, split in data.items():
        for subset_name, subset in split.items():
            for group in subset:
                for puzzle in group:
                    if puzzle.id not in identifier_map:
                        identifier_map[puzzle.id] = num_identifiers
                        num_identifiers += 1
    print (f"Total puzzle IDs (including <blank>): {num_identifiers}")

    # Save
    for split_name, split in data.items():
        os.makedirs(os.path.join(config.output_dir, split_name), exist_ok=True)

        # Translational augmentations
        enable_translational_augment = (
            split_name == "train" and config.translate_train_serialization
        )

        # Statistics
        total_examples = 0
        total_puzzles = 0
        total_groups = 0

        for subset_name, subset in split.items(): # "all" is the only subset
            # Construct subset
            results = {k: [] for k in ["inputs", "labels", "puzzle_identifiers", "puzzle_indices", "group_indices"]}
            results["puzzle_indices"].append(0)
            results["group_indices"].append(0)

            example_id = 0
            puzzle_id = 0

            for group in subset:
                for puzzle in group:
                    # Push puzzle
                    serialization_rng = np.random
                    if config.augmentation_rng_mode == "per_puzzle_v1":
                        seed_material = (
                            f"arc-serialization-v1\0{config.seed}\0{split_name}\0{puzzle.id}"
                        )
                        serialization_seed = int.from_bytes(
                            hashlib.sha256(seed_material.encode()).digest()[:4], "big"
                        )
                        serialization_rng = np.random.RandomState(serialization_seed)
                    no_aug_id = serialization_rng.randint(0, len(puzzle.examples))
                    for _idx_ex, (inp, out) in enumerate(puzzle.examples):
                        inp, out = np_grid_to_seq_translational_augment(
                            inp,
                            out,
                            do_translation=enable_translational_augment and _idx_ex != no_aug_id,
                            rng=serialization_rng,
                        )

                        results["inputs"].append(inp)
                        results["labels"].append(out)
                        example_id += 1

                        total_examples += 1

                    results["puzzle_indices"].append(example_id)
                    results["puzzle_identifiers"].append(identifier_map[puzzle.id])

                    puzzle_id += 1
                    total_puzzles += 1

                # Push group
                results["group_indices"].append(puzzle_id)
                total_groups += 1

            for k, v in results.items():
                if k in {"inputs", "labels"}:
                    v = np.stack(v, 0)
                else:
                    v = np.array(v, dtype=np.int32)

                np.save(os.path.join(config.output_dir, split_name, f"{subset_name}__{k}.npy"), v)

        # Metadata
        mask_token_id = 10 + 2  # PAD + EOS + "0" ... "9" + MASK
        metadata = PuzzleDatasetMetadata(
            seq_len=ARCMaxGridSize * ARCMaxGridSize,
            vocab_size=10 + 3,  # PAD + EOS + "0" ... "9" + MASK
            pad_id=0,
            ignore_label_id=0,
            blank_identifier_id=0,
            mask_token_id=mask_token_id,
            num_puzzle_identifiers=num_identifiers,
            total_groups=total_groups,
            mean_puzzle_examples=total_examples / total_puzzles,
            total_puzzles=total_puzzles,
            sets=list(split.keys())
        )

        # Save metadata as JSON.
        with open(os.path.join(config.output_dir, split_name, "dataset.json"), "w") as f:
            json.dump(metadata.model_dump(), f)

    # Save IDs mapping
    with open(os.path.join(config.output_dir, "identifiers.json"), "w") as f:
        ids_mapping = {v: k for k, v in identifier_map.items()}
        json.dump([ids_mapping.get(i, "<blank>") for i in range(num_identifiers)], f)

    # Save Test Puzzles
    with open(os.path.join(config.output_dir, "test_puzzles.json"), "w") as f:
        json.dump(test_puzzles, f)


@cli.command(singleton=True)
def main(config: DataProcessConfig):
    convert_dataset(config)


if __name__ == "__main__":
    cli()
