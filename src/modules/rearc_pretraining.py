"""Helpers for turning the RE-ARC dataset into pretraining records."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
import importlib
import os
from pathlib import Path
import sys
from typing import Any

from .grid_utils import grid_to_string, is_grid, makeprompt, output_prefix


# Type hints
Record = dict[str, Any]


def _parse_dataset_list(value: Sequence[str] | str | None) -> list[str] | None:
    """Normalize include/exclude inputs into a clean list."""
    if value is None:
        return None
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace(";", ",").split(",")]
        cleaned = [p for p in parts if p]
        return cleaned or None
    cleaned: list[str] = []
    for item in value:
        if not item:
            continue
        cleaned.append(str(item).strip())
    return cleaned or None


def iter_candidate_paths() -> Iterator[Path]:
    """Yield possible locations for the re-arc-2 repository."""
    env_candidates = [
        os.environ.get("RE_ARC_REPO_PATH"),
        os.environ.get("REARC_REPO_PATH"),
    ]
    for cand in env_candidates:
        if cand:
            yield Path(cand).expanduser().resolve()
    here = Path(__file__).resolve()
    project_root = here.parents[2]
    yield project_root / "external" / "re-arc-2"
    yield project_root / "re-arc-2"
    yield project_root.parent / "re-arc-2"


def resolve_rearc_repo_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Find the checkout of re-arc-2 or raise FileNotFoundError."""
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if path.exists():
            return path
    for candidate in iter_candidate_paths():
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Unable to locate re-arc-2 repository. Set RE_ARC_REPO_PATH or add the submodule under external/re-arc-2."
    )


def ensure_rearc_importable(repo_path: Path | None = None) -> Path:
    """Ensure the re_arc package can be imported and return its root path."""
    repo = resolve_rearc_repo_path(repo_path)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        importlib.import_module("re_arc")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(f"re_arc package not importable from {repo}. Did you init the submodule?") from exc
    return repo


def load_rearc_puzzles(
    include: Sequence[str] | str | None = None,
    exclude: Sequence[str] | str | None = None,
    *,
    repo_path: str | os.PathLike[str] | None = None,
    shuffle: bool = True,
    use_generators: bool = False,
    augment: bool = False,
    seed: int | None = None,
    max_examples_per_puzzle: int = 4,
    min_examples_per_puzzle: int = 2,
    train_only: bool = False,
    batch_size: int = 1,
    limit: int | None = None,
    epochs: int | None = 1,
) -> list[dict[str, Any]]:
    """Load puzzles from RE-ARC with optional include/exclude filters.

    Parameters
    ----------
    epochs: Optional[int]
        Number of complete passes through the underlying DataLoader. When
        greater than 1, additional passes allow sampling fresh augmentations or
        generator outputs. If ``None`` and ``limit`` is provided, the loader
        repeats until the limit is satisfied. If both ``epochs`` and ``limit``
        are ``None``, a single pass is performed (preserving previous
        behaviour).
    """
    ensure_rearc_importable(repo_path and Path(repo_path))
    include_norm = _parse_dataset_list(include)
    exclude_norm = _parse_dataset_list(exclude)
    from re_arc.data_loader import DataLoader  # type: ignore

    default_core = ["ARC-1 train", "ARC-1 eval", "ARC-2 train", "ARC-2 eval"]
    data_loader_kwargs = dict(
        include=include_norm,
        exclude=exclude_norm,
        augment=augment,
        seed=seed,
        shuffle=shuffle,
        use_generators=use_generators,
        max_examples_per_puzzle=max_examples_per_puzzle,
        min_examples_per_puzzle=min_examples_per_puzzle,
        train_only=train_only,
        batch_size=batch_size,
    )
    try:
        loader = DataLoader(**data_loader_kwargs)
    except AssertionError as err:
        if "arc-dataset-collection" not in str(err):
            raise
        print("⚠️ RE-ARC additional dataset bundle not found. Loading core ARC-1/ARC-2 sets only.")
        fallback_include = default_core
        if include_norm:
            fallback_include = [ds for ds in include_norm if ds in default_core]
        elif exclude_norm:
            fallback_include = [ds for ds in default_core if ds not in set(exclude_norm)]
        if not fallback_include:
            raise
        narrowed_kwargs = {k: v for k, v in data_loader_kwargs.items() if k != "include" and k != "exclude"}
        loader = DataLoader(include=fallback_include, **narrowed_kwargs)
    puzzles: list[dict[str, Any]] = []

    # Normalise epoch tracking; allow None to mean "run until limit".
    normalized_epochs: int | None
    if epochs is None:
        normalized_epochs = None
    else:
        try:
            normalized_epochs = int(epochs)
        except (TypeError, ValueError):
            normalized_epochs = 1
        if normalized_epochs <= 0:
            return []

    target = limit if (limit is not None and limit > 0) else None
    # Avoid infinite looping when neither epochs nor limit bound the sampling.
    if normalized_epochs is None and target is None:
        normalized_epochs = 1

    try:
        epochs_completed = 0
        while True:
            for puzzle in loader:
                puzzles.append(puzzle)
                if target is not None and len(puzzles) >= target:
                    break

            epochs_completed += 1
            if target is not None and len(puzzles) >= target:
                break
            if normalized_epochs is not None and epochs_completed >= normalized_epochs:
                break

            if hasattr(loader, "reset"):
                loader.reset()
    finally:
        if hasattr(loader, "reset"):
            loader.reset()

    if limit is not None and limit > 0:
        return puzzles[:limit]
    return puzzles


def puzzle_to_records(puzzle: dict[str, Any]) -> list[Record]:
    """Convert a single RE-ARC puzzle into prompt/answer training records."""
    records: list[Record] = []
    task_id = puzzle.get("task_id")
    train_examples = [ex for ex in puzzle.get("train", []) if _is_valid_pair(ex)]
    if not train_examples:
        return records
    for idx, test_example in enumerate(puzzle.get("test", [])):
        if not _is_valid_example(test_example):
            continue
        task_dict = {
            "train": train_examples,
            "test": [{"input": test_example["input"]}],
        }
        prompt = makeprompt(task_dict).rstrip() + " "
        target_grid = test_example.get("output")
        if not is_grid(target_grid):
            continue
        target = " " + output_prefix(target_grid) + grid_to_string(target_grid) + "."
        records.append(
            {
                "prompt": prompt,
                "correct_answer": target,
                "input_grid": test_example["input"],
                "output_grid": target_grid,
                "task_id": task_id,
                "test_index": idx,
            }
        )
    return records


def puzzles_to_records(puzzles: Iterable[dict[str, Any]]) -> list[Record]:
    """Convert many puzzles to flat prompt/answer rows."""
    all_records: list[Record] = []
    for puzzle in puzzles:
        all_records.extend(puzzle_to_records(puzzle))
    return all_records


def build_rearc_pretrain_records(
    *,
    include: Sequence[str] | str | None = None,
    exclude: Sequence[str] | str | None = None,
    repo_path: str | os.PathLike[str] | None = None,
    shuffle: bool = True,
    use_generators: bool = False,
    augment: bool = False,
    seed: int | None = None,
    limit: int | None = None,
    max_examples_per_puzzle: int = 4,
    min_examples_per_puzzle: int = 2,
    train_only: bool = False,
    epochs: int | None = 1,
    target_records: int | None = None,
) -> list[Record]:
    """Load RE-ARC puzzles and convert them into prompt/answer rows."""
    puzzle_cap = limit if (limit is not None and limit > 0) else None
    target_cap = target_records if (target_records is not None and target_records > 0) else None

    normalized_epochs: int | None
    if epochs is None:
        normalized_epochs = None if target_cap is not None else 1
    else:
        normalized_epochs = epochs if epochs > 0 else None

    ensure_rearc_importable(repo_path and Path(repo_path))
    from re_arc.data_loader import DataLoader  # type: ignore

    loader_kwargs = dict(
        include=_parse_dataset_list(include),
        exclude=_parse_dataset_list(exclude),
        augment=augment,
        seed=seed,
        shuffle=shuffle,
        use_generators=use_generators,
        max_examples_per_puzzle=max_examples_per_puzzle,
        min_examples_per_puzzle=min_examples_per_puzzle,
        train_only=train_only,
        batch_size=1,
    )

    loader = DataLoader(**loader_kwargs)
    records: list[Record] = []
    puzzles_emitted = 0
    epochs_completed = 0

    while True:
        if target_cap is not None and len(records) >= target_cap:
            break
        if puzzle_cap is not None and puzzles_emitted >= puzzle_cap:
            break

        try:
            puzzle = next(loader)
        except StopIteration:
            epochs_completed += 1
            if normalized_epochs is not None and epochs_completed >= normalized_epochs:
                break
            loader.reset()
            continue

        puzzles_emitted += 1
        puzzle_records = puzzle_to_records(puzzle)
        if puzzle_records:
            records.extend(puzzle_records)

    if target_cap is None:
        return records

    if target_cap == 0:
        return []

    if len(records) >= target_cap:
        return records[:target_cap]

    if not records:
        return []

    baseline = list(records)
    extras: list[Record] = []
    while len(baseline) + len(extras) < target_cap:
        remaining = target_cap - (len(baseline) + len(extras))
        source = baseline if remaining >= len(baseline) else baseline[:remaining]
        extras.extend(dict(item) for item in source)

    return baseline + extras[: target_cap - len(baseline)]


def _is_valid_pair(example: dict[str, Any]) -> bool:
    """Check if train example contains valid input/output grids."""
    if not isinstance(example, dict):
        return False
    inp = example.get("input")
    out = example.get("output")
    return is_grid(inp) and is_grid(out)


def _is_valid_example(example: dict[str, Any]) -> bool:
    """Check if test example contains an input and output grid."""
    if not isinstance(example, dict):
        return False
    return is_grid(example.get("input")) and is_grid(example.get("output"))
