"""Helpers for turning the RE-ARC dataset into pretraining records."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple, Dict, Any

from .grid_utils import makeprompt, output_prefix, grid_to_string, is_grid

# Type hints
Record = Dict[str, Any]


def _parse_dataset_list(value: Optional[Sequence[str] | str]) -> Optional[List[str]]:
    """Normalize include/exclude inputs into a clean list."""
    if value is None:
        return None
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace(";", ",").split(',')]
        cleaned = [p for p in parts if p]
        return cleaned or None
    cleaned: List[str] = []
    for item in value:
        if not item:
            continue
        cleaned.append(str(item).strip())
    return cleaned or None


def iter_candidate_paths() -> Iterator[Path]:
    """Yield possible locations for the re-arc-2 repository."""
    env_candidates = [
        os.environ.get('RE_ARC_REPO_PATH'),
        os.environ.get('REARC_REPO_PATH'),
    ]
    for cand in env_candidates:
        if cand:
            yield Path(cand).expanduser().resolve()
    here = Path(__file__).resolve()
    project_root = here.parents[2]
    yield project_root / 'external' / 're-arc-2'
    yield project_root / 're-arc-2'
    yield project_root.parent / 're-arc-2'


def resolve_rearc_repo_path(explicit: Optional[str | os.PathLike[str]] = None) -> Path:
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


def ensure_rearc_importable(repo_path: Optional[Path] = None) -> Path:
    """Ensure the re_arc package can be imported and return its root path."""
    repo = resolve_rearc_repo_path(repo_path)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        importlib.import_module('re_arc')
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"re_arc package not importable from {repo}. Did you init the submodule?"
        ) from exc
    return repo


def load_rearc_puzzles(
    include: Optional[Sequence[str] | str] = None,
    exclude: Optional[Sequence[str] | str] = None,
    *,
    repo_path: Optional[str | os.PathLike[str]] = None,
    shuffle: bool = True,
    use_generators: bool = False,
    augment: bool = False,
    seed: Optional[int] = None,
    max_examples_per_puzzle: int = 4,
    min_examples_per_puzzle: int = 2,
    train_only: bool = False,
    batch_size: int = 1,
    limit: Optional[int] = None,
    epochs: Optional[int] = 1,
) -> List[Dict[str, Any]]:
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
    repo = ensure_rearc_importable(repo_path and Path(repo_path))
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
        if 'arc-dataset-collection' not in str(err):
            raise
        print("⚠️ RE-ARC additional dataset bundle not found. Loading core ARC-1/ARC-2 sets only.")
        fallback_include = default_core
        if include_norm:
            fallback_include = [ds for ds in include_norm if ds in default_core]
        elif exclude_norm:
            fallback_include = [ds for ds in default_core if ds not in set(exclude_norm)]
        if not fallback_include:
            raise
        narrowed_kwargs = {k: v for k, v in data_loader_kwargs.items() if k != 'include' and k != 'exclude'}
        loader = DataLoader(include=fallback_include, **narrowed_kwargs)
    puzzles: List[Dict[str, Any]] = []

    # Normalise epoch tracking; allow None to mean "run until limit".
    normalized_epochs: Optional[int]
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

            if hasattr(loader, 'reset'):
                loader.reset()
    finally:
        if hasattr(loader, 'reset'):
            loader.reset()

    if limit is not None and limit > 0:
        return puzzles[:limit]
    return puzzles


def puzzle_to_records(puzzle: Dict[str, Any]) -> List[Record]:
    """Convert a single RE-ARC puzzle into prompt/answer training records."""
    records: List[Record] = []
    task_id = puzzle.get('task_id')
    train_examples = [ex for ex in puzzle.get('train', []) if _is_valid_pair(ex)]
    if not train_examples:
        return records
    for idx, test_example in enumerate(puzzle.get('test', [])):
        if not _is_valid_example(test_example):
            continue
        task_dict = {
            'train': train_examples,
            'test': [{'input': test_example['input']}],
        }
        prompt = makeprompt(task_dict).rstrip() + ' '
        target_grid = test_example.get('output')
        if not is_grid(target_grid):
            continue
        target = ' ' + output_prefix(target_grid) + grid_to_string(target_grid) + '.'
        records.append(
            {
                'prompt': prompt,
                'correct_answer': target,
                'task_id': task_id,
                'test_index': idx,
            }
        )
    return records


def puzzles_to_records(puzzles: Iterable[Dict[str, Any]]) -> List[Record]:
    """Convert many puzzles to flat prompt/answer rows."""
    all_records: List[Record] = []
    for puzzle in puzzles:
        all_records.extend(puzzle_to_records(puzzle))
    return all_records


def build_rearc_pretrain_records(
    *,
    include: Optional[Sequence[str] | str] = None,
    exclude: Optional[Sequence[str] | str] = None,
    repo_path: Optional[str | os.PathLike[str]] = None,
    shuffle: bool = True,
    use_generators: bool = False,
    augment: bool = False,
    seed: Optional[int] = None,
    limit: Optional[int] = None,
    max_examples_per_puzzle: int = 4,
    min_examples_per_puzzle: int = 2,
    train_only: bool = False,
    epochs: Optional[int] = 1,
) -> List[Record]:
    """Load RE-ARC puzzles and convert them into prompt/answer rows."""
    puzzles = load_rearc_puzzles(
        include=include,
        exclude=exclude,
        repo_path=repo_path,
        shuffle=shuffle,
        use_generators=use_generators,
        augment=augment,
        seed=seed,
        max_examples_per_puzzle=max_examples_per_puzzle,
        min_examples_per_puzzle=min_examples_per_puzzle,
        train_only=train_only,
        limit=limit,
        epochs=epochs,
    )
    return puzzles_to_records(puzzles)


def _is_valid_pair(example: Dict[str, Any]) -> bool:
    """Check if train example contains valid input/output grids."""
    if not isinstance(example, dict):
        return False
    inp = example.get('input')
    out = example.get('output')
    return is_grid(inp) and is_grid(out)


def _is_valid_example(example: Dict[str, Any]) -> bool:
    """Check if test example contains an input and output grid."""
    if not isinstance(example, dict):
        return False
    return is_grid(example.get('input')) and is_grid(example.get('output'))
