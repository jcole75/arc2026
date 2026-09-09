"""Bounded retention for completed DRM cohort artifacts.

The TTT stage writes a full EMA inference checkpoint and a resumable optimizer
checkpoint for every cohort.  Those files are useful while a cohort is
running, but are not needed after its repaired AIRV submission has been
atomically merged.  This module deliberately has no DRM imports so it can be
copied beside the archived Kaggle runner as a small deployment overlay.
"""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import Any


# These are the only runner states for which a valid cohort submission has
# been written.  A failed cohort is intentionally left intact for diagnosis
# and possible resume; callers must not reclaim it through this API.
COMPLETED_COHORT_STATUSES = frozenset(
    {"complete", "reused_submission", "deadline_partial"}
)

_CHECKPOINT_SUFFIXES = frozenset(
    {".bin", ".ckpt", ".pkl", ".pickle", ".pt", ".pt2", ".pth", ".safetensors"}
)
_DATA_ARRAY_SUFFIXES = frozenset({".npy", ".npz"})
_CACHE_METADATA_SUFFIXES = frozenset({".json", ".log", ".txt", ".yaml", ".yml"})


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _tree_bytes(path: Path) -> int:
    total = 0
    if path.is_symlink():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    if not path.is_dir():
        return 0
    for child in path.iterdir():
        total += _tree_bytes(child)
    return total


def _remove_file(path: Path, *, root: Path, summary: dict[str, Any]) -> None:
    """Unlink one owned regular file and account for its reclaimed bytes."""
    if path.is_symlink() or not path.is_file():
        return
    if not _is_within(path, root):
        raise ValueError(f"refusing to remove path outside cohort root: {path}")
    try:
        size = path.stat().st_size
        path.unlink()
    except FileNotFoundError:
        return
    except OSError as exc:
        summary.setdefault("errors", []).append(
            f"{path}: {type(exc).__name__}: {exc}"
        )
        return
    summary["removed_file_count"] += 1
    summary["removed_bytes"] += size


def _remove_cache(path: Path, *, root: Path, summary: dict[str, Any]) -> None:
    """Remove generated cache payloads while retaining small cache metadata."""
    if path.is_symlink() or not path.is_dir():
        return
    if not _is_within(path, root):
        raise ValueError(f"refusing to remove cache outside cohort root: {path}")
    for child in sorted(path.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if child.is_symlink() or not child.is_file():
            continue
        if child.suffix.lower() in _CACHE_METADATA_SUFFIXES:
            continue
        _remove_file(child, root=root, summary=summary)
    # Remove empty generated cache directories, but leave any directory that
    # still contains retained metadata in place.
    for child in sorted(path.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if child.is_symlink() or not child.is_dir():
            continue
        with suppress(OSError):
            child.rmdir()


def _checkpoint_file(path: Path) -> bool:
    name = path.name.lower()
    if path.suffix.lower() in _CACHE_METADATA_SUFFIXES:
        return False
    return (
        name.startswith("step_")
        or name.startswith("training_state_step_")
        or path.suffix.lower() in _CHECKPOINT_SUFFIXES
    )


def _remove_generated_files(
    directory: Path,
    *,
    root: Path,
    predicate: Any,
    summary: dict[str, Any],
) -> None:
    if directory.is_symlink() or not directory.is_dir():
        return
    for path in sorted(directory.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if path.is_symlink() or not path.is_file() or not predicate(path):
            continue
        _remove_file(path, root=root, summary=summary)
    for path in sorted(directory.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if path.is_symlink() or not path.is_dir():
            continue
        with suppress(OSError):
            path.rmdir()


def cleanup_completed_cohort_storage(
    cohort_root: Path,
    *,
    status: str,
    enabled: bool = True,
) -> dict[str, Any]:
    """Reclaim disposable files after a valid cohort result is committed.

    ``cohort_root`` must be one runner-owned ``cohort_XXXX`` directory.  The
    function removes generated TTT data arrays, checkpoint payloads under
    ``runs/*/adapt``, and cache payloads.  It never traverses evaluator output
    directories, and it leaves JSON, YAML, text logs, and all inference
    artifacts in place.  Non-completed statuses are returned as ``skipped``;
    this is the failure-preservation guard used by both local and Kaggle
    runners.
    """
    candidate_root = Path(cohort_root).expanduser()
    if candidate_root.is_symlink():
        raise ValueError(f"refusing to clean symlinked cohort root: {candidate_root}")
    root = candidate_root.resolve()
    result: dict[str, Any] = {
        "status": "disabled" if not enabled else "skipped",
        "cohort_root": str(root),
        "cohort_status": status,
        "removed_file_count": 0,
        "removed_bytes": 0,
    }
    if not enabled:
        result["reason"] = "cleanup disabled"
        return result
    if status not in COMPLETED_COHORT_STATUSES:
        result["reason"] = "cohort did not produce a valid submission"
        return result
    if not root.exists():
        result["status"] = "missing"
        result["reason"] = "cohort root does not exist"
        return result
    if root.name == "" or not root.name.startswith("cohort_"):
        raise ValueError(f"refusing to clean non-cohort directory: {root}")

    data_root = root / "data"
    _remove_generated_files(
        data_root,
        root=root,
        predicate=lambda path: path.suffix.lower() in _DATA_ARRAY_SUFFIXES,
        summary=result,
    )

    runs_root = root / "runs"
    if runs_root.is_dir() and not runs_root.is_symlink():
        for adapt_dir in sorted(runs_root.glob("*/adapt")):
            _remove_generated_files(
                adapt_dir,
                root=root,
                predicate=_checkpoint_file,
                summary=result,
            )

    cache_root = root / "cache"
    _remove_cache(cache_root, root=root, summary=result)

    result["status"] = "error" if result.get("errors") else "cleaned"
    result["retained_bytes"] = _tree_bytes(root)
    return result
