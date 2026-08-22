"""
Submission handling module for ARC Prize 2025 solution
Creates and manages submission files
"""

import json
import os
import sys
from collections import Counter
from copy import deepcopy
from typing import Any

try:  # Optional; only needed for model-based vote refinement.
    import joblib
except ImportError:  # pragma: no cover - optional dependency
    joblib = None
from .consensus_synthesis import synthesize_consensus_attempts, update_vote_metadata_with_consensus
from .grid_utils import is_valid_prediction
from .vote_refinement import build_vote_counters, refine_with_model, refine_with_runner_up


_DEFAULT_SUBMISSION_MAX_GRID_SIZE = 30
_OVERSIZE_GRID_POLICIES = {"allow", "clamp", "drop"}


def _env_first(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value is not None and str(value).strip():
            return str(value)
    return None


def _normalize_oversize_grid_policy(policy: str | None = None) -> str:
    raw = policy or _env_first(
        "ARC_SUBMISSION_OVERSIZE_GRID_POLICY",
        "SUBMISSION_OVERSIZE_GRID_POLICY",
    )
    normalized = str(raw or "clamp").strip().lower().replace("-", "_")
    if normalized in {"crop", "truncate", "trunc"}:
        normalized = "clamp"
    if normalized not in _OVERSIZE_GRID_POLICIES:
        print(
            f"Unknown submission oversize grid policy {raw!r}; using 'clamp'. "
            f"Valid values: {sorted(_OVERSIZE_GRID_POLICIES)}",
            file=sys.stderr,
        )
        normalized = "clamp"
    return normalized


def _submission_max_grid_size(max_grid_size: int | None = None) -> int:
    if max_grid_size is not None:
        raw: Any = max_grid_size
    else:
        raw = _env_first("ARC_SUBMISSION_MAX_GRID_SIZE", "SUBMISSION_MAX_GRID_SIZE")
    try:
        value = int(raw) if raw is not None else _DEFAULT_SUBMISSION_MAX_GRID_SIZE
    except (TypeError, ValueError):
        value = _DEFAULT_SUBMISSION_MAX_GRID_SIZE
    return max(1, value)


def _submission_grid_shape(grid) -> tuple[int, int]:
    if not isinstance(grid, list) or not grid or not isinstance(grid[0], list):
        return (0, 0)
    return (len(grid), len(grid[0]))


def _sanitize_grid_for_submission(
    grid,
    *,
    policy: str,
    max_grid_size: int,
    stats: Counter | None = None,
    source: str = "selected",
):
    """Apply the output-size policy to one already parsed candidate grid."""
    if not is_valid_prediction(grid):
        return None

    rows, cols = _submission_grid_shape(grid)
    if rows <= max_grid_size and cols <= max_grid_size:
        return grid

    if stats is not None:
        stats[f"{source}_oversize_seen"] += 1

    if policy == "allow":
        if stats is not None:
            stats[f"{source}_oversize_allowed"] += 1
        return grid

    if policy == "drop":
        if stats is not None:
            stats[f"{source}_oversize_dropped"] += 1
        return None

    clamped = [list(row[:max_grid_size]) for row in grid[:max_grid_size]]
    if stats is not None:
        stats[f"{source}_oversize_clamped"] += 1
    return clamped if is_valid_prediction(clamped) else None


def _sanitize_attempts_for_submission(
    attempts: list,
    *,
    policy: str,
    max_grid_size: int,
    stats: Counter | None = None,
    source: str = "attempt",
) -> list:
    sanitized = []
    for grid in attempts:
        clean = _sanitize_grid_for_submission(
            grid,
            policy=policy,
            max_grid_size=max_grid_size,
            stats=stats,
            source=source,
        )
        if clean is not None:
            sanitized.append(clean)
    return sanitized


def _print_grid_policy_summary(policy: str, max_grid_size: int, stats: Counter, *, prefix: str = "Submission") -> None:
    if not stats:
        return
    pieces = []
    for key in sorted(stats):
        if stats[key]:
            pieces.append(f"{key}={stats[key]}")
    if pieces:
        print(f"{prefix} grid-size policy: {policy} max={max_grid_size}; " + ", ".join(pieces))


def _prediction_grid_and_metadata(pred_item):
    if isinstance(pred_item, dict) and "final_decoded_grid" in pred_item:
        return pred_item["final_decoded_grid"], pred_item.get("candidate_metadata")
    return pred_item, None


def _grid_metadata_key(grid) -> str:
    return json.dumps(grid, sort_keys=True, separators=(",", ":"))


def _unique_grids_in_order(grids: list) -> list:
    return [grid for idx, grid in enumerate(grids) if grids.index(grid) == idx]


def _iter_candidate_pool_grids(metadata: dict | None):
    if not isinstance(metadata, dict):
        return
    for key in ("candidate_pool_grids", "topmax_candidate_grids", "diagnostic_candidate_grids"):
        raw_pool = metadata.get(key)
        if not isinstance(raw_pool, list):
            continue
        for idx, item in enumerate(raw_pool, start=1):
            grid = item.get("grid") if isinstance(item, dict) else item
            if is_valid_prediction(grid):
                yield deepcopy(grid), idx


def _record_sample_metadata(
    metadata_by_grid: dict,
    grid,
    metadata: dict | None,
    *,
    diagnostic_only: bool = False,
    candidate_pool_rank: int | None = None,
) -> None:
    if not isinstance(metadata, dict):
        return
    key = _grid_metadata_key(grid)
    entry = metadata_by_grid.setdefault(
        key,
        {
            "selection_scores": [],
            "selection_algorithms": [],
            "samples": [],
        },
    )
    if metadata.get("selection_score") is not None and not diagnostic_only:
        entry["selection_scores"].append(metadata.get("selection_score"))
    algorithm = metadata.get("selection_algorithm")
    if diagnostic_only:
        algorithm = f"{algorithm}:candidate_pool" if algorithm else "candidate_pool"
        entry["diagnostic_only"] = True
        if candidate_pool_rank is not None:
            ranks = entry.setdefault("candidate_pool_ranks", [])
            ranks.append(candidate_pool_rank)
    if algorithm is not None:
        entry["selection_algorithms"].append(algorithm)
    samples = metadata.get("samples")
    if isinstance(samples, list) and not diagnostic_only:
        entry["samples"].extend(samples)


def _collect_vote_grids(
    preds_for_task_key: list,
    *,
    oversize_grid_policy: str | None = None,
    max_submission_grid_size: int | None = None,
    policy_stats: Counter | None = None,
) -> tuple[list, list, dict]:
    """Return selected grids, diagnostic candidate-pool grids, and metadata by grid."""
    policy = _normalize_oversize_grid_policy(oversize_grid_policy)
    max_grid_size = _submission_max_grid_size(max_submission_grid_size)
    task_grids = []
    candidate_pool_grids = []
    metadata_by_grid = {}
    for pred_item in preds_for_task_key:
        grid, metadata = _prediction_grid_and_metadata(pred_item)

        # Use validation that excludes fallback patterns
        grid = _sanitize_grid_for_submission(
            grid,
            policy=policy,
            max_grid_size=max_grid_size,
            stats=policy_stats,
            source="selected",
        )
        if grid is not None:
            task_grids.append(grid)
            _record_sample_metadata(metadata_by_grid, grid, metadata)

        if isinstance(metadata, dict):
            for pool_grid, pool_rank in _iter_candidate_pool_grids(metadata):
                pool_grid = _sanitize_grid_for_submission(
                    pool_grid,
                    policy=policy,
                    max_grid_size=max_grid_size,
                    stats=policy_stats,
                    source="candidate_pool",
                )
                if pool_grid is None:
                    continue
                candidate_pool_grids.append(pool_grid)
                _record_sample_metadata(
                    metadata_by_grid,
                    pool_grid,
                    metadata,
                    diagnostic_only=True,
                    candidate_pool_rank=pool_rank,
                )
    return task_grids, candidate_pool_grids, metadata_by_grid


def extract_vote_metadata(
    predictions: dict[str, list],
    all_task_keys: list[str],
    *,
    oversize_grid_policy: str | None = None,
    max_submission_grid_size: int | None = None,
) -> dict:
    """Extract vote metadata from predictions without creating submission file.

    Args:
        predictions: Dictionary of task predictions
        all_task_keys: List of all task keys

    Returns:
        Dictionary containing vote metadata for true Top-Max scoring
    """
    vote_metadata = {}

    for task_key in all_task_keys:
        preds_for_task_key = predictions.get(task_key, [])

        task_grids, candidate_pool_grids, metadata_by_grid = _collect_vote_grids(
            preds_for_task_key,
            oversize_grid_policy=oversize_grid_policy,
            max_submission_grid_size=max_submission_grid_size,
        )
        task_grids_unique = _unique_grids_in_order(task_grids)
        topmax_grids_unique = _unique_grids_in_order(task_grids + candidate_pool_grids)

        # Collect vote metadata for true Top-Max scoring
        vote_counts = {}
        sample_metadata = {}
        for grid in topmax_grids_unique:
            vote_counts[str(grid)] = task_grids.count(grid)
            key = _grid_metadata_key(grid)
            if key in metadata_by_grid:
                sample_metadata[str(grid)] = metadata_by_grid[key]

        vote_metadata[task_key] = {
            "total_predictions": len(task_grids),
            "unique_predictions": len(task_grids_unique),
            "candidate_pool_predictions": len(candidate_pool_grids),
            "topmax_unique_predictions": len(topmax_grids_unique),
            "vote_counts": vote_counts,
            "all_unique_grids": topmax_grids_unique,
            "selected_unique_grids": task_grids_unique,
        }
        if sample_metadata:
            vote_metadata[task_key]["sample_metadata"] = sample_metadata

    return vote_metadata


def keysplit(key: str) -> tuple[str, int]:
    """Splits key like '0000000b_0' into ('0000000b', 0)."""
    parts = key.split("_")
    if len(parts) > 1 and parts[-1].isdigit():
        challenge_id_part = "_".join(parts[:-1])
        test_index_part = int(parts[-1])
        return challenge_id_part, test_index_part
    return key, 0


def _group_task_keys_by_challenge(all_task_keys: list[str]) -> dict[str, list[str]]:
    """Group task keys by challenge id, each list sorted by test index.

    Row order matches ``make_submission_with_vote_metadata`` so post-processors
    (consensus / refinement) can zip submission rows back to the correct keys
    even when test indices are non-contiguous (e.g. ``cid_1``, ``cid_2``).
    """
    challenge_id_to_task_keys: dict[str, list[str]] = {}
    for task_key in all_task_keys:
        challenge_id, _ = keysplit(task_key)
        challenge_id_to_task_keys.setdefault(challenge_id, []).append(task_key)
    for challenge_id, keys in challenge_id_to_task_keys.items():
        challenge_id_to_task_keys[challenge_id] = sorted(keys, key=lambda tk: keysplit(tk)[1])
    return challenge_id_to_task_keys


def make_submission(
    predictions: dict[str, list],
    all_task_keys: list[str],
    output_path: str,
    *,
    oversize_grid_policy: str | None = None,
    max_submission_grid_size: int | None = None,
) -> dict:
    """Creates and saves submission file in the specified JSON format."""
    submission_dict, _ = make_submission_with_vote_metadata(
        predictions,
        all_task_keys,
        output_path,
        oversize_grid_policy=oversize_grid_policy,
        max_submission_grid_size=max_submission_grid_size,
    )
    return submission_dict


def make_submission_with_vote_metadata(
    predictions: dict[str, list],
    all_task_keys: list[str],
    output_path: str,
    *,
    oversize_grid_policy: str | None = None,
    max_submission_grid_size: int | None = None,
) -> tuple[dict, dict]:
    """Creates and saves submission file in the specified JSON format.

    Returns:
        Tuple of (submission_dict, vote_metadata) where vote_metadata contains
        vote counts for all unique predictions per task for true Top-Max scoring.
    """

    policy = _normalize_oversize_grid_policy(oversize_grid_policy)
    max_grid_size = _submission_max_grid_size(max_submission_grid_size)
    policy_stats: Counter = Counter()

    challenge_id_to_task_keys = _group_task_keys_by_challenge(all_task_keys)
    sorted_challenge_ids = sorted(challenge_id_to_task_keys.keys())

    final_submission_dict = {}
    vote_metadata = {}

    for cid in sorted_challenge_ids:
        task_keys_for_cid = challenge_id_to_task_keys[cid]

        final_submission_dict[cid] = []

        for task_key in task_keys_for_cid:
            preds_for_task_key = predictions.get(task_key, [])

            task_grids, candidate_pool_grids, metadata_by_grid = _collect_vote_grids(
                preds_for_task_key,
                oversize_grid_policy=policy,
                max_submission_grid_size=max_grid_size,
                policy_stats=policy_stats,
            )

            # Simple deduplication and counting (like original solution)
            task_grids_unique = _unique_grids_in_order(task_grids)
            attempts = sorted(task_grids_unique, key=lambda x: -task_grids.count(x))[:2]
            topmax_grids_unique = _unique_grids_in_order(task_grids + candidate_pool_grids)

            # Collect vote metadata for true Top-Max scoring
            # Store all unique predictions with their vote counts
            vote_counts = {}
            sample_metadata = {}
            for grid in topmax_grids_unique:
                vote_counts[str(grid)] = task_grids.count(grid)
                key = _grid_metadata_key(grid)
                if key in metadata_by_grid:
                    sample_metadata[str(grid)] = metadata_by_grid[key]

            vote_metadata[task_key] = {
                "total_predictions": len(task_grids),
                "unique_predictions": len(task_grids_unique),
                "candidate_pool_predictions": len(candidate_pool_grids),
                "topmax_unique_predictions": len(topmax_grids_unique),
                "vote_counts": vote_counts,
                "all_unique_grids": topmax_grids_unique,
                "selected_unique_grids": task_grids_unique,
            }
            if sample_metadata:
                vote_metadata[task_key]["sample_metadata"] = sample_metadata

            # Ensure we have 2 attempts, pad with [[0]] if needed
            while len(attempts) < 2:
                attempts.append([[0]])

            # Select top 2 predictions for attempt_1 and attempt_2
            attempt1_grid = attempts[0]
            attempt2_grid = attempts[1]

            final_submission_dict[cid].append({"attempt_1": attempt1_grid, "attempt_2": attempt2_grid})

    _print_grid_policy_summary(policy, max_grid_size, policy_stats)

    # Save submission to file
    if output_path:
        print(f"Saving submission with {len(final_submission_dict)} challenge IDs to {output_path}...")
        try:
            with open(output_path, "w") as f:
                json.dump(final_submission_dict, f, indent=4)
            print("Submission saved successfully.")
        except OSError as e:
            print(f"Error saving submission file to {output_path}: {e}", file=sys.stderr)

    return final_submission_dict, vote_metadata


def make_submission_with_consensus(
    predictions: dict[str, list],
    all_task_keys: list[str],
    output_path: str | None,
    consensus_settings: dict | None = None,
    solutions_path: str | None = None,
    all_task_data: dict[str, dict] | None = None,
    *,
    oversize_grid_policy: str | None = None,
    max_submission_grid_size: int | None = None,
) -> tuple[dict, dict]:
    """Create a submission with consensus-synthesized attempt_2 where available."""

    policy = _normalize_oversize_grid_policy(oversize_grid_policy)
    max_grid_size = _submission_max_grid_size(max_submission_grid_size)
    policy_stats: Counter = Counter()
    submission, vote_metadata = make_submission_with_vote_metadata(
        predictions,
        all_task_keys,
        output_path=None,
        oversize_grid_policy=policy,
        max_submission_grid_size=max_grid_size,
    )
    baseline_submission = deepcopy(submission)
    consensus_settings = consensus_settings or {}
    verbose = bool(consensus_settings.get("verbose", True))
    try:
        task_log_limit = int(consensus_settings.get("log_task_limit", 40) or 40)
    except (TypeError, ValueError):
        task_log_limit = 40
    score_if_solutions = bool(consensus_settings.get("score_if_solutions_available", True))

    # Dynamically load task details if not provided to evaluate symbolic filters
    if all_task_data is None:
        try:
            from .data_loader import load_data
            from . import config
            all_task_data = load_data(config.DATA_PATH)
        except Exception as exc:
            print(f"[Consensus] Warning: Could not dynamically load task data for symbolic filtering: {exc}")

    stats = Counter()
    source_counts = Counter()
    task_actions: list[dict] = []
    challenge_id_to_task_keys = _group_task_keys_by_challenge(all_task_keys)

    for cid, tasks in submission.items():
        task_keys_for_cid = challenge_id_to_task_keys.get(cid, [])
        for idx, attempt_entry in enumerate(tasks):
            if idx < len(task_keys_for_cid):
                task_key = task_keys_for_cid[idx]
            else:
                # Should not happen when rows come from the same all_task_keys list.
                task_key = f"{cid}_{idx}"
                print(
                    f"[Consensus] Warning: submission row {cid}[{idx}] has no matching task key; "
                    f"falling back to {task_key!r}",
                    file=sys.stderr,
                )
            preds_for_task_key = predictions.get(task_key, [])
            if not preds_for_task_key:
                stats["no_predictions"] += 1
                continue

            # Evaluate zero-violation symbolic filters
            if all_task_data and task_key in all_task_data:
                task_dict = all_task_data[task_key]
                try:
                    from .symbolic_filters import passes_symbolic_filters
                    for pred_item in preds_for_task_key:
                        if isinstance(pred_item, dict) and "final_decoded_grid" in pred_item:
                            grid = pred_item["final_decoded_grid"]
                            meta = pred_item.setdefault("candidate_metadata", {})
                            if isinstance(meta, dict) and not meta.get("symbolic_rejected"):
                                # Mark as symbolic_rejected if violating hard-safe filters
                                if not passes_symbolic_filters(task_dict, grid):
                                    meta["symbolic_rejected"] = True
                except Exception as exc:
                    print(f"[Consensus] Error during symbolic filtering for task {task_key}: {exc}")

            attempts, info = synthesize_consensus_attempts(preds_for_task_key, consensus_settings)
            if not attempts:
                stats["no_valid_candidates"] += 1
                continue
            attempts = _sanitize_attempts_for_submission(
                attempts,
                policy=policy,
                max_grid_size=max_grid_size,
                stats=policy_stats,
                source="consensus",
            )
            if not attempts:
                stats["no_valid_candidates"] += 1
                continue
            stats["candidate_tasks"] += 1
            while len(attempts) < 2:
                attempts.append([[0]])
            before_attempt_1 = deepcopy(attempt_entry.get("attempt_1"))
            before_attempt_2 = deepcopy(attempt_entry.get("attempt_2"))
            attempt_entry["attempt_1"] = attempts[0]
            attempt_entry["attempt_2"] = attempts[1]
            update_vote_metadata_with_consensus(vote_metadata, task_key, attempts, info)
            slot2_source = str(info.get("slot2_source") or "unknown")
            source_counts[slot2_source] += 1
            changed_1 = before_attempt_1 != attempts[0]
            changed_2 = before_attempt_2 != attempts[1]
            if changed_1:
                stats["changed_attempt_1"] += 1
            if changed_2:
                stats["changed_attempt_2"] += 1
            if not changed_1 and not changed_2:
                stats["unchanged"] += 1
            task_actions.append(
                {
                    "task_key": task_key,
                    "predictions": len(preds_for_task_key),
                    "candidates": info.get("candidate_count", 0),
                    "qwen_candidates": info.get("qwen_candidate_count", 0),
                    "codet5_candidates": info.get("codet5_candidate_count", 0),
                    "giotto_candidates": info.get("giotto_candidate_count", 0),
                    "slot2_source": slot2_source,
                    "qwen_agreement": info.get("qwen_consensus_agreement"),
                    "codet5_agreement": info.get("codet5_consensus_agreement"),
                    "changed_attempt_1": changed_1,
                    "changed_attempt_2": changed_2,
                }
            )

    _print_grid_policy_summary(policy, max_grid_size, policy_stats, prefix="Consensus submission")

    if verbose:
        _print_consensus_summary(
            baseline_submission=baseline_submission,
            submission=submission,
            all_task_keys=all_task_keys,
            stats=stats,
            source_counts=source_counts,
            task_actions=task_actions,
            task_log_limit=task_log_limit,
            solutions_path=solutions_path if score_if_solutions else None,
        )

    if output_path:
        try:
            with open(output_path, "w") as f:
                json.dump(submission, f, indent=4)
            print(f"Submission with consensus synthesis saved to {output_path}")
        except OSError as e:
            print(f"Error saving submission file to {output_path}: {e}", file=sys.stderr)

    return submission, vote_metadata


def _load_consensus_solutions(solutions_path: str | None) -> dict | None:
    if not solutions_path or not os.path.exists(solutions_path):
        return None
    try:
        with open(solutions_path) as f:
            return json.load(f)
    except Exception as exc:
        print(f"[Consensus] Could not load solutions for before/after scoring: {exc}")
        return None


def _rowwise_pixel_accuracy(pred: list[list[int]], true: list[list[int]]) -> float:
    if not true or not isinstance(pred, list):
        return 0.0
    row_scores = []
    for row_idx, true_row in enumerate(true):
        pred_row = pred[row_idx] if row_idx < len(pred) and isinstance(pred[row_idx], list) else []
        if not true_row:
            row_scores.append(0.0)
            continue
        matches = sum(
            1
            for col_idx, true_cell in enumerate(true_row)
            if col_idx < len(pred_row) and pred_row[col_idx] == true_cell
        )
        row_scores.append(matches / len(true_row))
    return sum(row_scores) / len(row_scores) if row_scores else 0.0


def _attempt_quality(entry: dict, correct: list[list[int]]) -> dict[str, float | bool]:
    a1 = entry.get("attempt_1", []) if isinstance(entry, dict) else []
    a2 = entry.get("attempt_2", []) if isinstance(entry, dict) else []
    top1 = a1 == correct
    top2 = top1 or a2 == correct
    p1 = _rowwise_pixel_accuracy(a1, correct)
    p2 = max(p1, _rowwise_pixel_accuracy(a2, correct))
    return {"top1": top1, "top2": top2, "pixel1": p1, "pixel2": p2}


def _consensus_score_delta(
    baseline_submission: dict,
    submission: dict,
    all_task_keys: list[str],
    solutions: dict,
) -> tuple[dict[str, float], list[dict]]:
    available_submission_keys = {
        f"{cid}_{idx}"
        for cid, rows in submission.items()
        for idx, _ in enumerate(rows)
    }
    attempted_keys = [key for key in all_task_keys if key in available_submission_keys]
    rows = []
    totals = Counter()
    sums = Counter()
    for task_key in attempted_keys:
        cid, idx = keysplit(task_key)
        correct_outputs = solutions.get(cid)
        if not isinstance(correct_outputs, list) or idx >= len(correct_outputs):
            continue
        base_rows = baseline_submission.get(cid, [])
        final_rows = submission.get(cid, [])
        if idx >= len(base_rows) or idx >= len(final_rows):
            continue
        correct = correct_outputs[idx]
        before = _attempt_quality(base_rows[idx], correct)
        after = _attempt_quality(final_rows[idx], correct)
        totals["items"] += 1
        for key in ("top1", "top2"):
            sums[f"before_{key}"] += int(bool(before[key]))
            sums[f"after_{key}"] += int(bool(after[key]))
        for key in ("pixel1", "pixel2"):
            sums[f"before_{key}"] += float(before[key])
            sums[f"after_{key}"] += float(after[key])
        if before != after:
            rows.append(
                {
                    "task_key": task_key,
                    "before_top1": bool(before["top1"]),
                    "after_top1": bool(after["top1"]),
                    "before_top2": bool(before["top2"]),
                    "after_top2": bool(after["top2"]),
                    "before_pixel2": float(before["pixel2"]),
                    "after_pixel2": float(after["pixel2"]),
                }
            )
    denom = max(1, totals["items"])
    summary = {
        "items": float(totals["items"]),
        "before_top1": sums["before_top1"],
        "after_top1": sums["after_top1"],
        "before_top2": sums["before_top2"],
        "after_top2": sums["after_top2"],
        "before_pixel1": sums["before_pixel1"] / denom,
        "after_pixel1": sums["after_pixel1"] / denom,
        "before_pixel2": sums["before_pixel2"] / denom,
        "after_pixel2": sums["after_pixel2"] / denom,
    }
    return summary, rows


def _print_consensus_summary(
    *,
    baseline_submission: dict,
    submission: dict,
    all_task_keys: list[str],
    stats: Counter,
    source_counts: Counter,
    task_actions: list[dict],
    task_log_limit: int,
    solutions_path: str | None,
) -> None:
    print("\n--- Consensus Synthesis Actions ---")
    print(
        "[Consensus] "
        f"candidate_tasks={stats['candidate_tasks']} "
        f"no_predictions={stats['no_predictions']} "
        f"no_valid_candidates={stats['no_valid_candidates']} "
        f"changed_attempt_1={stats['changed_attempt_1']} "
        f"changed_attempt_2={stats['changed_attempt_2']} "
        f"unchanged={stats['unchanged']}"
    )
    if source_counts:
        formatted = ", ".join(f"{source}={count}" for source, count in sorted(source_counts.items()))
        print(f"[Consensus] slot2 source counts: {formatted}")
    if task_actions:
        limit = max(0, task_log_limit)
        print(f"[Consensus] task action sample ({min(limit, len(task_actions))}/{len(task_actions)}):")
        for action in task_actions[:limit]:
            q_agree = action.get("qwen_agreement")
            c_agree = action.get("codet5_agreement")
            q_text = "none" if q_agree is None else f"{float(q_agree):.3f}"
            c_text = "none" if c_agree is None else f"{float(c_agree):.3f}"
            print(
                "  - "
                f"{action['task_key']}: slot2={action['slot2_source']} "
                f"preds={action['predictions']} candidates={action['candidates']} "
                f"qwen={action['qwen_candidates']} codet5={action['codet5_candidates']} "
                f"giotto={action['giotto_candidates']} "
                f"q_agree={q_text} c_agree={c_text} "
                f"changed_a1={action['changed_attempt_1']} changed_a2={action['changed_attempt_2']}"
            )
        if len(task_actions) > limit:
            print(f"  ... {len(task_actions) - limit} additional consensus action(s) omitted")

    solutions = _load_consensus_solutions(solutions_path)
    if not solutions:
        print("[Consensus] before/after scoring skipped: no solutions file available.")
        return

    score_summary, changed_rows = _consensus_score_delta(
        baseline_submission,
        submission,
        [str(action["task_key"]) for action in task_actions] or all_task_keys,
        solutions,
    )
    item_count = int(score_summary["items"])
    print(
        "[Consensus] before/after on available solutions: "
        f"items={item_count} "
        f"top1={int(score_summary['before_top1'])}->{int(score_summary['after_top1'])} "
        f"(delta {int(score_summary['after_top1'] - score_summary['before_top1']):+d}), "
        f"top2={int(score_summary['before_top2'])}->{int(score_summary['after_top2'])} "
        f"(delta {int(score_summary['after_top2'] - score_summary['before_top2']):+d}), "
        f"pixel_top1={score_summary['before_pixel1']:.3f}->{score_summary['after_pixel1']:.3f}, "
        f"pixel_top2={score_summary['before_pixel2']:.3f}->{score_summary['after_pixel2']:.3f}"
    )
    if changed_rows:
        print(f"[Consensus] scoring-changed item sample ({min(task_log_limit, len(changed_rows))}/{len(changed_rows)}):")
        for row in changed_rows[: max(0, task_log_limit)]:
            print(
                "  - "
                f"{row['task_key']}: "
                f"top1={row['before_top1']}->{row['after_top1']} "
                f"top2={row['before_top2']}->{row['after_top2']} "
                f"pixel_top2={row['before_pixel2']:.3f}->{row['after_pixel2']:.3f}"
            )


def make_submission_with_refinement(
    predictions: dict[str, list],
    all_task_keys: list[str],
    output_path: str | None,
    refinement_settings: dict | None = None,
    *,
    oversize_grid_policy: str | None = None,
    max_submission_grid_size: int | None = None,
) -> tuple[dict, dict]:
    """Create a submission that includes a refinement-based second attempt.

    Attempt 1: existing grid-level majority voting (unchanged).
    Attempt 2: pixel-level refinement that selectively swaps risky pixels to the runner-up color.
    """

    refinement_settings = refinement_settings or {}
    policy = _normalize_oversize_grid_policy(oversize_grid_policy)
    max_grid_size = _submission_max_grid_size(max_submission_grid_size)
    policy_stats: Counter = Counter()
    strategy = refinement_settings.get("strategy", "heuristic")
    model_cfg = refinement_settings.get("model", {}) or {}
    model = None
    if strategy == "model" and model_cfg.get("enabled") and model_cfg.get("path"):
        if joblib is None:
            print("Model-based refinement requested but joblib is unavailable; falling back to heuristic.")
            strategy = "heuristic"
        else:
            try:
                model = joblib.load(model_cfg["path"])
            except Exception as exc:
                print(f"Model-based refinement requested but failed to load model at {model_cfg['path']}: {exc}")
                strategy = "heuristic"

    submission, vote_metadata = make_submission_with_vote_metadata(
        predictions,
        all_task_keys,
        output_path=None,
        oversize_grid_policy=policy,
        max_submission_grid_size=max_grid_size,
    )

    challenge_id_to_task_keys = _group_task_keys_by_challenge(all_task_keys)

    # Rebuild with refined attempt_2
    for cid, tasks in submission.items():
        task_keys_for_cid = challenge_id_to_task_keys.get(cid, [])
        for idx, attempt_entry in enumerate(tasks):
            if idx < len(task_keys_for_cid):
                task_key = task_keys_for_cid[idx]
            else:
                task_key = f"{cid}_{idx}"
                print(
                    f"[Refinement] Warning: submission row {cid}[{idx}] has no matching task key; "
                    f"falling back to {task_key!r}",
                    file=sys.stderr,
                )
            preds_for_task_key = predictions.get(task_key, [])
            task_grids = []
            for pred_item in preds_for_task_key:
                if isinstance(pred_item, dict) and "final_decoded_grid" in pred_item:
                    grid = pred_item["final_decoded_grid"]
                else:
                    grid = pred_item
                grid = _sanitize_grid_for_submission(
                    grid,
                    policy=policy,
                    max_grid_size=max_grid_size,
                    stats=policy_stats,
                    source="refinement",
                )
                if grid is not None:
                    task_grids.append(grid)

            counters = build_vote_counters(task_grids)

            if strategy == "heuristic":
                heur = refinement_settings.get("heuristic", {})
                base_grid, refined_grid, info = refine_with_runner_up(
                    counters,
                    max_swap_ratio=heur.get("max_swap_ratio", 0.03),
                    high_risk_margin=heur.get("high_risk_margin", 0.04),
                    high_risk_share=heur.get("high_risk_share", 0.42),
                    close_runner_margin=heur.get("close_runner_margin", 0.03),
                    close_runner_second_share=heur.get("close_runner_second_share", 0.40),
                )
            elif strategy == "model" and model is not None:
                base_grid, refined_grid, info = refine_with_model(
                    counters,
                    model=model,
                    threshold=model_cfg.get("threshold", 0.6),
                    max_swap_ratio=model_cfg.get("max_swap_ratio", 0.02),
                    min_second_share=model_cfg.get("min_second_share", 0.25),
                )
            else:
                base_grid, refined_grid, info = refine_with_runner_up(counters, max_swap_ratio=0.0)

            refined_grid = _sanitize_grid_for_submission(
                refined_grid,
                policy=policy,
                max_grid_size=max_grid_size,
                stats=policy_stats,
                source="refinement",
            )
            if refined_grid:
                attempt_entry["attempt_2"] = refined_grid
                # Attach a hint for downstream reporting
                meta = vote_metadata.get(task_key, {})
                meta["refinement_swaps"] = info.get("swaps", 0)
                vote_metadata[task_key] = meta

    _print_grid_policy_summary(policy, max_grid_size, policy_stats, prefix="Refinement submission")

    # Save submission to file if provided
    if output_path:
        try:
            with open(output_path, "w") as f:
                json.dump(submission, f, indent=4)
            print(f"Submission with refinement saved to {output_path}")
        except OSError as e:
            print(f"Error saving submission file to {output_path}: {e}", file=sys.stderr)

    return submission, vote_metadata
