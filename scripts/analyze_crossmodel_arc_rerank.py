#!/usr/bin/env python3
"""Evaluate cross-model reranking of a saved ARC candidate pool.

The script treats repeated runs of one checkpoint as variants of that checkpoint,
then gives every distinct checkpoint equal weight.  This prevents checkpoints
with extra A/B or retry runs from dominating the aggregate.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import pickle
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except ModuleNotFoundError:
    LogisticRegression = None
    GroupKFold = None
    StandardScaler = None
    make_pipeline = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.posthoc_codet5_likelihood_rerank import (
    Candidate,
    _candidate_pool,
    _candidate_static_features,
    _effective_votes,
    _load_json,
    _single_item_task,
    _solution_for_task_key,
    _split_task_key,
    _vote_key,
)
from src.modules.scoring import rowwise_pixel_accuracy


DEFAULT_CODET5_LOG = Path("run_logs/run_20260708_124608_7f1bd5c4.json")
DEFAULT_T5_ROOT = Path("/media/jcole75/8T/arc2026-runs")
DEFAULT_CHALLENGES = Path("data/arc-agi-2_evaluation_challenges.json")
DEFAULT_SOLUTIONS = Path("data/arc-agi-2_evaluation_solutions.json")
DEFAULT_OUTPUT = Path("reports/crossmodel_rerank_arc2holdout30_20260709")
T5_PATTERN = "t5gemma2_1b_longmix_chunk*/checkpoint_evals/eval_step_*/ttt_airv/logs/run_logs/run_*.json"
STEP_RE = re.compile(r"eval_step_(\d+)")

GridKey = tuple[tuple[int, ...], ...]


def _grid_key(grid: list[list[int]]) -> GridKey:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _grid_value(key: GridKey) -> list[list[int]]:
    return [list(row) for row in key]


def _vote_count(raw_counts: dict[str, Any], grid: list[list[int]]) -> int:
    value = raw_counts.get(str(grid), 0)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


@dataclass
class RunCandidate:
    votes: int
    vote_share: float
    rank: int
    reciprocal_rank: float


@dataclass
class AggregateCandidate:
    checkpoint_presence: float = 0.0
    variant_presence: float = 0.0
    vote_share: float = 0.0
    reciprocal_rank: float = 0.0
    top1_support: float = 0.0
    top2_support: float = 0.0
    top5_support: float = 0.0
    top10_support: float = 0.0
    recent_presence: float = 0.0
    recent_reciprocal_rank: float = 0.0
    legacy_presence: float = 0.0
    legacy_reciprocal_rank: float = 0.0
    phase_stability: float = 0.0
    max_vote_share: float = 0.0


@dataclass
class CandidateRecord:
    grid: list[list[int]]
    code_candidate: Candidate | None = None
    t5: AggregateCandidate = field(default_factory=AggregateCandidate)
    static: dict[str, float] = field(default_factory=dict)
    features: dict[str, float] = field(default_factory=dict)


def _discover_t5_logs(root: Path) -> list[Path]:
    return sorted(Path(path) for path in glob.glob(str(root / T5_PATTERN)))


def _step_for_path(path: Path) -> int | None:
    match = STEP_RE.search(str(path))
    return int(match.group(1)) if match else None


def _manifest(paths: list[Path]) -> list[tuple[str, int, int]]:
    return [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in paths]


def _run_candidates(metadata: dict[str, Any]) -> dict[GridKey, RunCandidate]:
    raw_grids = metadata.get("all_unique_grids") or []
    raw_counts = metadata.get("vote_counts") or {}
    rows: list[tuple[GridKey, int, int]] = []
    total_votes = 0
    for original_rank, grid in enumerate(raw_grids, start=1):
        if not isinstance(grid, list) or not grid:
            continue
        key = _grid_key(grid)
        votes = max(1, _vote_count(raw_counts, grid))
        total_votes += votes
        rows.append((key, votes, original_rank))
    ranked = sorted(rows, key=lambda row: (-row[1], row[2]))
    denominator = max(1, total_votes)
    return {
        key: RunCandidate(
            votes=votes,
            vote_share=votes / denominator,
            rank=rank,
            reciprocal_rank=1.0 / rank,
        )
        for rank, (key, votes, _original_rank) in enumerate(ranked, start=1)
    }


def _aggregate_t5_logs(
    paths: list[Path], expected_keys: set[str]
) -> tuple[dict[str, dict[GridKey, AggregateCandidate]], list[dict[str, Any]]]:
    by_step: dict[int, list[tuple[Path, dict[str, dict[GridKey, RunCandidate]]]]] = defaultdict(list)
    sources: list[dict[str, Any]] = []
    for path in paths:
        step = _step_for_path(path)
        if step is None:
            continue
        payload = _load_json(path)
        metadata = payload.get("scoring_results", {}).get("vote_metadata") or {}
        if set(metadata) != expected_keys:
            continue
        per_key = {task_key: _run_candidates(item) for task_key, item in metadata.items()}
        by_step[step].append((path, per_key))
        sources.append(
            {
                "path": str(path),
                "step": step,
                "run_id": payload.get("run_id"),
                "ttt_items": payload.get("config", {}).get("test_mode_ttt_items"),
                "inference_items": payload.get("config", {}).get("test_mode_inference_items"),
            }
        )

    steps = sorted(by_step)
    if not steps:
        raise RuntimeError(f"No comparable T5Gemma logs found under {paths[0].parents[6] if paths else 'input root'}")
    recent_steps = set(steps[-min(12, len(steps)):])
    legacy_steps = set(steps) - recent_steps
    phase_boundaries = np.array_split(np.asarray(steps, dtype=np.int64), min(3, len(steps)))
    phase_by_step = {
        int(step): phase_index
        for phase_index, phase_steps in enumerate(phase_boundaries)
        for step in phase_steps.tolist()
    }

    # First average variants within a checkpoint.
    per_step: dict[int, dict[str, dict[GridKey, dict[str, float]]]] = {}
    for step, variants in by_step.items():
        step_items: dict[str, dict[GridKey, dict[str, float]]] = {}
        variant_count = len(variants)
        for task_key in expected_keys:
            keys = set().union(*(set(per_key[task_key]) for _path, per_key in variants))
            item: dict[GridKey, dict[str, float]] = {}
            for key in keys:
                entries = [per_key[task_key].get(key) for _path, per_key in variants]
                present = [entry for entry in entries if entry is not None]
                item[key] = {
                    "presence": len(present) / variant_count,
                    "vote_share": sum(entry.vote_share for entry in present) / variant_count,
                    "rr": sum(entry.reciprocal_rank for entry in present) / variant_count,
                    "top1": sum(entry.rank <= 1 for entry in present) / variant_count,
                    "top2": sum(entry.rank <= 2 for entry in present) / variant_count,
                    "top5": sum(entry.rank <= 5 for entry in present) / variant_count,
                    "top10": sum(entry.rank <= 10 for entry in present) / variant_count,
                    "max_vote_share": max((entry.vote_share for entry in present), default=0.0),
                }
            step_items[task_key] = item
        per_step[step] = step_items

    checkpoint_count = len(steps)
    recent_count = len(recent_steps)
    aggregate: dict[str, dict[GridKey, AggregateCandidate]] = {}
    for task_key in expected_keys:
        all_keys = set().union(*(set(per_step[step][task_key]) for step in steps))
        item: dict[GridKey, AggregateCandidate] = {}
        for key in all_keys:
            phase_hits: set[int] = set()
            values: list[dict[str, float]] = []
            recent_values: list[dict[str, float]] = []
            legacy_values: list[dict[str, float]] = []
            for step in steps:
                value = per_step[step][task_key].get(key)
                if value is None:
                    continue
                values.append(value)
                if value["presence"] > 0:
                    phase_hits.add(phase_by_step[step])
                if step in recent_steps:
                    recent_values.append(value)
                else:
                    legacy_values.append(value)
            item[key] = AggregateCandidate(
                checkpoint_presence=len(values) / checkpoint_count,
                variant_presence=sum(value["presence"] for value in values) / checkpoint_count,
                vote_share=sum(value["vote_share"] for value in values) / checkpoint_count,
                reciprocal_rank=sum(value["rr"] for value in values) / checkpoint_count,
                top1_support=sum(value["top1"] for value in values) / checkpoint_count,
                top2_support=sum(value["top2"] for value in values) / checkpoint_count,
                top5_support=sum(value["top5"] for value in values) / checkpoint_count,
                top10_support=sum(value["top10"] for value in values) / checkpoint_count,
                recent_presence=len(recent_values) / max(1, recent_count),
                recent_reciprocal_rank=sum(value["rr"] for value in recent_values) / max(1, recent_count),
                legacy_presence=len(legacy_values) / max(1, len(legacy_steps)),
                legacy_reciprocal_rank=sum(value["rr"] for value in legacy_values) / max(1, len(legacy_steps)),
                phase_stability=len(phase_hits) / max(1, len(phase_boundaries)),
                max_vote_share=max((value["max_vote_share"] for value in values), default=0.0),
            )
        aggregate[task_key] = item
    return aggregate, sources


def _load_or_build_t5_aggregate(
    cache_path: Path,
    t5_paths: list[Path],
    expected_keys: set[str],
) -> tuple[dict[str, dict[GridKey, AggregateCandidate]], list[dict[str, Any]]]:
    meta = {"schema": 2, "sources": _manifest(t5_paths), "expected_keys": sorted(expected_keys)}
    if cache_path.is_file():
        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        if cached.get("meta") == meta:
            return cached["aggregate"], cached["sources"]
    aggregate, sources = _aggregate_t5_logs(t5_paths, expected_keys)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump({"meta": meta, "aggregate": aggregate, "sources": sources}, handle, pickle.HIGHEST_PROTOCOL)
    return aggregate, sources


def _build_records(
    code_metadata: dict[str, Any],
    t5_aggregate: dict[str, dict[GridKey, AggregateCandidate]],
    challenges: dict[str, Any],
) -> dict[str, list[CandidateRecord]]:
    result: dict[str, list[CandidateRecord]] = {}
    for task_key, metadata in code_metadata.items():
        task_id, item_index = _split_task_key(task_key)
        task = _single_item_task(challenges, task_id, item_index)
        code_candidates = _candidate_pool(task, metadata, "conservative")
        code_by_key = {_grid_key(candidate.grid): candidate for candidate in code_candidates}
        all_keys = set(code_by_key) | set(t5_aggregate.get(task_key, {}))
        records: list[CandidateRecord] = []
        code_sorted = sorted(code_candidates, key=_vote_key)
        code_rank = {id(candidate): rank for rank, candidate in enumerate(code_sorted, start=1)}
        total_code_votes = sum(_effective_votes(candidate) for candidate in code_candidates) or 1
        for key in all_keys:
            candidate = code_by_key.get(key)
            t5 = t5_aggregate.get(task_key, {}).get(key, AggregateCandidate())
            static = candidate.static_features if candidate is not None else _candidate_static_features(task, _grid_value(key))
            rank = code_rank.get(id(candidate), len(code_candidates) + 1) if candidate is not None else len(code_candidates) + 1
            votes = _effective_votes(candidate) if candidate is not None else 0
            features = {
                "code_present": float(candidate is not None),
                "code_log_votes": math.log1p(votes),
                "code_vote_share": votes / total_code_votes,
                "code_reciprocal_rank": (1.0 / rank) if candidate is not None else 0.0,
                "code_rank_pct": 1.0 - ((rank - 1) / max(1, len(code_candidates))),
                "code_symbolic_ok": float(candidate is not None and not candidate.rejected_by),
                "t5_checkpoint_presence": t5.checkpoint_presence,
                "t5_variant_presence": t5.variant_presence,
                "t5_vote_share": t5.vote_share,
                "t5_reciprocal_rank": t5.reciprocal_rank,
                "t5_top1_support": t5.top1_support,
                "t5_top2_support": t5.top2_support,
                "t5_top5_support": t5.top5_support,
                "t5_top10_support": t5.top10_support,
                "t5_recent_presence": t5.recent_presence,
                "t5_recent_reciprocal_rank": t5.recent_reciprocal_rank,
                "t5_legacy_presence": t5.legacy_presence,
                "t5_legacy_reciprocal_rank": t5.legacy_reciprocal_rank,
                "t5_phase_stability": t5.phase_stability,
                "t5_max_vote_share": t5.max_vote_share,
                "cross_model_present": float(candidate is not None and t5.checkpoint_presence > 0),
                **{f"static_{name}": float(value) for name, value in static.items()},
            }
            records.append(
                CandidateRecord(
                    grid=_grid_value(key),
                    code_candidate=candidate,
                    t5=t5,
                    static=static,
                    features=features,
                )
            )
        result[task_key] = records
    return result


def _score_record(record: CandidateRecord, method: str, weight: float = 1.0) -> float:
    f = record.features
    if method == "code_vote":
        return f["code_reciprocal_rank"]
    if method == "t5_rr":
        return f["t5_reciprocal_rank"]
    if method == "t5_presence":
        return f["t5_checkpoint_presence"] + 0.25 * f["t5_reciprocal_rank"]
    if method == "t5_top10":
        return f["t5_top10_support"] + 0.5 * f["t5_top2_support"] + 0.1 * f["t5_reciprocal_rank"]
    if method == "recent_t5":
        return f["t5_recent_presence"] + 0.25 * f["t5_recent_reciprocal_rank"]
    if method == "legacy_t5":
        return f["t5_legacy_presence"] + 0.25 * f["t5_legacy_reciprocal_rank"]
    if method == "cross_rr":
        return f["code_reciprocal_rank"] + weight * f["t5_reciprocal_rank"]
    if method == "cross_presence":
        return f["code_reciprocal_rank"] + weight * (
            f["t5_checkpoint_presence"] + 0.25 * f["t5_reciprocal_rank"]
        )
    raise ValueError(method)


def _rank_records(
    records: list[CandidateRecord],
    method: str,
    *,
    code_only: bool,
    weight: float = 1.0,
) -> list[CandidateRecord]:
    pool = [record for record in records if record.code_candidate is not None] if code_only else list(records)
    return sorted(
        pool,
        key=lambda record: (
            _score_record(record, method, weight),
            record.features["code_reciprocal_rank"],
            record.features["t5_reciprocal_rank"],
        ),
        reverse=True,
    )


def _attempts_for_method(
    records: dict[str, list[CandidateRecord]],
    method: str,
    *,
    code_only: bool,
    weight: float = 1.0,
    preserve_code_slot1: bool = False,
) -> dict[str, list[list[list[int]]]]:
    attempts: dict[str, list[list[list[int]]]] = {}
    for task_key, item_records in records.items():
        ranked = _rank_records(item_records, method, code_only=code_only, weight=weight)
        if preserve_code_slot1:
            baseline = _rank_records(item_records, "code_vote", code_only=True)
            first = baseline[0] if baseline else None
            ranked = [record for record in ranked if first is None or record.grid != first.grid]
            chosen = ([first.grid] if first is not None else []) + ([ranked[0].grid] if ranked else [])
        else:
            chosen = [record.grid for record in ranked[:2]]
        attempts[task_key] = chosen
    return attempts


def _attempts_for_ranker_pair(
    records: dict[str, list[CandidateRecord]],
    first_method: str,
    second_method: str,
    *,
    code_only: bool,
) -> dict[str, list[list[list[int]]]]:
    attempts: dict[str, list[list[list[int]]]] = {}
    for task_key, item_records in records.items():
        first_ranked = _rank_records(item_records, first_method, code_only=code_only)
        second_ranked = _rank_records(item_records, second_method, code_only=code_only)
        chosen: list[list[list[int]]] = []
        if first_ranked:
            chosen.append(first_ranked[0].grid)
        second = next(
            (record.grid for record in second_ranked if not chosen or record.grid != chosen[0]),
            None,
        )
        if second is not None:
            chosen.append(second)
        attempts[task_key] = chosen
    return attempts


def _evaluate_attempts(
    name: str,
    attempts: dict[str, list[list[list[int]]]],
    records: dict[str, list[CandidateRecord]],
    solutions: dict[str, Any],
    *,
    code_only: bool,
) -> dict[str, Any]:
    task_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    top1_keys: list[str] = []
    top2_keys: list[str] = []
    topmax_keys: list[str] = []
    for task_key, item_records in records.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        task_id, _item_index = _split_task_key(task_key)
        item_attempts = attempts.get(task_key, [])
        first = item_attempts[0] if item_attempts else []
        second = item_attempts[1] if len(item_attempts) > 1 else []
        top1 = float(first == correct)
        top2 = float(top1 > 0 or second == correct)
        eligible_records = (
            [record for record in item_records if record.code_candidate is not None]
            if code_only
            else item_records
        )
        topmax = float(any(record.grid == correct for record in eligible_records))
        pixel1 = rowwise_pixel_accuracy(first, correct)
        pixel2 = max(pixel1, rowwise_pixel_accuracy(second, correct))
        task_rows[task_id].append(
            {"top1": top1, "top2": top2, "topmax": topmax, "pixel1": pixel1, "pixel2": pixel2}
        )
        if top1:
            top1_keys.append(task_key)
        if top2:
            top2_keys.append(task_key)
        if topmax:
            topmax_keys.append(task_key)

    def official(metric: str) -> float:
        return sum(sum(row[metric] for row in rows) / len(rows) for rows in task_rows.values()) / max(1, len(task_rows))

    item_count = sum(len(rows) for rows in task_rows.values())
    return {
        "name": name,
        "challenges": len(task_rows),
        "items": item_count,
        "top1": official("top1"),
        "top2": official("top2"),
        "topmax": official("topmax"),
        "pixel1": official("pixel1"),
        "pixel2": official("pixel2"),
        "item_top1": len(top1_keys) / max(1, item_count),
        "item_top2": len(top2_keys) / max(1, item_count),
        "item_topmax": len(topmax_keys) / max(1, item_count),
        "top1_keys": top1_keys,
        "top2_keys": top2_keys,
        "topmax_keys": topmax_keys,
    }


def _oof_logistic_attempts(
    records: dict[str, list[CandidateRecord]],
    solutions: dict[str, Any],
    *,
    code_only: bool,
    folds: int,
) -> tuple[dict[str, list[list[list[int]]]], dict[str, Any]]:
    if LogisticRegression is None or GroupKFold is None or make_pipeline is None or StandardScaler is None:
        raise RuntimeError("scikit-learn is required for --run-supervised")

    feature_names = sorted(next(iter(next(iter(records.values())))).features)
    task_keys = sorted(records)
    challenge_groups = np.asarray([_split_task_key(key)[0] for key in task_keys])
    unique_groups = sorted(set(challenge_groups.tolist()))
    splitter = GroupKFold(n_splits=min(folds, len(unique_groups)))
    attempts: dict[str, list[list[list[int]]]] = {}
    fold_rows: list[dict[str, Any]] = []

    task_indices = np.arange(len(task_keys))
    for fold, (train_task_indices, test_task_indices) in enumerate(
        splitter.split(task_indices, groups=challenge_groups)
    ):
        train_x: list[list[float]] = []
        train_y: list[int] = []
        for task_index in train_task_indices:
            task_key = task_keys[int(task_index)]
            correct = _solution_for_task_key(solutions, task_key)
            candidates = [
                record for record in records[task_key]
                if not code_only or record.code_candidate is not None
            ]
            # Keep all strong candidates plus a deterministic spread of the tail.
            ordered = sorted(
                candidates,
                key=lambda record: (
                    max(record.features["code_reciprocal_rank"], record.features["t5_reciprocal_rank"]),
                    record.features["t5_checkpoint_presence"],
                ),
                reverse=True,
            )
            selected = ordered[:384]
            if len(ordered) > 384:
                stride = max(1, len(ordered) // 128)
                selected.extend(ordered[384::stride][:128])
            positive = next((record for record in candidates if record.grid == correct), None)
            if positive is not None and all(record.grid != positive.grid for record in selected):
                selected.append(positive)
            for record in selected:
                train_x.append([record.features[name] for name in feature_names])
                train_y.append(int(record.grid == correct))

        if not train_y or len(set(train_y)) < 2:
            raise RuntimeError(f"Fold {fold} has no positive training candidates")
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.25, class_weight="balanced", max_iter=2000),
        )
        model.fit(np.asarray(train_x, dtype=np.float32), np.asarray(train_y, dtype=np.int8))
        for task_index in test_task_indices:
            task_key = task_keys[int(task_index)]
            candidates = [
                record for record in records[task_key]
                if not code_only or record.code_candidate is not None
            ]
            x = np.asarray([[record.features[name] for name in feature_names] for record in candidates], dtype=np.float32)
            scores = model.predict_proba(x)[:, 1]
            ranked = [
                record for _score, record in sorted(
                    zip(scores.tolist(), candidates, strict=True),
                    key=lambda pair: (
                        pair[0],
                        pair[1].features["code_reciprocal_rank"],
                        pair[1].features["t5_reciprocal_rank"],
                    ),
                    reverse=True,
                )
            ]
            attempts[task_key] = [record.grid for record in ranked[:2]]
        fold_rows.append(
            {
                "fold": fold,
                "train_challenges": len(set(challenge_groups[train_task_indices].tolist())),
                "test_challenges": len(set(challenge_groups[test_task_indices].tolist())),
                "training_rows": len(train_y),
                "training_positives": int(sum(train_y)),
            }
        )
    return attempts, {"feature_names": feature_names, "folds": fold_rows}


def _diagnostics(
    records: dict[str, list[CandidateRecord]], solutions: dict[str, Any]
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    code_recoverable = 0
    t5_recoverable = 0
    union_recoverable = 0
    overlap_recoverable = 0
    for task_key, candidates in records.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        match = next((record for record in candidates if record.grid == correct), None)
        if match is None:
            continue
        code_hit = match.code_candidate is not None
        t5_hit = match.t5.checkpoint_presence > 0
        code_recoverable += int(code_hit)
        t5_recoverable += int(t5_hit)
        union_recoverable += 1
        overlap_recoverable += int(code_hit and t5_hit)
        rows.append(
            {
                "task_key": task_key,
                "code_present": code_hit,
                "code_votes": _effective_votes(match.code_candidate) if match.code_candidate is not None else 0,
                "code_reciprocal_rank": match.features["code_reciprocal_rank"],
                "t5_present": t5_hit,
                "t5_checkpoint_presence": match.t5.checkpoint_presence,
                "t5_reciprocal_rank": match.t5.reciprocal_rank,
                "t5_top10_support": match.t5.top10_support,
                "t5_recent_presence": match.t5.recent_presence,
                "t5_phase_stability": match.t5.phase_stability,
            }
        )
    return {
        "code_recoverable_items": code_recoverable,
        "t5_recoverable_items": t5_recoverable,
        "union_recoverable_items": union_recoverable,
        "overlap_recoverable_items": overlap_recoverable,
        "correct_candidate_features": rows,
    }


def _submission_from_attempts(
    attempts: dict[str, list[list[list[int]]]],
) -> dict[str, list[dict[str, list[list[int]]]]]:
    indexed: dict[str, dict[int, list[list[list[int]]]]] = defaultdict(dict)
    for task_key, grids in attempts.items():
        task_id, item_index = _split_task_key(task_key)
        indexed[task_id][item_index] = grids
    submission: dict[str, list[dict[str, list[list[int]]]]] = {}
    for task_id, by_index in indexed.items():
        items: list[dict[str, list[list[int]]]] = []
        for item_index in range(max(by_index) + 1):
            grids = by_index.get(item_index, [])
            first = grids[0] if grids else [[0]]
            second = grids[1] if len(grids) > 1 else first
            items.append({"attempt_1": first, "attempt_2": second})
        submission[task_id] = items
    return submission


def _write_summary(path: Path, payload: dict[str, Any]) -> None:
    rows = payload["results"]
    lines = [
        "# Cross-model ARC Candidate Rerank",
        "",
        f"Comparable T5Gemma runs: `{payload['source_stats']['runs']}` across "
        f"`{payload['source_stats']['checkpoints']}` checkpoint steps.",
        "",
        "| Method | Pool | Top1 | Top2 | Top-max | Pixel@2 | Item @2 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row.get('pool', '')} | {row['top1']:.6f} | {row['top2']:.6f} | "
            f"{row['topmax']:.6f} | {row['pixel2']:.6f} | {row['item_top2']:.4f} |"
        )
    diag = payload["diagnostics"]
    lines.extend(
        [
            "",
            "## Recall",
            "",
            f"CodeT5 recoverable items: `{diag['code_recoverable_items']}`; "
            f"T5Gemma recoverable items: `{diag['t5_recoverable_items']}`; "
            f"union recoverable items: `{diag['union_recoverable_items']}`; "
            f"exact overlap: `{diag['overlap_recoverable_items']}`.",
            "",
            "Repeated T5Gemma variants are averaged within checkpoint before checkpoints are averaged.",
            "Supervised rows, when present, are grouped out of fold by ARC challenge ID.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--codet5-run-log", type=Path, default=DEFAULT_CODET5_LOG)
    parser.add_argument("--t5-root", type=Path, default=DEFAULT_T5_ROOT)
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--task-keys-log",
        type=Path,
        help="Restrict a larger primary pool to task keys present in this run log.",
    )
    parser.add_argument(
        "--aggregate-cache",
        type=Path,
        help="Reuse a T5 checkpoint aggregate cache outside the output directory.",
    )
    parser.add_argument("--run-supervised", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    code_log = _load_json(args.codet5_run_log)
    code_metadata = code_log["scoring_results"]["vote_metadata"]
    if args.task_keys_log is not None:
        key_log = _load_json(args.task_keys_log)
        requested_keys = set(key_log["scoring_results"]["vote_metadata"])
        code_metadata = {key: value for key, value in code_metadata.items() if key in requested_keys}
        missing_keys = requested_keys - set(code_metadata)
        if missing_keys:
            raise SystemExit(
                f"Primary run log is missing {len(missing_keys)} requested task keys; "
                f"first missing key: {sorted(missing_keys)[0]}"
            )
    challenges = _load_json(args.challenges)
    solutions = _load_json(args.solutions)
    expected_keys = set(code_metadata)
    t5_paths = _discover_t5_logs(args.t5_root)
    if not t5_paths:
        raise SystemExit(f"No T5Gemma run logs found under {args.t5_root}")
    print(f"Discovered {len(t5_paths)} T5Gemma run logs; filtering for {len(expected_keys)} matching items.", flush=True)
    aggregate_cache = args.aggregate_cache or (args.output_dir / "t5_checkpoint_aggregate.pkl")
    aggregate, sources = _load_or_build_t5_aggregate(aggregate_cache, t5_paths, expected_keys)
    records = _build_records(code_metadata, aggregate, challenges)

    method_specs: list[tuple[str, str, bool, float, bool]] = [
        ("code_vote", "code", True, 1.0, False),
        ("t5_rr_code_pool", "code", True, 1.0, False),
        ("t5_presence_code_pool", "code", True, 1.0, False),
        ("code_slot1_t5_slot2_code_pool", "code", True, 1.0, True),
        ("recent_t5_code_pool", "code", True, 1.0, False),
        ("code_slot1_recent_t5_slot2_code_pool", "code", True, 1.0, True),
        ("legacy_t5_code_pool", "code", True, 1.0, False),
        ("code_slot1_legacy_t5_slot2_code_pool", "code", True, 1.0, True),
        ("t5_rr_union", "union", False, 1.0, False),
        ("t5_presence_union", "union", False, 1.0, False),
        ("t5_top10_union", "union", False, 1.0, False),
        ("recent_t5_union", "union", False, 1.0, False),
        ("code_slot1_t5_slot2_union", "union", False, 1.0, True),
        ("code_slot1_recent_t5_slot2_union", "union", False, 1.0, True),
        ("code_slot1_legacy_t5_slot2_union", "union", False, 1.0, True),
    ]
    method_lookup = {
        "code_vote": "code_vote",
        "t5_rr_code_pool": "t5_rr",
        "t5_presence_code_pool": "t5_presence",
        "code_slot1_t5_slot2_code_pool": "t5_presence",
        "recent_t5_code_pool": "recent_t5",
        "code_slot1_recent_t5_slot2_code_pool": "recent_t5",
        "legacy_t5_code_pool": "legacy_t5",
        "code_slot1_legacy_t5_slot2_code_pool": "legacy_t5",
        "t5_rr_union": "t5_rr",
        "t5_presence_union": "t5_presence",
        "t5_top10_union": "t5_top10",
        "recent_t5_union": "recent_t5",
        "code_slot1_t5_slot2_union": "t5_presence",
        "code_slot1_recent_t5_slot2_union": "recent_t5",
        "code_slot1_legacy_t5_slot2_union": "legacy_t5",
    }

    results: list[dict[str, Any]] = []
    fixed_attempts: dict[str, dict[str, list[list[list[int]]]]] = {}
    for name, pool, code_only, weight, preserve_slot1 in method_specs:
        attempts = _attempts_for_method(
            records,
            method_lookup[name],
            code_only=code_only,
            weight=weight,
            preserve_code_slot1=preserve_slot1,
        )
        row = _evaluate_attempts(name, attempts, records, solutions, code_only=code_only)
        row["pool"] = pool
        results.append(row)
        fixed_attempts[name] = attempts

    for code_only, pool in ((True, "code"), (False, "union")):
        for method in ("cross_rr", "cross_presence"):
            for weight in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
                name = f"{method}_w{weight:g}_{pool}"
                attempts = _attempts_for_method(
                    records, method, code_only=code_only, weight=weight
                )
                row = _evaluate_attempts(name, attempts, records, solutions, code_only=code_only)
                row["pool"] = pool
                results.append(row)

    pair_methods = ("code_vote", "t5_presence", "recent_t5", "legacy_t5", "t5_rr", "t5_top10")
    for code_only, pool in ((True, "code"), (False, "union")):
        for first_method in pair_methods:
            for second_method in pair_methods:
                if first_method == second_method:
                    continue
                name = f"pair_{first_method}__{second_method}_{pool}"
                attempts = _attempts_for_ranker_pair(
                    records, first_method, second_method, code_only=code_only
                )
                row = _evaluate_attempts(name, attempts, records, solutions, code_only=code_only)
                row["pool"] = pool
                results.append(row)

    supervised: dict[str, Any] = {}
    if args.run_supervised:
        for code_only, pool in ((True, "code"), (False, "union")):
            attempts, details = _oof_logistic_attempts(
                records, solutions, code_only=code_only, folds=args.folds
            )
            name = f"logistic_{args.folds}fold_oof_{pool}"
            row = _evaluate_attempts(name, attempts, records, solutions, code_only=code_only)
            row["pool"] = pool
            results.append(row)
            supervised[pool] = details

    steps = sorted({int(source["step"]) for source in sources})
    submission_dir = args.output_dir / "submissions"
    submission_dir.mkdir(parents=True, exist_ok=True)
    submission_paths: dict[str, str] = {}
    for name in (
        "code_vote",
        "code_slot1_recent_t5_slot2_code_pool",
        "code_slot1_recent_t5_slot2_union",
        "code_slot1_t5_slot2_code_pool",
        "code_slot1_t5_slot2_union",
    ):
        if name not in fixed_attempts:
            continue
        path = submission_dir / f"{name}.json"
        path.write_text(
            json.dumps(_submission_from_attempts(fixed_attempts[name]), separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        submission_paths[name] = str(path)

    payload = {
        "inputs": {
            "codet5_run_log": str(args.codet5_run_log),
            "t5_root": str(args.t5_root),
            "challenges": str(args.challenges),
            "solutions": str(args.solutions),
            "task_keys_log": str(args.task_keys_log) if args.task_keys_log else None,
            "aggregate_cache": str(aggregate_cache),
        },
        "source_stats": {
            "discovered_logs": len(t5_paths),
            "runs": len(sources),
            "checkpoints": len(steps),
            "min_step": min(steps),
            "max_step": max(steps),
            "sources": sources,
        },
        "diagnostics": _diagnostics(records, solutions),
        "results": sorted(results, key=lambda row: (row["top2"], row["top1"], row["pixel2"]), reverse=True),
        "supervised": supervised,
        "submissions": submission_paths,
        "notes": [
            "Repeated variants are averaged within checkpoint, then checkpoint aggregates receive equal weight.",
            "Fixed-policy sweep rows are exploratory on this labeled set; grouped OOF rows are the generalization check.",
            "Union-pool rows can add T5Gemma candidates and therefore are not pure reranking of the CodeT5 pool.",
        ],
    }
    output_json = args.output_dir / "crossmodel_rerank_analysis.json"
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_summary(args.output_dir / "summary.md", payload)
    print(f"Wrote {output_json}", flush=True)
    for row in payload["results"][:12]:
        print(
            f"{row['name']}: top1={row['top1']:.6f} top2={row['top2']:.6f} "
            f"topmax={row['topmax']:.6f} pixel2={row['pixel2']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
