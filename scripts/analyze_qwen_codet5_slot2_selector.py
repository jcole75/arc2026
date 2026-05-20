#!/usr/bin/env python3
"""Evaluate CPU-only slot-2 selectors for Qwen + CodeT5 candidate pools."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_qwen_codet5_union import (  # noqa: E402
    DEFAULT_QWEN_ROOT,
    _build_union_pool,
    _load_codet5_pool,
    _load_qwen_union,
    _rank,
    _same_shape_pixel_similarity,
    _shape,
)
from scripts.posthoc_codet5_likelihood_rerank import _effective_votes, _solution_for_task_key  # noqa: E402
from src.modules.grid_utils import is_grid  # noqa: E402
from src.modules.scoring import rowwise_pixel_accuracy  # noqa: E402


DEFAULT_CODET5_CACHE = Path("reports/codet5_rerank_arc15_qwen50_emit128/candidate_table_cache.pkl")
DEFAULT_OUTPUT = Path("reports/qwen_codet5_slot2_selector_emit128_qwen50")


@dataclass(frozen=True)
class Slot2Ref:
    task_key: str
    cand_index: int


def _grid_key(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(cell) for cell in row) for row in grid)


def _load_pool(qwen_root: Path, codet5_cache: Path, symbolic_rules: str):
    qwen_pool, _challenges, qwen_solutions = _load_qwen_union(qwen_root, symbolic_rules)
    codet5_pool, codet5_solutions = _load_codet5_pool(codet5_cache)
    union_pool = _build_union_pool(qwen_pool, codet5_pool)
    return union_pool, qwen_solutions or codet5_solutions


def _slot2_candidates(candidates: list[Any], qwen_ranked: list[Any], codet5_ranked: list[Any]) -> list[Any]:
    slot1 = qwen_ranked[0] if qwen_ranked else None
    seen: set[tuple[tuple[int, ...], ...]] = set()
    selected: list[Any] = []
    for cand in (
        qwen_ranked[1:8]
        + codet5_ranked[:64]
        + [cand for cand in candidates if cand.features.get("both_present")]
    ):
        if slot1 is not None and _grid_key(cand.grid) == _grid_key(slot1.grid):
            continue
        key = _grid_key(cand.grid)
        if key in seen:
            continue
        seen.add(key)
        selected.append(cand)
    return selected


def _candidate_features(cand: Any, qwen_ranked: list[Any], codet5_ranked: list[Any], slot1: Any | None) -> dict[str, float]:
    qpos = {id(item): idx for idx, item in enumerate(qwen_ranked, start=1)}
    cpos = {id(item): idx for idx, item in enumerate(codet5_ranked, start=1)}
    features: dict[str, float] = {}
    for key, value in cand.features.items():
        if isinstance(value, (int, float)):
            features[key] = float(value)
    features.update(
        {
            "q_rank_pct": (qpos.get(id(cand), len(qwen_ranked) + 1) - 1) / max(1, len(qwen_ranked) - 1),
            "c_rank_pct": (cpos.get(id(cand), len(codet5_ranked) + 1) - 1) / max(1, len(codet5_ranked) - 1),
            "slot1_sim": _same_shape_pixel_similarity(slot1.grid, cand.grid) if slot1 is not None else 0.0,
            "same_shape_slot1": float(slot1 is not None and _shape(slot1.grid) == _shape(cand.grid)),
            "is_qwen2": float(len(qwen_ranked) > 1 and cand is qwen_ranked[1]),
            "is_qwen_top4": float(cand in qwen_ranked[:4]),
            "is_qwen_top8": float(cand in qwen_ranked[:8]),
            "is_codet5_top2": float(cand in codet5_ranked[:2]),
            "is_codet5_top4": float(cand in codet5_ranked[:4]),
            "is_codet5_top8": float(cand in codet5_ranked[:8]),
            "is_codet5_top16": float(cand in codet5_ranked[:16]),
            "is_codet5_top32": float(cand in codet5_ranked[:32]),
        }
    )
    if cand.qwen is not None:
        for key, value in cand.qwen.features.items():
            if isinstance(value, (int, float)):
                features[f"q_{key}"] = float(value)
        features["q_votes"] = float(cand.qwen.votes)
        features["q_kgmon"] = float(cand.qwen.kgmon)
    else:
        features["q_votes"] = 0.0
        features["q_kgmon"] = 0.0
    if cand.codet5 is not None:
        static = getattr(cand.codet5, "static_features", {}) or {}
        for key, value in static.items():
            if isinstance(value, (int, float)):
                features[f"c_static_{key}"] = float(value)
        features["c_votes"] = float(getattr(cand.codet5, "votes", 0) or 0)
        features["c_effective_votes"] = float(_effective_votes(cand.codet5))
        features["c_kgmon"] = float(getattr(cand.codet5, "kgmon", 0.0) or 0.0)
        features["c_full_probmul_3"] = float(getattr(cand.codet5, "full_probmul_3", 0.0) or 0.0)
        features["c_samples"] = float(len(getattr(cand.codet5, "samples", []) or []))
    else:
        features["c_votes"] = 0.0
        features["c_effective_votes"] = 0.0
        features["c_kgmon"] = 0.0
        features["c_full_probmul_3"] = 0.0
        features["c_samples"] = 0.0
    return features


def _build_rows(pool: dict[str, list[Any]], solutions: dict[str, Any]):
    refs: list[Slot2Ref] = []
    row_dicts: list[dict[str, float]] = []
    labels: list[int] = []
    pixel_labels: list[float] = []
    key_to_rows: dict[str, list[int]] = {}
    task_rank_info: list[dict[str, Any]] = []

    for task_key, candidates in sorted(pool.items(), key=lambda item: int(item[0].split("_")[1])):
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        qwen_ranked = _rank(candidates, "qwen_soft")
        codet5_ranked = _rank(candidates, "codet5_symbolic_vote")
        slot1 = qwen_ranked[0] if qwen_ranked else None
        selected = _slot2_candidates(candidates, qwen_ranked, codet5_ranked)
        key_rows: list[int] = []
        exact_slot2_rank = None
        codet5_exact_rank = None
        qwen_top2 = bool(slot1 and slot1.grid == correct) or bool(len(qwen_ranked) > 1 and qwen_ranked[1].grid == correct)

        for rank, cand in enumerate(codet5_ranked, start=1):
            if cand.grid == correct:
                codet5_exact_rank = rank
                break
        for cand_index, cand in enumerate(selected):
            row_idx = len(refs)
            refs.append(Slot2Ref(task_key, cand_index))
            row_dicts.append(_candidate_features(cand, qwen_ranked, codet5_ranked, slot1))
            label = int(cand.grid == correct)
            labels.append(label)
            pixel_labels.append(rowwise_pixel_accuracy(cand.grid, correct) if is_grid(cand.grid) else 0.0)
            key_rows.append(row_idx)
            if label and exact_slot2_rank is None:
                exact_slot2_rank = len(key_rows)
        key_to_rows[task_key] = key_rows
        task_rank_info.append(
            {
                "task_key": task_key,
                "qwen_top1": bool(slot1 and slot1.grid == correct),
                "qwen_top2": qwen_top2,
                "candidate_count": len(selected),
                "slot2_exact_rank_in_candidate_set": exact_slot2_rank,
                "codet5_symbolic_exact_rank": codet5_exact_rank,
            }
        )
    feature_names = sorted({key for row in row_dicts for key in row})
    x = np.asarray([[row.get(name, 0.0) for name in feature_names] for row in row_dicts], dtype=np.float32)
    y = np.asarray(labels, dtype=np.int8)
    y_pixel = np.asarray(pixel_labels, dtype=np.float32)
    groups = np.asarray([ref.task_key for ref in refs])
    return refs, row_dicts, x, y, y_pixel, groups, feature_names, key_to_rows, task_rank_info


def _slot1_by_task(pool: dict[str, list[Any]]) -> dict[str, Any | None]:
    return {task_key: (_rank(cands, "qwen_soft")[0] if _rank(cands, "qwen_soft") else None) for task_key, cands in pool.items()}


def _evaluate_slot2_scores(
    name: str,
    scores: np.ndarray,
    refs: list[Slot2Ref],
    pool: dict[str, list[Any]],
    solutions: dict[str, Any],
    key_to_rows: dict[str, list[int]],
) -> dict[str, Any]:
    slot1_by_task = _slot1_by_task(pool)
    top1 = top2 = oracle_top2 = items = 0
    pix1_total = pix2_total = 0.0
    solved: list[str] = []
    oracle_solved: list[str] = []
    selected: dict[str, dict[str, Any]] = {}
    ref_by_key = {(ref.task_key, ref.cand_index): idx for idx, ref in enumerate(refs)}

    for task_key, row_indices in key_to_rows.items():
        correct = _solution_for_task_key(solutions, task_key)
        if correct is None:
            continue
        slot1 = slot1_by_task.get(task_key)
        ranked = sorted(
            row_indices,
            key=lambda idx: (
                float(scores[idx]),
                refs[idx].cand_index * -1,
            ),
            reverse=True,
        )
        candidates = _slot2_candidates(pool[task_key], _rank(pool[task_key], "qwen_soft"), _rank(pool[task_key], "codet5_symbolic_vote"))
        slot2 = candidates[refs[ranked[0]].cand_index] if ranked else None
        is_top1 = bool(slot1 and slot1.grid == correct)
        is_top2 = is_top1 or bool(slot2 and slot2.grid == correct)
        oracle = is_top1 or any(candidates[refs[idx].cand_index].grid == correct for idx in row_indices)
        pix1 = rowwise_pixel_accuracy(slot1.grid, correct) if slot1 is not None and is_grid(slot1.grid) else 0.0
        pix2 = max(pix1, rowwise_pixel_accuracy(slot2.grid, correct) if slot2 is not None and is_grid(slot2.grid) else 0.0)
        top1 += int(is_top1)
        top2 += int(is_top2)
        oracle_top2 += int(oracle)
        pix1_total += pix1
        pix2_total += pix2
        items += 1
        if is_top2:
            solved.append(task_key)
        if oracle:
            oracle_solved.append(task_key)
        selected[task_key] = {
            "selected_score": float(scores[ranked[0]]) if ranked else None,
            "selected_is_correct": bool(slot2 and slot2.grid == correct),
            "selected_source": (
                "both"
                if slot2 is not None and slot2.qwen is not None and slot2.codet5 is not None
                else "qwen"
                if slot2 is not None and slot2.qwen is not None
                else "codet5"
                if slot2 is not None and slot2.codet5 is not None
                else "none"
            ),
        }
    return {
        "method": name,
        "items": items,
        "top1_count": top1,
        "top2_count": top2,
        "oracle_top2_count": oracle_top2,
        "pixel_top1": pix1_total / items if items else 0.0,
        "pixel_top2": pix2_total / items if items else 0.0,
        "top2_solved_keys": solved,
        "oracle_top2_solved_keys": oracle_solved,
        "selected": selected,
    }


def _score_from_weights(row_dicts: list[dict[str, float]], weights: dict[str, float]) -> np.ndarray:
    scores = np.zeros(len(row_dicts), dtype=np.float32)
    for feature, weight in weights.items():
        if not weight:
            continue
        scores += np.asarray([row.get(feature, 0.0) for row in row_dicts], dtype=np.float32) * float(weight)
    return scores


def _hand_specs() -> list[tuple[str, dict[str, float]]]:
    return [
        ("qwen2", {"is_qwen2": 1.0}),
        ("codet5_rank", {"codet5_rank_score": 1.0, "symbolic_rejected": -10.0}),
        ("hybrid_rank", {"qwen_rank_score": 1.0, "codet5_rank_score": 0.5, "both_present": 0.25, "soft_penalty": -0.1}),
        ("codet5_static_prior", {"codet5_rank_score": 0.7, "c_static_shape_prior": -1.0, "c_static_color_prior": -0.5, "soft_penalty": -0.2}),
        ("codet5_diverse", {"codet5_rank_score": 0.8, "slot1_sim": -0.5, "symbolic_rejected": -10.0}),
        ("qwen_codet5_agree", {"qwen_rank_score": 1.0, "codet5_rank_score": 0.5, "both_present": 1.0}),
    ]


def _model_specs() -> list[tuple[str, Any]]:
    return [
        ("logreg", make_pipeline(StandardScaler(), LogisticRegression(C=0.2, class_weight="balanced", max_iter=2000))),
        (
            "extratrees",
            ExtraTreesClassifier(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=123,
                n_jobs=-1,
            ),
        ),
        (
            "randomforest",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                random_state=456,
                n_jobs=-1,
            ),
        ),
        (
            "hgb",
            HistGradientBoostingClassifier(
                max_iter=120,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=0.1,
                random_state=789,
            ),
        ),
    ]


def _learned_scores(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> list[tuple[str, np.ndarray]]:
    out: list[tuple[str, np.ndarray]] = []
    unique_groups = sorted(set(groups), key=lambda key: int(str(key).split("_")[1]))
    for name, model in _model_specs():
        scores = np.zeros(len(y), dtype=np.float32)
        for holdout in unique_groups:
            train = groups != holdout
            test = groups == holdout
            if len(set(y[train].tolist())) < 2:
                continue
            model.fit(x[train], y[train])
            if hasattr(model, "predict_proba"):
                scores[test] = model.predict_proba(x[test])[:, 1]
            else:
                scores[test] = model.decision_function(x[test])
        out.append((f"loo_{name}", scores))
    return out


def _oracle_rank_rows(task_rank_info: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for info in task_rank_info:
        if info["qwen_top2"]:
            continue
        if info["slot2_exact_rank_in_candidate_set"] is None and info["codet5_symbolic_exact_rank"] is None:
            continue
        rows.append(info)
    return rows


def _write_report(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "slot2_selector_analysis.json").write_text(json.dumps(payload, indent=2))
    lines = [
        "# Qwen + CodeT5 Slot-2 Selector",
        "",
        "CPU-only selector over saved aligned Qwen50 and CodeT5 emit128 candidate pools.",
        "",
        "## Candidate Stats",
        "",
        f"- Tasks: {payload['candidate_stats']['tasks']}",
        f"- Slot-2 candidate rows: {payload['candidate_stats']['rows']}",
        f"- Positive slot-2 rows: {payload['candidate_stats']['positive_rows']}",
        f"- Features: {payload['candidate_stats']['features']}",
        "",
        "## Methods",
        "",
        "| Method | Top1 | Top2 | Oracle slot2 | Pixel top2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in payload["methods"]:
        lines.append(
            f"| {row['method']} | {row['top1_count']}/{row['items']} | "
            f"{row['top2_count']}/{row['items']} | {row['oracle_top2_count']}/{row['items']} | "
            f"{row['pixel_top2']:.4f} |"
        )
    lines.extend(["", "## Recoverable Qwen Misses", "", "| Task | Slot2 exact rank | CodeT5 symbolic exact rank |", "|---|---:|---:|"])
    for row in payload["recoverable_qwen_misses"]:
        lines.append(
            f"| {row['task_key']} | {row['slot2_exact_rank_in_candidate_set'] or '-'} | "
            f"{row['codet5_symbolic_exact_rank'] or '-'} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The current feature set does not cross-validatedly improve exact top2 over Qwen soft.",
            "- CodeT5 adds oracle slot-2 capacity, but the new exact candidate is too low-ranked for the tested gates and learners.",
            "- Future improvement likely needs better task-specific confidence/ranking features or additional generation that raises the new candidate naturally.",
            "",
        ]
    )
    (output_dir / "summary.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-root", type=Path, default=DEFAULT_QWEN_ROOT)
    parser.add_argument("--codet5-cache", type=Path, default=DEFAULT_CODET5_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--symbolic-rules", default="zero_violation")
    args = parser.parse_args()

    pool, solutions = _load_pool(args.qwen_root, args.codet5_cache, args.symbolic_rules)
    refs, row_dicts, x, y, _y_pixel, groups, feature_names, key_to_rows, task_rank_info = _build_rows(pool, solutions)

    methods: list[dict[str, Any]] = []
    for name, weights in _hand_specs():
        scores = _score_from_weights(row_dicts, weights)
        row = _evaluate_slot2_scores(name, scores, refs, pool, solutions, key_to_rows)
        row["weights"] = weights
        methods.append(row)
    for name, scores in _learned_scores(x, y, groups):
        methods.append(_evaluate_slot2_scores(name, scores, refs, pool, solutions, key_to_rows))
    methods.sort(key=lambda row: (row["top2_count"], row["top1_count"], row["pixel_top2"]), reverse=True)

    payload = {
        "inputs": {
            "qwen_root": str(args.qwen_root),
            "codet5_cache": str(args.codet5_cache),
            "symbolic_rules": args.symbolic_rules,
        },
        "candidate_stats": {
            "tasks": len(key_to_rows),
            "rows": len(refs),
            "positive_rows": int(y.sum()),
            "features": len(feature_names),
        },
        "feature_names": feature_names,
        "methods": [
            {key: value for key, value in row.items() if key != "selected"}
            for row in methods
        ],
        "recoverable_qwen_misses": _oracle_rank_rows(task_rank_info),
    }
    _write_report(args.output_dir, payload)
    for row in payload["methods"]:
        print(
            f"{row['method']}: top1={row['top1_count']}/{row['items']} "
            f"top2={row['top2_count']}/{row['items']} oracle={row['oracle_top2_count']}/{row['items']} "
            f"pix2={row['pixel_top2']:.4f}"
        )
    print(f"Wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
