#!/usr/bin/env python3
"""Numpy-only, nested task-group CV for a regularized logistic slot selector.

All outputs, generators and replay seeds for a task stay in one outer fold.
Inner folds choose regularization using top-two utility then log loss. Outer
labels are used only for reporting. Training never consumes task IDs as features.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from collect import protected
from score import SCHEMA, predict_features


RIDGES = (0.001, 0.01, 0.1)


def split_tasks(tasks, folds, seed):
    tasks = np.asarray(sorted(set(tasks)))
    if len(tasks) < folds:
        raise ValueError("not enough distinct tasks for CV")
    tasks = np.random.default_rng(seed).permutation(tasks)
    return {str(task): i % folds for i, task in enumerate(tasks)}


def choose_features(names, variant):
    if variant == "length":
        return [n for n in names if n.startswith("source_") or n.endswith("_log_tokens")
                or n in ("log_tokens", "tokens_present", "cap_hit", "finish_stop", "baseline_rank1")]
    if variant == "no_markers":
        return [n for n in names if not n.startswith("marker_")]
    if variant == "no_confidence":
        return [n for n in names if not n.startswith(("conf_", "kgmon_"))]
    if variant != "full":
        raise ValueError("unknown variant")
    return names


def flatten(pools, names):
    x, y, tasks, pool_rows, weights = [], [], [], [], []
    counts = Counter(p["task"] for p in pools)
    for p in pools:
        indices = []
        for features, label in zip(p["features"], p["labels"]):
            indices.append(len(x))
            x.append([features[n] for n in names])
            y.append(label)
            tasks.append(p["task"])
            # Each task gets equal total weight, each nonempty scenario equal weight.
            weights.append(1.0 / (counts[p["task"]] * len(p["labels"])))
        pool_rows.append(indices)
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(tasks), pool_rows, np.asarray(weights)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def fit(x, y, weights, names, ridge):
    if not len(y):
        raise ValueError("empty training fold")
    weights = weights / weights.sum()
    mean = weights @ x
    scale = np.sqrt(weights @ ((x - mean) ** 2))
    scale[scale < 1e-8] = 1.0
    z = np.column_stack([np.ones(len(y)), np.clip((x - mean) / scale, -8, 8)])
    beta = np.zeros(z.shape[1])
    prior = np.clip(weights @ y, 1e-5, 1 - 1e-5)
    beta[0] = np.log(prior / (1 - prior))
    penalty = np.full(len(beta), ridge)
    penalty[0] = 0.0

    def loss(b):
        v = z @ b
        return float(weights @ (np.logaddexp(0, v) - y * v) + .5 * ((penalty * b) @ b))

    for _ in range(60):
        pred = sigmoid(z @ beta)
        gradient = z.T @ (weights * (pred - y)) + penalty * beta
        hessian = z.T @ ((weights * pred * (1 - pred))[:, None] * z) + np.diag(penalty + 1e-10)
        step = np.linalg.solve(hessian, gradient)
        before = loss(beta)
        alpha = 1.0
        while alpha > 1e-6 and loss(beta - alpha * step) > before:
            alpha *= .5
        beta -= alpha * step
        if np.max(np.abs(alpha * step)) < 1e-7:
            break
    if not np.isfinite(beta).all():
        raise ValueError("nonfinite model")
    return {"schema": SCHEMA, "features": names, "mean": mean.tolist(), "scale": scale.tolist(),
            "weights": beta[1:].tolist(), "intercept": float(beta[0]), "ridge": ridge}


def predict(model, x):
    return sigmoid(np.clip((x - np.asarray(model["mean"])) / np.asarray(model["scale"]), -8, 8)
                   @ np.asarray(model["weights"]) + model["intercept"])


def utility(pools, pool_rows, scores, task_set):
    by_task = defaultdict(list)
    for p, rows in zip(pools, pool_rows):
        if p["task"] not in task_set:
            continue
        ranked = sorted(rows, key=lambda i: (-scores[i], i))[:2]
        labels = dict(zip(rows, p["labels"]))
        by_task[p["task"]].append(int(any(labels[i] for i in ranked)))
    return float(np.mean([np.mean(v) for v in by_task.values()]))


def tune(x, y, groups, weights, names, pools, pool_rows, training_tasks, inner_folds, seed):
    inner = split_tasks(training_tasks, inner_folds, seed)
    choices = []
    for ridge in RIDGES:
        predictions = np.full(len(y), np.nan)
        for fold in range(inner_folds):
            held = {t for t, f in inner.items() if f == fold}
            train_mask = np.asarray([t in training_tasks and t not in held for t in groups])
            test_mask = np.asarray([t in held for t in groups])
            model = fit(x[train_mask], y[train_mask], weights[train_mask], names, ridge)
            predictions[test_mask] = predict(model, x[test_mask])
        mask = np.asarray([t in training_tasks for t in groups])
        q = np.clip(predictions[mask], 1e-9, 1 - 1e-9)
        logloss = float(np.average(-(y[mask] * np.log(q) + (1 - y[mask]) * np.log1p(-q)), weights=weights[mask]))
        choices.append({"ridge": ridge, "inner_top2_task_macro": utility(pools, pool_rows, predictions, training_tasks), "inner_logloss": logloss})
    # Utility first; no outer validation labels influence this choice.
    best = min(choices, key=lambda c: (-c["inner_top2_task_macro"], c["inner_logloss"], -c["ridge"]))
    return best["ridge"], choices


def evaluate(pools, pool_rows, scores, keep=None):
    counts = Counter()
    task_values = defaultdict(list)
    switches, threshold = Counter(), Counter()
    y_all, q_all, per_pool = [], [], []
    for p, indices in zip(pools, pool_rows):
        if keep is not None and not keep(p):
            continue
        y = p["labels"]
        rank = sorted(range(len(indices)), key=lambda j: (-scores[indices[j]], j))
        b1, b2 = int(any(y[:1])), int(any(y[:2]))
        s1, s2 = int(any(y[j] for j in rank[:1])), int(any(y[j] for j in rank[:2]))
        oracle = int(any(y))
        counts.update({"outputs": 1, "candidates": len(y), "oracle": oracle, "baseline_top1": b1, "baseline_top2": b2,
                       "selector_top1": s1, "selector_top2": s2, "top1_slots": min(1, len(y)), "top2_slots": min(2, len(y)),
                       "top2_wins": int(s2 > b2), "top2_losses": int(s2 < b2), "more_than_two_candidates": int(len(y) > 2)})
        task_values[p["task"]].append((b2, s2))
        for j, idx in enumerate(indices):
            positive = scores[idx] >= .5
            threshold.update({"tp": int(positive and y[j]), "fp": int(positive and not y[j]), "fn": int(not positive and y[j]), "tn": int(not positive and not y[j])})
            y_all.append(y[j]); q_all.append(scores[idx])
        if rank and rank[0] != 0:
            switches.update({"changed_top1": 1, "new_top1_correct": y[rank[0]], "old_top1_correct": y[0]})
        per_pool.append({"task": p["task"], "test_index": p["test_index"], "scenario": p["scenario"], "baseline_top1": b1,
                         "selector_top1": s1, "baseline_top2": b2, "selector_top2": s2, "oracle": oracle,
                         "selected_baseline_ranks": [j + 1 for j in rank[:2]], "scores": [float(scores[i]) for i in indices]})
    result = dict(counts)
    result["tasks"] = len(task_values)
    for prefix in ("baseline", "selector"):
        for k in (1, 2):
            hit = counts[f"{prefix}_top{k}"]
            result[f"{prefix}_top{k}_precision"] = hit / max(counts[f"top{k}_slots"], 1)
            result[f"{prefix}_top{k}_recall"] = hit / max(counts["oracle"], 1)
            result[f"{prefix}_pass_at_{k}"] = hit / max(counts["outputs"], 1)
        result[f"{prefix}_pass_at_2_task_macro"] = float(np.mean([np.mean([r[0 if prefix == 'baseline' else 1] for r in rows]) for rows in task_values.values()])) if task_values else 0.0
    result["threshold_0.5"] = {**dict(threshold), "precision": threshold["tp"] / max(threshold["tp"] + threshold["fp"], 1),
                               "recall": threshold["tp"] / max(threshold["tp"] + threshold["fn"], 1)}
    result["top1_switches"] = dict(switches)
    if y_all:
        y_all, q_all = np.asarray(y_all), np.asarray(q_all)
        result["candidate_brier"] = float(np.mean((y_all - q_all) ** 2))
        order = np.argsort(q_all, kind="stable")
        ranks = np.zeros(len(q_all))
        for inds in np.split(order, np.flatnonzero(np.diff(q_all[order])) + 1):
            ranks[inds] = np.mean(np.arange(len(inds)) + np.searchsorted(q_all[order], q_all[inds[0]]) + 1)
        pos, neg = int(y_all.sum()), int(len(y_all) - y_all.sum())
        result["candidate_auc"] = float((ranks[y_all == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)) if pos and neg else None
    return result, per_pool


def bootstrap_delta(rows, seed, repetitions=10000):
    task_rows = defaultdict(list)
    for r in rows:
        task_rows[r["task"]].append(r["selector_top2"] - r["baseline_top2"])
    if not task_rows:
        return None
    values = list(task_rows.values())
    sums = np.asarray([sum(v) for v in values], float)
    counts = np.asarray([len(v) for v in values], float)
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(values), size=(repetitions, len(values)))
    deltas = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)
    return {"paired_task_bootstrap_repetitions": repetitions, "delta_percentage_points": 100 * float(sums.sum() / counts.sum()),
            "ci95_percentage_points": (100 * np.quantile(deltas, [.025, .975])).tolist(),
            "delta_solves_per_172": float(172 * sums.sum() / counts.sum()),
            "ci95_solves_per_172": (172 * np.quantile(deltas, [.025, .975])).tolist()}


def run_cv(dataset, variant, folds, inner_folds, seed):
    pools = dataset["pools"]
    names = choose_features(dataset["feature_names"], variant)
    x, y, groups, pool_rows, weights = flatten(pools, names)
    assignment = split_tasks([p["task"] for p in pools], folds, seed)
    all_tasks = set(assignment)
    scores = np.full(len(y), np.nan)
    receipts = []
    for fold in range(folds):
        held = {t for t, f in assignment.items() if f == fold}
        training = all_tasks - held
        assert not training & held
        ridge, inner = tune(x, y, groups, weights, names, pools, pool_rows, training, inner_folds, seed + 100 + fold)
        train_mask = np.asarray([t in training for t in groups])
        test_mask = np.asarray([t in held for t in groups])
        model = fit(x[train_mask], y[train_mask], weights[train_mask], names, ridge)
        scores[test_mask] = predict(model, x[test_mask])
        # Exported, stdlib inference is numerically identical to numpy inference.
        test_indices = np.flatnonzero(test_mask)[:16]
        check = predict_features(model, [dict(zip(names, x[i])) for i in test_indices])
        if not np.allclose(check, scores[test_indices], atol=1e-12, rtol=0):
            raise ValueError("Kaggle scorer parity failure")
        receipts.append({"fold": fold, "held_tasks": sorted(held), "training_tasks": len(training), "ridge": ridge, "inner": inner})
        print(f"CV {variant} seed={seed} fold={fold} ridge={ridge}", flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("missing OOF predictions")
    subsets = {"all": None, "eval120_second_guess": lambda p: p["family"] == "second_guess",
               "eval120_reference": lambda p: p["scenario"] == "reference_eval120_independent",
               "second_guess_mixed50": lambda p: p["family"] == "second_guess" and p["nvarc_available"],
               "second_guess_direct_only122": lambda p: p["family"] == "second_guess" and not p["nvarc_available"]}
    subsets.update({name: (lambda p, name=name: p["scenario"] == name) for name in sorted({p["scenario"] for p in pools})})
    metrics, oof = {}, None
    for name, keep in subsets.items():
        metrics[name], rows = evaluate(pools, pool_rows, scores, keep)
        metrics[name]["paired_delta"] = bootstrap_delta(rows, seed)
        if name == "all":
            oof = rows
    return {"variant": variant, "seed": seed, "features": names, "folds": receipts, "metrics": metrics}, oof


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[20261010, 20261011, 20261012])
    ap.add_argument("--variants", nargs="+", default=["full", "length", "no_markers", "no_confidence"])
    a = ap.parse_args()
    start = time.monotonic()
    path, out = protected(a.dataset), protected(a.out)
    dataset = json.loads(path.read_text())
    if dataset.get("schema") != "arc-slot-dataset-v1":
        ap.error("unsupported dataset schema")
    out.mkdir(parents=True, exist_ok=True)
    result = {"dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "numpy_version": np.__version__,
              "folds": a.folds, "inner_folds": a.inner_folds, "ridges": RIDGES, "runs": []}
    for variant in a.variants:
        for seed in (a.seeds if variant == "full" else a.seeds[:1]):
            r, rows = run_cv(dataset, variant, a.folds, a.inner_folds, seed)
            result["runs"].append(r)
            (out / f"oof_{variant}_{seed}.json").write_text(json.dumps(rows))
    names = choose_features(dataset["feature_names"], "full")
    x, y, groups, pool_rows, weights = flatten(dataset["pools"], names)
    ridge, choices = tune(x, y, groups, weights, names, dataset["pools"], pool_rows, set(groups), a.inner_folds, a.seeds[0] + 999)
    model = fit(x, y, weights, names, ridge)
    model["training_dataset_sha256"] = result["dataset_sha256"]
    model["deployment_status"] = "research; consult dated C2 report before notebook use"
    (out / "model.json").write_text(json.dumps(model, indent=2))
    result["final_model_ridge"] = ridge
    result["final_model_inner_choices"] = choices
    result["runtime_seconds"] = time.monotonic() - start
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({"out": str(out), "runtime_seconds": result["runtime_seconds"],
                      "primary": result["runs"][0]["metrics"]["eval120_second_guess"]}), flush=True)


if __name__ == "__main__":
    main()
