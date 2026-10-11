#!/usr/bin/env python3
"""Independently audit saved task-CV counts and stdlib/NumPy model parity."""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from score import load_model, predict_features
from train import predict


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cv", required=True)
    a = ap.parse_args()
    dataset_path, root = Path(a.dataset), Path(a.cv)
    data = json.loads(dataset_path.read_text())
    metrics = json.loads((root / "metrics.json").read_text())
    assert hashlib.sha256(dataset_path.read_bytes()).hexdigest() == metrics["dataset_sha256"]
    pools = data["pools"]
    for run in metrics["runs"]:
        rows = json.loads((root / f"oof_{run['variant']}_{run['seed']}.json").read_text())
        assert len(rows) == len(pools)
        held = [t for f in run["folds"] for t in f["held_tasks"]]
        assert len(held) == len(set(held)) == len({p["task"] for p in pools})
        assert set(held) == {p["task"] for p in pools}
        counts = Counter()
        sg = Counter()
        for p, r in zip(pools, rows):
            assert (p["task"], p["test_index"], p["scenario"]) == (r["task"], r["test_index"], r["scenario"])
            q, y = r["scores"], p["labels"]
            assert len(q) == len(y) and all(0 <= x <= 1 for x in q)
            order = sorted(range(len(q)), key=lambda j: (-q[j], j))
            expected = {"outputs": 1, "candidates": len(y), "oracle": int(any(y)), "baseline_top1": int(any(y[:1])),
                        "baseline_top2": int(any(y[:2])), "selector_top1": int(any(y[j] for j in order[:1])),
                        "selector_top2": int(any(y[j] for j in order[:2]))}
            for k in ("oracle", "baseline_top1", "baseline_top2", "selector_top1", "selector_top2"):
                assert expected[k] == r[k]
            assert r["selected_baseline_ranks"] == [j + 1 for j in order[:2]]
            if len(y) <= 2:
                assert expected["baseline_top2"] == expected["selector_top2"]
            counts.update(expected)
            if p["family"] == "second_guess":
                sg.update(expected)
        for subset, counted in (("all", counts), ("eval120_second_guess", sg)):
            for k, value in counted.items():
                assert run["metrics"][subset][k] == value
    model = load_model(root / "model.json")
    features = [r for p in pools for r in p["features"]]
    x = np.asarray([[r[k] for k in model["features"]] for r in features])
    start = time.perf_counter()
    pure = np.asarray(predict_features(model, features))
    seconds = time.perf_counter() - start
    error = float(np.max(np.abs(pure - predict(model, x))))
    assert error < 1e-12
    print(json.dumps({"status": "passed", "cv_runs_audited": len(metrics["runs"]), "pools_audited_per_run": len(pools),
                      "distinct_tasks": len(set(held)), "scored_candidates": len(features), "max_export_probability_error": error,
                      "stdlib_scoring_seconds": seconds, "stdlib_microseconds_per_candidate": seconds / len(features) * 1e6,
                      "model_bytes": (root / "model.json").stat().st_size,
                      "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "model.json", root / "metrics.json")}}, indent=2))


if __name__ == "__main__":
    main()
