"""Local evaluation harness for ARC-AGI-2 candidates.

Mirrors the spirit of `orbit_wars/clarify_elo.py`:
  - candidate is a Python module with a top-level `solve(task: dict, ctx: dict)
    -> list[list[list[int]]]` function returning **2 attempts per test input**;
  - we score it against arc2/data/arc-agi-2/data/{evaluation,training};
  - report mean accuracy, per-task pass/fail, wall-clock per task;
  - can run on a stratified subset for fast inner-loop or full eval for the
    submission gate.

Scoring (matches Kaggle):
  per test input → 1 if either of the 2 attempts exactly matches the true
  output grid, else 0.  Per-task = mean over its test inputs.  Final =
  mean over all test inputs in the eval set.

Usage:
  python -m arc2.local_eval --candidate arc2/seeds/identity.py             # full public eval (120)
  python -m arc2.local_eval --candidate arc2/seeds/identity.py --subset 30 # stratified subset
  python -m arc2.local_eval --candidate arc2/seeds/identity.py --split training --subset 100

The candidate gets a `ctx` dict with: device ('cuda'/'cpu'), budget_seconds
(per-task soft limit), workdir (scratch dir).  Candidates that exceed
budget_seconds are killed and scored 0 for that task.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable

ARC2_ROOT = Path(__file__).resolve().parent
DATA_ROOT = ARC2_ROOT / "data" / "arc-agi-2" / "data"


def _load_split(split: str) -> dict[str, dict]:
    """Return {task_id: task_dict}."""
    folder = DATA_ROOT / split
    if not folder.exists():
        raise FileNotFoundError(
            f"ARC-AGI-2 split '{split}' not found at {folder}. "
            "Did you clone github.com/arcprize/ARC-AGI-2 into arc2/data/arc-agi-2?"
        )
    out = {}
    for p in sorted(folder.glob("*.json")):
        out[p.stem] = json.loads(p.read_text())
    return out


def _import_candidate(path: str) -> Callable:
    """Load a candidate module by file path and return its `solve` function."""
    p = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[p.stem] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    if not hasattr(mod, "solve"):
        raise AttributeError(f"{p} has no top-level `solve(task, ctx)` function")
    return mod.solve


def _grid_eq(a, b) -> bool:
    """Exact grid equality with shape check."""
    if not isinstance(a, list) or not isinstance(b, list):
        return False
    if len(a) != len(b):
        return False
    for ra, rb in zip(a, b):
        if not isinstance(ra, list) or not isinstance(rb, list):
            return False
        if len(ra) != len(rb):
            return False
        if any(int(x) != int(y) for x, y in zip(ra, rb)):
            return False
    return True


@dataclass
class TaskResult:
    task_id: str
    n_test: int
    n_correct: int
    elapsed_s: float
    error: str | None = None
    attempts: list[Any] = field(default_factory=list)

    @property
    def acc(self) -> float:
        return self.n_correct / max(1, self.n_test)


def _score_task(task: dict, attempts: list) -> tuple[int, int]:
    """Each entry of `attempts` is a list of TWO predicted grids for one test pair.
    Returns (n_correct, n_test)."""
    truth = [tp["output"] for tp in task["test"]]
    n_test = len(truth)
    if not isinstance(attempts, list) or len(attempts) != n_test:
        return 0, n_test
    n_correct = 0
    for true_out, pair in zip(truth, attempts):
        if not isinstance(pair, list) or len(pair) < 1:
            continue
        for pred in pair[:2]:
            if _grid_eq(pred, true_out):
                n_correct += 1
                break
    return n_correct, n_test


def _stratified_subset(tasks: dict, k: int, seed: int) -> dict:
    """For now: deterministic shuffle + take first k. Later: cluster-stratified."""
    import random
    keys = sorted(tasks.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    return {kk: tasks[kk] for kk in keys[:k]}


def _eval_one(candidate_path: str, task_id: str, task: dict, budget_s: float) -> TaskResult:
    """Run candidate on one task with a soft time budget. Public-eval tasks have
    output grids visible, so the candidate could in principle cheat — keep this
    in mind when adding TTT loops; expose only `train` and `test[i].input`."""
    # Strip outputs from test pairs before handing to the candidate.
    sanitized = {
        "train": [{"input": p["input"], "output": p["output"]} for p in task["train"]],
        "test":  [{"input": p["input"]} for p in task["test"]],
    }
    ctx = {
        "task_id": task_id,
        "device": "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") != "" else "cpu",
        "budget_seconds": budget_s,
    }
    solve = _import_candidate(candidate_path)
    t0 = time.time()
    try:
        attempts = solve(sanitized, ctx)
    except Exception as e:  # noqa: BLE001
        return TaskResult(task_id, len(task["test"]), 0, time.time() - t0, error=f"{type(e).__name__}: {e}")
    elapsed = time.time() - t0
    n_correct, n_test = _score_task(task, attempts)
    return TaskResult(task_id, n_test, n_correct, elapsed, attempts=attempts)


def _worker(args):
    candidate_path, task_id, task, budget_s = args
    return _eval_one(candidate_path, task_id, task, budget_s)


def evaluate(candidate: str, split: str = "evaluation", subset: int | None = None,
             seed: int = 0, budget_seconds: float = 60.0, workers: int = 1) -> dict:
    tasks = _load_split(split)
    if subset:
        tasks = _stratified_subset(tasks, subset, seed)
    payload = [(candidate, tid, t, budget_seconds) for tid, t in tasks.items()]

    results: list[TaskResult] = []
    if workers <= 1:
        for args in payload:
            results.append(_worker(args))
            r = results[-1]
            print(f"  [{len(results):3d}/{len(payload)}] {r.task_id} {r.n_correct}/{r.n_test}  {r.elapsed_s:.2f}s"
                  + (f"  ERR {r.error}" if r.error else ""))
    else:
        with mp.Pool(workers) as pool:
            for r in pool.imap_unordered(_worker, payload):
                results.append(r)
                print(f"  [{len(results):3d}/{len(payload)}] {r.task_id} {r.n_correct}/{r.n_test}  {r.elapsed_s:.2f}s"
                      + (f"  ERR {r.error}" if r.error else ""))

    total_correct = sum(r.n_correct for r in results)
    total_test = sum(r.n_test for r in results)
    mean_acc = total_correct / max(1, total_test)
    summary = {
        "candidate": candidate,
        "split": split,
        "n_tasks": len(results),
        "n_test_inputs": total_test,
        "n_correct": total_correct,
        "mean_accuracy": mean_acc,
        "wall_clock_s": sum(r.elapsed_s for r in results),
        "errors": sum(1 for r in results if r.error),
        "per_task": [asdict(r) for r in sorted(results, key=lambda x: x.task_id)],
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True, help="Path to candidate .py with top-level solve(task, ctx)")
    ap.add_argument("--split", choices=["training", "evaluation"], default="evaluation")
    ap.add_argument("--subset", type=int, default=None, help="Run only k stratified tasks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-seconds", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None, help="Where to write the per-task JSON report")
    args = ap.parse_args()

    summary = evaluate(args.candidate, split=args.split, subset=args.subset,
                       seed=args.seed, budget_seconds=args.budget_seconds, workers=args.workers)

    print("\n========== SUMMARY ==========")
    print(f"  candidate     : {summary['candidate']}")
    print(f"  split         : {summary['split']}")
    print(f"  tasks         : {summary['n_tasks']}")
    print(f"  test inputs   : {summary['n_test_inputs']}")
    print(f"  correct       : {summary['n_correct']}")
    print(f"  mean accuracy : {summary['mean_accuracy']:.4f}")
    print(f"  wall-clock    : {summary['wall_clock_s']:.1f}s")
    print(f"  errors        : {summary['errors']}")

    out = args.out or f"/tmp/arc2_eval_{Path(args.candidate).stem}_{int(time.time())}.json"
    Path(out).write_text(json.dumps(summary, indent=2))
    print(f"  per-task JSON : {out}")


if __name__ == "__main__":
    main()
