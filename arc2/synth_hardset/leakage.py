"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Eval-leakage check for generated tasks. The 120 public-eval tasks are our ruler (and Jack's
  holdout basis), so nothing trained on may match or nearly match any of their grids. Three tests,
  each counted separately so a family's rejection rate is visible in the manifest:
    exact_grid  - a generated grid equals an eval grid under some turn/flip and some colour
                  relabelling (canonical form: least D4 view after first-appearance colour relabel).
    near_grid   - same shape under some turn/flip as an eval grid, and the drawn cells (those not
                  in the commonest colour) overlap: intersection over union at least 0.9, with at
                  least 8 drawn cells. Comparing whole-grid agreement instead flagged any two
                  mostly-empty grids of one size (105 false hits on the ARC-AGI-2 training set).
    task_shape  - the task's multiset of (grid shape, sorted colour counts) equals an eval task's,
                  the plan's "same shape set, same colour multiset" near-copy test.
  Generated families draw from the same rules and sizes as their real puzzles, so a small draw can
  land on an eval grid in a rotation; that is why canonical forms are compared, not raw grids.
SRP/DRY check: Pass - D4 views from common; arc2/synth/lookalikes.py finds look-alike tasks for
  prompting, it does not test leakage, so nothing is duplicated.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

import numpy as np

from .common import Task, arr, d4_views, load_all_eval, task_grids

NEAR_IOU = 0.9
NEAR_MIN_DRAWN = 8


def _relabel(a: np.ndarray) -> np.ndarray:
    """Colours renamed 0,1,2,... in order of first appearance (row-major)."""
    mapping, out = {}, np.empty_like(a)
    for idx, v in enumerate(a.ravel().tolist()):
        if v not in mapping:
            mapping[v] = len(mapping)
        out.ravel()[idx] = mapping[v]
    return out


def canonical_hash(g) -> str:
    a = arr(g)
    keys = []
    for v in d4_views(a):
        r = _relabel(v)
        keys.append(bytes(r.shape) + r.astype(np.uint8).tobytes())
    return hashlib.sha1(min(keys)).hexdigest()


def _mask(a: np.ndarray) -> np.ndarray:
    return a != Counter(a.ravel().tolist()).most_common(1)[0][0]


def task_signature(task: Task) -> tuple:
    sig = []
    for _, _, _, g in task_grids(task):
        a = arr(g)
        h, w = a.shape
        sig.append(((min(h, w), max(h, w)), tuple(sorted(Counter(a.ravel().tolist()).values()))))
    return tuple(sorted(sig))


class EvalIndex:
    """Canonical hashes, background masks by shape, and task signatures of the 120 eval tasks."""

    def __init__(self, tasks: dict[str, Task] | None = None):
        tasks = tasks if tasks is not None else load_all_eval()
        self.exact: dict[str, str] = {}
        self.masks: dict[tuple[int, int], list[tuple[str, np.ndarray]]] = defaultdict(list)
        self.signatures: dict[tuple, str] = {}
        for tid, task in tasks.items():
            self.signatures[task_signature(task)] = tid
            for _, _, _, g in task_grids(task):
                self.exact.setdefault(canonical_hash(g), tid)
                a = arr(g)
                for v in d4_views(a):
                    m = _mask(v)
                    if m.sum() >= NEAR_MIN_DRAWN:
                        self.masks[v.shape].append((tid, m))
        self.n_tasks = len(tasks)

    def check(self, task: Task) -> list[tuple[str, str]]:
        """(reason, eval task id) for every hit; empty means clean."""
        hits = []
        sig = task_signature(task)
        if sig in self.signatures:
            hits.append(("task_shape", self.signatures[sig]))
        for _, _, _, g in task_grids(task):
            h = canonical_hash(g)
            if h in self.exact:
                hits.append(("exact_grid", self.exact[h]))
                continue
            a = arr(g)
            m = _mask(a)
            if m.sum() < NEAR_MIN_DRAWN:
                continue
            for tid, em in self.masks.get(a.shape, ()):
                if (m & em).sum() >= NEAR_IOU * (m | em).sum():
                    hits.append(("near_grid", tid))
                    break
        return hits


if __name__ == "__main__":
    # self-check: every eval task must be caught by the index built from all eval tasks
    idx = EvalIndex()
    tasks = load_all_eval()
    caught = sum(1 for t in tasks.values() if idx.check(t))
    print(f"eval index: {idx.n_tasks} tasks, {len(idx.exact)} distinct canonical grids; "
          f"self-check caught {caught}/{len(tasks)}")
