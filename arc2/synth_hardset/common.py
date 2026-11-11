"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Shared grid helpers for the hard-set synthetic generators (arc2/synth_hardset): flood fills,
  the eight D4 views, the public-eval loader, and the small Family contract every generator module
  follows (generate / solve / dial check / the real puzzle it is gated on). Grids are lists of lists
  of ints 0-9 at the edges and numpy arrays inside. Used by families/*.py, gate.py, leakage.py,
  build.py and ruler.py.
SRP/DRY check: Pass - checked arc2/synth (LLM-written solvers, a different job), arc2/training/augment.py
  (augmentation only; reused by build.py, not copied) and arc2/local_eval.py (scoring of candidate
  modules, not grid utilities). Nothing here duplicates them.
"""
from __future__ import annotations

import json
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

# The public ARC-AGI-2 evaluation set (120 tasks). arc-explainer keeps the canonical copy; the
# leakage check and the gates read it from there unless ARC2_EVAL_DIR points elsewhere.
DEFAULT_EVAL_DIR = Path.home() / "GitHub" / "arc-explainer" / "data" / "evaluation2"

ORTHO = ((1, 0), (-1, 0), (0, 1), (0, -1))
KING = ORTHO + ((1, 1), (1, -1), (-1, 1), (-1, -1))

Grid = list[list[int]]
Task = dict[str, Any]


def eval_dir() -> Path:
    import os
    return Path(os.environ.get("ARC2_EVAL_DIR", DEFAULT_EVAL_DIR))


def load_eval_task(task_id: str) -> Task:
    path = eval_dir() / f"{task_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"public-eval task {task_id} not found at {path}")
    return json.loads(path.read_text())


def load_all_eval() -> dict[str, Task]:
    d = eval_dir()
    tasks = {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}
    if len(tasks) != 120:
        raise RuntimeError(f"expected the 120 public-eval tasks in {d}, found {len(tasks)}")
    return tasks


def arr(g: Grid) -> np.ndarray:
    return np.asarray(g, dtype=np.int64)


def to_list(a: np.ndarray) -> Grid:
    return [[int(v) for v in row] for row in a]


def d4_views(a: np.ndarray) -> list[np.ndarray]:
    """The eight symmetries in a fixed order: rotations of a, then rotations of a transposed."""
    out = []
    for t in (False, True):
        b = a.T if t else a
        for k in range(4):
            out.append(np.rot90(b, k).copy())
    return out


def components(mask: np.ndarray, nbrs=ORTHO) -> tuple[np.ndarray, list[list[tuple[int, int]]]]:
    """Label the True cells of mask into connected components. Returns (label grid, cell lists)."""
    H, W = mask.shape
    lab = -np.ones((H, W), dtype=np.int64)
    comps: list[list[tuple[int, int]]] = []
    for r in range(H):
        for c in range(W):
            if mask[r, c] and lab[r, c] < 0:
                k = len(comps)
                lab[r, c] = k
                q = deque([(r, c)])
                cells = [(r, c)]
                while q:
                    a, b = q.popleft()
                    for dr, dc in nbrs:
                        x, y = a + dr, b + dc
                        if 0 <= x < H and 0 <= y < W and mask[x, y] and lab[x, y] < 0:
                            lab[x, y] = k
                            q.append((x, y))
                            cells.append((x, y))
                comps.append(cells)
    return lab, comps


def most_common_colour(a: np.ndarray) -> int:
    return Counter(a.ravel().tolist()).most_common(1)[0][0]


def task_grids(task: Task):
    """Every grid in a task: (split, pair index, 'input'|'output', grid)."""
    for split in ("train", "test"):
        for i, pair in enumerate(task.get(split, [])):
            for side in ("input", "output"):
                if side in pair:
                    yield split, i, side, pair[side]


def valid_grid(g: Grid) -> bool:
    if not g or not isinstance(g, list) or not g[0]:
        return False
    w = len(g[0])
    if not (1 <= len(g) <= 30 and 1 <= w <= 30):
        return False
    return all(len(row) == w and all(isinstance(v, int) and 0 <= v <= 9 for v in row) for row in g)


@dataclass
class Family:
    """One generator family. Every module in families/ exposes exactly one of these as FAMILY.

    generate(rng, params) -> task with train and test pairs, outputs filled by solve().
    solve(task, input grid) -> output grid. Takes the whole task because some rules (torn picture)
      are only defined by what the train outputs share.
    dial_flip_differs(task, params) -> True when the task's trap dial is exercised: flipping it
      changes at least one train output AND the test output. A task where the trap is set but
      never shown teaches a coin flip, so build.py rejects those.
    real_id: the public-eval puzzle the family is modelled on; gate.py runs solve() on it.
    real_kwargs: the solver settings that reproduce the real puzzle (the gated reading).
    """
    name: str
    real_id: str
    version: str
    generate: Callable[[np.random.Generator, dict], Task]
    solve: Callable[[Task, Grid], Grid]
    dial_flip_differs: Callable[[Task, dict], bool]
    sample_params: Callable[[np.random.Generator], dict]
    notes: str = ""
    extra: dict = field(default_factory=dict)


def fill_outputs(task: Task, solve: Callable[[Task, Grid], Grid]) -> Task:
    for split in ("train", "test"):
        for pair in task[split]:
            pair["output"] = solve(task, pair["input"])
    return task


def verify_task(task: Task, solve: Callable[[Task, Grid], Grid]) -> list[str]:
    """Problems with a generated task; empty list means it passes the generator contract."""
    problems = []
    n_train, n_test = len(task.get("train", [])), len(task.get("test", []))
    if not 2 <= n_train <= 5:
        problems.append(f"train pairs {n_train} outside 2-5")
    if not 1 <= n_test <= 3:
        problems.append(f"test pairs {n_test} outside 1-3")
    for split, i, side, g in task_grids(task):
        if not valid_grid(g):
            problems.append(f"{split}[{i}].{side} is not a valid ARC grid")
    if problems:
        return problems
    for split in ("train", "test"):
        for i, pair in enumerate(task[split]):
            if solve(task, pair["input"]) != pair["output"]:
                problems.append(f"solver does not reproduce {split}[{i}]")
            if pair["input"] == pair["output"]:
                problems.append(f"{split}[{i}] output equals input")
    ins = [repr(p["input"]) for p in task["train"] + task["test"]]
    if len(set(ins)) != len(ins):
        problems.append("duplicate input grids")
    return problems
