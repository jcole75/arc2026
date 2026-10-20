"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Family 5a, "spiral", modelled on public-eval da515329 (never solved by any logged attempt; the
  note was tagged 'read'). The input is a plus sign with arms of length k on an empty grid. Each arm
  becomes one of four interleaved square spirals, always turning clockwise and clipped by the grid
  edge. Coded and gated 19-Oct-2026: for k >= 2 the arm turns at its tip, and each later corner is
  a long run (2, 6, 10, 14, ... cells), a jog of k-2 cells to the outside, then k more cells in the
  run's direction; for k = 1 the arm goes one cell further, then runs of 4, 8, 12, ... with no jog.
  That drawing reproduces all three train pairs and the test pair of da515329 (k = 1, 3, 2 and 4).
  The note's "leaving a one-square gap" is right but misses the corner jog, which is where hand
  traces drift. Only k = 1..4 are generated, the sizes the real puzzle shows; larger k would be an
  extrapolation of the jog rule, which the real puzzle never confirms.
  The trap dial (novel_k): the test plus has an arm length no train pair shows, as in the real test.
SRP/DRY check: Pass - only grid helpers from ..common.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..common import Family, Grid, Task, arr, fill_outputs, to_list

VERSION = "1.0.0"
CW = {(-1, 0): (0, 1), (0, 1): (1, 0), (1, 0): (0, -1), (0, -1): (-1, 0)}
KS = (1, 2, 3, 4)


# ---------------------------------------------------------------- solver

def _arm_moves(k: int, d0: tuple[int, int], reach: int) -> list[tuple[int, int]]:
    """Unit steps of one spiral arm after its plus tip, long enough to leave any 30x30 grid."""
    moves: list[tuple[int, int]] = []
    d = d0
    if k == 1:
        moves.append(d)
        run = 4
        while len(moves) < reach:
            d = CW[d]
            moves += [d] * run
            run += 4
        return moves
    n = 0
    while len(moves) < reach:
        d = CW[d]
        moves += [d] * (2 + 4 * n)
        moves += [CW[d]] * (k - 2)  # the jog, to the outside of the turn
        moves += [d] * k
        n += 1
    return moves


def read_plus(g: np.ndarray) -> tuple[int, int, int, int, int]:
    """(background, colour, centre row, centre col, arm length) of the plus."""
    bg = Counter(g.ravel().tolist()).most_common(1)[0][0]
    cells = list(zip(*np.where(g != bg)))
    if not cells:
        raise ValueError("no plus sign")
    colour = int(g[cells[0]])
    cr = Counter(int(r) for r, _ in cells).most_common(1)[0][0]
    cc = Counter(int(c) for _, c in cells).most_common(1)[0][0]
    k = sum(1 for r, _ in cells if r == cr) // 2
    if g[cr, cc] != bg or k < 1 or len(cells) != 4 * k:
        raise ValueError("input is not a hollow-centred plus")
    return bg, colour, cr, cc, k


def draw(inp: Grid) -> Grid:
    g = arr(inp)
    H, W = g.shape
    bg, colour, cr, cc, k = read_plus(g)
    out = g.copy()
    reach = 8 * (H + W)
    for d0 in ((-1, 0), (0, 1), (1, 0), (0, -1)):
        r, c = cr + k * d0[0], cc + k * d0[1]
        for dr, dc in _arm_moves(k, d0, reach):
            r, c = r + dr, c + dc
            if 0 <= r < H and 0 <= c < W:
                out[r, c] = colour
    return to_list(out)


def solve(task: Task, inp: Grid) -> Grid:
    return draw(inp)


# ---------------------------------------------------------------- generator

def sample_params(rng: np.random.Generator) -> dict:
    return {
        "size_lo": int(rng.integers(10, 21)),
        "size_hi": 30,
        "square_p": 0.75,
        "novel_k": bool(rng.random() < 0.5),
        "bg_zero_p": 0.8,
        "n_train": int(rng.integers(3, 5)),
        "n_test": 1,
    }


def _plus_grid(rng, params, k, bg, colour) -> Grid:
    lo, hi = params["size_lo"], params["size_hi"]
    H = int(rng.integers(lo, hi + 1))
    W = H if rng.random() < params["square_p"] else int(rng.integers(lo, hi + 1))
    m = k + 1  # keep the whole plus and one cell of air inside the grid
    H, W = max(H, 2 * m + 1), max(W, 2 * m + 1)
    g = np.full((H, W), bg, dtype=np.int64)
    cr, cc = int(rng.integers(m, H - m)), int(rng.integers(m, W - m))
    for i in range(1, k + 1):
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            g[cr + i * dr, cc + i * dc] = colour
    return to_list(g)


def generate(rng: np.random.Generator, params: dict) -> Task:
    n_train, n_test = params["n_train"], params["n_test"]
    for _ in range(200):
        bg = 0 if rng.random() < params["bg_zero_p"] else int(rng.integers(1, 10))
        colour = int(rng.choice([c for c in range(10) if c != bg]))
        if params["novel_k"]:
            test_k = int(rng.choice(KS[1:]))  # an unseen k still needs the jog rule shown
            train_ks = [int(rng.choice([k for k in KS if k != test_k])) for _ in range(n_train)]
        else:
            train_ks = [int(rng.choice(KS)) for _ in range(n_train)]
            test_k = int(rng.choice(train_ks))
        # the jog (k-2 cells) has to be visible: at least two different k >= 2 among the train pairs
        if len({k for k in train_ks if k >= 2}) < 2:
            continue
        ins = [_plus_grid(rng, params, k, bg, colour) for k in train_ks + [test_k] * n_test]
        if len({repr(g) for g in ins}) != len(ins):
            continue
        task = {"train": [{"input": g} for g in ins[:n_train]], "test": [{"input": g} for g in ins[n_train:]]}
        return fill_outputs(task, solve)
    raise RuntimeError(f"spiral: could not build a task for {params}")


def dial_flip_differs(task: Task, params: dict) -> bool:
    train_ks = {read_plus(arr(p["input"]))[4] for p in task["train"]}
    test_ks = {read_plus(arr(p["input"]))[4] for p in task["test"]}
    if params.get("novel_k"):
        return not (test_ks & train_ks)
    return test_ks <= train_ks


FAMILY = Family(
    name="spiral",
    real_id="da515329",
    version=VERSION,
    generate=generate,
    solve=solve,
    dial_flip_differs=dial_flip_differs,
    sample_params=sample_params,
    notes="four clockwise arms with a k-2 corner jog; k in 1..4; gated on da515329; dial novel_k",
)
