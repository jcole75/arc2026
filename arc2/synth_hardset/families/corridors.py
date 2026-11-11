"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Family 5b, "marble corridors", modelled on public-eval 9bbf930d (solved once among logged
  attempts and by none of Jack Cole's runs; the note was tagged 'read'). Coloured bars stack top to
  bottom with an open corridor between every two; the left column holds a marble at every row. A
  corridor whose two bars share a colour releases its marble: it rolls right along the corridor.
  When something blocks it, it turns to the one open side and keeps rolling; it stops at the grid
  edge, when both sides or neither side are open, or when it is blocked while running up or down
  inside a corridor that was not released. Marbles do not meet: each path is traced on the input.
  Coded and gated 19-Oct-2026: reproduces all three train pairs and the test pair of 9bbf930d. The
  note's "where each marble finally stops is the fiddly part" is the last clause above.
  Trap dials: every task has a released marble that turns (so "roll to the end of the row" fails on
  a train pair and the test); when the test needs the stop-in-a-closed-corridor clause, a train
  pair shows it too.
SRP/DRY check: Pass - only grid helpers from ..common.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..common import Family, Grid, Task, arr, to_list

VERSION = "1.0.0"


# ---------------------------------------------------------------- solver

def roll(inp: Grid, mode: str = "real") -> Grid:
    """mode 'real' is the gated rule; 'straight' never turns; 'no_corridor_stop' drops the last clause."""
    g = arr(inp)
    H, W = g.shape
    gate = int(g[0, 0])
    path = Counter(g[:, 1].tolist()).most_common(1)[0][0]

    def bar(r):
        if not 0 <= r < H:
            return None
        c = Counter(v for v in g[r, 2:].tolist() if v not in (path, gate))
        return c.most_common(1)[0][0] if c else None

    corridor = [Counter(g[r, 2:].tolist()).most_common(1)[0][0] == path for r in range(H)]
    released = {r for r in range(H) if corridor[r] and g[r, 0] == gate
                and bar(r - 1) is not None and bar(r - 1) == bar(r + 1)}
    out = g.copy()
    for r in sorted(released):
        out[r, 0] = path
        pos, d = (r, 0), (0, 1)
        while True:
            x, y = pos[0] + d[0], pos[1] + d[1]
            if not (0 <= x < H and 0 <= y < W):
                break
            if g[x, y] == path:
                pos = (x, y)
                continue
            if mode == "straight":
                break
            if mode == "real" and corridor[pos[0]] and pos[0] not in released and d[1] == 0:
                break
            opts = [nd for nd in ((d[1], d[0]), (-d[1], -d[0]))
                    if 0 <= pos[0] + nd[0] < H and 0 <= pos[1] + nd[1] < W and g[pos[0] + nd[0], pos[1] + nd[1]] == path]
            if len(opts) != 1:
                break
            d = opts[0]
        out[pos] = gate
    return to_list(out)


def solve(task: Task, inp: Grid) -> Grid:
    return roll(inp, "real")


# ---------------------------------------------------------------- generator

def sample_params(rng: np.random.Generator) -> dict:
    return {
        "bars": int(rng.integers(5, 12)),
        "width": int(rng.integers(12, 25)),
        "walls": int(rng.integers(1, 4)),
        "same_p": float(rng.choice([0.3, 0.45])),
        "n_train": int(rng.integers(3, 5)),
        "n_test": 1,
    }


def _one(rng, params, gate, path, palette):
    nb, W = params["bars"], params["width"]
    H = 2 * nb - 1
    if H > 30:
        return None
    g = np.full((H, W), path, dtype=np.int64)
    g[:, 0] = gate
    colours = [int(rng.choice(palette))]
    for _ in range(nb - 1):
        colours.append(colours[-1] if rng.random() < params["same_p"] else int(rng.choice(palette)))
    for k, col in enumerate(colours):
        r = 2 * k
        end = int(rng.integers(W - 4, W))
        g[r, 2:end + 1] = col
    # vertical walls in the right-hand region make channels the marbles turn into
    for _ in range(params["walls"]):
        col = int(rng.choice(palette))
        c = int(rng.integers(W // 2, W))
        r0 = int(rng.integers(0, H - 2))
        r1 = int(rng.integers(r0 + 2, min(H, r0 + 9)))
        g[r0:r1, c] = col
    # bar rows must stay mostly bar and corridor rows mostly path, so the reading is unambiguous
    for r in range(H):
        major = Counter(g[r, 2:].tolist()).most_common(1)[0][0]
        if (r % 2 == 0) == (major == path):
            return None
    return to_list(g)


def _released_turns(inp: Grid) -> bool:
    return roll(inp, "real") != roll(inp, "straight")


def generate(rng: np.random.Generator, params: dict) -> Task:
    n_train, n_test = params["n_train"], params["n_test"]
    for _ in range(300):
        gate, path = (int(v) for v in rng.choice(10, size=2, replace=False))
        palette = [c for c in range(10) if c not in (gate, path)]
        palette = [int(c) for c in rng.choice(palette, size=int(rng.integers(3, 6)), replace=False)]
        ins = []
        for _ in range((n_train + n_test) * 30):
            g = _one(rng, params, gate, path, palette)
            if g is None or roll(g) == g:
                continue
            k = len(ins)
            if (k == 0 or k >= n_train) and not _released_turns(g):
                continue
            ins.append(g)
            if len(ins) == n_train + n_test:
                break
        if len(ins) < n_train + n_test:
            continue
        if len({repr(x) for x in ins}) != len(ins):
            continue
        task = {"train": [{"input": x, "output": roll(x)} for x in ins[:n_train]],
                "test": [{"input": x, "output": roll(x)} for x in ins[n_train:]]}
        if dial_flip_differs(task, params):
            return task
    raise RuntimeError(f"corridors: could not build a task for {params}")


def dial_flip_differs(task: Task, params: dict) -> bool:
    straight = any(roll(p["input"], "straight") != p["output"] for p in task["train"]) and \
        all(roll(p["input"], "straight") != p["output"] for p in task["test"])
    test_needs_stop = any(roll(p["input"], "no_corridor_stop") != p["output"] for p in task["test"])
    train_shows_stop = any(roll(p["input"], "no_corridor_stop") != p["output"] for p in task["train"])
    return straight and (train_shows_stop or not test_needs_stop)


FAMILY = Family(
    name="corridors",
    real_id="9bbf930d",
    version=VERSION,
    generate=generate,
    solve=solve,
    dial_flip_differs=dial_flip_differs,
    sample_params=sample_params,
    notes="same-colour bars release a marble; it turns to the one open side; stops when blocked running vertically in a closed corridor; gated on 9bbf930d",
)
