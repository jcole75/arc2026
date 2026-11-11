"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Family 7a, "repair the lines", modelled on public-eval 7b80bb43 (solved by at most two logged
  attempts and by none of Jack Cole's runs; the note was tagged 'read'). Long straight lines of one
  colour on a background; some lines have a three-cell gap. A gap is mended only when its broken-off
  piece, two cells on a slant, hangs from the cell at one end of the gap and leans toward the gap.
  Every loose slanted piece is swept away, mended or not. Gaps with no piece hanging from them stay
  open, and a piece hanging from an unbroken stretch of line is swept away without mending anything.
  Coded and gated 19-Oct-2026: reproduces both train pairs and the test pair of 7b80bb43. The real
  puzzle only shows three-cell gaps with two-cell pieces, so only that size is generated.
  Reading the pieces needs care: a short stub sticking out of a line is still part of a line when
  the same line carries on past a gap (the "stub" test), and is debris otherwise.
  The trap dial (decoys): open gaps with no piece, pieces hanging from unbroken line, and loose
  pieces far from any line, so that "fill every gap" and "fill near any debris" both fail. The
  generator keeps a task only when the naive "fill every three-cell gap" answer is wrong on at least
  one train pair and on the test.
SRP/DRY check: Pass - only grid helpers from ..common.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..common import Family, Grid, Task, arr, to_list

VERSION = "1.0.0"
GAP = 3


# ---------------------------------------------------------------- solver

def _run_len(g, r, c, col, dr, dc) -> int:
    H, W = g.shape
    n = 1
    for s in (1, -1):
        x, y = r + s * dr, c + s * dc
        while 0 <= x < H and 0 <= y < W and g[x, y] == col:
            n += 1
            x, y = x + s * dr, y + s * dc
    return n


def mend(inp: Grid) -> Grid:
    g = arr(inp)
    H, W = g.shape
    order = Counter(g.ravel().tolist()).most_common()
    if len(order) < 2:
        return to_list(g)
    bg, col = order[0][0], order[1][0]
    inside = lambda r, c: 0 <= r < H and 0 <= c < W

    def solid(r, c):
        return g[r, c] == col and (_run_len(g, r, c, col, 0, 1) >= 3 or _run_len(g, r, c, col, 1, 0) >= 3)

    def stub(r, c):
        # sticks out of a solid line, and past a gap the same line continues: part of a line
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if inside(r - dr, c - dc) and solid(r - dr, c - dc):
                x, y = r + dr, c + dc
                while inside(x, y) and g[x, y] == col:
                    x, y = x + dr, y + dc
                while inside(x, y) and g[x, y] == bg:
                    x, y = x + dr, y + dc
                if inside(x, y) and g[x, y] == col:
                    return True
        return False

    def loose(r, c):
        if g[r, c] != col or solid(r, c) or stub(r, c):
            return False
        # a two-cell run counts as line unless its partner is a solid line cell (a piece touching a line)
        if _run_len(g, r, c, col, 0, 1) >= 2 and not any(inside(r, c + d) and solid(r, c + d) for d in (-1, 1)):
            return False
        if _run_len(g, r, c, col, 1, 0) >= 2 and not any(inside(r + d, c) and solid(r + d, c) for d in (-1, 1)):
            return False
        return True

    seen, chains = set(), []
    for r in range(H):
        for c in range(W):
            if (r, c) in seen or not loose(r, c):
                continue
            stack, chain = [(r, c)], []
            seen.add((r, c))
            while stack:
                a, b = stack.pop()
                chain.append((a, b))
                for dr in (-1, 1):
                    for dc in (-1, 1):
                        x, y = a + dr, b + dc
                        if inside(x, y) and (x, y) not in seen and loose(x, y):
                            seen.add((x, y))
                            stack.append((x, y))
            if len(chain) >= 2:
                chains.append(chain)
    out = g.copy()
    for chain in chains:
        n = len(chain) + 1  # a piece of n-1 cells mends a gap of n
        for a, b in chain:
            for dr in (-1, 1):
                for dc in (-1, 1):
                    E = (a - dr, b - dc)
                    if not inside(*E) or g[E] != col or E in chain:
                        continue
                    if sorted(chain) != sorted((E[0] + i * dr, E[1] + i * dc) for i in range(1, len(chain) + 1)):
                        continue
                    for horiz, (sr, sc) in ((True, (0, dc)), (False, (dr, 0))):
                        if _run_len(g, E[0], E[1], col, *((0, 1) if horiz else (1, 0))) < 2:
                            continue
                        cells = [(E[0] + i * sr, E[1] + i * sc) for i in range(1, n + 1)]
                        far = (E[0] + (n + 1) * sr, E[1] + (n + 1) * sc)
                        if all(inside(x, y) and g[x, y] == bg for x, y in cells) and inside(*far) and g[far] == col:
                            for x, y in cells:
                                out[x, y] = col
    for chain in chains:
        for x, y in chain:
            out[x, y] = bg
    return to_list(out)


def solve(task: Task, inp: Grid) -> Grid:
    return mend(inp)


def naive(inp: Grid) -> Grid:
    """The tempting wrong rule: fill every three-cell gap in a line and sweep away loose pieces."""
    g = arr(mend(inp))
    H, W = g.shape
    order = Counter(g.ravel().tolist()).most_common()
    bg, col = order[0][0], order[1][0]
    out = g.copy()
    for r in range(H):
        for c in range(W):
            for dr, dc in ((0, 1), (1, 0)):
                if g[r, c] != col or not (0 <= r - dr and 0 <= c - dc and g[r - dr, c - dc] == col):
                    continue
                cells = [(r + i * dr, c + i * dc) for i in range(1, GAP + 1)]
                far = (r + (GAP + 1) * dr, c + (GAP + 1) * dc)
                if far[0] < H and far[1] < W and all(g[x, y] == bg for x, y in cells) and g[far] == col:
                    for x, y in cells:
                        out[x, y] = col
    return to_list(out)


# ---------------------------------------------------------------- generator

def sample_params(rng: np.random.Generator) -> dict:
    return {
        "height": int(rng.integers(14, 31)),
        "width": int(rng.integers(14, 31)),
        "lines": int(rng.integers(3, 7)),
        "mends": int(rng.integers(1, 3)),
        "decoys": int(rng.integers(1, 4)),
        "n_train": int(rng.integers(2, 4)),
        "n_test": 1,
    }


def _layout(rng, params, bg, col):
    """Lines (row or column, start, end), at least three apart from parallel lines."""
    H, W = params["height"], params["width"]
    g = np.full((H, W), bg, dtype=np.int64)
    rows, cols, lines = [], [], []
    for _ in range(params["lines"] * 6):
        if len(lines) >= params["lines"]:
            break
        horiz = rng.random() < 0.5
        n, m = (H, W) if horiz else (W, H)
        k = int(rng.integers(1, n - 1))
        used = rows if horiz else cols
        if any(abs(k - u) < 4 for u in used):
            continue
        a = 0 if rng.random() < 0.6 else int(rng.integers(0, m // 3))
        b = m - 1 if rng.random() < 0.6 else int(rng.integers(2 * m // 3, m))
        used.append(k)
        lines.append((horiz, k, a, b))
        if horiz:
            g[k, a:b + 1] = col
        else:
            g[a:b + 1, k] = col
    return g, lines


def _free(g, cells, bg, col, allow=()):
    """Cells are background and touch no line cell except those listed in allow."""
    H, W = g.shape
    for r, c in cells:
        if not (0 <= r < H and 0 <= c < W) or g[r, c] != bg:
            return False
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                x, y = r + dr, c + dc
                if (x, y) in cells or (x, y) in allow:
                    continue
                if 0 <= x < H and 0 <= y < W and g[x, y] == col:
                    return False
    return True


def _gap_spots(g, lines, col):
    """Places on a line for a three-cell gap: three cells of a straight stretch with at least three
    line cells on each side, and no crossing line within two cells."""
    H, W = g.shape
    spots = []
    for horiz, k, a, b in lines:
        for s in range(a + 3, b - 2 - GAP + 1):
            cells = [(k, s + i) if horiz else (s + i, k) for i in range(GAP)]
            ok = True
            for r, c in cells:
                for d in (-2, -1, 0, 1, 2):
                    x, y = (r + d, c) if horiz else (r, c + d)
                    if d and 0 <= x < H and 0 <= y < W and g[x, y] == col:
                        ok = False
            if ok:
                spots.append((horiz, cells))
    return spots


def _one_input(rng, params, bg, col):
    g, lines = _layout(rng, params, bg, col)
    want = g.copy()  # the answer: every line whole, except gaps left open on purpose
    spots = _gap_spots(g, lines, col)
    rng.shuffle(spots)
    taken: set = set()
    mends = decoys = 0
    kinds = ["mend"] * params["mends"] + list(rng.choice(["open", "hang", "float"], size=params["decoys"]))
    for kind in kinds:
        if kind == "float":
            r, c = int(rng.integers(0, g.shape[0])), int(rng.integers(0, g.shape[1]))
            dr, dc = (1 if rng.random() < 0.5 else -1), (1 if rng.random() < 0.5 else -1)
            ln = int(rng.integers(2, 4))
            cells = [(r + i * dr, c + i * dc) for i in range(ln)]
            if _free(g, cells, bg, col):
                for x, y in cells:
                    g[x, y] = col
                decoys += 1
            continue
        while spots:
            horiz, gap = spots.pop()
            if any(abs(gr - tr) + abs(gc - tc) < 6 for gr, gc in gap for tr, tc in taken):
                continue
            break
        else:
            return None
        if kind == "hang":
            # a piece hanging from an unbroken stretch: swept away, nothing mended
            E = gap[1]
        else:
            for x, y in gap:
                g[x, y] = bg
            if kind == "mend":
                for x, y in gap:
                    want[x, y] = col
            else:
                for x, y in gap:
                    want[x, y] = bg
            if kind == "open":
                taken.update(gap)
                decoys += 1
                continue
            # hang the piece from the line cell at one end of the gap, leaning toward the gap
            end = 0 if rng.random() < 0.5 else 1
            E = ((gap[0][0], gap[0][1] - 1) if horiz else (gap[0][0] - 1, gap[0][1])) if end == 0 else \
                ((gap[-1][0], gap[-1][1] + 1) if horiz else (gap[-1][0] + 1, gap[-1][1]))
        side = 1 if rng.random() < 0.5 else -1
        if kind == "hang":
            toward = 1 if rng.random() < 0.5 else -1
        else:
            toward = 1 if end == 0 else -1
        dr, dc = (side, toward) if horiz else (toward, side)
        piece = [(E[0] + i * dr, E[1] + i * dc) for i in (1, 2)]
        if not _free(g, piece, bg, col, allow={E} | ({(E[0] + dr, E[1]), (E[0], E[1] + dc)})):
            if kind == "mend":
                return None
            continue
        for x, y in piece:
            g[x, y] = col
        taken.update(gap)
        if kind == "mend":
            mends += 1
        else:
            decoys += 1
    if mends < 1:
        return None
    if mend(to_list(g)) != to_list(want):
        return None  # the solver must read exactly what was drawn
    return to_list(g)


def generate(rng: np.random.Generator, params: dict) -> Task:
    n_train, n_test = params["n_train"], params["n_test"]
    for _ in range(300):
        bg, col = (int(v) for v in rng.choice(10, size=2, replace=False))
        ins = []
        for _ in range((n_train + n_test) * 20):
            p = _one_input(rng, params, bg, col)
            if p is not None:
                ins.append(p)
            if len(ins) == n_train + n_test:
                break
        if len(ins) < n_train + n_test:
            continue
        task = {"train": [{"input": p, "output": mend(p)} for p in ins[:n_train]],
                "test": [{"input": p, "output": mend(p)} for p in ins[n_train:]]}
        if dial_flip_differs(task, params):
            return task
    raise RuntimeError(f"repair_lines: could not build a task for {params}")


def dial_flip_differs(task: Task, params: dict) -> bool:
    train = any(naive(p["input"]) != p["output"] for p in task["train"])
    test = all(naive(p["input"]) != p["output"] for p in task["test"])
    return train and test


FAMILY = Family(
    name="repair_lines",
    real_id="7b80bb43",
    version=VERSION,
    generate=generate,
    solve=solve,
    dial_flip_differs=dial_flip_differs,
    sample_params=sample_params,
    notes="mend a 3-cell gap only when a 2-cell slanted piece hangs from its end toward it; gated on 7b80bb43",
)
