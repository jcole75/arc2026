"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Family "spill", modelled on public-eval b9e38dc0, one of the four tasks Jack Cole's Unsolved
  Atlas lists as never solved by his runs or the frontier harness (outside our hard eighteen; it is
  hard test, never trained on, like every eval task). A container drawn in one wall colour is open
  on one side; a colour inside it floods every open cell of the container, then pours out through
  the opening and fans out as a cone to the grid edge. Any other object casts a shadow: the cells
  straight downstream of it stay empty, inside the container and out. Walls block but cast no shadow.
  The cone's edges continue the container's walls at the mouth: if the walls widen by one cell per
  row, so does the spill; if they widen by one cell every two rows, the spill does too.
  Coded and gated 19-Oct-2026: reproduces all three train pairs and the test pair of b9e38dc0
  (spills downward, leftward, upward and leftward; wall slopes of one-per-row and one-per-two-rows).
  Reading details: the container is the largest one-colour 8-connected shape; the spilling colour is
  the commonest other colour inside its bounding box; the open side is where a flood from that
  colour leaves the bounding box.
  Generated mouths always widen toward the opening, as all four real ones do (straight or narrowing
  mouths would extrapolate the rule).
  Trap dials: obstacles (shadows must be kept) and nozzle slopes (a fixed 45-degree cone is wrong).
  A task is kept only when the test answer differs from the shadow-free answer or the 45-degree-cone
  answer, and every such tempting answer is already wrong on some train pair.
SRP/DRY check: Pass - flood fills via ..common.components; the cone extrapolation is specific here.
"""
from __future__ import annotations

from collections import Counter, deque

import numpy as np

from ..common import KING, ORTHO, Family, Grid, Task, arr, components, to_list

VERSION = "1.0.0"
DOWN_K = {(1, 0): 0, (0, -1): 1, (-1, 0): 2, (0, 1): 3}  # np.rot90 turns that make the flow point down


# ---------------------------------------------------------------- solver

def spill(inp: Grid, mode: str = "real") -> Grid:
    """mode 'real' (gated), 'no_shadow' (objects cast no shadow), 'cone45' (spill widens one per row)."""
    g = arr(inp)
    H, W = g.shape
    cnt = Counter(g.ravel().tolist())
    bg = cnt.most_common(1)[0][0]
    best = None
    for col in cnt:
        if col == bg:
            continue
        _, comps = components(g == col, KING)
        for cells in comps:
            if best is None or len(cells) > len(best[1]):
                best = (col, cells)
    if best is None:
        raise ValueError("no container")
    wall, wcells = best
    r0, r1 = min(r for r, _ in wcells), max(r for r, _ in wcells)
    c0, c1 = min(c for _, c in wcells), max(c for _, c in wcells)
    inside = Counter(int(g[r, c]) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1) if g[r, c] not in (bg, wall))
    if not inside:
        raise ValueError("nothing inside the container")
    seed = inside.most_common(1)[0][0]
    starts = [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1) if g[r, c] == seed]
    seen, q, leak = set(starts), deque(starts), Counter()
    while q:
        x0, y0 = q.popleft()
        for dr, dc in ORTHO:
            x, y = x0 + dr, y0 + dc
            if not (r0 <= x <= r1 and c0 <= y <= c1):
                if 0 <= x < H and 0 <= y < W and g[x, y] == bg:
                    leak[(dr, dc)] += 1
                continue
            if (x, y) not in seen and g[x, y] in (bg, seed):
                seen.add((x, y))
                q.append((x, y))
    if not leak:
        raise ValueError("the container is closed")
    k = DOWN_K[leak.most_common(1)[0][0]]
    a = np.rot90(g, k)
    Hh, Ww = a.shape
    box = np.zeros_like(g, dtype=bool)
    box[r0:r1 + 1, c0:c1 + 1] = True
    boxr = np.rot90(box, k)
    seeds = [(int(r), int(c)) for r, c in zip(*np.where(a == seed)) if boxr[r, c]]
    bot = max(r for r in range(Hh) if boxr[r].any())
    shadow = np.zeros(a.shape, dtype=bool)
    if mode != "no_shadow":
        for r in range(1, Hh):
            for c in range(Ww):
                if a[r, c] == bg and (a[r - 1, c] not in (bg, seed, wall) or shadow[r - 1, c]):
                    shadow[r, c] = True
    filled = np.zeros(a.shape, dtype=bool)
    q = deque(seeds)
    for s in seeds:
        filled[s] = True
    while q:
        x0, y0 = q.popleft()
        for dr, dc in ORTHO:
            x, y = x0 + dr, y0 + dc
            if 0 <= x < Hh and 0 <= y < Ww and boxr[x, y] and not filled[x, y] and a[x, y] == bg and not shadow[x, y]:
                filled[x, y] = True
                q.append((x, y))
    # wall cells hugging the fill, row by row; their last run and step set the cone's edges
    left, right = [], []
    for r in range(bot + 1):
        cs = [c for c in range(Ww) if filled[r, c]]
        if not cs:
            continue
        L, R = min(cs), max(cs)
        if L > 0 and a[r, L - 1] == wall:
            left.append(L - 1)
        if R + 1 < Ww and a[r, R + 1] == wall:
            right.append(R + 1)
    if not left or not right:
        raise ValueError("cannot read the mouth")

    def edge(ws, outward):
        runs = []
        for c in ws:
            if runs and runs[-1][0] == c:
                runs[-1][1] += 1
            else:
                runs.append([c, 1])
        if mode == "cone45":
            return [runs[-1][0], 1, outward, 1]
        step = runs[-1][0] - runs[-2][0] if len(runs) >= 2 else 0
        return [runs[-1][0], runs[-1][1], step, runs[-2][1] if len(runs) >= 2 else 1]

    le, ri = edge(left, -1), edge(right, 1)
    for r in range(bot + 1, Hh):
        for e in (le, ri):
            e[1] += 1
            if e[1] > e[3]:
                e[0] += e[2]
                e[1] = 1
        for c in range(max(0, le[0] + 1), min(Ww, ri[0])):
            if a[r, c] == bg and not shadow[r, c]:
                filled[r, c] = True
    out = a.copy()
    out[filled] = seed
    return to_list(np.rot90(out, -k))


def solve(task: Task, inp: Grid) -> Grid:
    return spill(inp, "real")


# ---------------------------------------------------------------- generator

def sample_params(rng: np.random.Generator) -> dict:
    return {
        "height": int(rng.integers(12, 25)),
        "width": int(rng.integers(13, 25)),
        "obstacles": int(rng.integers(0, 4)),
        "nozzle_p": 0.5,
        "n_train": int(rng.integers(2, 4)),
        "n_test": 1,
    }


def _container(rng, H, W, nozzle: bool):
    """Walls in the flow-down frame: a closed top, two side walls, open bottom (the mouth)."""
    depth = int(rng.integers(4, min(10, H - 4)))
    top = int(rng.integers(0, max(1, H - depth - 4)))
    width0 = int(rng.integers(1, 4))
    cx = int(rng.integers(width0 // 2 + 2, W - width0 // 2 - 2))
    L, R = cx - width0 // 2 - 1, cx + (width0 - width0 // 2)
    run = 2 if nozzle else 1
    segs = []
    # every real mouth widens toward the opening (one cell per row, or per two rows); only that is made
    step_l, step_r = -1, 1
    for i in range(depth):
        r = top + 1 + i
        if i and i % run == 0:
            L += step_l
            R += step_r
        if R - L < 2 or L < 0 or R >= W:
            return None
        segs.append((r, L, R))
    walls = set()
    r_top, Lt, Rt = top, segs[0][1], segs[0][2]
    for c in range(Lt, Rt + 1):
        walls.add((r_top, c))
    for r, L, R in segs:
        walls.add((r, L))
        walls.add((r, R))
    interior = [(r, c) for r, L, R in segs for c in range(L + 1, R)]
    return walls, interior, segs


def _one(rng, params, colours):
    bg, wall, seed, obst = colours
    H, W = params["height"], params["width"]
    nozzle = rng.random() < params["nozzle_p"]
    built = _container(rng, H, W, nozzle)
    if built is None:
        return None
    walls, interior, segs = built
    g = np.full((H, W), bg, dtype=np.int64)
    for r, c in walls:
        g[r, c] = wall
    near_top = [p for p in interior if p[0] <= segs[0][0] + 1]
    for i in rng.choice(len(near_top), size=min(len(near_top), int(rng.integers(1, 3))), replace=False):
        g[near_top[i]] = seed
    mouth = segs[-1][0]
    for _ in range(params["obstacles"]):
        r = int(rng.integers(segs[1][0], H - 1))
        c = int(rng.integers(0, W))
        if g[r, c] == bg and all(not (0 <= r + dr < H and 0 <= c + dc < W) or g[r + dr, c + dc] in (bg, obst)
                                 for dr, dc in KING):
            g[r, c] = obst
    if mouth >= H - 2:
        return None
    g = np.rot90(g, int(rng.integers(4)))
    inp = to_list(g)
    try:
        out = spill(inp)
    except (ValueError, KeyError):
        return None
    # the spill has to reach well beyond the container
    if sum(v == seed for row in out for v in row) - sum(v == seed for row in inp for v in row) < 8:
        return None
    return inp, out


def generate(rng: np.random.Generator, params: dict) -> Task:
    n_train, n_test = params["n_train"], params["n_test"]
    for _ in range(300):
        colours = [int(c) for c in rng.choice(10, size=4, replace=False)]
        pairs = []
        for _ in range((n_train + n_test) * 30):
            one = _one(rng, params, colours)
            if one is not None and all(one[0] != p["input"] for p in pairs):
                pairs.append({"input": one[0], "output": one[1]})
            if len(pairs) == n_train + n_test:
                break
        if len(pairs) < n_train + n_test:
            continue
        task = {"train": pairs[:n_train], "test": pairs[n_train:]}
        if dial_flip_differs(task, params):
            return task
    raise RuntimeError(f"spill: could not build a task for {params}")


def _alt(inp, mode):
    try:
        return spill(inp, mode)
    except ValueError:
        return None


def dial_flip_differs(task: Task, params: dict) -> bool:
    shown_any = False
    for mode in ("no_shadow", "cone45"):
        test_diff = any(_alt(p["input"], mode) != p["output"] for p in task["test"])
        train_diff = any(_alt(p["input"], mode) != p["output"] for p in task["train"])
        if test_diff and not train_diff:
            return False  # the test needs a detail no example shows
        shown_any |= test_diff
    return shown_any


FAMILY = Family(
    name="spill",
    real_id="b9e38dc0",
    version=VERSION,
    generate=generate,
    solve=solve,
    dial_flip_differs=dial_flip_differs,
    sample_params=sample_params,
    notes="container floods, pours out as a cone continuing the mouth's wall slope; objects shadow downstream; gated on b9e38dc0 (Jack's atlas)",
)
