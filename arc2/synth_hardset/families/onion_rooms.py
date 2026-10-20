"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Family 3, "onion rooms", modelled on public-eval 13e47133 (never solved by any logged attempt).
  Wall lines (the second commonest colour) cut the grid into rooms of the background colour. A room
  holds a short diagonal run of dots from one of its corners: the dot at depth 0 (touching the wall
  or edge) is the outer ring's colour, the dot at depth 1 the next ring's, and so on. Every cell of
  the room is repainted by its depth, the colour list restarting from the first colour once it runs
  out. Depth is the king-move distance to the nearest cell outside the room. Gate result on
  19-Oct-2026: restart + king-move depth reproduces all three train and both test pairs; "clamp"
  (deepest colour runs to the middle, Gemini 3 Deep Think's written rule) fails every pair, and
  plain 4-neighbour depth fails three of five.
  The trap dial (late_tell): when on, the first train pair has no room deep enough for "clamp" and
  "restart" to differ, so only a later pair refutes the clamp reading; the test always needs restart.
SRP/DRY check: Pass - flood fill from ..common.components; the depth BFS is specific to this rule.
"""
from __future__ import annotations

from collections import Counter, deque

import numpy as np

from ..common import KING, ORTHO, Family, Grid, Task, arr, components, fill_outputs, to_list

VERSION = "1.0.0"


# ---------------------------------------------------------------- solver

def _bg_wall(g: np.ndarray) -> tuple[int, int]:
    order = [c for c, _ in Counter(g.ravel().tolist()).most_common()]
    if len(order) < 2:
        raise ValueError("need a background and a wall colour")
    return order[0], order[1]


def room_depths(g: np.ndarray, wall: int) -> list[tuple[list[tuple[int, int]], dict]]:
    """Each room (4-connected non-wall region) with the king-move depth of every cell in it."""
    H, W = g.shape
    lab, rooms = components(g != wall, ORTHO)
    out = []
    for k, cells in enumerate(rooms):
        dist, q = {}, deque()
        for r, c in cells:
            for dr, dc in KING:
                x, y = r + dr, c + dc
                if not (0 <= x < H and 0 <= y < W) or lab[x, y] != k:
                    dist[(r, c)] = 0
                    q.append((r, c))
                    break
        while q:
            a, b = q.popleft()
            for dr, dc in KING:
                x, y = a + dr, b + dc
                if 0 <= x < H and 0 <= y < W and lab[x, y] == k and (x, y) not in dist:
                    dist[(x, y)] = dist[(a, b)] + 1
                    q.append((x, y))
        out.append((cells, dist))
    return out


def paint(inp: Grid, mode: str = "restart") -> Grid:
    g = arr(inp)
    bg, wall = _bg_wall(g)
    out = g.copy()
    for cells, dist in room_depths(g, wall):
        dots = {dist[(r, c)]: int(g[r, c]) for r, c in cells if g[r, c] != bg}
        if not dots:
            continue
        period = max(dots) + 1
        for r, c in cells:
            d = dist[(r, c)]
            idx = d % period if mode == "restart" else min(d, period - 1)
            out[r, c] = dots.get(idx, bg)
    return to_list(out)


def solve(task: Task, inp: Grid) -> Grid:
    return paint(inp, "restart")


# ---------------------------------------------------------------- generator

def sample_params(rng: np.random.Generator) -> dict:
    return {
        "height": int(rng.integers(10, 31)),
        "width": int(rng.integers(10, 31)),
        "splits": int(rng.integers(1, 4)),
        "box": bool(rng.random() < 0.4),
        "max_dots": int(rng.integers(2, 4)),
        "late_tell": bool(rng.random() < 0.5),
        "n_train": int(rng.integers(3, 5)),
        "n_test": int(rng.integers(1, 3)),
    }


def _walls(rng, H, W, splits, box) -> np.ndarray:
    """Guillotine wall lines (each splits one rectangle, leaving both sides at least 3 wide), plus an
    optional rectangular wall loop that may run off the grid edge, as in the 30x30 pairs."""
    m = np.zeros((H, W), dtype=bool)
    rects = [(0, 0, H, W)]
    for _ in range(splits):
        rng.shuffle(rects)
        for i, (r, c, h, w) in enumerate(rects):
            horiz = rng.random() < 0.5 if (h >= 7 and w >= 7) else h >= 7
            if horiz and h >= 7:
                y = int(rng.integers(r + 3, r + h - 3))
                m[y, c:c + w] = True
                rects[i:i + 1] = [(r, c, y - r, w), (y + 1, c, r + h - y - 1, w)]
                break
            if not horiz and w >= 7:
                x = int(rng.integers(c + 3, c + w - 3))
                m[r:r + h, x] = True
                rects[i:i + 1] = [(r, c, h, x - c), (r, x + 1, h, c + w - x - 1)]
                break
    if box:
        r, c, h, w = max(rects, key=lambda t: t[2] * t[3])
        if h >= 9 and w >= 9:
            bh, bw = int(rng.integers(5, h - 2)), int(rng.integers(5, w - 2))
            br, bc = int(rng.integers(r + 2, r + h - bh + 1)), int(rng.integers(c + 2, c + w - bw + 1))
            br2, bc2 = min(br + bh - 1, H - 1), min(bc + bw - 1, W - 1)
            m[br, bc:bc2 + 1] = True
            m[br2, bc:bc2 + 1] = True
            m[br:br2 + 1, bc] = True
            m[br:br2 + 1, bc2] = True
    return m


def _dot_runs(cells, dist, k):
    """Starts and directions of k-long diagonal runs from a depth-0 cell inward, depth i at step i."""
    runs = []
    for (r, c) in cells:
        if dist[(r, c)] != 0:
            continue
        for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            if all(dist.get((r + i * dr, c + i * dc)) == i for i in range(k)):
                runs.append(((r, c), (dr, dc)))
    return runs


def _draw_pair(rng, params, bg, wall, palette, shallow: bool) -> Grid | None:
    H, W = params["height"], params["width"]
    g = np.full((H, W), bg, dtype=np.int64)
    g[_walls(rng, H, W, params["splits"], params["box"])] = wall
    rooms = room_depths(g, wall)
    if len(rooms) < 2:
        return None
    dotted = 0
    for cells, dist in rooms:
        if len(cells) < 6 or rng.random() < 0.2:
            continue  # some rooms stay plain
        maxd = max(dist.values())
        k = int(rng.integers(1, params["max_dots"] + 1))
        k = min(k, maxd + 1)
        if shallow and k >= 2 and maxd >= k:
            k = 1  # keep clamp == restart in this pair
        runs = _dot_runs(cells, dist, k)
        if not runs:
            continue
        (r, c), (dr, dc) = runs[int(rng.integers(len(runs)))]
        cols = rng.choice(palette, size=k, replace=False)
        for i in range(k):
            g[r + i * dr, c + i * dc] = int(cols[i])
        dotted += 1
    if dotted == 0:
        return None
    # the solver finds background and wall by count; keep that reading unambiguous
    cnt = Counter(g.ravel().tolist()).most_common()
    if cnt[0][0] != bg or cnt[1][0] != wall or (len(cnt) > 2 and cnt[2][1] == cnt[1][1]):
        return None
    return to_list(g)


def _clamp_differs(inp: Grid) -> bool:
    return paint(inp, "restart") != paint(inp, "clamp")


def generate(rng: np.random.Generator, params: dict) -> Task:
    for _ in range(400):
        bg, wall = (int(v) for v in rng.choice(10, size=2, replace=False))
        palette = [c for c in range(10) if c not in (bg, wall)]
        need = params["n_train"] + params["n_test"]
        pairs = []
        for _ in range(need * 10):
            k = len(pairs)
            shallow = params["late_tell"] and k == 0
            p = _draw_pair(rng, params, bg, wall, palette, shallow)
            if p is None:
                continue
            differs = _clamp_differs(p)
            if shallow and differs:
                continue
            if k >= params["n_train"] and not differs:
                continue  # every test pair needs the restart reading
            if not params["late_tell"] and k == 0 and not differs:
                continue
            pairs.append(p)
            if len(pairs) == need:
                break
        if len(pairs) < need:
            continue
        train_in, test_in = pairs[:params["n_train"]], pairs[params["n_train"]:]
        if not any(_clamp_differs(p) for p in train_in):
            continue
        task = {"train": [{"input": p} for p in train_in], "test": [{"input": p} for p in test_in]}
        return fill_outputs(task, solve)
    raise RuntimeError(f"onion_rooms: could not build a task for {params}")


def dial_flip_differs(task: Task, params: dict) -> bool:
    flips = [paint(p["input"], "clamp") != p["output"] for p in task["train"]]
    if params.get("late_tell") and flips[0]:
        return False
    return any(flips) and all(paint(p["input"], "clamp") != p["output"] for p in task["test"])


FAMILY = Family(
    name="onion_rooms",
    real_id="13e47133",
    version=VERSION,
    generate=generate,
    solve=solve,
    dial_flip_differs=dial_flip_differs,
    sample_params=sample_params,
    notes="restart + king-move depth gated on 13e47133; dial late_tell hides the clamp refutation from pair 1",
)
