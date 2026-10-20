"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Family 1, "marble maze", modelled on public-eval 88e364bc (never solved by any logged attempt).
  Closed rooms are drawn in one wall colour each; yellow marbles (4) inside a room slide in the
  direction shown by that colour's sign, a small framed square in a grid corner whose arrow runs
  from tail cells to a red head (2). A marble stops at the cell before a wall or another marble.
  On a slant it also stops when either of the two side-steps is a wall (the "corner squeeze"); only
  walls count for the squeeze, not other marbles. Gate result on 19-Oct-2026: with squeeze='either'
  the solver reproduces all three train and both test pairs of 88e364bc; 'both' and 'none' each
  fail one train pair (train[3] is the only pair that tells the readings apart).
  The trap dial: half the generated tasks use the real physics ('either'), half let marbles slip
  past corners ('none'). The solver reads which one from the train pairs, and the generator only
  keeps tasks where flipping the physics changes at least one train output and every test output,
  so the examples always decide it.
SRP/DRY check: Pass - grid helpers come from ..common; this file only knows the marble rule.
"""
from __future__ import annotations

from collections import Counter, deque

import numpy as np

from ..common import ORTHO, Family, Grid, Task, arr, fill_outputs, to_list

MARBLE, HEAD, BG = 4, 2, 0
FRAME_COLOURS = (1, 3, 5, 6, 7, 8, 9)
DIRS = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
VERSION = "1.0.0"


# ---------------------------------------------------------------- solver

def _room_wall_colour(g: np.ndarray, start: tuple[int, int]) -> int:
    """Colour of the wall around the marble's room (4-connected empty/marble region)."""
    H, W = g.shape
    q, seen, border = deque([start]), {start}, Counter()
    while q:
        r, c = q.popleft()
        for dr, dc in ORTHO:
            x, y = r + dr, c + dc
            if not (0 <= x < H and 0 <= y < W):
                continue
            v = int(g[x, y])
            if v in (BG, MARBLE):
                if (x, y) not in seen:
                    seen.add((x, y))
                    q.append((x, y))
            else:
                border[v] += 1
    if not border:
        raise ValueError(f"marble at {start} is not inside any room")
    return border.most_common(1)[0][0]


def read_signs(g: np.ndarray) -> dict[int, tuple[int, int]]:
    """Map frame colour -> slide direction. A head's frame is the commonest non-head colour around
    it; its tails are neighbours of any other non-background colour; direction = head minus tail."""
    H, W = g.shape
    votes: dict[int, Counter] = {}
    for r, c in zip(*np.where(g == HEAD)):
        around = Counter(int(g[r + dr, c + dc]) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                         if (dr or dc) and 0 <= r + dr < H and 0 <= c + dc < W and g[r + dr, c + dc] != HEAD)
        if not around:
            continue
        frame = around.most_common(1)[0][0]
        for dr, dc in DIRS:
            x, y = r - dr, c - dc
            if 0 <= x < H and 0 <= y < W and int(g[x, y]) not in (frame, HEAD, BG, MARBLE):
                votes.setdefault(frame, Counter())[(dr, dc)] += 1
    return {f: v.most_common(1)[0][0] for f, v in votes.items()}


def slide_all(inp: Grid, squeeze: str) -> Grid:
    """Apply the slide with the given corner physics: 'either' (real puzzle) or 'none'."""
    g = arr(inp)
    out = g.copy()
    H, W = g.shape
    dirs = read_signs(g)
    plan = []
    for r, c in zip(*np.where(g == MARBLE)):
        colour = _room_wall_colour(g, (int(r), int(c)))
        if colour not in dirs:
            raise ValueError(f"no sign for room colour {colour}")
        plan.append(((int(r), int(c)), dirs[colour]))
    # front-most marble first, so a trailing marble stops against one that already moved
    plan.sort(key=lambda t: -(t[0][0] * t[1][0] + t[0][1] * t[1][1]))
    for (r, c), (dr, dc) in plan:
        out[r, c] = BG
        while True:
            x, y = r + dr, c + dc
            if not (0 <= x < H and 0 <= y < W) or out[x, y] != BG:
                break
            if dr and dc and squeeze == "either":
                if g[r + dr, c] not in (BG, MARBLE) or g[r, c + dc] not in (BG, MARBLE):
                    break
            r, c = x, y
        out[r, c] = MARBLE
    return to_list(out)


def induce_squeeze(task: Task) -> str:
    """Which corner physics the train pairs show. Real puzzle: 'either' only."""
    fits = [s for s in ("either", "none")
            if all(slide_all(p["input"], s) == p["output"] for p in task["train"] if "output" in p)]
    if not fits:
        raise ValueError("no corner physics reproduces the train pairs")
    return fits[0]


def solve(task: Task, inp: Grid) -> Grid:
    return slide_all(inp, task.get("_squeeze") or induce_squeeze(task))


# ---------------------------------------------------------------- generator

def sample_params(rng: np.random.Generator) -> dict:
    rooms = int(rng.integers(1, 4))
    return {
        "size": int(rng.integers(20 if rooms == 3 else 16, 25)),  # three rooms and signs need room
        "rooms": rooms,
        "marbles_per_room": (1, int(rng.integers(2, 5))),
        "squeeze": "either" if rng.random() < 0.5 else "none",
        "n_train": int(rng.integers(3, 6)),
        "n_test": int(rng.integers(1, 3)),
    }


def _sign(F: int, T: int, d: tuple[int, int]) -> np.ndarray:
    """5x5 framed sign. Straight: two parallel tail-tail-head arrows. Slant: one diagonal arrow."""
    s = np.full((5, 5), F, dtype=np.int64)
    dr, dc = d
    if dr and dc:
        cells = [(1 + (1 - dr), 1 + (1 - dc))]  # tail corner opposite the motion
        cells.append((2, 2))
        cells.append((2 + dr, 2 + dc))
        s[cells[0]] = T
        s[cells[1]] = T
        s[cells[2]] = HEAD
    else:
        for lane in (1, 3):
            line = [(lane, 1), (lane, 2), (lane, 3)] if dr == 0 else [(1, lane), (2, lane), (3, lane)]
            if dr == 0 and dc < 0 or dc == 0 and dr < 0:
                line = line[::-1]
            s[line[0]] = T
            s[line[1]] = T
            s[line[2]] = HEAD
    return s


def _blob(rng, h, w) -> np.ndarray:
    """A connected union of rectangles inside an h x w box (interior of a room)."""
    m = np.zeros((h, w), dtype=bool)
    r0, c0 = int(rng.integers(0, max(1, h // 3))), int(rng.integers(0, max(1, w // 3)))
    m[r0:r0 + int(rng.integers(h // 2, h - r0 + 1)), c0:c0 + int(rng.integers(w // 2, w - c0 + 1))] = True
    for _ in range(int(rng.integers(1, 4))):
        ys, xs = np.where(m)
        k = int(rng.integers(len(ys)))
        hh, ww = int(rng.integers(2, max(3, h // 2 + 1))), int(rng.integers(2, max(3, w // 2 + 1)))
        r, c = max(0, ys[k] - int(rng.integers(0, hh))), max(0, xs[k] - int(rng.integers(0, ww)))
        m[r:r + hh, c:c + ww] = True
    return m


def _draw_pair(rng, params, colours, dirs, corners) -> tuple[np.ndarray, list] | None:
    n = params["size"]
    g = np.zeros((n, n), dtype=np.int64)
    taken = np.zeros((n, n), dtype=bool)
    for (F, T), d, (cr, cc) in zip(colours, dirs, corners):
        r, c = (0 if cr == 0 else n - 5), (0 if cc == 0 else n - 5)
        g[r:r + 5, c:c + 5] = _sign(F, T, d)
        taken[max(0, r - 1):r + 6, max(0, c - 1):c + 6] = True
    rooms = []
    for (F, _), d in zip(colours, dirs):
        for _ in range(60):
            h, w = int(rng.integers(4, min(13, n - 3))), int(rng.integers(4, min(13, n - 3)))
            r, c = int(rng.integers(0, n - h - 1)), int(rng.integers(0, n - w - 1))
            # interior occupies [r+1, r+1+h) inside a one-cell wall ring. Walls of different rooms
            # may touch (as in 88e364bc); a room's own wall still encloses it completely.
            if taken[r:r + h + 2, c:c + w + 2].any():
                continue
            blob = _blob(rng, h, w)
            if blob.sum() < 8:
                continue
            full = np.zeros((n, n), dtype=bool)
            full[r + 1:r + 1 + h, c + 1:c + 1 + w] = blob
            near = np.zeros_like(full)
            ys, xs = np.where(full)
            for y, x in zip(ys, xs):
                near[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = True
            wall = near & ~full
            g[wall] = F
            taken[r:r + h + 2, c:c + w + 2] = True
            rooms.append((full, d))
            break
        else:
            return None
    return g, rooms


def _path(g: np.ndarray, s: tuple[int, int], d: tuple[int, int], squeeze: str) -> list[tuple[int, int]]:
    """Cells a lone marble visits from s (walls only; other marbles ignored)."""
    H, W = g.shape
    (dr, dc), (r, c) = d, s
    path = [s]
    while True:
        x, y = r + dr, c + dc
        if not (0 <= x < H and 0 <= y < W) or g[x, y] not in (BG, MARBLE):
            break
        if dr and dc and squeeze == "either" and (g[r + dr, c] not in (BG, MARBLE) or g[r, c + dc] not in (BG, MARBLE)):
            break
        r, c = x, y
        path.append((r, c))
    return path


def _place_marbles(rng, g: np.ndarray, rooms, k_range, want_squeeze: bool) -> Grid | None:
    """Put marbles so every one moves under both physics and no marble's path (under either physics)
    crosses another marble's start, so the answer never depends on the order they move in. With
    want_squeeze, one marble in a slanted room is placed where the two physics disagree."""
    g = g.copy()
    lo, hi = k_range
    starts: list[tuple[int, int]] = []
    paths: list[set] = []

    def try_add(cell, d) -> bool:
        pe, pn = _path(g, cell, d, "either"), _path(g, cell, d, "none")
        if len(pe) < 2 or len(pn) < 2:
            return False
        p = set(pe) | set(pn)
        if any(s in p for s in starts) or any(cell in q for q in paths):
            return False
        starts.append(cell)
        paths.append(p)
        return True

    order = list(range(len(rooms)))
    rng.shuffle(order)
    if want_squeeze:
        slanted = [i for i in order if rooms[i][1][0] and rooms[i][1][1]]
        if not slanted:
            return None
        full, d = rooms[slanted[0]]
        cells = [(int(r), int(c)) for r, c in zip(*np.where(full))]
        sq = [c for c in cells if _path(g, c, d, "either")[-1] != _path(g, c, d, "none")[-1]]
        rng.shuffle(sq)
        if not any(try_add(c, d) for c in sq[:20]):
            return None
    for i in order:
        full, d = rooms[i]
        cells = [(int(r), int(c)) for r, c in zip(*np.where(full))]
        rng.shuffle(cells)
        have = sum(1 for s in starts if full[s])
        want = max(have, int(rng.integers(lo, hi + 1)))
        for c in cells:
            if have >= want:
                break
            if try_add(c, d):
                have += 1
        if have == 0:
            return None
    for s in starts:
        g[s] = MARBLE
    return to_list(g)


def _squeeze_differs(inp: Grid) -> bool:
    return slide_all(inp, "either") != slide_all(inp, "none")


def generate(rng: np.random.Generator, params: dict) -> Task:
    sq = params["squeeze"]
    for _ in range(400):
        nrooms = params["rooms"]
        frames = rng.choice(FRAME_COLOURS, size=nrooms, replace=False).tolist()
        colours = []
        for F in frames:
            tails = [c for c in (1, 3, 5, 6, 7, 8, 9) if c != F]
            colours.append((int(F), int(rng.choice(tails))))
        dirs = [DIRS[int(rng.integers(len(DIRS)))] for _ in range(nrooms)]
        if not any(dr and dc for dr, dc in dirs):  # the trap needs a slanted room
            dirs[0] = DIRS[int(rng.integers(4, 8))]
        corner_ids = rng.choice(4, size=nrooms, replace=False)
        corners = [((k // 2) * 1, (k % 2) * 1) for k in corner_ids]
        # one sign layout per task (the legend is the same in every example, as in 88e364bc)
        pairs = []
        need = params["n_train"] + params["n_test"]
        for _ in range(need * 8):
            drawn = _draw_pair(rng, params, colours, dirs, corners)
            if drawn is None:
                continue
            # the first train pair and every test pair show the corner case; the rest are mixed
            k = len(pairs)
            want = k == 0 or k >= params["n_train"] or rng.random() < 0.5
            inp = _place_marbles(rng, drawn[0], drawn[1], params["marbles_per_room"], want)
            if inp is None:
                continue
            pairs.append(inp)
            if len(pairs) == need:
                break
        if len(pairs) < need:
            continue
        train_in, test_in = pairs[:params["n_train"]], pairs[params["n_train"]:]
        # dial check: physics must be visible in a train pair and must matter in every test pair
        if not any(_squeeze_differs(p) for p in train_in):
            continue
        if not all(_squeeze_differs(p) for p in test_in):
            continue
        task = {"train": [{"input": p} for p in train_in], "test": [{"input": p} for p in test_in],
                "_squeeze": sq}
        fill_outputs(task, solve)
        del task["_squeeze"]
        if induce_squeeze(task) != sq:
            continue
        return task
    raise RuntimeError(f"marble_maze: could not build a task for {params}")


def dial_flip_differs(task: Task, params: dict) -> bool:
    flip = "none" if params["squeeze"] == "either" else "either"
    train = any(slide_all(p["input"], flip) != p["output"] for p in task["train"])
    test = all(slide_all(p["input"], flip) != p["output"] for p in task["test"])
    return train and test


FAMILY = Family(
    name="marble_maze",
    real_id="88e364bc",
    version=VERSION,
    generate=generate,
    solve=solve,
    dial_flip_differs=dial_flip_differs,
    sample_params=sample_params,
    notes="corner squeeze 'either' gated on 88e364bc; dial squeeze in {either, none}",
)
