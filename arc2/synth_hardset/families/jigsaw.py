"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Family 7b, "jigsaw", modelled on public-eval 446ef5d2 (solved by at most two logged attempts;
  the note was tagged 'read'). A framed rectangular picture was cut into rectangular pieces that lie
  scattered on the background. One piece wears a three-cell L-shaped marker around a corner: that
  piece has not moved. The answer is the picture reassembled around it, everything else cleared.
  Coded and gated 19-Oct-2026: reproduces both train pairs and both test pairs of 446ef5d2 with three
  readings the note left out: (1) the frame colour is the commonest colour on the pieces' edges and
  every cell of the picture's outer ring must be it; (2) pieces that touch in the input are cut into
  the fewest rectangles; (3) when the frame admits several assemblies (the second real test admits
  six), the right one is the smoothest: fewest neighbouring cells of different colour, i.e. the
  picture's lines run on across the cuts. The true answer had clearly fewer breaks than all five
  wrong fits.
  Generated pieces never touch (rule 2 is not exercised by generated tasks).
  The trap dial (multi_fit): the test picture's frame alone admits more than one assembly, so only
  continuing the picture's lines decides it, as in the real second test.
SRP/DRY check: Pass - flood fill from ..common.components; nothing else in arc2 assembles pieces.
"""
from __future__ import annotations

import itertools
from collections import Counter

import numpy as np

from ..common import ORTHO, Family, Grid, Task, arr, components, to_list

VERSION = "1.0.0"


# ---------------------------------------------------------------- solver

def _n_comps(cells) -> int:
    cells, n = set(cells), 0
    while cells:
        stack = [cells.pop()]
        n += 1
        while stack:
            a, b = stack.pop()
            for dr, dc in ORTHO:
                x = (a + dr, b + dc)
                if x in cells:
                    cells.remove(x)
                    stack.append(x)
    return n


def rect_splits(cells) -> list[list[tuple[int, int, int, int]]]:
    """Fewest-rectangle guillotine cuts of a connected cell set (r0, c0, r1, c1 per rectangle)."""
    cells = frozenset(cells)
    rs, cs = [r for r, _ in cells], [c for _, c in cells]
    r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
    if len(cells) == (r1 - r0 + 1) * (c1 - c0 + 1):
        return [[(r0, c0, r1, c1)]]
    out = []
    for axis, lo, hi in ((0, r0, r1), (1, c0, c1)):
        for k in range(lo, hi):
            A = frozenset(x for x in cells if x[axis] <= k)
            B = cells - A
            if A and B and _n_comps(A) == 1 and _n_comps(B) == 1:
                for a in rect_splits(A):
                    for b in rect_splits(B):
                        out.append(a + b)
    uniq = {tuple(sorted(o)): o for o in out}
    if not uniq:
        return []
    fewest = min(len(o) for o in uniq.values())
    return [o for o in uniq.values() if len(o) == fewest]


def assemblies(pieces, frame: int, limit: int = 64):
    """Every way the pieces tile a rectangle whose outer ring is all frame colour (no turning)."""
    area = sum(a.size for _, a in pieces)
    found = []
    for h in range(1, 31):
        if area % h or area // h > 30:
            continue
        w = area // h
        if any(a.shape[0] > h or a.shape[1] > w for _, a in pieces):
            continue
        board = -np.ones((h, w), dtype=np.int64)
        where: dict[int, tuple[int, int]] = {}

        def fits(a, r, c):
            ph, pw = a.shape
            if r + ph > h or c + pw > w or (board[r:r + ph, c:c + pw] != -1).any():
                return False
            ring = np.zeros((ph, pw), dtype=bool)
            if r == 0:
                ring[0, :] = True
            if r + ph == h:
                ring[-1, :] = True
            if c == 0:
                ring[:, 0] = True
            if c + pw == w:
                ring[:, -1] = True
            return bool((a[ring] == frame).all())

        def place(used):
            if len(found) >= limit:
                return
            empty = np.argwhere(board == -1)
            if len(empty) == 0:
                found.append((board.copy(), dict(where)))
                return
            r, c = empty[0]
            for i, (_, a) in enumerate(pieces):
                if i in used or not fits(a, r, c):
                    continue
                ph, pw = a.shape
                board[r:r + ph, c:c + pw] = a
                where[i] = (int(r), int(c))
                place(used | {i})
                board[r:r + ph, c:c + pw] = -1
                del where[i]

        place(frozenset())
    return found


def _roughness(board: np.ndarray) -> int:
    return int((board[:, 1:] != board[:, :-1]).sum() + (board[1:] != board[:-1]).sum())


def read_scene(g: np.ndarray):
    """(background, marker cells, list of piece choices) where each choice is a list of pieces."""
    cnt = Counter(g.ravel().tolist())
    bg = cnt.most_common(1)[0][0]
    markers = [c for c, n in cnt.items() if n == 3 and c != bg]
    if len(markers) != 1:
        raise ValueError(f"expected one three-cell marker colour, found {markers}")
    mk = markers[0]
    marker = [(int(r), int(c)) for r, c in zip(*np.where(g == mk))]
    _, groups = components((g != bg) & (g != mk), ORTHO)
    options = [rect_splits(cells) for cells in groups]
    return bg, marker, options


def candidates(inp: Grid):
    """(roughness, output) for every frame-valid assembly around the marked piece."""
    g = arr(inp)
    H, W = g.shape
    bg, marker, options = read_scene(g)
    out = []
    for choice in itertools.product(*options):
        rects = [r for part in choice for r in part]
        pieces = [((r0, c0), g[r0:r1 + 1, c0:c1 + 1].copy()) for r0, c0, r1, c1 in rects]
        anchor = [i for i, ((r0, c0), a) in enumerate(pieces)
                  if any(r0 - 1 <= r <= r0 + a.shape[0] and c0 - 1 <= c <= c0 + a.shape[1] for r, c in marker)]
        if len(anchor) != 1:
            continue
        edge = Counter()
        for _, a in pieces:
            edge.update(a[0].tolist() + a[-1].tolist() + a[:, 0].tolist() + a[:, -1].tolist())
        frame = edge.most_common(1)[0][0]
        (ar, ac), _ = pieces[anchor[0]]
        for board, where in assemblies(pieces, frame):
            pr, pc = where[anchor[0]]
            R0, C0 = ar - pr, ac - pc
            h, w = board.shape
            if R0 < 0 or C0 < 0 or R0 + h > H or C0 + w > W:
                continue
            o = np.full((H, W), bg, dtype=np.int64)
            o[R0:R0 + h, C0:C0 + w] = board
            out.append((_roughness(board), o))
    return out


def reassemble(inp: Grid) -> Grid:
    cands = candidates(inp)
    if not cands:
        raise ValueError("no assembly fits the frame")
    best = min(r for r, _ in cands)
    outs = {o.tobytes(): o for r, o in cands if r == best}
    if len(outs) != 1:
        raise ValueError(f"{len(outs)} equally smooth assemblies")
    return to_list(next(iter(outs.values())))


def solve(task: Task, inp: Grid) -> Grid:
    return reassemble(inp)


# ---------------------------------------------------------------- generator

def sample_params(rng: np.random.Generator) -> dict:
    return {
        "size": int(rng.integers(14, 27)),
        "pic_h": int(rng.integers(6, 11)),
        "pic_w": int(rng.integers(6, 15)),
        "cuts": int(rng.integers(2, 5)),
        "multi_fit": bool(rng.random() < 0.5),
        "n_train": int(rng.integers(2, 4)),
        "n_test": 1,
    }


def _picture(rng, h, w, frame, fill, ink) -> np.ndarray:
    """Framed picture: outer ring, a fill, and lines/boxes in one or two ink colours."""
    p = np.full((h, w), fill, dtype=np.int64)
    p[0, :] = p[-1, :] = p[:, 0] = p[:, -1] = frame
    for _ in range(int(rng.integers(2, 5))):
        colour = int(rng.choice(ink))
        if rng.random() < 0.5:  # box outline
            bh, bw = int(rng.integers(3, max(4, h - 1))), int(rng.integers(3, max(4, w - 1)))
            r, c = int(rng.integers(1, max(2, h - bh))), int(rng.integers(1, max(2, w - bw)))
            r1, c1 = min(r + bh - 1, h - 2), min(c + bw - 1, w - 2)
            p[r, c:c1 + 1] = p[r1, c:c1 + 1] = colour
            p[r:r1 + 1, c] = p[r:r1 + 1, c1] = colour
        elif rng.random() < 0.5:
            r = int(rng.integers(1, h - 1))
            p[r, 1:w - 1] = colour
        else:
            c = int(rng.integers(1, w - 1))
            p[1:h - 1, c] = colour
    return p


def _cut(rng, h, w, cuts):
    """Guillotine cuts into rectangles at least 2x2 (r0, c0, r1, c1, inclusive)."""
    rects = [(0, 0, h - 1, w - 1)]
    for _ in range(cuts):
        rng.shuffle(rects)
        for i, (r0, c0, r1, c1) in enumerate(rects):
            horiz = rng.random() < 0.5
            if horiz and r1 - r0 + 1 >= 4:
                k = int(rng.integers(r0 + 1, r1 - 1))
                rects[i:i + 1] = [(r0, c0, k, c1), (k + 1, c0, r1, c1)]
                break
            if not horiz and c1 - c0 + 1 >= 4:
                k = int(rng.integers(c0 + 1, c1 - 1))
                rects[i:i + 1] = [(r0, c0, r1, k), (r0, k + 1, r1, c1)]
                break
    return rects


def _one(rng, params, colours):
    bg, frame, fill, marker, *ink = colours
    n = params["size"]
    h, w = min(params["pic_h"], n - 4), min(params["pic_w"], n - 4)
    pic = _picture(rng, h, w, frame, fill, ink)
    rects = _cut(rng, h, w, params["cuts"])
    if len(rects) < 3:
        return None
    g = np.full((n, n), bg, dtype=np.int64)
    busy = np.zeros((n, n), dtype=bool)
    R0, C0 = int(rng.integers(1, n - h)), int(rng.integers(1, n - w))
    anchor = int(rng.integers(len(rects)))
    want = np.full((n, n), bg, dtype=np.int64)
    want[R0:R0 + h, C0:C0 + w] = pic
    order = [anchor] + [i for i in range(len(rects)) if i != anchor]
    for i in order:
        r0, c0, r1, c1 = rects[i]
        piece = pic[r0:r1 + 1, c0:c1 + 1]
        ph, pw = piece.shape
        if i == anchor:
            r, c = R0 + r0, C0 + c0
        else:
            for _ in range(200):
                r, c = int(rng.integers(0, n - ph + 1)), int(rng.integers(0, n - pw + 1))
                if not busy[max(0, r - 1):r + ph + 1, max(0, c - 1):c + pw + 1].any():
                    break
            else:
                return None
        g[r:r + ph, c:c + pw] = piece
        busy[max(0, r - 1):r + ph + 1, max(0, c - 1):c + pw + 1] = True
        if i == anchor:
            # three-cell L around one outer corner of the anchored piece
            corners = [(r - 1, c - 1, 1, 1), (r - 1, c + pw, 1, -1), (r + ph, c - 1, -1, 1), (r + ph, c + pw, -1, -1)]
            rng.shuffle(corners)
            for (mr, mc, sr, sc) in corners:
                cells = [(mr, mc), (mr + sr, mc), (mr, mc + sc)]
                if all(0 <= x < n and 0 <= y < n and g[x, y] == bg for x, y in cells):
                    for x, y in cells:
                        g[x, y] = marker
                    busy[max(0, mr - 1):mr + 2, max(0, mc - 1):mc + 2] = True
                    break
            else:
                return None
    if Counter(g.ravel().tolist())[marker] != 3 or any(v == 3 for c, v in Counter(g.ravel().tolist()).items() if c != marker):
        return None
    try:
        if reassemble(to_list(g)) != to_list(want):
            return None
    except ValueError:
        return None
    return to_list(g), to_list(want)


def _fits(inp: Grid) -> int:
    return len({o.tobytes() for _, o in candidates(inp)})


def generate(rng: np.random.Generator, params: dict) -> Task:
    n_train, n_test = params["n_train"], params["n_test"]
    for _ in range(200):
        colours = [int(c) for c in rng.choice(10, size=int(rng.integers(5, 7)), replace=False)]
        pairs = []
        for _ in range((n_train + n_test) * 25):
            one = _one(rng, params, colours)
            if one is None:
                continue
            k = len(pairs)
            if k >= n_train and params["multi_fit"] and _fits(one[0]) < 2:
                continue
            pairs.append({"input": one[0], "output": one[1]})
            if len(pairs) == n_train + n_test:
                break
        if len(pairs) == n_train + n_test:
            return {"train": pairs[:n_train], "test": pairs[n_train:]}
    raise RuntimeError(f"jigsaw: could not build a task for {params}")


def dial_flip_differs(task: Task, params: dict) -> bool:
    if params.get("multi_fit"):
        return all(_fits(p["input"]) >= 2 for p in task["test"])
    return True


FAMILY = Family(
    name="jigsaw",
    real_id="446ef5d2",
    version=VERSION,
    generate=generate,
    solve=solve,
    dial_flip_differs=dial_flip_differs,
    sample_params=sample_params,
    notes="frame ring + marked anchor + smoothest assembly; gated on 446ef5d2; dial multi_fit",
)
