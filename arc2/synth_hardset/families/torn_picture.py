"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Family 2, "torn picture", modelled on public-eval 269e22fb (never solved by any logged attempt).
  Every task has one hidden two-colour master picture. Each train output is the whole master, turned
  or flipped (one of the eight D4 views) and drawn in that pair's two colours; each input is a piece
  cut from that output, never turned itself. The answer is the master in the one view and colouring
  in which the test piece sits exactly. Gate result on 19-Oct-2026: reading the master from train[0]
  and searching the eight views times the two colour assignments gives exactly one placement for all
  five train and both test pairs of 269e22fb, and each is the expected output.
  The trap dial (novel_view): when on, the test view is one no train pair used, so no train output
  can be copied; the generator always rejects tasks whose test answer equals a train output.
  Masters are random line drawings (walks, outlines, blocks) with no D4 symmetry, so the view is
  always decidable, and every piece must have exactly one placement.
SRP/DRY check: Pass - D4 views from ..common; nothing else in arc2 reconstructs a shared master.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..common import Family, Grid, Task, arr, d4_views, to_list

VERSION = "1.0.0"


# ---------------------------------------------------------------- solver

def binarize(g: np.ndarray) -> np.ndarray:
    """1 where the grid has its commonest colour."""
    return (g == Counter(g.ravel().tolist()).most_common(1)[0][0]).astype(np.int8)


def placements(piece: np.ndarray, master: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Every (view, row, col, colour for 1, colour for 0) where the piece sits in a view of master."""
    cols = sorted(set(piece.ravel().tolist()))
    if len(cols) > 2:
        return []
    maps = [(cols[0], cols[0])] if len(cols) == 1 else [(cols[0], cols[1]), (cols[1], cols[0])]
    h, w = piece.shape
    hits = []
    for vi, m in enumerate(d4_views(master)):
        H, W = m.shape
        if h > H or w > W:
            continue
        for a, b in maps:
            coloured = np.where(m == 1, a, b)
            for r in range(H - h + 1):
                for c in range(W - w + 1):
                    if np.array_equal(coloured[r:r + h, c:c + w], piece):
                        hits.append((vi, r, c, a, b))
    return hits


def candidate_outputs(task: Task, inp: Grid) -> list[Grid]:
    master = binarize(arr(task["train"][0]["output"]))
    views = d4_views(master)
    outs = {}
    for vi, _, _, a, b in placements(arr(inp), master):
        o = np.where(views[vi] == 1, a, b)
        outs[(o.shape, o.tobytes())] = o
    return [to_list(o) for o in outs.values()]


def solve(task: Task, inp: Grid) -> Grid:
    outs = candidate_outputs(task, inp)
    if len(outs) != 1:
        raise ValueError(f"piece has {len(outs)} distinct completions, expected exactly one")
    return outs[0]


# ---------------------------------------------------------------- generator

def sample_params(rng: np.random.Generator) -> dict:
    s = int(rng.integers(12, 21))
    square = rng.random() < 0.8
    return {
        "height": s,
        "width": s if square else int(rng.integers(12, 21)),
        "strokes": int(rng.integers(5, 13)),
        "piece_min": 5,
        "piece_max": int(rng.integers(9, 15)),
        "recolour_p": float(rng.choice([0.0, 0.3, 0.6])),
        "novel_view": bool(rng.random() < 0.5),
        "n_train": int(rng.integers(3, 6)),
        "n_test": int(rng.integers(1, 3)),
    }


def _master(rng, H, W, strokes) -> np.ndarray:
    """A two-tone line drawing: rook walks one or two cells thick, rectangle outlines and blocks."""
    m = np.zeros((H, W), dtype=np.int8)
    for _ in range(strokes):
        kind = rng.choice(["walk", "walk", "outline", "block"])
        if kind == "walk":
            r, c = int(rng.integers(H)), int(rng.integers(W))
            t = int(rng.integers(1, 3))
            for _ in range(int(rng.integers(3, 8))):
                dr, dc = [(0, 1), (0, -1), (1, 0), (-1, 0)][int(rng.integers(4))]
                for _ in range(int(rng.integers(2, 9))):
                    m[max(0, r):r + t, max(0, c):c + t] = 1
                    r, c = min(max(r + dr, 0), H - 1), min(max(c + dc, 0), W - 1)
        elif kind == "outline":
            h, w = int(rng.integers(3, H // 2 + 2)), int(rng.integers(3, W // 2 + 2))
            r, c = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
            m[r, c:c + w] = 1
            m[r + h - 1, c:c + w] = 1
            m[r:r + h, c] = 1
            m[r:r + h, c + w - 1] = 1
        else:
            h, w = int(rng.integers(2, 5)), int(rng.integers(2, 5))
            r, c = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
            m[r:r + h, c:c + w] = 1
    return m


def _asymmetric(m: np.ndarray) -> bool:
    """No turn or flip maps the master onto itself, so the view of every output is decidable. (A
    colour swap cannot map it onto itself either: the two colours have different counts.)"""
    views = d4_views(m)
    return not any(v.shape == m.shape and np.array_equal(v, m) for v in views[1:])


def _pair(rng, master, view, colours, params) -> dict | None:
    v = d4_views(master)[view]
    a, b = colours
    out = np.where(v == 1, a, b)
    H, W = out.shape
    for _ in range(40):
        h = int(rng.integers(params["piece_min"], min(params["piece_max"], H - 1) + 1))
        w = int(rng.integers(params["piece_min"], min(params["piece_max"], W - 1) + 1))
        r, c = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
        piece = out[r:r + h, c:c + w]
        if len(set(piece.ravel().tolist())) != 2:
            continue
        hits = placements(piece, master)
        if len({(x[0], x[3], x[4]) for x in hits}) == 1 and len(hits) == 1:
            return {"input": to_list(piece), "output": to_list(out)}
    return None


def generate(rng: np.random.Generator, params: dict) -> Task:
    H, W = params["height"], params["width"]
    for _ in range(200):
        master = _master(rng, H, W, params["strokes"])
        frac = master.mean()
        if not 0.25 <= frac <= 0.45:
            continue  # keep "1" the drawn minority, so the main colour is the background
        master = 1 - master  # 1 = commonest colour, matching binarize()
        if not _asymmetric(master):
            continue
        n_train, n_test = params["n_train"], params["n_test"]
        base = tuple(int(x) for x in rng.choice(10, size=2, replace=False))
        train_views = [int(v) for v in rng.choice(8, size=n_train, replace=n_train > 8)]
        if params["novel_view"]:
            spare = [v for v in range(8) if v not in train_views]
            if not spare:
                continue
            test_views = [int(rng.choice(spare)) for _ in range(n_test)]
        else:
            test_views = [int(rng.choice(train_views)) for _ in range(n_test)]
        pairs = []
        for k, view in enumerate(train_views + test_views):
            colours = base
            # without a novel view, a test answer in a seen view must still differ from every
            # train output, so it gets a colour pair of its own
            must_recolour = k >= n_train and not params["novel_view"]
            if k > 0 and (must_recolour or rng.random() < params["recolour_p"]):
                used = {tuple(sorted(set(sum(q["output"], [])))) for q in pairs}
                for _ in range(20):
                    colours = tuple(int(x) for x in rng.choice(10, size=2, replace=False))
                    if not must_recolour or tuple(sorted(colours)) not in used:
                        break
            p = _pair(rng, master, view, colours, params)
            if p is None:
                break
            pairs.append(p)
        if len(pairs) != n_train + n_test:
            continue
        task = {"train": pairs[:n_train], "test": pairs[n_train:]}
        train_outs = [p["output"] for p in task["train"]]
        if any(p["output"] in train_outs for p in task["test"]):
            continue  # a copied train output must never be the answer
        if len({repr(p["input"]) for p in pairs}) != len(pairs):
            continue
        # the master read back from train[0] must give the same answers (main colour = commonest)
        try:
            if all(solve(task, p["input"]) == p["output"] for p in pairs):
                return task
        except ValueError:
            continue
    raise RuntimeError(f"torn_picture: could not build a task for {params}")


def dial_flip_differs(task: Task, params: dict) -> bool:
    """The answer is never a train output; with novel_view, its view is one no train pair used."""
    train_outs = [p["output"] for p in task["train"]]
    if any(p["output"] in train_outs for p in task["test"]):
        return False
    if not params.get("novel_view"):
        return True
    master = binarize(arr(task["train"][0]["output"]))
    views = d4_views(master)

    def view_of(out):
        b = binarize(arr(out))
        return {i for i, v in enumerate(views) if v.shape == b.shape and np.array_equal(v, b)}
    seen = set().union(*(view_of(p["output"]) for p in task["train"]))
    return all(not (view_of(p["output"]) & seen) for p in task["test"])


FAMILY = Family(
    name="torn_picture",
    real_id="269e22fb",
    version=VERSION,
    generate=generate,
    solve=solve,
    dial_flip_differs=dial_flip_differs,
    sample_params=sample_params,
    notes="one master, D4 view x colour pair per example, unique placement; gated on 269e22fb; dial novel_view",
)
