"""ARC-specific utilities, numpy representations, geometric transforms, and self-AIRV helpers."""

from __future__ import annotations

import copy
import json
import math
import os
import sys
from collections import Counter, defaultdict, deque
from itertools import combinations, permutations, product
from pathlib import Path
from typing import Any, Callable

import numpy as np
import scipy.ndimage as ndi


def to_list(grid: Any) -> list[list[int]]:
    if isinstance(grid, np.ndarray):
        return grid.tolist()
    if isinstance(grid, list):
        if not grid:
            return []
        if isinstance(grid[0], list):
            return [[int(c) for c in row] for row in grid]
        if isinstance(grid[0], str):
            return [[int(c) for c in row] for row in grid]
    if isinstance(grid, str):
        lines = [line.strip() for line in grid.strip().splitlines() if line.strip()]
        if not lines:
            return []
        if "," in lines[0]:
            return [[int(c.strip()) for c in line.split(",") if c.strip()] for line in lines]
        if " " in lines[0]:
            return [[int(c.strip()) for c in line.split() if c.strip()] for line in lines]
        return [[int(c) for c in line] for line in lines]
    return []


def to_np(grid: Any) -> np.ndarray:
    return np.array(to_list(grid), dtype=int)


def to_str(grid: Any) -> list[str]:
    g = to_list(grid)
    return ["".join(str(int(c)) for c in row) for row in g]


def to_space(grid: Any) -> list[str]:
    g = to_list(grid)
    return [" ".join(str(int(c)) for c in row) for row in g]


def to_comma(grid: Any) -> list[str]:
    g = to_list(grid)
    return [", ".join(str(int(c)) for c in row) for row in g]


def grid_shape(grid: Any) -> list[int] | None:
    g = to_list(grid)
    if not g or not isinstance(g, list):
        return None
    return [len(g), len(g[0]) if isinstance(g[0], list) else 0]


def is_valid_grid(grid: Any) -> bool:
    if not isinstance(grid, list) or not grid:
        return False
    if not isinstance(grid[0], list) or not grid[0]:
        return False
    width = len(grid[0])
    return all(isinstance(r, list) and len(r) == width for r in grid)


def print_grid(grid: Any, mode: str = "compact") -> None:
    g = to_list(grid)
    if mode == "space":
        print("\n".join(to_space(g)))
    elif mode == "comma":
        print("\n".join(to_comma(g)))
    else:
        print("\n".join(to_str(g)))


def print_diff(left: Any, right: Any) -> None:
    l, r = to_list(left), to_list(right)
    if grid_shape(l) != grid_shape(r):
        print(f"Shape mismatch: {grid_shape(l)} vs {grid_shape(r)}")
        return
    rows, cols = len(l), len(l[0])
    mismatches = 0
    for row in range(rows):
        l_str = "".join(str(l[row][c]) for c in range(cols))
        r_str = "".join(str(r[row][c]) for c in range(cols))
        diff_str = "".join("." if l[row][c] == r[row][c] else "X" for c in range(cols))
        diff_count = sum(1 for c in range(cols) if l[row][c] != r[row][c])
        mismatches += diff_count
        mark = f" (diff: {diff_count})" if diff_count else ""
        print(f"r{row:02d}: {l_str} | {r_str} | {diff_str}{mark}")
    print(f"Total diff cells: {mismatches}/{rows * cols} ({mismatches / max(rows * cols, 1) * 100:.1f}%)")


def show_side_by_side(left: Any, right: Any, sep: str = "   |   ") -> None:
    l, r = to_list(left), to_list(right)
    r_l, c_l = (len(l), len(l[0])) if l and l[0] else (0, 0)
    r_r, c_r = (len(r), len(r[0])) if r and r[0] else (0, 0)
    max_rows = max(r_l, r_r)
    pad_l = c_l
    print(f"{'Input (' + str(r_l) + 'x' + str(c_l) + ')':<{pad_l}}{sep}{'Output (' + str(r_r) + 'x' + str(c_r) + ')'}")
    print("-" * (pad_l + len(sep) + c_r))
    for row in range(max_rows):
        l_str = "".join(str(c) for c in l[row]) if row < r_l else " " * pad_l
        r_str = "".join(str(c) for c in r[row]) if row < r_r else ""
        print(f"{l_str:<{pad_l}}{sep}{r_str}")


def crop(grid: Any, r1: int, c1: int, r2: int, c2: int) -> list[list[int]]:
    g = to_list(grid)
    if not g:
        return []
    return [row[c1 : c2 + 1] for row in g[r1 : r2 + 1]]


def show_crop(grid: Any, r1: int, c1: int, r2: int, c2: int, mode: str = "compact") -> None:
    c = crop(grid, r1, c1, r2, c2)
    print(f"Crop [{r1}:{r2}, {c1}:{c2}] (shape {len(c)}x{len(c[0]) if c else 0}):")
    print_grid(c, mode=mode)


def color_mask(grid: Any, color: int) -> list[list[int]]:
    g = to_list(grid)
    return [[1 if cell == color else 0 for cell in row] for row in g]


def show_color_mask(grid: Any, color: int) -> None:
    m = color_mask(grid, color)
    cnt = sum(sum(r) for r in m)
    print(f"Color {color} mask (count={cnt}):")
    for row in m:
        print("".join(str(c) if c else "." for c in row))


def summary(train: list[Any] | None = None, test_input: Any | None = None) -> None:
    t = train
    ti = test_input
    if t is None:
        try:
            with open("arc_data.json", "r") as f:
                d = json.load(f)
                t = d.get("train", [])
                if ti is None:
                    ti = d.get("test_input", [])
        except Exception:
            t = []
    if t is None:
        t = []
    print(f"=== Task Summary: {len(t)} Training Pairs, 1 Test Input ===")
    for idx, p in enumerate(t):
        inp = p.get("input") if isinstance(p, dict) else p[0]
        out = p.get("output") if isinstance(p, dict) else p[1]
        sh_in = grid_shape(inp)
        sh_out = grid_shape(out)
        c_in = sorted(unique_colors(inp))
        c_out = sorted(unique_colors(out))
        diff_desc = "Same Shape" if sh_in == sh_out else f"Shape Change ({sh_in[0]}x{sh_in[1]} -> {sh_out[0]}x{sh_out[1]})"
        print(f"Pair {idx}: In {sh_in[0]}x{sh_in[1]} {c_in} -> Out {sh_out[0]}x{sh_out[1]} {c_out} | {diff_desc}")
    if ti is not None:
        sh_test = grid_shape(ti)
        c_test = sorted(unique_colors(ti)) if ti else []
        print(f"Test 0: In {sh_test[0]}x{sh_test[1]} {c_test} -> Out ?")


def show_pair(idx: int, mode: str = "side_by_side", train: list[Any] | None = None) -> None:
    t = train
    if t is None:
        try:
            with open("arc_data.json", "r") as f:
                t = json.load(f).get("train", [])
        except Exception:
            t = []
    if not t or idx >= len(t):
        print(f"Invalid pair index {idx}. Available pairs: 0..{len(t)-1 if t else 0}")
        return
    p = t[idx]
    inp = p.get("input") if isinstance(p, dict) else p[0]
    out = p.get("output") if isinstance(p, dict) else p[1]
    if mode == "side_by_side":
        print(f"=== Example {idx} (Side-by-Side) ===")
        show_side_by_side(inp, out)
    else:
        sh_in = grid_shape(inp)
        sh_out = grid_shape(out)
        print(f"=== Example {idx} Input ({sh_in[0]}x{sh_in[1]}) ===")
        print_grid(inp, mode=mode)
        print(f"=== Example {idx} Output ({sh_out[0]}x{sh_out[1]}) ===")
        print_grid(out, mode=mode)


def show_test(mode: str = "compact", test_input: Any | None = None) -> None:
    ti = test_input
    if ti is None:
        try:
            with open("arc_data.json", "r") as f:
                ti = json.load(f).get("test_input", [])
        except Exception:
            ti = []
    sh_test = grid_shape(ti)
    print(f"=== Test Input ({sh_test[0]}x{sh_test[1]}) ===")
    print_grid(ti, mode=mode)


def show_diff(idx: int, train: list[Any] | None = None) -> None:
    t = train
    if t is None:
        try:
            with open("arc_data.json", "r") as f:
                t = json.load(f).get("train", [])
        except Exception:
            t = []
    if not t or idx >= len(t):
        print(f"Invalid pair index {idx}. Available pairs: 0..{len(t)-1 if t else 0}")
        return
    p = t[idx]
    inp = p.get("input") if isinstance(p, dict) else p[0]
    out = p.get("output") if isinstance(p, dict) else p[1]
    print(f"=== Example {idx} Diff (Input vs Output) ===")
    print_diff(inp, out)


def show_all(mode: str = "compact", train: list[Any] | None = None, test_input: Any | None = None) -> None:
    summary(train=train, test_input=test_input)
    t = train
    ti = test_input
    if t is None or ti is None:
        try:
            with open("arc_data.json", "r") as f:
                d = json.load(f)
                if t is None:
                    t = d.get("train", [])
                if ti is None:
                    ti = d.get("test_input", [])
        except Exception:
            pass
    for idx in range(len(t or [])):
        print()
        show_pair(idx, mode=mode, train=t)
    print()
    show_test(mode=mode, test_input=ti)


def show_objects(grid_or_idx: Any, connectivity: int = 4, background: int = 0, train: list[Any] | None = None) -> None:
    g = None
    if isinstance(grid_or_idx, int):
        t = train
        if t is None:
            try:
                with open("arc_data.json", "r") as f:
                    t = json.load(f).get("train", [])
            except Exception:
                t = []
        if t and grid_or_idx < len(t):
            p = t[grid_or_idx]
            g = p.get("input") if isinstance(p, dict) else p[0]
            print(f"Connected objects for Pair {grid_or_idx} Input:")
    else:
        g = grid_or_idx
        print("Connected objects for Grid:")

    if g is None:
        print("No grid provided.")
        return

    objs = find_objects(g, connectivity=connectivity, background=background)
    print(f"Found {len(objs)} objects (connectivity={connectivity}, background={background}):")
    for idx, obj in enumerate(objs):
        bbox = obj["bbox"]
        h = bbox[2] - bbox[0] + 1
        w = bbox[3] - bbox[1] + 1
        print(f"  Object #{idx}: color={obj['color']} size={obj['size']} bbox=({bbox[0]},{bbox[1]} to {bbox[2]},{bbox[3]}) shape={h}x{w}")


def identity(g: Any) -> list[list[int]]:
    return [list(r) for r in to_list(g)]


def rot90(g: Any) -> list[list[int]]:
    l = to_list(g)
    return [list(r) for r in zip(*l[::-1], strict=False)]


def rot180(g: Any) -> list[list[int]]:
    l = to_list(g)
    return [row[::-1] for row in l[::-1]]


def rot270(g: Any) -> list[list[int]]:
    l = to_list(g)
    return [list(r) for r in zip(*l, strict=False)][::-1]


def hmirror(g: Any) -> list[list[int]]:
    l = to_list(g)
    return l[::-1]


def vmirror(g: Any) -> list[list[int]]:
    l = to_list(g)
    return [row[::-1] for row in l]


def dmirror(g: Any) -> list[list[int]]:
    l = to_list(g)
    return [list(r) for r in zip(*l, strict=False)]


def cmirror(g: Any) -> list[list[int]]:
    l = to_list(g)
    return [list(row) for row in zip(*(r[::-1] for r in l[::-1]), strict=False)]


GEOM_TRANSFORMS: dict[
    str,
    tuple[
        Callable[[Any], list[list[int]]],
        Callable[[Any], list[list[int]]],
    ],
] = {
    "identity": (identity, identity),
    "rot90": (rot90, rot270),
    "rot180": (rot180, rot180),
    "rot270": (rot270, rot90),
    "hmirror": (hmirror, hmirror),
    "vmirror": (vmirror, vmirror),
    "dmirror": (dmirror, dmirror),
    "cmirror": (cmirror, cmirror),
}


def all_dihedrals(grid: Any) -> dict[str, list[list[int]]]:
    g = to_list(grid)
    return {name: fwd(g) for name, (fwd, _) in GEOM_TRANSFORMS.items()}


def color_counts(grid: Any) -> Counter:
    g = to_list(grid)
    c = Counter()
    for row in g:
        c.update(row)
    return c


def unique_colors(grid: Any) -> list[int]:
    return sorted(list(color_counts(grid).keys()))


def replace_color(grid: Any, old_color: int, new_color: int) -> list[list[int]]:
    g = to_list(grid)
    return [[new_color if c == old_color else c for c in row] for row in g]


def color_map(grid: Any, mapping: dict[int, int]) -> list[list[int]]:
    g = to_list(grid)
    return [[mapping.get(c, c) for c in row] for row in g]


def bounding_box(grid: Any, background: int = 0) -> tuple[int, int, int, int] | None:
    arr = to_np(grid)
    coords = list(zip(*np.where(arr != background)))
    if not coords:
        return None
    rmin, rmax = min(r for r, c in coords), max(r for r, c in coords)
    cmin, cmax = min(c for r, c in coords), max(c for r, c in coords)
    return int(rmin), int(cmin), int(rmax), int(cmax)


def crop_to_bbox(grid: Any, background: int = 0) -> list[list[int]]:
    bbox = bounding_box(grid, background)
    if bbox is None:
        return to_list(grid)
    rmin, cmin, rmax, cmax = bbox
    g = to_list(grid)
    return [row[cmin : cmax + 1] for row in g[rmin : rmax + 1]]


def find_objects(grid: Any, connectivity: int = 4, background: int = 0) -> list[dict[str, Any]]:
    arr = to_np(grid)
    struct = ndi.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    objects = []
    unique_cols = [c for c in np.unique(arr) if c != background]
    for color in unique_cols:
        mask = arr == color
        labeled, num = ndi.label(mask, structure=struct)
        for obj_id in range(1, num + 1):
            obj_mask = labeled == obj_id
            coords = list(zip(*np.where(obj_mask)))
            rmin, rmax = min(r for r, c in coords), max(r for r, c in coords)
            cmin, cmax = min(c for r, c in coords), max(c for r, c in coords)
            obj_grid = arr[rmin : rmax + 1, cmin : cmax + 1].copy()
            obj_grid[~obj_mask[rmin : rmax + 1, cmin : cmax + 1]] = background
            objects.append(
                {
                    "color": int(color),
                    "coords": coords,
                    "size": len(coords),
                    "bbox": (int(rmin), int(cmin), int(rmax), int(cmax)),
                    "grid": obj_grid.tolist(),
                    "shape": (int(rmax - rmin + 1), int(cmax - cmin + 1)),
                }
            )
    return objects


def verify_rule(
    func: Callable[[Any], Any],
    pairs: list[dict[str, Any]] | list[tuple[Any, Any]],
    check_geom: bool = True,
    check_colors: bool = False,
) -> tuple[bool, str]:
    reports = []
    base_ok = True
    for i, p in enumerate(pairs):
        inp = p["input"] if isinstance(p, dict) else p[0]
        out = p["output"] if isinstance(p, dict) else p[1]
        try:
            res = to_list(func(inp))
            out_l = to_list(out)
            if res != out_l:
                base_ok = False
                reports.append(
                    f"Base pair {i}: MISMATCH (res shape {len(res)}x{len(res[0]) if res else 0} vs gold {len(out_l)}x{len(out_l[0]) if out_l else 0})"
                )
        except Exception as e:
            base_ok = False
            reports.append(f"Base pair {i}: ERROR {e}")

    if not base_ok:
        reports.insert(0, "FAILED on base training pairs.")
        return False, "\n".join(reports)

    reports.append(f"ALL {len(pairs)} base training pairs: PASSED")

    if check_geom:
        geom_passes = []
        for name in ["rot90", "rot180", "rot270", "hmirror", "vmirror"]:
            fwd, inv = GEOM_TRANSFORMS[name]
            geom_ok = True
            for i, p in enumerate(pairs):
                inp = p["input"] if isinstance(p, dict) else p[0]
                out = p["output"] if isinstance(p, dict) else p[1]
                t_inp = fwd(inp)
                t_out = fwd(out)
                try:
                    res = to_list(func(t_inp))
                    if res != to_list(t_out):
                        geom_ok = False
                        break
                except Exception:
                    geom_ok = False
                    break
            geom_passes.append((name, geom_ok))
        pass_names = [n for n, ok in geom_passes if ok]
        fail_names = [n for n, ok in geom_passes if not ok]
        reports.append(
            f"Geometric Invariance: {len(pass_names)}/{len(geom_passes)} passed (OK: {pass_names}, Equivariant: {len(fail_names)==0})"
        )

    return True, "\n".join(reports)


def airv_predict(
    func: Callable[[Any], Any],
    test_inp: Any,
    pairs: list[dict[str, Any]] | list[tuple[Any, Any]],
    views: list[str] = ["identity", "rot90", "rot180", "rot270"],
) -> dict[str, Any]:
    results = {}
    valid_preds = []

    for view in views:
        if view not in GEOM_TRANSFORMS:
            continue
        fwd, inv = GEOM_TRANSFORMS[view]
        all_train_ok = True
        for p in pairs:
            inp = p["input"] if isinstance(p, dict) else p[0]
            out = p["output"] if isinstance(p, dict) else p[1]
            try:
                if to_list(func(fwd(inp))) != to_list(fwd(out)):
                    all_train_ok = False
                    break
            except Exception:
                all_train_ok = False
                break

        raw_pred = None
        can_pred = None
        if all_train_ok:
            try:
                raw_pred = func(fwd(test_inp))
                can_pred = inv(raw_pred)
                valid_preds.append(can_pred)
            except Exception:
                pass
        results[view] = {"train_ok": all_train_ok, "pred": can_pred}

    counts = Counter()
    key_to_grid = {}
    first_seen = {}
    for idx, g in enumerate(valid_preds):
        k = json.dumps(to_list(g))
        if k not in key_to_grid:
            key_to_grid[k] = to_list(g)
            first_seen[k] = idx
        counts[k] += 1

    sorted_keys = sorted(counts.keys(), key=lambda k: (-counts[k], first_seen[k]))
    att1 = key_to_grid[sorted_keys[0]] if sorted_keys else None
    att2 = key_to_grid[sorted_keys[1]] if len(sorted_keys) > 1 else att1
    return {
        "attempt_1": att1,
        "attempt_2": att2,
        "views": results,
        "vote_counts": {k: counts[k] for k in sorted_keys},
        "unique_candidates": len(sorted_keys),
    }


def setup_environment(task: dict[str, Any], test_index: int, scratch_dir: Path) -> None:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    train_pairs = [
        {"input": pair.get("input"), "output": pair.get("output")}
        for pair in task.get("train", [])
    ]
    test_input = task.get("test", [])[test_index].get("input") if task.get("test") else []

    data = {
        "train": train_pairs,
        "test_input": test_input,
    }
    (scratch_dir / "arc_data.json").write_text(json.dumps(data))
