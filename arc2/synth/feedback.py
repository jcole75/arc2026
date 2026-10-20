"""
Author: Claude Opus 5.5
Date: 12-October-2026
PURPOSE: Turn a sandbox run of transform(grid) into (a) a verdict per training example and (b) the
    checker's reply the model reads next round. The reply copies the layout of the tool responses in
    NVIDIA's Nemotron-SFT-ARC-AGI-v1 traces ("Results: k/n training examples passed", a PASS/FAIL line
    per example with match metrics and the generated grid, then the test input's output), so a model
    later fine-tuned on those traces sees the same thing here. Failing examples are capped so one
    reply stays a few thousand tokens at most.
SRP/DRY check: Pass - scoring and wording only; running the code is sandbox.py.
"""
from __future__ import annotations

COLOR_NAMES = ["black", "blue", "red", "green", "yellow", "gray", "magenta", "orange", "sky", "brown"]


def grid_text(g) -> str:
    return "\n".join(" ".join(str(v) for v in row) for row in g)


def shape(g) -> tuple[int, int]:
    return (len(g), len(g[0]) if g else 0)


def _color_remap_match(got, want) -> tuple[float, list]:
    """Best cell accuracy after a one-to-one recolouring of got (greedy by co-occurrence)."""
    pairs: dict[tuple[int, int], int] = {}
    for ra, rb in zip(got, want):
        for a, b in zip(ra, rb):
            pairs[(a, b)] = pairs.get((a, b), 0) + 1
    used_a, used_b, mapping = set(), set(), {}
    for (a, b), n in sorted(pairs.items(), key=lambda kv: -kv[1]):
        if a not in used_a and b not in used_b:
            mapping[a] = b
            used_a.add(a)
            used_b.add(b)
    total = len(want) * len(want[0])
    hit = sum(1 for ra, rb in zip(got, want) for a, b in zip(ra, rb) if mapping.get(a, a) == b)
    changed = [(COLOR_NAMES[a], COLOR_NAMES[b]) for a, b in mapping.items() if a != b]
    return hit / total, changed


def _offset_match(got, want, max_shift: int = 6) -> tuple[float, tuple[int, int]]:
    """Best share of want's cells matched when got is shifted by up to max_shift in each direction."""
    hw, ww = shape(want)
    hg, wg = shape(got)
    best, best_off = 0.0, (0, 0)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            hit = 0
            for y in range(hw):
                yy = y + dy
                if not 0 <= yy < hg:
                    continue
                rg, rw = got[yy], want[y]
                for x in range(ww):
                    xx = x + dx
                    if 0 <= xx < wg and rg[xx] == rw[x]:
                        hit += 1
            s = hit / (hw * ww)
            if s > best:
                best, best_off = s, (dy, dx)
    return best, best_off


def compare(got, want) -> dict:
    """Metrics for one example. exact is the only one that decides anything."""
    if got == want:
        return {"exact": True, "cell_accuracy": 1.0}
    if shape(got) != shape(want):
        off, at = _offset_match(got, want)
        return {"exact": False, "cell_accuracy": 0.0, "shape_got": shape(got), "shape_want": shape(want),
                "offset_match": off, "offset": at}
    total = len(want) * len(want[0])
    diff = sum(1 for ra, rb in zip(got, want) for a, b in zip(ra, rb) if a != b)
    remap, changed = _color_remap_match(got, want)
    return {"exact": False, "cell_accuracy": (total - diff) / total, "diff_cells": diff, "total_cells": total,
            "remap_match": remap, "remap": changed}


def check_run(run: dict, train: list, n_test: int) -> dict:
    """Score a sandbox run whose grids were train inputs followed by the test inputs."""
    if "error" in run:
        return {"ran": False, "error": run["error"], "n_pass": 0, "n_train": len(train), "per_example": [],
                "test_outputs": [None] * n_test, "test_errors": [run["error"]] * n_test,
                "mean_cell_accuracy": 0.0}
    res = run["results"]
    per, n_pass, acc = [], 0, 0.0
    for ex, r in zip(train, res[:len(train)]):
        if "error" in r:
            per.append({"error": r["error"]})
            continue
        m = compare(r["ok"], ex["output"])
        m["got"] = r["ok"]
        per.append(m)
        n_pass += m["exact"]
        acc += m["cell_accuracy"]
    tests = res[len(train):]
    return {"ran": True, "n_pass": n_pass, "n_train": len(train), "per_example": per,
            "mean_cell_accuracy": acc / max(1, len(train)),
            "test_outputs": [t.get("ok") for t in tests], "test_errors": [t.get("error") for t in tests]}


def reply_text(chk: dict, max_fail_grids: int = 2, max_grid_cells: int = 400) -> str:
    """The checker's message to the model, in the layout of NVIDIA's arc_python_executor replies."""
    if not chk["ran"]:
        return "❌ Code failed to run:\n" + chk["error"]
    n, k = chk["n_train"], chk["n_pass"]
    test_ok = all(t is not None for t in chk["test_outputs"])
    lines = [f"🎉 All {n} training examples PASSED!" if k == n else f"Results: {k}/{n} training examples passed"]
    shown = 0
    for i, m in enumerate(chk["per_example"], 1):
        if "error" in m:
            lines.append(f"Example {i}: ❌ ERROR\n{m['error'].rstrip()}")
            continue
        if m["exact"]:
            lines.append(f"Example {i}: ✅ PASS (shape: {shape(m['got'])})")
            continue
        lines.append(f"Example {i}: ❌ FAIL")
        if "shape_got" in m:
            lines.append(f"  exact_match: 0.000 - Boards have different shapes: {m['shape_got']} vs {m['shape_want']}"
                         f" (yours vs expected)")
            lines.append(f"  spatial_offset_match: {m['offset_match']:.3f} - Best match at offset {m['offset']}")
        else:
            lines.append(f"  exact_match: 0.000 - Boards differ in {m['diff_cells']} out of {m['total_cells']} cells")
            lines.append(f"  cell_accuracy: {m['cell_accuracy']:.3f} - Cell accuracy: "
                         f"{m['total_cells'] - m['diff_cells']}/{m['total_cells']} cells correct")
            remap = (f"{m['remap_match']:.3f} - Best match with color remapping: {100 * m['remap_match']:.1f}%"
                     + (f". Remapped: {m['remap']}" if m["remap"] else ""))
            lines.append(f"  color_permutation_match: {remap}")
        if shown < max_fail_grids and len(m["got"]) * len(m["got"][0]) <= max_grid_cells:
            lines.append("  Generated output:\n" + grid_text(m["got"]))
            shown += 1
    lines.append("")
    lines.append("Test input execution:")
    for j, (g, e) in enumerate(zip(chk["test_outputs"], chk["test_errors"]), 1):
        tag = f"Test {j}: " if len(chk["test_outputs"]) > 1 else ""
        if g is None:
            lines.append(f"  {tag}❌ ERROR on the test input\n{(e or '').rstrip()}")
        elif len(g) * len(g[0]) <= max_grid_cells:
            lines.append(f"  {tag}Generated output (shape: {shape(g)}):\n{grid_text(g)}")
        else:
            lines.append(f"  {tag}Generated output (shape: {shape(g)})")
    if k == n and not test_ok:
        lines.append("\nEvery training example passes, but the program fails on the test input. Make it general "
                     "enough to handle the test input and call arc_python_executor again.")
    return "\n".join(lines)
