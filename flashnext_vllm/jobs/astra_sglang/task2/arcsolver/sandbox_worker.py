"""Bounded disposable Python worker. Receives examples, never evaluation answers.

This is a practical accidental-code guard, not an adversarial security boundary.
The notebook has no network; API experiment workers receive no credentials.
"""
import ast
import builtins
import collections
import contextlib
import copy
import io
import json
import math
import resource
import sys
import traceback

import numpy as np
from scipy import ndimage

resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2, 1024**2))
resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
ALLOWED = {"numpy", "scipy", "collections", "itertools", "functools", "math", "copy", "heapq",
           "bisect", "statistics", "random", "re", "json", "operator", "fractions", "decimal", "typing", "dataclasses"}
BLOCKED = {"open", "exec", "eval", "compile", "input", "breakpoint", "__import__", "globals",
           "locals", "vars", "getattr", "setattr", "delattr", "memoryview"}


def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED:
        raise ImportError("Only numpy, scipy, and common pure Python math/collection modules are allowed")
    return builtins.__import__(name, globals, locals, fromlist, level)


def check(code):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and (node.id in BLOCKED or node.id.startswith("__")):
            raise ValueError(f"Unavailable name: {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in {
                "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt", "fromfile", "tofile", "memmap", "ctypes"}):
            raise ValueError(f"Unavailable attribute: {node.attr}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(n.split(".")[0] not in ALLOWED for n in names):
                raise ValueError("Import outside allowed modules")
    return tree


def components(grid, background=0, diagonal=False, same_color=True):
    """Objects with color, size, bbox=(r0,c0,r1,c1), pixels, and cropped grid."""
    a = np.asarray(grid)
    seen = np.zeros(a.shape, bool)
    ans = []
    neighbors = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                 if (dr or dc) and (diagonal or abs(dr)+abs(dc) == 1)]
    for r, c in np.ndindex(a.shape):
        if seen[r, c] or a[r, c] == background:
            continue
        color = int(a[r, c]); stack = [(r, c)]; seen[r, c] = True; cells = []
        while stack:
            p, q = stack.pop(); cells.append((p, q))
            for dr, dc in neighbors:
                x, y = p+dr, q+dc
                if (0 <= x < a.shape[0] and 0 <= y < a.shape[1] and not seen[x, y]
                        and a[x, y] != background and (not same_color or a[x, y] == color)):
                    seen[x, y] = True; stack.append((x, y))
        rr, cc = zip(*cells); r0, c0, r1, c1 = min(rr), min(cc), max(rr)+1, max(cc)+1
        crop = np.full((r1-r0, c1-c0), background, dtype=int)
        for x,y in cells: crop[x-r0,y-c0] = a[x,y]
        ans.append(dict(color=color, size=len(cells), bbox=(r0,c0,r1,c1), pixels=cells, grid=crop))
    return ans


def base_namespace():
    safe = {k: v for k, v in vars(builtins).items() if k not in BLOCKED and not k.startswith("_")}
    safe["__import__"] = safe_import
    safe["__build_class__"] = builtins.__build_class__
    return {"__builtins__": safe, "__name__": "candidate", "np": np, "ndimage": ndimage,
            "components": components, "Counter": collections.Counter, "defaultdict": collections.defaultdict,
            "deque": collections.deque, "math": math, "copy": copy}


def grid(value):
    a = np.asarray(value)
    if a.ndim != 2 or not all(1 <= s <= 30 for s in a.shape):
        raise ValueError(f"Expected a 2D grid with dimensions 1..30, got {a.shape}")
    if not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all() or not ((a >= 0) & (a <= 9) & (a == np.floor(a))).all():
        raise ValueError("Grid values must be integer colors 0..9")
    return a.astype(int).tolist()


class CappedOutput(io.StringIO):
    def write(self, text):
        room = max(0, 10000 - self.tell())
        super().write(text[:room])
        return len(text)


task = json.loads(sys.stdin.readline())
namespace = base_namespace()
namespace.update(train=[{k: np.array(v, dtype=int) for k, v in p.items()} for p in task["train"]],
                 test=[np.array(p["input"], dtype=int) for p in task["test"]])
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    capture = CappedOutput()
    try:
        req = json.loads(line)
        tree = check(req["code"])
        with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
            if req["kind"] == "python":
                exec(compile(tree, "<explore>", "exec"), namespace)
                ans = {"text": capture.getvalue() or "(No output; use print to inspect results.)"}
            else:
                ns = base_namespace()
                exec(compile(tree, "<transform>", "exec"), ns)
                transform = ns.get("transform")
                if not callable(transform):
                    raise ValueError("Define transform(grid) in the submitted source")
                outputs = []
                for pair in task["train"] + task["test"]:
                    try:
                        outputs.append({"output": grid(transform(copy.deepcopy(pair["input"])))})
                    except BaseException as e:
                        frames=[f'{frame.name} line {frame.lineno}' for frame in traceback.extract_tb(e.__traceback__)
                                if frame.filename=='<transform>']
                        where='; '+', '.join(frames[-3:]) if frames else ''
                        outputs.append({"error": (f"{type(e).__name__}: {e}"+where)[:700]})
                ans = {"results": outputs}
    except BaseException:
        ans = {"error": traceback.format_exc(limit=3)[-2000:], "text": capture.getvalue()}
    print(json.dumps(ans), flush=True)
