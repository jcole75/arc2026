"""Count ARC tasks solvable by index-map + global color-map rules (no NN).

Gives the ceiling for a hand-written transformer that implements these rules.
"""
import json, sys
import numpy as np

D4 = [lambda a: a, lambda a: np.rot90(a, 1), lambda a: np.rot90(a, 2), lambda a: np.rot90(a, 3),
      lambda a: a[::-1], lambda a: a[:, ::-1], lambda a: a.T, lambda a: np.rot90(a, 2).T]

def candidates(x):
    """Yield (name, grid) for each index-map family applied to x."""
    for k, f in enumerate(D4):
        yield f"d4_{k}", f(x)
    for a in (1, 2, 3, 4):
        for b in (1, 2, 3, 4):
            if a * b > 1:
                yield f"tile_{a}x{b}", np.tile(x, (a, b))
                yield f"up_{a}x{b}", np.kron(x, np.ones((a, b), dtype=x.dtype))
    # mirror tilings (2x2 kaleidoscope variants)
    yield "mirror_h", np.hstack([x, x[:, ::-1]])
    yield "mirror_v", np.vstack([x, x[::-1]])
    top = np.hstack([x, x[:, ::-1]])
    yield "mirror_4", np.vstack([top, top[::-1]])

def fit(task):
    pairs = [(np.array(p["input"]), np.array(p["output"])) for p in task["train"]]
    names = [n for n, _ in candidates(pairs[0][0])]
    for name in names:
        cmap, ok = {}, True
        for x, y in pairs:
            g = dict(candidates(x))[name]
            if g.shape != y.shape:
                ok = False; break
            for c_in, c_out in zip(g.ravel(), y.ravel()):
                if cmap.setdefault(int(c_in), int(c_out)) != c_out:
                    ok = False; break
            if not ok: break
        if ok:
            return name, cmap
    return None

def main(ch_path, sol_path):
    ch, sol = json.load(open(ch_path)), json.load(open(sol_path))
    solved, fitted = [], 0
    for tid, task in ch.items():
        r = fit(task)
        if r is None: continue
        fitted += 1
        name, cmap = r
        good = True
        for t, y in zip(task["test"], sol[tid]):
            g = dict(candidates(np.array(t["input"])))[name]
            pred = np.vectorize(lambda c: cmap.get(int(c), int(c)))(g)
            good &= pred.shape == np.array(y).shape and (pred == np.array(y)).all()
        if good: solved.append((tid, name))
    print(f"{ch_path}: tasks={len(ch)} fit_demos={fitted} solved={len(solved)}")
    for s in solved: print("  ", *s)

if __name__ == "__main__":
    main(*sys.argv[1:3])
