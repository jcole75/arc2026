"""A transformer whose weights are written by hand, not trained, that solves ARC tasks in-context.

Weight-space programming in the sense of the MIT/OfficeChai write-up: every
matrix below is set analytically.  The forward pass is a plain residual
transformer (embedding -> [attention, ReLU MLP] blocks -> linear readout) with
no task-specific Python logic.  The model reads all demonstration pairs plus
the test input, picks the first rule in a fixed library whose index map and
global color map agree with every demonstration, and writes the test output.

Rule library (41 rules): the 8 dihedral transforms, 15 tilings, 15
up-scalings and 3 mirror tilings, each composed with an in-context color map.

Token layout: one token per cell of every demonstration input/output grid and
the test input grid, a 30x30 test-output canvas, and one null token used as the
"no match" attention sink.  Positional features (row, column, grid size of the
pair's input grid, own grid size) are given in the embedding, as segment and
2-D position encodings.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

G = 30          # max grid side
NC = 10         # colors
MAXP = 12       # max pairs (demos + test)
BETA = 50.0     # attention sharpness


# ----------------------------------------------------------------------------- rules
def _d4(k):
    return [lambda a: a, lambda a: np.rot90(a, 1), lambda a: np.rot90(a, 2), lambda a: np.rot90(a, 3),
            lambda a: a[::-1], lambda a: a[:, ::-1], lambda a: a.T, lambda a: np.rot90(a, 2).T][k]


def _rules():
    rules = [(f"d4_{k}", _d4(k)) for k in range(8)]
    for a in (1, 2, 3, 4):
        for b in (1, 2, 3, 4):
            if a * b > 1:
                rules.append((f"tile_{a}x{b}", lambda x, a=a, b=b: np.tile(x, (a, b))))
                rules.append((f"up_{a}x{b}", lambda x, a=a, b=b: np.kron(x, np.ones((a, b), dtype=x.dtype))))

    def m4(x):
        top = np.hstack([x, x[:, ::-1]])
        return np.vstack([top, top[::-1]])
    rules += [("mirror_h", lambda x: np.hstack([x, x[:, ::-1]])),
              ("mirror_v", lambda x: np.vstack([x, x[::-1]])), ("mirror_4", m4)]
    return rules


RULES = _rules()
K = len(RULES)


def _rule_tables(f):
    """Express a rule's index map as separable lookup tables.

    Returns (row_src, col_src, size) where row_src = (u, s, T) means
    src_row = T[u_value, s_value] with u in {'r','c'} and s in {'H','W'}
    (T entry -1 = undefined), and size maps (H, W) -> output (H', W').
    """
    cols = {k: [] for k in ("r", "c", "H", "W", "row", "col")}
    out_axis = {}
    for H in range(1, G + 1):
        for W in range(1, G + 1):
            y = f(np.arange(H * W).reshape(H, W))
            out_axis[(H, W)] = y.shape
            y = y[:G, :G]
            r, c = np.indices(y.shape)
            for name, v in (("r", r), ("c", c), ("H", np.full_like(r, H)), ("W", np.full_like(r, W)),
                            ("row", y // W), ("col", y % W)):
                cols[name].append(v.ravel())
    cols = {k: np.concatenate(v) for k, v in cols.items()}
    found = {}
    for which in ("row", "col"):
        for u in ("r", "c"):
            for s in ("H", "W"):
                T = -np.ones((G, G + 1), dtype=int)
                T[cols[u], cols[s]] = cols[which]
                if (T[cols[u], cols[s]] == cols[which]).all():
                    found[which] = (u, s, T)
                    break
            if which in found:
                break
        assert which in found, "rule is not separable"
    return found["row"], found["col"], out_axis


# ----------------------------------------------------------------------------- residual layout
class Layout:
    def __init__(self):
        self.n = 0
        self.s = {}

    def add(self, name, size):
        self.s[name] = slice(self.n, self.n + size)
        self.n += size

    def __getitem__(self, name):
        return self.s[name]


def build_layout():
    L = Layout()
    for name, size in [("const", 1), ("is_in", 1), ("is_dout", 1), ("is_canvas", 1), ("is_null", 1),
                       ("color", NC), ("in_row", G), ("in_col", G), ("in_pair", MAXP), ("out_pair", MAXP),
                       ("row", G), ("col", G), ("srcH", G + 1), ("srcW", G + 1), ("ownH", G + 1), ("ownW", G + 1)]:
        L.add(name, size)
    for k in range(K):
        for name, size in [("srow", G), ("scol", G), ("Hk", G + 1), ("Wk", G + 1), ("sc", NC + 1),
                           ("m", NC + 1), ("err", 1), ("E", 1), ("valid", 1), ("sel", 1)]:
            L.add(f"{name}{k}", size)
    L.add("out", NC + 1)  # 10 colors + pad
    return L


# ----------------------------------------------------------------------------- weights
def build_weights():
    L = build_layout()
    D = L.n
    rng = lambda sl: range(sl.start, sl.stop)
    blocks = []

    # Block 1 (MLP only): index-map lookups and output-size one-hots for every rule.
    pair_units = {}  # (u, s, i, j) -> hidden index
    W1, W2, b1 = [], [], []

    def unit(in_terms, bias):
        v = np.zeros(D); [v.__setitem__(i, v[i] + w) for i, w in in_terms]
        W1.append(v); b1.append(bias); W2.append(np.zeros(D))
        return len(W1) - 1

    feat = {"r": L["row"], "c": L["col"], "H": L["srcH"], "W": L["srcW"]}
    for u in ("r", "c"):
        for s in ("H", "W"):
            for i in range(G):
                for j in range(1, G + 1):
                    pair_units[(u, s, i, j)] = unit([(feat[u].start + i, 1.0), (feat[s].start + j, 1.0)], -1.0)
    size_units = {}
    for s in ("H", "W"):
        for j in range(1, G + 1):
            size_units[(s, j)] = unit([(feat[s].start + j, 1.0)], 0.0)
    for k, (_, f) in enumerate(RULES):
        (ur, sr, Tr), (uc, scc, Tc), out_axis = _rule_tables(f)
        for (u, s, T, dst) in ((ur, sr, Tr, L[f"srow{k}"]), (uc, scc, Tc, L[f"scol{k}"])):
            for i in range(G):
                for j in range(1, G + 1):
                    if T[i, j] >= 0:
                        W2[pair_units[(u, s, i, j)]][dst.start + T[i, j]] += 1.0
        # output size: H' depends on one of (H, W) only for every rule in the library
        for axis, name in ((0, "Hk"), (1, "Wk")):
            for s in ("H", "W"):
                tab = {}
                ok = True
                for (H, W), shp in out_axis.items():
                    key = H if s == "H" else W
                    if tab.setdefault(key, shp[axis]) != shp[axis]:
                        ok = False
                        break
                if ok:
                    break
            for j, v in tab.items():
                if v <= G:
                    W2[size_units[(s, j)]][L[f"{name}{k}"].start + v] += 1.0
    blocks.append({"mlp": (np.array(W1).T, np.array(b1), np.array(W2))})

    # Block 2 (attention): head k gathers the source cell color under rule k.
    heads = []
    for k in range(K):
        dq = 2 * G + MAXP + 1
        Wq, Wk, Wv = np.zeros((D, dq)), np.zeros((D, dq)), np.zeros((D, NC + 1))
        for i in range(G):
            Wq[L[f"srow{k}"].start + i, i] = BETA
            Wq[L[f"scol{k}"].start + i, G + i] = BETA
            Wk[L["in_row"].start + i, i] = 1
            Wk[L["in_col"].start + i, G + i] = 1
        for p in range(MAXP):
            Wq[L["out_pair"].start + p, 2 * G + p] = BETA
            Wk[L["in_pair"].start + p, 2 * G + p] = 1
        Wq[L["const"].start, dq - 1] = BETA
        Wk[L["is_null"].start, dq - 1] = 2.5
        for c in range(NC):
            Wv[L["color"].start + c, c] = 1
        Wv[L["is_null"].start, NC] = 1
        Wo = np.zeros((NC + 1, D))
        for c in range(NC + 1):
            Wo[c, L[f"sc{k}"].start + c] = 1
        heads.append((Wq, Wk, Wv, Wo))
    blocks.append({"attn": heads})

    # Block 3 (attention): head k estimates the color map P(out color | source color) from demos.
    heads = []
    for k in range(K):
        Wq, Wk, Wv = np.zeros((D, NC + 1)), np.zeros((D, NC + 1)), np.zeros((D, NC + 1))
        for c in range(NC):
            Wq[L[f"sc{k}"].start + c, c] = BETA
            Wk[L[f"sc{k}"].start + c, c] = 1
            Wv[L["color"].start + c, c] = 1
        Wq[L["const"].start, NC] = BETA
        for name in ("is_in", "is_canvas"):
            Wk[L[name].start, NC] = -10
        Wk[L["is_null"].start, NC] = 0.5
        Wv[L["is_null"].start, NC] = 1
        Wo = np.zeros((NC + 1, D))
        for c in range(NC + 1):
            Wo[c, L[f"m{k}"].start + c] = 1
        heads.append((Wq, Wk, Wv, Wo))
    # Block 3 MLP: per-demo-cell error of rule k (color map disagreement + size mismatch).
    W1, b1, W2 = [], [], []

    def unit3(terms, bias, outs):
        v = np.zeros(D)
        for i, w in terms:
            v[i] += w
        o = np.zeros(D)
        for i, w in outs:
            o[i] += w
        W1.append(v); b1.append(bias); W2.append(o)

    for k in range(K):
        e = L[f"err{k}"].start
        unit3([(L["is_dout"].start, 1)], 0, [(e, 3)])
        for c in range(NC):
            unit3([(L[f"m{k}"].start + c, 1), (L["color"].start + c, 1)], -1, [(e, -1)])
        for j in range(G + 1):
            unit3([(L[f"Hk{k}"].start + j, 1), (L["ownH"].start + j, 1)], -1, [(e, -1)])
            unit3([(L[f"Wk{k}"].start + j, 1), (L["ownW"].start + j, 1)], -1, [(e, -1)])
    blocks.append({"attn": heads, "mlp": (np.array(W1).T, np.array(b1), np.array(W2))})

    # Block 4: every token averages the per-cell errors over all demo output cells.
    Wq, Wk, Wv = np.zeros((D, 1)), np.zeros((D, 1)), np.zeros((D, K))
    Wq[L["const"].start, 0] = BETA
    Wk[L["const"].start, 0] = -10
    Wk[L["is_dout"].start, 0] = 11
    Wo = np.zeros((K, D))
    for k in range(K):
        Wv[L[f"err{k}"].start, k] = 1
        Wo[k, L[f"E{k}"].start] = 1
    W1, b1, W2 = [], [], []
    for k in range(K):  # valid_k = relu(1 - 2e4 * E_k)
        unit3([(L[f"E{k}"].start, -2e4), (L["const"].start, 1)], 0, [(L[f"valid{k}"].start, 1)])
    blocks.append({"attn": [(Wq, Wk, Wv, Wo)], "mlp": (np.array(W1).T, np.array(b1), np.array(W2))})

    # Block 5: sel_k = relu(valid_k - sum_{j<k} valid_j)  (first consistent rule wins).
    W1, b1, W2 = [], [], []
    for k in range(K):
        unit3([(L[f"valid{k}"].start, 1)] + [(L[f"valid{j}"].start, -1) for j in range(k)], 0,
              [(L[f"sel{k}"].start, 1)])
    blocks.append({"mlp": (np.array(W1).T, np.array(b1), np.array(W2))})

    # Block 6: write the answer: mapped color, identity for unseen colors, pad outside the grid.
    W1, b1, W2 = [], [], []
    o = L["out"].start
    for k in range(K):
        for c in range(NC):
            unit3([(L[f"m{k}"].start + c, 1), (L[f"sel{k}"].start, 1)], -1, [(o + c, 1)])
            unit3([(L[f"sc{k}"].start + c, 1), (L[f"m{k}"].start + NC, 1), (L[f"sel{k}"].start, 1)], -2,
                  [(o + c, 1)])
        unit3([(L[f"sc{k}"].start + NC, 1), (L[f"sel{k}"].start, 1)], -1, [(o + NC, 1)])
    blocks.append({"mlp": (np.array(W1).T, np.array(b1), np.array(W2))})

    W_out = np.zeros((D, NC + 1))
    for c in range(NC + 1):
        W_out[o + c, c] = 1
    return L, blocks, W_out


# ----------------------------------------------------------------------------- model
class HandWrittenTransformer:
    def __init__(self, device="cpu"):
        self.L, blocks, W_out = build_weights()
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
        self.blocks = []
        for b in blocks:
            nb = {}
            if "attn" in b:
                nb["attn"] = [tuple(t(m) for m in h) for h in b["attn"]]
            if "mlp" in b:
                nb["mlp"] = tuple(t(m) for m in b["mlp"])
            self.blocks.append(nb)
        self.W_out = t(W_out)
        self.device = device

    def n_params(self):
        n = self.W_out.numel()
        for b in self.blocks:
            for h in b.get("attn", []):
                n += sum(m.numel() for m in h)
            n += sum(m.numel() for m in b.get("mlp", ()))
        return n

    def embed(self, task, test_index=0):
        L = self.L
        rows = []

        def tok(**f):
            v = np.zeros(L.n, dtype=np.float32)
            v[L["const"].start] = 1
            for name, idx in f.items():
                if isinstance(idx, bool):
                    v[L[name].start] = float(idx)
                else:
                    v[L[name].start + idx] = 1
            rows.append(v)

        tok(is_null=True)
        pairs = [(np.array(p["input"]), np.array(p["output"])) for p in task["train"]]
        pairs.append((np.array(task["test"][test_index]["input"]), None))
        for p, (x, y) in enumerate(pairs):
            H, W = x.shape
            for r in range(H):
                for c in range(W):
                    tok(is_in=True, color=int(x[r, c]), in_row=r, in_col=c, in_pair=p, srcH=H, srcW=W)
            if y is not None:
                for r in range(y.shape[0]):
                    for c in range(y.shape[1]):
                        tok(is_dout=True, color=int(y[r, c]), out_pair=p, row=r, col=c, srcH=H, srcW=W,
                            ownH=y.shape[0], ownW=y.shape[1])
            else:
                for r in range(G):
                    for c in range(G):
                        tok(is_canvas=True, out_pair=p, row=r, col=c, srcH=H, srcW=W)
        return torch.tensor(np.stack(rows), device=self.device)

    @torch.no_grad()
    def forward(self, x, chunk=2048):
        for b in self.blocks:
            if "attn" in b:
                delta = torch.zeros_like(x)
                for Wq, Wk, Wv, Wo in b["attn"]:
                    k, v = x @ Wk, x @ Wv
                    for s in range(0, x.shape[0], chunk):
                        q = x[s:s + chunk] @ Wq
                        a = torch.softmax(q @ k.T, dim=-1)
                        delta[s:s + chunk] += (a @ v) @ Wo
                x = x + delta
            if "mlp" in b:
                W1, b1, W2 = b["mlp"]
                x = x + torch.relu(x @ W1 + b1) @ W2
        return x @ self.W_out

    def solve(self, task, test_index=0):
        x = self.embed(task, test_index)
        logits = self.forward(x)
        canvas = logits[-G * G:].reshape(G, G, NC + 1)
        if canvas.max() < 0.5:
            return None  # no rule in the library fits the demonstrations
        cls = canvas.argmax(-1).cpu().numpy()
        filled = cls < NC
        if not filled.any():
            return None
        h = int(np.where(filled.any(1))[0].max()) + 1
        w = int(np.where(filled.any(0))[0].max()) + 1
        return cls[:h, :w].tolist()


def max_tokens_ok(task):
    n = 1 + G * G + sum(np.array(p["input"]).size + np.array(p["output"]).size for p in task["train"])
    return len(task["train"]) < MAXP and n < 20000


def main(ch_path, sol_path, limit=None):
    ch, sol = json.load(open(ch_path)), json.load(open(sol_path))
    model = HandWrittenTransformer("cuda" if torch.cuda.is_available() and "--cuda" in sys.argv else "cpu")
    print(f"hand-written transformer: {model.n_params():,} weights, residual width {model.L.n}, "
          f"{len(model.blocks)} blocks, {K} rules")
    tasks = list(ch.items())[: int(limit) if limit else None]
    solved, answered, items = [], 0, 0
    for tid, task in tasks:
        ok_task = True
        for i, y in enumerate(sol[tid]):
            items += 1
            pred = model.solve(task, i) if max_tokens_ok(task) else None
            answered += pred is not None
            good = pred == y
            ok_task &= good
            if good:
                solved.append(f"{tid}[{i}]")
    print(f"{ch_path}: tasks={len(tasks)} items={items} answered={answered} correct_items={len(solved)}")
    print("  correct:", " ".join(solved))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(*args)
