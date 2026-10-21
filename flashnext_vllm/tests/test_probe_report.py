"""Test jobs/fnx_quality/probe_report.py on synthetic dumps: one trace corrupted from layer 2's QSA output on.
Run: python tests/test_probe_report.py"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "jobs/fnx_quality"))
import probe_report  # noqa: E402

LAYERS = [(0, "gdn"), (1, "gdn"), (2, "qsa"), (3, "gdn"), (4, "gdn"), (5, "qsa")]
rng = np.random.default_rng(0)
N = 600
TRACES = {k: rng.integers(5, 50000, N) for k in ("aaaa1111_0_a1", "bbbb2222_0_a1", "cccc3333_0_a1")}
BAD, BAD_STEP_POS, BAD_OFF = "bbbb2222_0_a1", 256, 59
BASE = {(k, L, kind): rng.random(N) + 1.0 for k in TRACES for L, t in LAYERS
        for kind in ((t,) if t == "gdn" else ("idx", "qsa")) + ("mlp", "hs")}


def site_vals(k, pos, corrupt_from):
    """Per-row values for every site key; corruption (+0.5) from site index corrupt_from on (None: none)."""
    out, idx = {}, 0
    for L, t in LAYERS:
        for kind in ((t,) if t == "gdn" else ("idx", "qsa")) + ("mlp", "hs"):
            v = BASE[(k, L, kind)][pos] + rng.normal(0, 1e-5, len(pos))
            hit = corrupt_from is not None and idx >= corrupt_from
            if kind == "idx":
                out[f"{L}.idx.sum"] = (pos * 7).astype(np.int64)
                out[f"{L}.idx.cnt"] = np.full(len(pos), 2051, dtype=np.int64)
            else:
                out[f"{L}.{kind}.norm"] = (v + (0.5 if hit else 0)).astype(np.float32)
                out[f"{L}.{kind}.proj"] = (v * 0.3).astype(np.float32)
            idx += 1
    return out


QSA2 = [f"{L}.{k}" for L, t in LAYERS for k in ((t,) if t == "gdn" else ("idx", "qsa")) + ("mlp", "hs")].index("2.qsa")


def write_pass(d: Path, batched: bool):
    d.mkdir(parents=True)
    steps = []
    chunks = [(k, s) for s in range(0, N, 256) for k in TRACES] if batched else \
        [(k, s) for k in TRACES for s in range(0, N, 256)]
    group = 3 if batched else 1
    for i in range(0, len(chunks), group):
        segs = chunks[i:i + group]
        cols = defaultdict_list()
        qsl = [0]
        for k, s in segs:
            pos = np.arange(s, min(s + 256, N))
            corrupt = batched and k == BAD and s == BAD_STEP_POS
            vals = site_vals(k, pos, None)
            if corrupt:  # rows from offset BAD_OFF on are corrupted from layer 2's QSA output
                bad = site_vals(k, pos, QSA2)
                for key in vals:
                    vals[key][BAD_OFF:] = bad[key][BAD_OFF:]
            cols["positions"].append(pos)
            cols["input_ids"].append(TRACES[k][pos])
            for key, v in vals.items():
                cols[key].append(v)
            qsl.append(qsl[-1] + len(pos))
        steps.append(({k: np.concatenate(v) for k, v in cols.items()}, np.array(qsl)))
    allcols, qs, offs, stepcol = {}, [], [0], []
    for si, (c, q) in enumerate(steps):
        for k, v in c.items():
            allcols.setdefault(k, []).append(v)
        qs.append(q)
        offs.append(offs[-1] + len(q))
        stepcol.append(np.full(len(c["positions"]), si, dtype=np.int32))
    np.savez(d / "layer_dump.npz", step=np.concatenate(stepcol), qsl=np.concatenate(qs), qsl_off=np.array(offs),
             **{k: np.concatenate(v) for k, v in allcols.items()})
    for k, ids in TRACES.items():
        np.savez(d / f"{k}.npz", ids=ids.astype(np.int32), actual=ACTUAL[k] if not batched else
                 np.where((k == BAD) & (np.arange(N) >= BAD_STEP_POS + BAD_OFF), ACTUAL[k] - 3, ACTUAL[k]))


def defaultdict_list():
    from collections import defaultdict
    return defaultdict(list)


ACTUAL = {k: rng.normal(-1, 0.3, N).astype(np.float32) for k in TRACES}


def main():
    with tempfile.TemporaryDirectory() as td:
        c4, c1 = Path(td) / "c4", Path(td) / "c1"
        write_pass(c4, True)
        write_pass(c1, False)
        buf = io.StringIO()
        sys.argv = ["probe_report.py", str(c4), str(c1)]
        with contextlib.redirect_stdout(buf):
            probe_report.main()
        out = buf.getvalue()
        print(out)
        assert "rows mapped: c4 1.000" in out and "c1 1.000" in out, out
        assert "bbbb2222_0_a1: first gross logprob index 315 (position 315)" in out, out
        assert "[('2.qsa', 197), ('none', 59)]" in out, out
        assert "offsets 59..255" in out, out
        assert "aaaa1111" not in out.split("gross rows per trace:")[1].split("\n")[0], out
    print("PROBE REPORT TEST OK")


if __name__ == "__main__":
    main()
