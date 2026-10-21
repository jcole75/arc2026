"""Synthetic-routing test for arc2vllm/make_uneven_masks.py. Run: python tests/test_make_uneven_masks.py"""
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arc2vllm"))
import make_uneven_masks as mum  # noqa: E402


def zipf_layer(alpha, seed, jitter):
    r = random.Random(seed)
    order = list(range(512))
    r.shuffle(order)
    mass, counts = [0.0] * 512, [0] * 512
    for rank, e in enumerate(order):
        m = 1.0 / (rank + 1) ** alpha * (1 - jitter + 2 * jitter * r.random())
        mass[e], counts[e] = m * 1e4, int(m * 2e4) + 1
    return mass, counts


def main():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        usage = {"format": "arc2-routing-v1", "mass": {}, "counts": {}}
        jack = {"splits": {"usage": {}, "heldout": {}}}
        for l in range(48):
            alpha = 0.6 + 0.9 * (l % 7) / 6  # flatness varies by layer
            m, c = zipf_layer(alpha, l, 0.2)
            usage["mass"][str(l)], usage["counts"][str(l)] = m, c
            jack["splits"]["usage"][str(l)] = {"mass": m, "counts": c}
            hm, hc = zipf_layer(alpha, l, 0.3)
            jack["splits"]["heldout"][str(l)] = {"mass": hm, "counts": hc}
        (td / "usage.json").write_text(json.dumps(usage))
        (td / "jack.json").write_text(json.dumps(jack))
        for src in ("usage.json", "jack.json"):
            out = td / f"out_{src}"
            assert mum.main([str(td / src), "--keep", "104", "--front", "0,1", "--out", str(out)]) == 0
            for name in ("keep104_uniform", "keep104_tau", "keep104_tau_front1"):
                m = json.loads((out / f"{name}.json").read_text())
                k = m["kept_per_layer"]
                assert sum(k) == 104 * 48 and all(x % 4 == 0 and 32 <= x <= 512 for x in k), name
                assert all(sorted(m["keep"][str(l)]) == m["keep"][str(l)] and len(set(m["keep"][str(l)])) == k[l]
                           for l in range(48))
            rep = {r["name"]: r for r in json.loads((out / "keep104_report.json").read_text())}
            assert rep["keep104_tau"]["usage_kept_share_min"] > rep["keep104_uniform"]["usage_kept_share_min"]
            assert rep["keep104_tau"]["usage_kept_share_mean"] >= rep["keep104_uniform"]["usage_kept_share_mean"]
            front = rep["keep104_tau_front1"]["kept_per_layer"]
            assert sum(front[:8]) > sum(rep["keep104_tau"]["kept_per_layer"][:8]), "front weight keeps more early"
            if src == "jack.json":
                assert "heldout_kept_share_mean" in rep["keep104_tau"]
        # uniform top-K keeps exactly the K highest-mass experts
        m = json.loads((td / "out_usage.json" / "keep104_uniform.json").read_text())
        top = sorted(range(512), key=lambda e: -usage["mass"]["0"][e])[:104]
        assert m["keep"]["0"] == sorted(top)
    print("test_make_uneven_masks: OK")


if __name__ == "__main__":
    main()
