"""Test arc2vllm/reap_scores.py on the synthetic MoE checkpoint of test_repair_moe.py (needs torch + safetensors;
CPU): REAP(e) = mean over routed tokens of routing weight x expert output norm, against a per-token reference; experts
outside the mask score 0; the router rows come from the patch when one is given.
Run: python tests/test_reap_scores.py"""
import json
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arc2vllm"))
sys.path.insert(0, str(ROOT / "tests"))
import reap_scores  # noqa: E402
from test_repair_moe import E, H, KEEP, LAYERS, PRE, build_teacher  # noqa: E402


def main():
    gen = torch.Generator().manual_seed(1)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        teacher = tmp / "teacher"
        teacher.mkdir()
        ref = build_teacher(teacher, gen)
        keep = {str(l): sorted(torch.randperm(E, generator=gen)[:KEEP].tolist()) for l in range(LAYERS)}
        (tmp / "mask.json").write_text(json.dumps({"format": "arc2-keep-v1", "experts": E, "keep": keep}))
        cap = tmp / "train"
        cap.mkdir()
        xs = {}
        for l in range(LAYERS):
            xs[l] = torch.randn(300, H, generator=gen).to(torch.bfloat16)
            torch.save({"x": xs[l]}, cap / f"L{l:02d}_00000.pt")
        # layer 1's router rows from a patch (scaled, so routing differs from the teacher's sliced rows)
        rows1 = (ref[1]["router"][keep["1"]] * 3).to(torch.bfloat16)
        save_file({PRE.format(1) + "gate.weight": rows1}, str(tmp / "patch.safetensors"))
        assert reap_scores.main([str(teacher), str(cap), str(tmp / "reap.json"), "--mask", str(tmp / "mask.json"),
                                 "--patch", str(tmp / "patch.safetensors"), "--layers", "0-1", "--device", "cpu",
                                 "--batch", "128"]) == 0
        out = json.loads((tmp / "reap.json").read_text())
        for l in range(LAYERS):
            kept = keep[str(l)]
            router = (ref[l]["router"][kept] if l == 0 else rows1.float())
            s, c = torch.zeros(E, dtype=torch.float64), torch.zeros(E)
            logits = (xs[l] @ router.to(torch.bfloat16).T).float()  # bf16 routing logits, as the server and the scorer
            for x, lg in zip(xs[l].float(), logits):
                w, j = torch.softmax(lg, -1).topk(10)
                w = w / w.sum()
                for wk, jj in zip(w, j.tolist()):
                    e = kept[jj]
                    ex = ref[l]["experts"][e]
                    y = (F.silu(x @ ex["gate_proj"]) * (x @ ex["up_proj"])) @ ex["down_proj"]
                    s[e] += float(wk * y.norm())
                    c[e] += 1
            want = torch.where(c > 0, s / c.clamp(min=1), torch.zeros_like(s))
            got = torch.tensor(out["mass"][str(l)], dtype=torch.float64)
            assert out["counts"][str(l)] == c.long().tolist(), l
            assert all(got[e] == 0 for e in range(E) if e not in kept), l
            assert torch.allclose(got, want, rtol=3e-2, atol=1e-4), (l, got, want)
    print("ok")


if __name__ == "__main__":
    main()
