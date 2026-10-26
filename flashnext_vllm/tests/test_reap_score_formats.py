"""CPU test of arc2vllm/reap_score.py on two fake checkpoints (2026-10-26):
- Qwen4Exp / Albucino style: auto_gptq W4 experts (qweight / qzeros stored 7 / scales), "shared_expert" + sigmoid "shared_expert_gate";
- DeepSeek / dots3-note-prev style: FP8 block experts (weight / weight_scale_inv, block 128), ungated "shared_experts" in FP8,
  config n_routed_experts + quantization_config.weight_block_size.
For each: the captured MoE output y is built from the exact dequantised weights, so reap_score's reconstruction must match it
(rel err ~ bf16 rounding) and its REAP sums must equal a direct computation.

    python flashnext_vllm/tests/test_reap_score_formats.py   (torch + safetensors, CPU)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

TOOL = Path(__file__).resolve().parents[1] / "arc2vllm" / "reap_score.py"
H, I, E, K, L, T = 256, 128, 6, 2, 2, 40   # hidden, expert inter, experts, top-k, layers (layer 0 dense), tokens
g = torch.Generator().manual_seed(0)


def w4_pack(w):
    """w [out, in] -> auto_gptq (qweight [in/8, out] int32, qzeros [in/128, out/8] int32 stored 7, scales [in/128, out] fp16), deq."""
    out_f, in_f = w.shape
    wt = w.t().contiguous()                                   # [in, out]
    gr = wt.reshape(in_f // 128, 128, out_f)
    scale = (gr.abs().amax(1) / 7).clamp_min(1e-8)            # [groups, out]
    q = (torch.round(gr / scale[:, None]) + 8).clamp(0, 15).to(torch.int32).reshape(in_f, out_f)
    deq = ((q.reshape(in_f // 128, 128, out_f) - 8) * scale[:, None].half().float()).reshape(in_f, out_f).t()
    qw = torch.zeros(in_f // 8, out_f, dtype=torch.int32)
    for i in range(8):
        qw |= q[i::8] << (4 * i)
    z = torch.full((in_f // 128, out_f), 7, dtype=torch.int32)
    qz = torch.zeros(in_f // 128, out_f // 8, dtype=torch.int32)
    for i in range(8):
        qz |= z[:, i::8] << (4 * i)
    return {"qweight": qw, "qzeros": qz, "scales": scale.half()}, deq


def fp8_block(w):
    """w [out, in] -> (fp8 weight, scale_inv [out/128, in/128] fp32), deq."""
    out_f, in_f = w.shape
    b = w.reshape(out_f // 128, 128, in_f // 128, 128)
    s = (b.abs().amax((1, 3)) / 448).clamp_min(1e-8)
    q = (b / s[:, None, :, None]).to(torch.float8_e4m3fn)
    deq = (q.float() * s[:, None, :, None]).reshape(out_f, in_f)
    return q.reshape(out_f, in_f), s.float(), deq


def build(root: Path, style: str):
    root.mkdir(parents=True)
    t, wm, deq = {}, {}, {}
    pre = "model.language_model.layers." if style == "w4" else "model.layers."
    for li in range(1, L):
        base = f"{pre}{li}.mlp."
        for e in range(E):
            for p, (o, i_) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
                w = torch.randn(o, i_, generator=g) * 0.05
                if style == "w4":
                    parts, d = w4_pack(w)
                    for k, v in parts.items():
                        t[f"{base}experts.{e}.{p}.{k}"] = v
                else:
                    q, s, d = fp8_block(w)
                    t[f"{base}experts.{e}.{p}.weight"], t[f"{base}experts.{e}.{p}.weight_scale_inv"] = q, s
                deq[(li, e, p)] = d.to(torch.bfloat16).float()
        sh = "shared_expert" if style == "w4" else "shared_experts"
        for p, (o, i_) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
            w = torch.randn(o, i_, generator=g) * 0.05
            if style == "w4":
                t[f"{base}{sh}.{p}.weight"] = w.to(torch.bfloat16)
                deq[(li, "sh", p)] = w.to(torch.bfloat16).float()
            else:
                q, s, d = fp8_block(w)
                t[f"{base}{sh}.{p}.weight"], t[f"{base}{sh}.{p}.weight_scale_inv"] = q, s
                deq[(li, "sh", p)] = d.to(torch.bfloat16).float()
        if style == "w4":
            gw = torch.randn(1, H, generator=g) * 0.05
            t[f"{base}shared_expert_gate.weight"] = gw.to(torch.bfloat16)
            deq[(li, "gate")] = gw.to(torch.bfloat16).float()
    save_file(t, str(root / "model-00001.safetensors"))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model-00001.safetensors" for n in t}}))
    tc = {"num_hidden_layers": L, "num_experts_per_tok": K}
    if style == "w4":
        tc["num_experts"] = E
        cfg = {"text_config": tc, "quantization_config": {"group_size": 128}}
    else:
        tc["n_routed_experts"] = E
        cfg = dict(tc, quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]})
    (root / "config.json").write_text(json.dumps(cfg))
    return deq


def capture(cap: Path, deq):
    cap.mkdir(parents=True)
    expect = {}
    for li in range(1, L):
        x = (torch.randn(T, H, generator=g)).to(torch.bfloat16)
        logits = torch.randn(T, E, generator=g)
        w, ids = torch.topk(torch.softmax(logits, -1), K, -1)
        w = (w / w.sum(-1, keepdim=True)).half()
        xf = x.float()
        y = torch.zeros(T, H)
        reap = torch.zeros(E, dtype=torch.float64)
        for tt in range(T):
            for k in range(K):
                e = int(ids[tt, k])
                o = F.linear(F.silu(F.linear(xf[tt], deq[(li, e, "gate_proj")])) * F.linear(xf[tt], deq[(li, e, "up_proj")]),
                             deq[(li, e, "down_proj")])
                y[tt] += float(w[tt, k]) * o
                reap[e] += float(w[tt, k]) * o.norm().item()
        s = F.linear(F.silu(F.linear(xf, deq[(li, "sh", "gate_proj")])) * F.linear(xf, deq[(li, "sh", "up_proj")]), deq[(li, "sh", "down_proj")])
        if (li, "gate") in deq:
            s = torch.sigmoid(F.linear(xf, deq[(li, "gate")])) * s
        y += s
        torch.save({"x": x, "y": y.to(torch.bfloat16), "ids": ids.to(torch.int16), "w": w}, cap / f"L{li:02d}_s0_c0000.pt")
        expect[li] = reap
    return expect


def main() -> int:
    tmp = Path(tempfile.mkdtemp())
    for style in ("w4", "fp8"):
        root, cap, out = tmp / style / "ck", tmp / style / "cap", tmp / style / "out"
        deq = build(root, style)
        expect = capture(cap, deq)
        r = subprocess.run([sys.executable, str(TOOL), "--model", str(root), "--capture", str(cap), "--out", str(out), "--device", "cpu"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        st = json.loads((out / "reap_stats.json").read_text())
        for li in range(1, L):
            got = torch.tensor(st["layers"][str(li)]["reap"], dtype=torch.float64)
            rel = float((got - expect[li]).abs().max() / expect[li].abs().max())
            v = st["validation"][str(li)]
            print(json.dumps({"style": style, "layer": li, "reap_max_rel_err": rel, "recon_rel_err_median": v["rel_err_median"],
                              "shared_included": v["shared_included"]}))
            assert rel < 1e-2, rel
            assert v["rel_err_median"] < 0.02 and v["shared_included"], v
    print("reap_score formats test OK", tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
