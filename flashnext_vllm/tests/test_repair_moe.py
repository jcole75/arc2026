"""Test arc2vllm/repair_moe.py + patch_tensors.py on a synthetic two-layer MoE checkpoint (needs torch + safetensors;
CPU): the teacher forward against a per-token reference, the patch landing in a prune_experts.py checkpoint without
touching the source, and (--init-patch) training pulling a noisy copy of the teacher's router and shared expert back
toward the teacher. Random synthetic experts give the shared expert nothing to learn about the dropped ones, so the
pruned run only checks that the repair never loses to the plain pruned layer.
Run: python tests/test_repair_moe.py"""
import json
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arc2vllm"))
import patch_tensors  # noqa: E402
import prune_experts  # noqa: E402
import repair_moe as rm  # noqa: E402

H, I, IS, E, KEEP, LAYERS = 128, 128, 64, 16, 12, 2
PRE = "model.language_model.layers.{}.mlp."


def pack_int4(q):
    """int [K, N] in 0..15 -> auto_gptq int32 [K/8, N] (8 nibbles along K, low first)."""
    k, n = q.shape
    q = q.to(torch.int64).reshape(k // 8, 8, n)
    word = torch.zeros(k // 8, n, dtype=torch.int64)
    for i in range(8):
        word |= q[:, i, :] << (4 * i)
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word)
    return word.to(torch.int32)


def quant(w):
    """float [K, N] -> (qweight, scales fp16, dequantized float): sym int4 g128, zero 8."""
    g = w.reshape(w.shape[0] // 128, 128, w.shape[1])
    s = (g.abs().amax(1) / 7).clamp(min=1e-8).to(torch.float16)
    q = (g / s.float()[:, None, :]).round().clamp(-8, 7) + 8
    deq = ((q - 8) * s.float()[:, None, :]).reshape(w.shape)
    return pack_int4(q.reshape(w.shape)), s, deq


def build_teacher(d: Path, gen):
    tensors_a, tensors_b, ref = {}, {}, {}
    for layer in range(LAYERS):
        p = PRE.format(layer)
        ref[layer] = {"experts": []}
        for e in range(E):
            ws = {}
            for proj, shape in (("gate_proj", (H, I)), ("up_proj", (H, I)), ("down_proj", (I, H))):
                qw, sc, deq = quant(torch.randn(*shape, generator=gen) * 0.08)
                tensors_a[f"{p}experts.{e}.{proj}.qweight"] = qw
                tensors_a[f"{p}experts.{e}.{proj}.scales"] = sc
                tensors_a[f"{p}experts.{e}.{proj}.qzeros"] = torch.full((shape[0] // 128, shape[1] // 8), 0x77777777 - 2 ** 32,
                                                                        dtype=torch.int64).to(torch.int32)
                ws[proj] = deq
            ref[layer]["experts"].append(ws)
        router = (torch.randn(E, H, generator=gen) * 0.1).to(torch.bfloat16)
        tensors_a[p + "gate.weight"] = router
        sh = {f"shared_expert.{n}_proj.weight": (torch.randn(*s, generator=gen) * 0.08).to(torch.bfloat16)
              for n, s in (("gate", (IS, H)), ("up", (IS, H)), ("down", (H, IS)))}
        sh["shared_expert_gate.weight"] = (torch.randn(1, H, generator=gen) * 0.05).to(torch.bfloat16)
        for k, v in sh.items():
            tensors_b[p + k] = v  # a shard with no experts or routers: prune_experts links it
        ref[layer].update(router=router.float(), **{k: v.float() for k, v in sh.items()})
    save_file(tensors_a, str(d / "model-00001.safetensors"))
    save_file(tensors_b, str(d / "model-00002.safetensors"))
    wm = {n: "model-00001.safetensors" for n in tensors_a} | {n: "model-00002.safetensors" for n in tensors_b}
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (d / "config.json").write_text(json.dumps({"text_config": {"num_experts": E, "hidden_size": H,
                                                               "num_hidden_layers": LAYERS}}))
    return ref


def reference_block(x, r):
    """Per-token fp32 reference of the teacher block."""
    out = torch.zeros(x.shape[0], H)
    for t in range(x.shape[0]):
        xt = x[t].float()
        probs = torch.softmax(xt @ r["router"].T, -1)
        w, j = probs.topk(10)
        w = w / w.sum()
        for wk, e in zip(w, j.tolist()):
            ex = r["experts"][e]
            out[t] += wk * ((F.silu(xt @ ex["gate_proj"]) * (xt @ ex["up_proj"])) @ ex["down_proj"])
        s = (F.silu(xt @ r["shared_expert.gate_proj.weight"].T) * (xt @ r["shared_expert.up_proj.weight"].T)) \
            @ r["shared_expert.down_proj.weight"].T
        out[t] += s * torch.sigmoid(xt @ r["shared_expert_gate.weight"].T)
    return out


def main():
    gen = torch.Generator().manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        teacher = tmp / "teacher"
        teacher.mkdir()
        ref = build_teacher(teacher, gen)
        keep = {str(l): sorted(torch.randperm(E, generator=gen)[:KEEP].tolist()) for l in range(LAYERS)}
        mask = tmp / "mask.json"
        mask.write_text(json.dumps({"format": "arc2-keep-v1", "experts": E, "keep": keep}))
        cap = tmp / "cap"
        for split, n in (("train", 3072), ("heldout", 512)):
            (cap / split).mkdir(parents=True)
            for l in range(LAYERS):
                x = torch.randn(n, H, generator=gen).to(torch.bfloat16)
                part = {"x": x}
                if split == "heldout":
                    part["y"] = reference_block(x, ref[l]).to(torch.bfloat16)
                torch.save(part, cap / split / f"L{l:02d}_00000.pt")
        out = tmp / "out"
        assert rm.main([str(teacher), str(mask), str(cap), str(out), "--layers", f"0-{LAYERS - 1}", "--epochs", "3",
                        "--batch", "512", "--device", "cpu", "--lr-router", "2e-3", "--lr-shared", "1e-3"]) == 0
        rep = json.loads((out / "repair_report.json").read_text())
        for row in rep["layers"]:
            assert row["teacher_vs_server_val"] < 1e-3, row  # our block matches the per-token reference
            assert row["dropped_top10_mass_val"] > 0, row
            assert row["repaired_val"] <= row["plain_val"], row
        patch = load_file(str(out / "repair_patch.safetensors"))
        assert patch[PRE.format(0) + "gate.weight"].shape == (KEEP, H)
        assert patch[PRE.format(0) + "gate.weight"].dtype == torch.bfloat16
        # the patch lands in prune_experts' output, rows in ascending expert id, and the source stays untouched
        pruned = tmp / "pruned"
        assert prune_experts.main([str(teacher), str(mask), str(pruned)]) == 0
        before = (teacher / "model-00002.safetensors").read_bytes()
        assert patch_tensors.main([str(pruned), str(out / "repair_patch.safetensors")]) == 0
        assert (teacher / "model-00002.safetensors").read_bytes() == before
        wm = json.loads((pruned / "model.safetensors.index.json").read_text())["weight_map"]
        for name, t in patch.items():
            got = load_file(str(pruned / wm[name]))[name]
            assert torch.equal(got, t), name
        # a repaired layer served through block_bf16 with the patched weights reproduces the trainer's held-out error
        l0 = PRE.format(0)
        ck = rm.Checkpoint(teacher)
        ex = rm.load_experts(ck, 0, E, "cpu")
        x, _ = rm.load_capture(cap / "heldout", 0)
        kept = torch.tensor(keep["0"])
        t_router = ck.get(l0 + "gate.weight")
        t_sh = [ck.get(l0 + f"shared_expert.{n}_proj.weight") for n in ("gate", "up", "down")]
        t_sh.append(ck.get(l0 + "shared_expert_gate.weight"))
        yt = rm.block_bf16(x, t_router, torch.arange(E), ex, t_sh)
        sh = [patch[l0 + f"shared_expert.{n}_proj.weight"] for n in ("gate", "up", "down")] + [patch[l0 + "shared_expert_gate.weight"]]
        err = rm.rel_err(rm.block_bf16(x, patch[l0 + "gate.weight"], kept, ex, sh), yt)
        assert abs(err - rep["layers"][0]["repaired_val"]) < 1e-5, (err, rep["layers"][0]["repaired_val"])
        # recovery: every expert kept, the run starts from the teacher's BF16 parts plus noise (a previous round's patch)
        full = {str(l): list(range(E)) for l in range(LAYERS)}
        mask_all = tmp / "mask_all.json"
        mask_all.write_text(json.dumps({"format": "arc2-keep-v1", "experts": E, "keep": full}))
        noisy = {}
        for l in range(LAYERS):
            p = PRE.format(l)
            for n in ("gate.weight", "shared_expert.gate_proj.weight", "shared_expert.up_proj.weight",
                      "shared_expert.down_proj.weight", "shared_expert_gate.weight"):
                t = ck.get(p + n).float()
                noisy[p + n] = (t + 0.5 * t.std() * torch.randn(t.shape, generator=gen)).to(torch.bfloat16)
        save_file(noisy, str(tmp / "noisy.safetensors"))
        out2 = tmp / "out2"
        assert rm.main([str(teacher), str(mask_all), str(cap), str(out2), "--layers", "0", "--epochs", "8",
                        "--batch", "512", "--device", "cpu", "--lr-router", "3e-3", "--lr-shared", "3e-3",
                        "--lr-scales", "1", "--init-patch", str(tmp / "noisy.safetensors"),
                        "--init-mask", str(mask_all)]) == 0
        r2 = json.loads((out2 / "repair_report.json").read_text())["layers"][0]
        assert r2["dropped_top10_mass_val"] == 0, r2
        assert r2["repaired_val"] < 0.5 * r2["plain_val"], r2  # training undoes most of the noise
        # the closed-form step alone: only the shared down projection is off, so the ridge refit recovers it
        down_only = {}
        for l in range(LAYERS):
            p = PRE.format(l)
            for n in ("gate.weight", "shared_expert.gate_proj.weight", "shared_expert.up_proj.weight",
                      "shared_expert_gate.weight"):
                down_only[p + n] = ck.get(p + n)
            t = ck.get(p + "shared_expert.down_proj.weight").float()
            down_only[p + "shared_expert.down_proj.weight"] = (t + 0.5 * t.std() * torch.randn(t.shape, generator=gen)).to(torch.bfloat16)
        save_file(down_only, str(tmp / "down_only.safetensors"))
        out3 = tmp / "out3"
        assert rm.main([str(teacher), str(mask_all), str(cap), str(out3), "--layers", "0", "--epochs", "0",
                        "--batch", "512", "--device", "cpu", "--init-patch", str(tmp / "down_only.safetensors"),
                        "--init-mask", str(mask_all)]) == 0
        r3 = json.loads((out3 / "repair_report.json").read_text())["layers"][0]
        assert r3["ls_lambda"] is not None and r3["repaired_val"] < 0.05 * r3["plain_val"], r3
    print("ok", [(r["layer"], r["plain_val"], r["repaired_val"]) for r in rep["layers"]], (r2["plain_val"], r2["repaired_val"]), (r3["plain_val"], r3["repaired_val"]))


if __name__ == "__main__":
    main()
