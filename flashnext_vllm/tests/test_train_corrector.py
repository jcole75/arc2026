"""arc2vllm/train_corrector.py + the moe_corrector plugin on the synthetic two-layer MoE of test_repair_moe.py (CPU;
needs torch + safetensors). The capture is the PRUNED model's (its block inputs, and on held-out rows its outputs), as
on a box. Checks: the trainer's student block matches the captured student outputs; a corrector never makes a layer
worse on held-out rows and closes part of the gap; the saved tensors have the plugin's names and shapes; the plugin
(on a stand-in Qwen3NextSparseMoeBlock) adds exactly the trained correction to the block output, once.
Run: python tests/test_train_corrector.py"""
import json
import sys
import tempfile
import types
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arc2vllm"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "fnx/plugins"))
import repair_moe as rm  # noqa: E402
import test_repair_moe as tr  # noqa: E402
import train_corrector as tc  # noqa: E402


def stub_vllm():
    """Just enough of vLLM for the plugin: a MoE block class whose forward returns a fixed function of its input."""
    qn = types.ModuleType("vllm.model_executor.models.qwen3_next")

    class Qwen3NextSparseMoeBlock(torch.nn.Module):
        def __init__(self, *args, prefix="", **kwargs):
            super().__init__()

        def forward(self, hidden_states):
            return hidden_states * 0.5

    qn.Qwen3NextSparseMoeBlock = Qwen3NextSparseMoeBlock
    ut = types.ModuleType("vllm.model_executor.models.utils")
    ut.extract_layer_index = lambda prefix: int(prefix.split("layers.")[1].split(".")[0])
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.models"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["vllm.model_executor.models.qwen3_next"] = qn
    sys.modules["vllm.model_executor.models.utils"] = ut
    return Qwen3NextSparseMoeBlock


def main():
    gen = torch.Generator().manual_seed(1)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        teacher = tmp / "teacher"
        teacher.mkdir()
        tr.build_teacher(teacher, gen)
        keep = {str(l): sorted(torch.randperm(tr.E, generator=gen)[:tr.KEEP].tolist()) for l in range(tr.LAYERS)}
        mask = tmp / "mask.json"
        mask.write_text(json.dumps({"format": "arc2-keep-v1", "experts": tr.E, "keep": keep}))
        ck = rm.Checkpoint(teacher)
        cap = tmp / "cap"
        basis = torch.randn(6, tr.H, generator=gen)  # real block inputs sit near a low-dimensional manifold
        for split, n in (("train", 16384), ("heldout", 1024)):
            (cap / split).mkdir(parents=True)
            for l in range(tr.LAYERS):
                x = (torch.randn(n, 6, generator=gen) @ basis + 0.05 * torch.randn(n, tr.H, generator=gen)).to(torch.bfloat16)
                part = {"x": x}
                if split == "heldout":  # the pruned server's own block output
                    p = tr.PRE.format(l)
                    ex = rm.load_experts(ck, l, tr.E, "cpu")
                    router = ck.get(p + "gate.weight")
                    sh = [ck.get(p + f"shared_expert.{k}_proj.weight") for k in ("gate", "up", "down")]
                    sh.append(ck.get(p + "shared_expert_gate.weight"))
                    kept = torch.tensor(keep[str(l)])
                    part["y"] = rm.block_bf16(x, router[kept], kept, ex, sh).to(torch.bfloat16)
                torch.save(part, cap / split / f"L{l:02d}_00000.pt")
        out = tmp / "out"
        assert tc.main([str(teacher), str(mask), str(cap), str(out), "--layers", f"0-{tr.LAYERS - 1}", "--width", "128",
                        "--epochs", "3", "--batch", "512", "--device", "cpu"]) == 0
        rep = json.loads((out / "corrector_report.json").read_text())
        for row in rep["layers"]:
            assert row["student_vs_server_val"] < 1e-3, row
            assert row["corrected_val"] <= row["plain_val"], row
            assert row["ridge_val"] <= row["plain_val"] and row["corrected_val"] <= row["ridge_val"], row
        assert any(r["closed"] > 0.05 for r in rep["layers"]), rep["layers"]
        w = load_file(str(out / "corrector.safetensors"))
        layer = next(r["layer"] for r in rep["layers"] if r["corrected"])
        g, u, d = (w[tc.NAME.format(layer, n)] for n in ("gate", "up", "down"))
        assert g.shape == (128, tr.H) and u.shape == (128, tr.H) and d.shape == (tr.H, 128) and g.dtype == torch.bfloat16

        # the plugin: block output + C(x) for a corrected layer, untouched elsewhere and for MTP blocks
        cls = stub_vllm()
        from arc2_fnx_plugins import moe_corrector

        moe_corrector.install(str(out / "corrector.safetensors"))
        x = torch.randn(5, tr.H).to(torch.bfloat16)
        blk = cls(prefix=f"model.language_model.layers.{layer}.mlp")
        want = x * 0.5 + tc.corrector_out(x, g, u, d).to(torch.bfloat16)
        assert torch.allclose(blk.forward(x).float(), want.float(), atol=1e-2), "corrected block output"
        other = cls(prefix="model.language_model.layers.99.mlp")
        assert torch.equal(other.forward(x), x * 0.5), "a layer with no corrector is unchanged"
        mtp = cls(prefix=f"mtp.layers.{layer}.mlp")
        assert torch.equal(mtp.forward(x), x * 0.5), "MTP blocks are unchanged"
        print("closed per layer:", [r["closed"] for r in rep["layers"]])
    print("OK")


if __name__ == "__main__":
    main()
