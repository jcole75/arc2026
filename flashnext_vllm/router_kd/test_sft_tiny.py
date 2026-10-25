"""CPU test of the FN SFT step (2026-10-25): LoRA on the tiny Albucino-layout checkpoint (test_albucino_tiny.albucino_layout).
1. a fresh adapter reproduces the base logits exactly, and lora.apply fails on a target that matches nothing;
2. sft.py trains (held CE falls) and every adapted module's B moves (no code path bypasses the wrapped forward);
3. merged-dense.safetensors written into a copy of the checkpoint by arc2vllm/apply_dense_overlay.py, loaded plainly, reproduces the
   adapter model's logits; a mismatched overlay is refused;
4. --merge-check reports base / adapter / merged-bf16 / merged-int8.

    cd <staging with scripts/router_kd> && python -m scripts.router_kd.test_sft_tiny
"""

import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from scripts.router_kd import checkpoint as ck
from scripts.router_kd import lora
from scripts.router_kd import model as rm
from scripts.router_kd import sft
from scripts.router_kd import tiny
from scripts.router_kd.test_albucino_tiny import albucino_layout

OVERLAY_TOOL = Path(__file__).resolve().parents[1] / "arc2vllm" / "apply_dense_overlay.py"
if not OVERLAY_TOOL.exists():  # staging symlink: scripts/router_kd -> flashnext_vllm/router_kd
    OVERLAY_TOOL = Path(__file__).resolve().parent.parent / "arc2vllm" / "apply_dense_overlay.py"


def load(cfg_dir, d):
    return rm.load(cfg_dir, ck.DenseSource(d), ck.ExpertCache(source=ck.DenseSource(d)), vision=False, gradient_checkpointing=False,
                   log=lambda *_: None)


def logits(m, ids):
    with torch.no_grad():
        return m(input_ids=ids).logits.float()


def main() -> int:
    tmp = Path(tempfile.mkdtemp())
    info = tiny.write_checkpoint(tmp / "ck")
    lay = albucino_layout(info, tmp / "albucino")
    cfg_dir = tmp / "ck" / "config"
    tc = info["config"].text_config
    ids = torch.randint(0, tc.vocab_size, (1, 40), generator=torch.Generator().manual_seed(1))
    m = load(cfg_dir, lay["albucino"])
    base = logits(m, ids)
    ad = lora.apply(m, r=4, alpha=8)
    assert torch.equal(logits(m, ids), base), "fresh adapter must reproduce the base exactly"
    try:
        lora.apply(load(cfg_dir, lay["albucino"]), targets=["no_such_proj"])
        raise AssertionError("missing target accepted")
    except ValueError:
        pass
    print(json.dumps({"adapted_modules": len(ad), "kinds": sorted({n.rsplit(".", 1)[-1] for n in ad})}))
    del m
    # examples (held = every 4th) and a short SFT run with a large lr
    ex = tmp / "examples"
    ex.mkdir()
    rng = random.Random(0)
    rows = []
    pattern = [rng.randrange(tc.vocab_size) for _ in range(12)]
    with open(ex / "examples.jsonl", "w") as fh:
        for i in range(12):
            n = rng.randint(50, 90)
            prompt = [rng.randrange(tc.vocab_size) for _ in range(n // 2)]
            reply = (pattern * 10)[: n - n // 2]           # a learnable reply
            e = {"id": f"tiny:{i}", "game": f"t{i % 4}", "split": "held" if i % 4 == 0 else "train", "input_ids": prompt + reply,
                 "target_start": len(prompt)}
            fh.write(json.dumps(e) + "\n")
            rows.append(e)
    sel = {s: {"ids": [e["id"] for e in rows if e["split"] == s],
               "targets": sum(len(e["input_ids"]) - e["target_start"] for e in rows if e["split"] == s)} for s in ("train", "held")}
    (ex / "selection.json").write_text(json.dumps(sel))
    out = tmp / "sft"
    rc = sft.main(["--config", str(cfg_dir), "--dense", str(lay["albucino"]), "--experts", "dense", "--device", "cpu", "--no-vision",
                   "--kernels", "torch", "--examples", str(ex), "--out", str(out), "--r", "4", "--alpha", "8", "--lr", "3e-3",
                   "--targets-per-step", "64", "--max-window", "48", "--margin", "8", "--epochs", "4", "--eval-every", "4",
                   "--save-every", "4", "--chunk", "32", "--merge-check"])
    res = json.loads((out / "sft_result.json").read_text())
    print(json.dumps({k: res[k] for k in ("held_ce_before", "held_ce_best", "best_step", "steps")}), json.dumps(res["merge_check"]))
    assert rc == 0 and res["held_ce_best"] < res["held_ce_before"] - 0.05, res
    f = ck.SafetensorsFile(out / "adapter-best" / "adapter.safetensors")
    still = [n for n in f.names() if n.endswith("lora_B") and float(f.get(n).abs().max()) == 0.0]
    assert not still, f"adapter B never moved (bypassed forward?): {still[:4]}"
    mc = res["merge_check"]
    assert abs(mc["merged_bf16"] - mc["adapter"]) < 0.02, mc
    # overlay into a copy of the checkpoint (symlinked shards, as a pruned dir), then a plain load must match the adapter model
    served = tmp / "served"
    served.mkdir()
    for p in lay["albucino"].iterdir():
        (served / p.name).symlink_to(p)
    before = (lay["albucino"] / "model-00001.safetensors").read_bytes()
    r = subprocess.run([sys.executable, str(OVERLAY_TOOL), str(served), str(out / "merged-dense.safetensors")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (lay["albucino"] / "model-00001.safetensors").read_bytes() == before, "overlay modified the symlink target"
    m2 = load(cfg_dir, served)
    m3 = load(cfg_dir, lay["albucino"])
    ad3 = lora.apply(m3, r=4, alpha=8)
    lora.load_adapter(ad3, out / "adapter-best" / "adapter.safetensors")
    l2, l3 = logits(m2, ids), logits(m3, ids)
    with lora.Swap(ad3, merged=True):          # the in-process bf16 merge: the overlay must reproduce it exactly
        l4 = logits(m3, ids)
    rel = float((l2 - l3).norm() / l3.norm())
    moved = float((l3 - base).norm() / base.norm())
    print(json.dumps({"overlay_vs_inprocess_merge_equal": bool(torch.equal(l2, l4)), "merged_vs_adapter_rel": rel,
                      "adapter_vs_base_rel": moved}))
    assert torch.equal(l2, l4), "overlay-loaded model differs from the in-process bf16 merge"
    assert rel < 0.25 * moved and moved > 1e-3, (rel, moved)   # bf16 rounding of W + delta only
    # a mismatched overlay is refused
    bad = tmp / "bad.safetensors"
    n0 = next(iter(ck.SafetensorsFile(out / "merged-dense.safetensors").names()))
    ck.write_safetensors(bad, {n0: torch.zeros(3, 3, dtype=torch.bfloat16)})
    r = subprocess.run([sys.executable, str(OVERLAY_TOOL), str(served), str(bad)], capture_output=True, text=True)
    assert r.returncode != 0, "mismatched overlay accepted"
    print("sft tiny test OK", tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
