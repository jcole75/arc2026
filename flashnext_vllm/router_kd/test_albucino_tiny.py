"""CPU test of the Albucino adaptations (2026-10-22): a tiny checkpoint in Albucino's layout (one index holding dense + W4 experts, PLE
n-gram shards in FP8 E4M3 with a per-table ``weight_scale``) must load with ``--experts dense`` and give the same logits as the ARC-3 layout
whose n-gram table holds the dequantised FP8 values; then teacher_session (teacher cache + mask ladder) runs on pre-tokenized examples with
arc2-keep-v1 masks, and the unpruned arm reproduces the cache.  Needs transformers >= 5.18 (qwen4_exp).

    cd <staging with scripts/router_kd> && python -m scripts.router_kd.test_albucino_tiny
"""

import json
import random
import tempfile
from pathlib import Path

import torch

from scripts.router_kd import checkpoint as ck
from scripts.router_kd import model as rm
from scripts.router_kd import teacher_session
from scripts.router_kd import tiny


def albucino_layout(info, out: Path) -> dict:
    """dense/ + experts/ -> one Albucino-style directory; returns the ARC-3-layout dense dir with the FP8-dequantised n-gram table."""
    root = Path(info["root"])
    dense = ck.DenseSource(root / "dense")
    tensors, deq = {}, {}
    scales = {}
    for n in dense.names():
        t = dense.get(n).clone()
        if ".ngram_embedding.shard_" in n:
            base = n.split(".shard_")[0]
            if base not in scales:
                peak = max(float(dense.get(m).float().abs().max()) for m in dense.names() if m.startswith(base + ".shard_"))
                scales[base] = torch.tensor([peak / 448.0], dtype=torch.bfloat16)
            s = float(scales[base].float())
            q = (t.float() / s).to(torch.float8_e4m3fn)
            tensors[n] = q
            deq[n] = (q.float() * s).to(torch.bfloat16)
        else:
            tensors[n] = t
            deq[n] = t
    for base, s in scales.items():
        tensors[base + ".weight_scale"] = s
    cache = ck.ExpertCache(root / "experts")
    for layer in range(info["config"].text_config.num_hidden_layers):
        f = cache._layer(layer)
        for n in f.names():
            tensors.setdefault(n, f.get(n).clone())
    out.mkdir(parents=True)
    fp8_names = [n for n in tensors if ".ngram_embedding.shard_" in n]
    ck.write_safetensors(out / "model-00001.safetensors", {n: t for n, t in tensors.items() if n not in fp8_names})
    ck.write_safetensors(out / "model-00002.safetensors", {n: tensors[n] for n in fp8_names})
    wm = {n: ("model-00002.safetensors" if n in fp8_names else "model-00001.safetensors") for n in tensors}
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    ref = root / "dense_fp8deq"
    ref.mkdir()
    ck.write_safetensors(ref / "model-00001.safetensors", deq)
    (ref / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {n: "model-00001.safetensors" for n in deq}}))
    return {"albucino": out, "ref_dense": ref, "scales": {k: float(v.float()) for k, v in scales.items()}}


def main() -> int:
    tmp = Path(tempfile.mkdtemp())
    info = tiny.write_checkpoint(tmp / "ck")
    lay = albucino_layout(info, tmp / "albucino")
    cfg_dir = tmp / "ck" / "config"
    a = rm.load(cfg_dir, ck.DenseSource(lay["albucino"]), ck.ExpertCache(source=ck.DenseSource(lay["albucino"])), vision=False,
                gradient_checkpointing=False, log=lambda *_: None)
    b = rm.load(cfg_dir, ck.DenseSource(lay["ref_dense"]), ck.ExpertCache(tmp / "ck" / "experts"), vision=False,
                gradient_checkpointing=False, log=lambda *_: None)
    vocab = info["config"].text_config.vocab_size
    ids = torch.randint(0, vocab, (1, 48), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        la, lb = a(input_ids=ids).logits.float(), b(input_ids=ids).logits.float()
    rel = float((la - lb).norm() / lb.norm())
    print(json.dumps({"albucino_vs_dequantised_ref_rel": rel, "scales": lay["scales"]}))
    assert rel < 1e-3, rel
    del b
    # teacher session on pre-tokenized examples + arc2-keep-v1 masks
    ex = tmp / "examples"
    ex.mkdir()
    rows, rng = [], random.Random(0)
    with open(ex / "examples.jsonl", "w") as fh:
        for i in range(8):
            n = rng.randint(40, 90)
            e = {"id": f"tiny:{i}", "game": f"t{i % 4}", "split": "held" if i % 4 == 0 else "train",
                 "input_ids": [rng.randrange(vocab) for _ in range(n)], "target_start": n // 2}
            fh.write(json.dumps(e) + "\n")
            rows.append(e)
    sel = {s: {"ids": [e["id"] for e in rows if e["split"] == s],
               "targets": sum(len(e["input_ids"]) - e["target_start"] for e in rows if e["split"] == s)} for s in ("train", "held")}
    (ex / "selection.json").write_text(json.dumps(sel))
    tc = info["config"].text_config
    masks = []
    for tag, drop in (("base375", 2), ("keep_x_uniform", 3)):
        kept = tiny.random_mask(tc.num_experts, tc.num_hidden_layers, drop=drop, seed=drop)
        p = tmp / f"{tag}.json"
        p.write_text(json.dumps({"format": "arc2-keep-v1", "experts": tc.num_experts, "keep": {str(k): v for k, v in kept.items()}}))
        masks.append(f"{tag}={p}")
    rc = teacher_session.main(["--config", str(cfg_dir), "--dense", str(lay["albucino"]), "--experts", "dense", "--device", "cpu",
                               "--no-vision", "--kernels", "torch", "--examples", str(ex), "--teacher", str(tmp / "teacher"),
                               "--out-dir", str(tmp / "out"), "--masks", *masks, "--modes", "w4", "--int3-layers", "",
                               "--chunk", "32"])
    lad = json.loads((tmp / "out" / "ladder.json").read_text())
    print(json.dumps({"rc": rc, "arms": {k: v["kl_token_mean"] for k, v in lad["arms"].items()}, "sanity": lad["sanity_unpruned_kl"]}))
    assert rc == 0 and abs(lad["sanity_unpruned_kl"]) < 1e-4
    assert lad["arms"]["keep_x_uniform/w4"]["kl_token_mean"] > 0
    # router KD on the second mask with the same teacher cache: ARC-2 export (pruned-routers.safetensors under the served names)
    from scripts.router_kd import train  # noqa: PLC0415

    rc = train.main(["--config", str(cfg_dir), "--dense", str(lay["albucino"]), "--experts", "dense", "--device", "cpu", "--no-vision",
                     "--kernels", "torch", "--examples", str(ex), "--teacher", str(tmp / "teacher"), "--mask", masks[1].split("=", 1)[1],
                     "--out", str(tmp / "kd"), "--lr", "1e-3", "--targets-per-step", "64", "--max-window", "64", "--margin", "8",
                     "--eval-every", "2", "--save-every", "1", "--chunk", "32"])
    exp = ck.SafetensorsFile(tmp / "kd" / "router-override" / train.ARC2_ROUTERS)
    kept = rm.kept_from_mask(masks[1].split("=", 1)[1])[0]
    shapes = {n: tuple(exp.meta(n)["shape"]) for n in exp.names()}
    want = {f"model.language_model.layers.{li}.mlp.gate.weight": (len(kept[li]), tc.hidden_size) for li in kept}
    print(json.dumps({"train_rc": rc, "exported": len(shapes)}))
    assert rc == 0 and shapes == want, (shapes, want)
    print("albucino tiny test OK", tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
