"""Synthetic-checkpoint test for build_overlay.py + the loader's read plan (no torch / vLLM needed).

hybrid (experts, routers, dense, PLE shards, vision) -> prune_experts.py -> a stand-in requant (one dense tensor
replaced by new qweight/scales tensors) -> build_overlay.py; then every FINAL tensor is rebuilt from the manifest
through readplan (plan_fills + Reader + stream, several thread counts / run sizes) and compared byte for byte.
Run: python jobs/fnx_kaggle_load/tests/test_overlay.py
"""
import json
import random
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "plugin"), str(ROOT / "arc2vllm")]
import build_overlay  # noqa: E402
import prune_experts  # noqa: E402
from arc2_fnx_load import readplan  # noqa: E402
from safetensors_raw import read_header  # noqa: E402

L, E, H, KEEP = 3, 8, 6, 6


def write_st(path: Path, tensors: dict):
    header, off, blobs = {}, 0, []
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
        blobs.append(data)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def tensor_bytes(path: Path, name: str) -> bytes:
    header, data = read_header(path)
    a, b = header[name]["data_offsets"]
    with open(path, "rb") as fh:
        fh.seek(data + a)
        return fh.read(b - a)


def rand(rnd, n):
    return bytes(rnd.randrange(256) for _ in range(n))


def build(td: Path):
    rnd = random.Random(1)
    src = td / "hybrid"
    src.mkdir()
    cfg = {"architectures": ["Qwen4ExpForConditionalGeneration"],
           "text_config": {"num_hidden_layers": L, "num_experts": E, "hidden_size": H},
           "quantization_config": {"quant_method": "auto-round", "bits": 4, "extra_config": {r".*mlp\.gate.*": {"bits": 16}}}}
    (src / "config.json").write_text(json.dumps(cfg))
    (src / "tokenizer.json").write_text("{}")
    wmap = {}
    for layer in range(L):
        t = {f"model.language_model.layers.{layer}.linear_attn.out_proj.weight": ("BF16", [H, H], rand(rnd, 2 * H * H))}
        for e in range(E):
            for part, dtype, shape, size in (("gate_proj.qweight", "I32", [1, 4], 16), ("gate_proj.qzeros", "I32", [1, 1], 4),
                                             ("gate_proj.scales", "F16", [1, 4], 8)):
                t[f"model.language_model.layers.{layer}.mlp.experts.{e}.{part}"] = (dtype, shape, rand(rnd, size))
        f = f"model-{layer + 1:05d}-of-00006.safetensors"
        write_st(src / f, t)
        wmap.update({n: f for n in t})
    mixed = {f"model.language_model.layers.{layer}.mlp.gate.weight": ("BF16", [E, H], rand(rnd, E * H * 2))
             for layer in range(L)}
    mixed["lm_head.weight"] = ("BF16", [5, H], rand(rnd, 5 * H * 2))
    mixed["model.visual.blocks.0.attn.qkv.weight"] = ("BF16", [2, H], rand(rnd, 2 * H * 2))
    write_st(src / "model-00004-of-00006.safetensors", mixed)
    wmap.update({n: "model-00004-of-00006.safetensors" for n in mixed})
    ple = {f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight":
           ("F8_E4M3", [7, 4], rand(rnd, 28)) for i in range(4)}
    write_st(src / "model-00005-of-00006.safetensors", ple)
    wmap.update({n: "model-00005-of-00006.safetensors" for n in ple})
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))
    keep = {str(layer): sorted(rnd.sample(range(E), KEEP)) for layer in range(L)}
    mask = td / "mask.json"
    mask.write_text(json.dumps({"format": "arc2-keep-v1", "experts": E, "keep": keep}))
    pruned = td / "pruned"
    prune_experts.main([str(src), str(mask), str(pruned)])
    # stand-in requant: out_proj of layer 0 becomes qweight + scales in a new file; the BF16 weight is gone
    final = td / "final"
    final.mkdir()
    idx = json.loads((pruned / "model.safetensors.index.json").read_text())
    gone = "model.language_model.layers.0.linear_attn.out_proj.weight"
    new = {gone.replace(".weight", ".qweight"): ("I32", [1, H], rand(rnd, 4 * H)),
           gone.replace(".weight", ".scales"): ("F16", [1, H], rand(rnd, 2 * H))}
    by_file = {}
    for n, f in idx["weight_map"].items():
        if n != gone:
            by_file.setdefault(f, []).append(n)
    wmap = {}
    for f, names in by_file.items():  # rewrite every file without `gone` (a copy, as requant_dense does)
        header, _ = read_header(pruned / f)
        write_st(final / f, {n: (header[n]["dtype"], header[n]["shape"], tensor_bytes(pruned / f, n)) for n in names})
        wmap.update({n: f for n in names})
    write_st(final / "requant-00001.safetensors", new)
    wmap.update({n: "requant-00001.safetensors" for n in new})
    (final / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))
    for f in ("config.json", "tokenizer.json", "PRUNE_RECEIPT.json"):
        (final / f).write_bytes((pruned / f).read_bytes())
    return src, final, mask, keep


def rebuild(manifest, roots, threads, run, gap, job):
    items = [readplan.Item(t["name"], t["dtype"], t["shape"],
                           [(str(Path(roots[s]) / f), off, n) for s, f, off, n in t["pieces"]]) for t in manifest["tensors"]]
    fills = readplan.plan_fills(items, run=run, gap=gap)
    reader = readplan.Reader(threads)
    readplan.JOB = job
    got = {}
    for f in readplan.stream(reader, fills, lambda size: memoryview(bytearray(size)), inflight_bytes=200):
        for it, off in f.tensors:
            got[it.name] = bytes(f.buf[off:off + it.nbytes])
    reader.close()
    return got


def main():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src, final, mask, keep = build(td)
        out = td / "overlay"
        summary = build_overlay.main([str(src), str(final), str(mask), str(out), "--name", "test", "--threads", "4"])
        man = json.loads((out / "fnx_overlay.json").read_text())
        names = {t["name"] for t in man["tensors"]}
        fin = build_overlay.entries(final)
        assert names == set(fin), set(fin) ^ names
        over = [t["name"] for t in man["tensors"] if t["pieces"][0][0] == "overlay"]
        assert sorted(over) == sorted(n for n in fin if n.endswith((".qweight", ".scales")) and "linear_attn" in n), over
        router = next(t for t in man["tensors"] if t["name"].endswith("layers.1.mlp.gate.weight"))
        assert router["shape"][0] == KEEP and router["pieces"][0][0] == "hybrid"
        for args in ((1, 1 << 20, 1 << 10, 1 << 20), (8, 64, 0, 7), (3, 100, 50, 13)):
            got = rebuild(man, {"hybrid": src, "overlay": out}, *args)
            for n, e in fin.items():
                assert got[n] == tensor_bytes(final / e[0], n), (n, args)
        print("ok", json.dumps(summary["stats"]), "overlay tensors", len(over))


if __name__ == "__main__":
    main()
