"""ple_bf16_swap: PLE entries move to the BF16 shards, FP8 PLE files and scales leave the index, config loses the dtype key."""
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arc2vllm"))
import ple_bf16_swap as pbs


def st_file(path: Path, tensors: dict):
    """Minimal safetensors file: header + zero data."""
    hdr, off = {}, 0
    for name, (dtype, shape, nbytes) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    h = json.dumps(hdr).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"\0" * off)


PLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."


def test_swap(tmp_path):
    model, bf16 = tmp_path / "model", tmp_path / "bf16"
    model.mkdir(); bf16.mkdir()
    st_file(model / "ple-fp8-1.safetensors", {PLE + "shard_0.weight": ("F8_E4M3", [4, 2], 8), PLE + "shard_1.weight": ("F8_E4M3", [4, 2], 8),
                                              PLE + "weight_scale": ("F32", [], 4)})
    st_file(model / "dense-1.safetensors", {"model.language_model.layers.0.x.weight": ("BF16", [2, 2], 8)})
    idx = {"weight_map": {PLE + "shard_0.weight": "ple-fp8-1.safetensors", PLE + "shard_1.weight": "ple-fp8-1.safetensors",
                          PLE + "weight_scale": "ple-fp8-1.safetensors", "model.language_model.layers.0.x.weight": "dense-1.safetensors"}}
    (model / "model.safetensors.index.json").write_text(json.dumps(idx))
    (model / "config.json").write_text(json.dumps({"text_config": {"ple_embedding_dtype": "float8_e4m3fn", "ngram_size": 3}}))
    import torch
    from safetensors.torch import save_file
    save_file({PLE + "shard_0.weight": torch.zeros(4, 2, dtype=torch.bfloat16),
               "model.language_model.layers.1.mlp.experts.down_proj": torch.zeros(2, 2, dtype=torch.bfloat16)},
              str(bf16 / "model-00006-of-00131.safetensors"), metadata={"format": "pt"})
    save_file({PLE + "shard_1.weight": torch.zeros(4, 2, dtype=torch.bfloat16)}, str(bf16 / "model-00007-of-00131.safetensors"),
              metadata={"format": "pt"})
    bidx = {"weight_map": {PLE + "shard_0.weight": "model-00006-of-00131.safetensors", PLE + "shard_1.weight": "model-00007-of-00131.safetensors"}}
    rec = pbs.swap(model, bf16, bidx, log=lambda m: None, keep_sources=True)
    new = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    assert new[PLE + "shard_0.weight"] == "ple-bf16-model-00006-of-00131.safetensors" and PLE + "weight_scale" not in new
    assert "ple-fp8-1.safetensors" not in new.values() and new["model.language_model.layers.0.x.weight"] == "dense-1.safetensors"
    assert set(pbs.header(model / "ple-bf16-model-00006-of-00131.safetensors")) == {PLE + "shard_0.weight"}, "PLE-only output file"
    cfg = json.loads((model / "config.json").read_text())
    assert "ple_embedding_dtype" not in cfg["text_config"] and rec["moved"] == 2 and (model / pbs.MARK).exists()


def test_refuses_mixed_fp8_shard(tmp_path):
    model, bf16 = tmp_path / "model", tmp_path / "bf16"
    model.mkdir(); bf16.mkdir()
    st_file(model / "mixed.safetensors", {PLE + "shard_0.weight": ("F8_E4M3", [4, 2], 8), "model.language_model.layers.1.other.weight": ("BF16", [2], 4)})
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {PLE + "shard_0.weight": "mixed.safetensors",
                                                                                     "model.language_model.layers.1.other.weight": "mixed.safetensors"}}))
    (model / "config.json").write_text("{}")
    import pytest
    with pytest.raises(SystemExit):
        pbs.swap(model, bf16, {"weight_map": {PLE + "shard_0.weight": "model-00006-of-00131.safetensors"}}, log=lambda m: None)
