#!/usr/bin/env python3
"""Merge the RL LoRA adapter into the base attention weights and write the dense overlay (merged_stepN.safetensors) that
apply_dense_overlay.py writes into a pruned checkpoint.

    merged = bf16(W.float() + (B.float() @ A.float()) * alpha / r)     (fn_rl's lora._merged; W = the hybrid's BF16 tensor)

usage: merge_lora_overlay.py MODEL_DIR ADAPTER_DIR OUT.safetensors [--check REFERENCE.safetensors]

MODEL_DIR is the downloaded hybrid (or a pruned copy of it: the attention tensors are the same). ADAPTER_DIR holds
adapter.json + adapter.safetensors. Needs only torch. --check compares every merged tensor with a reference overlay.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import torch

DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
NAME = {v: k for k, v in DT.items()}


def header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def read(path: Path, name: str, h=None) -> torch.Tensor:
    h, start = h or header(path)
    e = h[name]
    a, b = e["data_offsets"]
    with open(path, "rb") as f:
        f.seek(start + a)
        buf = bytearray(f.read(b - a))
    return torch.frombuffer(buf, dtype=DT[e["dtype"]]).reshape(e["shape"])


def write(path: Path, tensors: dict, meta: dict) -> None:
    hdr, off = {"__metadata__": meta}, 0
    for n, t in tensors.items():
        nb = t.numel() * t.element_size()
        hdr[n] = {"dtype": NAME[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + nb]}
        off += nb
    raw = json.dumps(hdr, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for t in tensors.values():
            f.write(t.contiguous().view(torch.uint8).numpy().tobytes())
    tmp.rename(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("adapter_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--check", type=Path)
    a = ap.parse_args()
    cfg = json.loads((a.adapter_dir / "adapter.json").read_text())
    scale = cfg["alpha"] / cfg["r"]
    wm = json.loads((a.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    ad = a.adapter_dir / "adapter.safetensors"
    adh = header(ad)
    heads: dict = {}
    out = {}
    for m in sorted(cfg["modules"]):
        name = f"{m}.weight"
        f = a.model_dir / wm[name]
        heads.setdefault(f, header(f))
        w = read(f, name, heads[f])
        if w.dtype != torch.bfloat16:
            raise SystemExit(f"{name}: base is {w.dtype}, expected bfloat16")
        delta = (read(ad, f"{m}.lora_B", adh).float() @ read(ad, f"{m}.lora_A", adh).float()) * scale
        out[name] = (w.float() + delta).to(torch.bfloat16)
    write(a.out, out, {"format": "arc2-dense-overlay-v1", "rl_step": str(cfg.get("step", ""))})
    print(f"wrote {len(out)} tensors to {a.out} (r {cfg['r']}, alpha {cfg['alpha']}, step {cfg.get('step')})")
    if a.check:
        rh = header(a.check)
        bad = 0
        for n, t in out.items():
            ref = read(a.check, n, rh)
            diff = (t.float() - ref.float()).abs()
            if diff.max() > 0:
                bad += 1
                print(f"{n}: {int((diff > 0).sum())} of {diff.numel()} elements differ, max {diff.max().item():.3g}")
        print(f"check: {len(out) - bad} of {len(out)} tensors identical to {a.check.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
