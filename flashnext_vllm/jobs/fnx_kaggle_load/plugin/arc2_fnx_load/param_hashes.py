"""ARC2_FNX_PARAM_HASHES=<dir>: sha256 of every parameter and buffer of the loaded model, per rank.

Taken after load_weights + process_weights_after_loading (Marlin repack etc.), i.e. exactly what the forward pass
reads. Two load paths that give the same file set give the same model: params_rank<r>.json is compared offline
(compare_hashes.py). Deferred PLE rows are waited for first.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

CHUNK = 256 << 20


def tensor_sha256(t) -> str:
    import torch

    h = hashlib.sha256()
    flat = t.detach().contiguous().reshape(-1)
    flat = flat.view(torch.uint8) if flat.dtype != torch.bool else flat.to(torch.uint8)
    for i in range(0, flat.numel(), CHUNK):
        h.update(flat[i:i + CHUNK].cpu().numpy())
    return h.hexdigest()


def dump(model, out_dir: str) -> None:
    import torch

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    t = time.time()
    seen, rows = set(), {}
    named = list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False))
    for name, ten in named:
        key = (ten.data_ptr(), tuple(ten.shape), ten.dtype) if ten.numel() else None
        try:
            rows[name] = [str(ten.dtype), list(ten.shape), str(ten.device.type),
                          "alias" if key in seen else tensor_sha256(ten)]
        except Exception as exc:  # noqa: BLE001
            rows[name] = [str(ten.dtype), list(ten.shape), str(ten.device.type), f"error {exc!r}"[:200]]
        if key:
            seen.add(key)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"params_rank{rank}.json").write_text(json.dumps(
        {"rank": rank, "pid": os.getpid(), "count": len(rows), "seconds": round(time.time() - t, 1), "params": rows},
        indent=0) + "\n")


def install(out_dir: str) -> None:
    from vllm.model_executor.model_loader import base_loader

    orig = base_loader.BaseModelLoader.load_model
    if getattr(orig, "_fnx_hashes", False):
        return

    def load_model(self, *a, **kw):
        model = orig(self, *a, **kw)
        from .overlay_loader import wait_ple

        wait_ple("param_hashes")
        dump(model, out_dir)
        return model

    load_model._fnx_hashes = True
    base_loader.BaseModelLoader.load_model = load_model
