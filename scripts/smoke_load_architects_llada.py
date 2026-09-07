#!/usr/bin/env python3
"""Load-only smoke for the custom recursive LLaDA checkpoint."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

from src.modules.architects_llada_runner import _load_model


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device-map", default="single_cuda")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--disable-flash-attention", action="store_true")
    args = parser.parse_args()

    import torch

    started = time.time()
    loaded = _load_model(
        args.model,
        {
            "architects_llada_dtype": "bfloat16",
            "architects_llada_device_map": args.device_map,
            "architects_llada_load_in_4bit": args.load_in_4bit,
            "architects_llada_disable_flash_attention": args.disable_flash_attention,
        },
        {},
    )
    torch.cuda.synchronize(loaded.device)
    model_root = Path(args.model).resolve()
    model_file = model_root / "model.safetensors"
    config_file = model_root / "config.json"
    payload = {
        "status": "passed",
        "model_root": str(model_root),
        "model_safetensors_size": model_file.stat().st_size,
        "model_safetensors_sha256": _sha256(model_file),
        "config_sha256": _sha256(config_file),
        "model_class": type(loaded.model).__name__,
        "device": str(loaded.device),
        "dtype": str(next(loaded.model.parameters()).dtype),
        "device_map_requested": args.device_map,
        "load_in_4bit_requested": args.load_in_4bit,
        "flash_attention_disabled": args.disable_flash_attention,
        "quantization_config": getattr(loaded.model.config, "quantization_config", None),
        "mask_token_id": loaded.mask_token_id,
        "vocab_size": int(getattr(loaded.model.config, "vocab_size", -1)),
        "load_seconds": time.time() - started,
        "cuda_allocated_bytes": int(torch.cuda.memory_allocated(loaded.device)),
        "cuda_reserved_bytes": int(torch.cuda.memory_reserved(loaded.device)),
        "cuda_total_memory_bytes": int(torch.cuda.mem_get_info(loaded.device)[1]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    del loaded
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
