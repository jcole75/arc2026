#!/usr/bin/env python3
"""Materialize a provenance-recorded T5Gemma2 base plus LoRA checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    base = args.base_model.resolve()
    adapter = args.adapter.resolve()
    output = args.output.resolve()
    base_weight = base / "model.safetensors"
    adapter_weight = adapter / "adapter_model.safetensors"
    adapter_config_path = adapter / "adapter_config.json"
    for path in (
        base / "config.json",
        base / "tokenizer.json",
        base_weight,
        adapter_weight,
        adapter_config_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")

    adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    if adapter_config.get("peft_type") != "LORA":
        raise ValueError("adapter is not a LoRA checkpoint")
    if adapter_config.get("task_type") != "SEQ_2_SEQ_LM":
        raise ValueError("adapter is not a seq2seq checkpoint")

    import peft
    from peft import PeftModel
    from safetensors import safe_open
    import torch
    import transformers
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    adapter_tensor_names: list[str] = []
    with safe_open(adapter_weight, framework="pt", device="cpu") as handle:
        adapter_tensor_names = list(handle.keys())
    vision_adapter_tensors = [
        name for name in adapter_tensor_names if ".vision_tower." in name
    ]
    if vision_adapter_tensors:
        raise ValueError("text-only longmix adapter unexpectedly contains vision tensors")

    torch.manual_seed(0)
    started = time.monotonic()
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            base, local_files_only=True, use_fast=True, trust_remote_code=True
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            base,
            local_files_only=True,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
        model = model.merge_and_unload(safe_merge=True)
        encoder = model.model.encoder
        if getattr(encoder, "vision_tower", None) is not None:
            encoder.vision_tower = None
        if getattr(encoder, "multi_modal_projector", None) is not None:
            encoder.multi_modal_projector = None
        model.save_pretrained(temporary, safe_serialization=True)
        tokenizer.save_pretrained(temporary)

        output_weight = temporary / "model.safetensors"
        output_tokenizer = temporary / "tokenizer.json"
        if not output_weight.is_file() or not output_tokenizer.is_file():
            raise RuntimeError("merged checkpoint is incomplete")
        manifest = {
            "format_version": 1,
            "stage": "t5gemma2_longmix_lora_merge",
            "base_model": str(base),
            "base_weight": str(base_weight.resolve()),
            "base_weight_sha256": _sha256(base_weight),
            "adapter": str(adapter),
            "adapter_weight_sha256": _sha256(adapter_weight),
            "adapter_config_sha256": _sha256(adapter_config_path),
            "adapter_rank": adapter_config.get("r"),
            "adapter_alpha": adapter_config.get("lora_alpha"),
            "adapter_tensor_count": len(adapter_tensor_names),
            "adapter_vision_tensor_count": 0,
            "output_weight_sha256": _sha256(output_weight),
            "output_tokenizer_sha256": _sha256(output_tokenizer),
            "output_weight_bytes": output_weight.stat().st_size,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "peft_version": peft.__version__,
            "runtime_seconds": time.monotonic() - started,
            "unused_random_vision_modules_removed_before_save": True,
        }
        _atomic_json(temporary / "merge_manifest.json", manifest)
        os.replace(temporary, output)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
