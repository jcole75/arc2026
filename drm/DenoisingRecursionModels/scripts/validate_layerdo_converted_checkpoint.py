#!/usr/bin/env python3
"""Validate that a converted layer-drop checkpoint is materialized and tied."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    from transformers import (
        AutoConfig,
        AutoTokenizer,
        LongT5EncoderModel,
        PreTrainedTokenizerFast,
        T5EncoderModel,
    )

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    model_class = (
        T5EncoderModel
        if config.model_type == "t5"
        else LongT5EncoderModel
    )
    model, loading = model_class.from_pretrained(
        checkpoint,
        local_files_only=True,
        output_loading_info=True,
    )
    model = model.eval()
    missing = loading["missing_keys"]
    unexpected = loading["unexpected_keys"]
    mismatched = loading["mismatched_keys"]
    if missing or unexpected or mismatched:
        raise RuntimeError(
            "encoder checkpoint is not an exact runtime load: "
            f"missing={missing}, unexpected={unexpected}, mismatched={mismatched}"
        )
    tokenizer_fallback_used = False
    try:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    except Exception:
        tokenizer_file = checkpoint / "tokenizer.json"
        if not tokenizer_file.is_file():
            raise
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file))
        tokenizer_fallback_used = True
    meta = [name for name, value in model.named_parameters() if value.is_meta]
    if meta:
        raise RuntimeError(f"converted checkpoint retains meta tensors: {meta[:5]}")
    shared = model.shared.weight
    embedding_values_equal = torch.equal(model.encoder.embed_tokens.weight, shared)
    if not embedding_values_equal:
        raise RuntimeError("converted encoder embedding does not match shared.weight")
    tied_before_runtime_normalization = (
        model.encoder.embed_tokens.weight.data_ptr() == shared.data_ptr()
    )
    if not tied_before_runtime_normalization:
        # Mirrors CodeT5SupportEncoder's compatibility normalization for
        # Transformers releases that materialize the exact LongT5 alias as a
        # separate parameter.
        model.encoder.embed_tokens = model.shared
    tied_encoder = model.encoder.embed_tokens.weight.data_ptr() == shared.data_ptr()
    if not tied_encoder:
        raise RuntimeError("runtime embedding normalization did not tie the encoder")
    parameters = list(model.parameters())
    input_ids = torch.tensor([[5, 6, 7, 8, 1]], dtype=torch.long)
    mask = torch.ones_like(input_ids)
    with torch.no_grad():
        hidden = model(input_ids=input_ids, attention_mask=mask).last_hidden_state
    if not torch.isfinite(hidden).all():
        raise RuntimeError("converted encoder smoke output is non-finite")
    weights = sorted(checkpoint.glob("*.safetensors")) + sorted(checkpoint.glob("*.bin"))
    report = {
        "format_version": 1,
        "status": "pass",
        "checkpoint": str(checkpoint),
        "model_class": model_class.__name__,
        "model_type": config.model_type,
        "encoder_layer_count": len(model.encoder.block),
        "unique_parameter_count": sum(value.numel() for value in parameters),
        "meta_tensor_count": len(meta),
        "shared_embedding_tied_to_encoder": tied_encoder,
        "embedding_values_equal_before_runtime_tie": embedding_values_equal,
        "tied_before_runtime_normalization": tied_before_runtime_normalization,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "mismatched_keys": mismatched,
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_fallback_used": tokenizer_fallback_used,
        "tokenizer_vocab_size": len(tokenizer),
        "encoder_smoke_shape": list(hidden.shape),
        "encoder_smoke_mean": float(hidden.float().mean()),
        "encoder_smoke_std": float(hidden.float().std()),
        "weight_sha256s": {path.name: sha256(path) for path in weights},
    }
    output = checkpoint / "load_validation.json"
    temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
