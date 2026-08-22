#!/usr/bin/env python3
"""Convert an ARC layer-dropout Flax seq2seq model to a PyTorch encoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def preserve_fast_tokenizer(source: Path, output: Path) -> None:
    """Copy the checkpoint's fast tokenizer when slow conversion omitted it."""

    source_tokenizer_json = source / "tokenizer.json"
    output_tokenizer_json = output / "tokenizer.json"
    if source_tokenizer_json.is_file() and not output_tokenizer_json.is_file():
        shutil.copy2(source_tokenizer_json, output_tokenizer_json)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gcs-uri", required=True)
    return parser.parse_args()


def load_complete_flax_model(model_class, config, source: Path):
    """Load a full seq2seq Flax checkpoint without leaving meta tensors.

    Transformers 4.57's LongT5 override can receive ``None`` instead of the
    expected loading-info dictionary after its generic meta-device loader.
    The explicit converter uses the same canonical Flax key mapping on a
    normally allocated model and avoids that wrapper bug.
    """

    try:
        model = model_class.from_pretrained(
            source,
            from_flax=True,
            local_files_only=True,
            low_cpu_mem_usage=False,
        )
    except AttributeError as error:
        if "'NoneType' object has no attribute 'get'" not in str(error):
            raise
        from transformers.modeling_flax_pytorch_utils import (
            load_flax_checkpoint_in_pytorch_model,
        )

        model = model_class(config)
        model = load_flax_checkpoint_in_pytorch_model(
            model, source / "flax_model.msgpack"
        )
    meta = [name for name, parameter in model.named_parameters() if parameter.is_meta]
    if meta:
        raise RuntimeError(f"Flax conversion left meta parameters: {meta[:8]}")
    return model


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    required = (source / "config.json", source / "flax_model.msgpack")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    from transformers import (
        AutoConfig,
        AutoTokenizer,
        LongT5EncoderModel,
        LongT5ForConditionalGeneration,
        T5EncoderModel,
        T5ForConditionalGeneration,
    )

    config = AutoConfig.from_pretrained(source, local_files_only=True)
    model_type = str(config.model_type).lower()
    if model_type == "t5":
        model_class = T5ForConditionalGeneration
        encoder_class = T5EncoderModel
    elif model_type == "longt5":
        model_class = LongT5ForConditionalGeneration
        encoder_class = LongT5EncoderModel
    else:
        raise ValueError(f"unsupported layer-drop model type: {model_type}")
    # Convert the complete seq2seq wrapper first. Loading a Flax seq2seq
    # checkpoint directly into an encoder-only PyTorch class loses the shared
    # embedding on several Transformers releases. Transplant the fully loaded
    # encoder into the matching encoder-only wrapper so the saved artifact is
    # both compact and exactly compatible with DRM's runtime loader.
    full_model = load_complete_flax_model(model_class, config, source)
    model = encoder_class(config)
    model.shared = full_model.shared
    model.encoder = full_model.encoder
    model.tie_weights()
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            source, local_files_only=True, use_fast=True
        )
    except Exception:
        # The LongT5 snapshot's tokenizer.json was written by a newer
        # tokenizers release than its model converter.  Reconstructing from
        # the checkpoint's original SentencePiece model preserves IDs.
        tokenizer = AutoTokenizer.from_pretrained(
            source, local_files_only=True, use_fast=False
        )
    output.mkdir(parents=True)
    model.save_pretrained(output, safe_serialization=True)
    # Transformers 5.x no longer restores LongT5EncoderModel's shared token
    # embedding into encoder.embed_tokens when only shared.weight is present.
    # Safetensors normally drops this tied alias. Store an exact cloned alias so
    # the DRM runtime cannot silently create a random encoder embedding.
    if model_type == "longt5":
        from safetensors.torch import load_file, save_file

        weights_path = output / "model.safetensors"
        state = load_file(weights_path)
        embedding_key = "encoder.embed_tokens.weight"
        if embedding_key not in state:
            state[embedding_key] = state["shared.weight"].clone()
            temporary_weights = output / f"model.safetensors.tmp-{os.getpid()}"
            save_file(state, temporary_weights, metadata={"format": "pt"})
            os.replace(temporary_weights, weights_path)
    tokenizer.save_pretrained(output)
    # A legacy LongT5 tokenizer may be reconstructed as a slow SentencePiece
    # tokenizer by the converter environment. Preserve the checkpoint's own
    # fast-tokenizer serialization for runtimes where sentencepiece is absent.
    preserve_fast_tokenizer(source, output)
    copied = []
    for path in source.iterdir():
        if path.name.startswith("train_") and path.suffix in {".yaml", ".json"}:
            shutil.copy2(path, output / path.name)
            copied.append(path.name)
    weight_files = sorted(
        path for path in output.iterdir() if path.name.endswith((".bin", ".safetensors"))
    )
    if not weight_files:
        raise RuntimeError("conversion produced no PyTorch weight artifact")
    manifest = {
        "format_version": 1,
        "source_gcs_uri": args.gcs_uri,
        "source_directory": str(source),
        "source_flax_sha256": sha256(source / "flax_model.msgpack"),
        "model_type": model_type,
        "flax_conversion_model_class": model_class.__name__,
        "converted_model_class": encoder_class.__name__,
        "encoder_layer_count": len(model.encoder.block),
        "encoder_parameter_count": sum(
            parameter.numel() for parameter in model.encoder.parameters()
        ),
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_vocab_size": len(tokenizer),
        "output_weight_sha256s": {path.name: sha256(path) for path in weight_files},
        "copied_training_manifests": copied,
        "decoder_weights_included": False,
        "drm_loader_matches_converted_model_class": True,
        "weights_reinitialized": False,
    }
    atomic_json(output / "conversion_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
