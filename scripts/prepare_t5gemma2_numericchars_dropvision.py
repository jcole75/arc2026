#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


NUMERIC_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open() as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n")


def _set_nested(data: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    cur: dict[str, Any] = data
    for key in path[:-1]:
        nxt = cur.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[key] = nxt
        cur = nxt
    cur[path[-1]] = value


def _numeric_vocab(tokenizer_json: Path) -> dict[str, int]:
    data = _read_json(tokenizer_json)
    model = data.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("vocab"), dict):
        raise ValueError(f"Could not find WordLevel vocab in {tokenizer_json}")
    return {str(token): int(idx) for token, idx in model["vocab"].items()}


def _build_row_map(source_tokenizer: Any, numeric_vocab: dict[str, int]) -> tuple[list[int], dict[str, Any]]:
    special_ids = {
        "<pad>": int(source_tokenizer.pad_token_id),
        "<eos>": int(source_tokenizer.eos_token_id),
        "<unk>": int(source_tokenizer.unk_token_id),
    }
    row_ids = [0] * len(numeric_vocab)
    details: dict[str, Any] = {}
    for token, numeric_id in sorted(numeric_vocab.items(), key=lambda item: item[1]):
        if token in special_ids:
            source_ids = [special_ids[token]]
        else:
            source_ids = [int(tok) for tok in source_tokenizer.encode(token, add_special_tokens=False)]
        if not source_ids:
            source_ids = [int(source_tokenizer.unk_token_id)]
        row_ids[numeric_id] = source_ids[0]
        details[token] = {
            "numeric_id": numeric_id,
            "source_ids": source_ids,
            "used_source_id": source_ids[0],
            "single_source_token": len(source_ids) == 1,
        }
    return row_ids, details


def _has_nested(data: dict[str, Any], path: tuple[str, ...]) -> bool:
    cur: Any = data
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return False
        cur = cur[key]
    return True


def _set_if_present_or_forced(
    data: dict[str, Any],
    path: tuple[str, ...],
    value: Any,
    *,
    force: bool = False,
) -> None:
    if force or _has_nested(data, path):
        _set_nested(data, path, value)


def _modify_t5gemma_config(
    config: dict[str, Any],
    vocab_size: int,
    *,
    vision_tower_dropped: bool,
) -> dict[str, Any]:
    config = json.loads(json.dumps(config))
    model_type = str(config.get("model_type") or "").lower()
    for path in (
        ("vocab_size",),
        ("encoder", "vocab_size"),
        ("encoder", "text_config", "vocab_size"),
        ("decoder", "vocab_size"),
    ):
        _set_if_present_or_forced(
            config,
            path,
            vocab_size,
            force=path != ("vocab_size",) or model_type in {"t5gemma", "t5gemma2"},
        )
    for path in (
        ("tie_word_embeddings",),
        ("encoder", "tie_word_embeddings"),
        ("encoder", "text_config", "tie_word_embeddings"),
        ("decoder", "tie_word_embeddings"),
    ):
        if model_type == "t5gemma2":
            # The drop-vision runtime patch disables invalid tying before load.
            # Preserve this legacy flag for old T5Gemma2 numeric exports.
            _set_nested(config, path, True)
        else:
            # Plain text-only T5Gemma has distinct encoder/decoder embeddings
            # in the source checkpoint and no separate LM-head tensor.
            _set_if_present_or_forced(config, path, False, force=model_type == "t5gemma")
    for scope in ((), ("encoder", "text_config"), ("decoder",)):
        force = scope == ()
        _set_if_present_or_forced(config, (*scope, "pad_token_id"), 0, force=force)
        _set_if_present_or_forced(config, (*scope, "eos_token_id"), 1, force=force)
        _set_if_present_or_forced(config, (*scope, "bos_token_id"), 2, force=force)
    config["arc_numericchars_text_only"] = True
    config["arc_dropvision_text_only"] = bool(vision_tower_dropped)
    return config


def _copy_optional_file(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copy2(src, dst)


def _download_file(repo_id: str, filename: str, *, token: bool, cache_dir: Path) -> Path | None:
    try:
        return Path(hf_hub_download(repo_id, filename, token=token, cache_dir=str(cache_dir)))
    except Exception:
        return None


def _is_dropped_key(key: str) -> bool:
    return ".vision_tower." in key or ".multi_modal_projector." in key


def _is_vocab_sized_key(key: str) -> bool:
    return key in {
        "model.encoder.embed_tokens.weight",
        "model.decoder.embed_tokens.weight",
        "lm_head.out_proj.weight",
        "lm_head.weight",
        "shared.weight",
    }


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def prepare(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists():
        if not args.force:
            raise FileExistsError(f"{output_dir} already exists; pass --force to overwrite")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    cache_dir = Path(args.cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading source snapshot: {args.source_model}")
    source_dir = Path(
        snapshot_download(
            args.source_model,
            token=True,
            cache_dir=str(cache_dir),
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "model-*.safetensors",
                "model.safetensors.index.json",
            ],
        )
    )
    print(f"Source snapshot: {source_dir}")

    numeric_files: dict[str, Path] = {}
    for filename in NUMERIC_TOKENIZER_FILES:
        path = _download_file(args.numeric_tokenizer_repo, filename, token=True, cache_dir=cache_dir)
        if path is not None:
            numeric_files[filename] = path
            shutil.copy2(path, output_dir / filename)
    if "tokenizer.json" not in numeric_files or "tokenizer_config.json" not in numeric_files:
        raise RuntimeError(f"Missing numeric tokenizer files from {args.numeric_tokenizer_repo}")

    from transformers import AutoTokenizer

    source_tokenizer = AutoTokenizer.from_pretrained(
        args.source_model,
        token=True,
        trust_remote_code=True,
        cache_dir=str(cache_dir),
    )
    numeric_vocab = _numeric_vocab(numeric_files["tokenizer.json"])
    row_ids, row_map_details = _build_row_map(source_tokenizer, numeric_vocab)
    vocab_size = len(row_ids)
    row_index = torch.tensor(row_ids, dtype=torch.long)
    print(f"Numeric vocab size: {vocab_size}")
    print(f"Embedding row map: {row_ids}")

    source_index = _read_json(source_dir / "model.safetensors.index.json")
    weight_map = source_index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError("Source checkpoint is expected to be a sharded safetensors checkpoint")

    vision_tower_dropped = any(_is_dropped_key(str(key)) for key in weight_map)
    source_vocab_keys = {str(key) for key in weight_map if _is_vocab_sized_key(str(key))}
    source_eoi_keys = {str(key) for key in weight_map if str(key).endswith(".eoi_embedding")}

    source_config = _read_json(source_dir / "config.json")
    config = _modify_t5gemma_config(
        source_config,
        vocab_size,
        vision_tower_dropped=vision_tower_dropped,
    )
    model_type = str(config.get("model_type") or "").lower()
    _write_json(output_dir / "config.json", config)

    gen_config_path = source_dir / "generation_config.json"
    if gen_config_path.exists():
        gen_config = _read_json(gen_config_path)
        gen_config["pad_token_id"] = 0
        gen_config["eos_token_id"] = 1
        gen_config["bos_token_id"] = 2
        _write_json(output_dir / "generation_config.json", gen_config)

    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for key, shard_name in weight_map.items():
        shard_to_keys[str(shard_name)].append(str(key))

    output_weight_map: dict[str, str] = {}
    total_size = 0
    written_keys: set[str] = set()
    shard_names = sorted(shard_to_keys)
    for shard_idx, shard_name in enumerate(shard_names, start=1):
        source_shard = source_dir / shard_name
        output_shard = f"model-{shard_idx:05d}-of-{len(shard_names):05d}.safetensors"
        tensors: dict[str, torch.Tensor] = {}
        print(f"Converting shard {shard_idx}/{len(shard_names)}: {shard_name}")
        with safe_open(source_shard, framework="pt", device="cpu") as handle:
            for key in shard_to_keys[shard_name]:
                if _is_dropped_key(key):
                    continue
                if _is_vocab_sized_key(key):
                    embedding = handle.get_tensor(key)
                    small = embedding.index_select(0, row_index).contiguous()
                    tensors[key] = small
                    continue
                if key.endswith(".eoi_embedding"):
                    eoi = handle.get_tensor(key).contiguous()
                    tensors[key] = eoi
                    continue
                tensors[key] = handle.get_tensor(key).contiguous()

        if (
            "model.encoder.embed_tokens.weight" in tensors
            and "model.decoder.embed_tokens.weight" not in source_vocab_keys
            and "model.decoder.embed_tokens.weight" not in written_keys
        ):
            tensors["model.decoder.embed_tokens.weight"] = tensors["model.encoder.embed_tokens.weight"].clone()
        if (
            "model.encoder.embed_tokens.weight" in tensors
            and "lm_head.out_proj.weight" not in source_vocab_keys
            and "lm_head.out_proj.weight" not in written_keys
            and model_type == "t5gemma2"
        ):
            tensors["lm_head.out_proj.weight"] = tensors["model.encoder.embed_tokens.weight"].clone()
        if (
            "lm_head.out_proj.weight" not in source_vocab_keys
            and "lm_head.out_proj.weight" not in written_keys
            and model_type == "t5gemma"
        ):
            if "model.decoder.embed_tokens.weight" in tensors:
                tensors["lm_head.out_proj.weight"] = tensors["model.decoder.embed_tokens.weight"].clone()
            elif (
                "model.decoder.embed_tokens.weight" not in source_vocab_keys
                and "model.encoder.embed_tokens.weight" in tensors
            ):
                tensors["lm_head.out_proj.weight"] = tensors["model.encoder.embed_tokens.weight"].clone()
        if (
            "model.encoder.embed_tokens.eoi_embedding" in tensors
            and "model.decoder.embed_tokens.eoi_embedding" not in source_eoi_keys
            and "model.decoder.embed_tokens.eoi_embedding" not in written_keys
        ):
            tensors["model.decoder.embed_tokens.eoi_embedding"] = tensors[
                "model.encoder.embed_tokens.eoi_embedding"
            ].clone()

        save_file(tensors, output_dir / output_shard, metadata={"format": "pt"})
        for key, tensor in tensors.items():
            output_weight_map[key] = output_shard
            total_size += _tensor_nbytes(tensor)
        written_keys.update(tensors)
        print(f"  wrote {len(tensors)} tensors -> {output_shard}")

    if any(_is_dropped_key(key) for key in output_weight_map):
        raise RuntimeError("Internal error: dropped vision/projector key was written")
    required_keys = {
        "model.encoder.embed_tokens.weight",
        "model.decoder.embed_tokens.weight",
    }
    if model_type in {"t5gemma", "t5gemma2"}:
        required_keys.add("lm_head.out_proj.weight")
    required_keys.update(key for key in source_vocab_keys if key.startswith("lm_head."))
    required_keys.update(source_eoi_keys)
    for required in sorted(required_keys):
        if required not in written_keys:
            raise RuntimeError(f"Missing required output tensor: {required}")

    _write_json(
        output_dir / "model.safetensors.index.json",
        {
            "metadata": {"total_size": total_size},
            "weight_map": dict(sorted(output_weight_map.items())),
        },
    )
    _write_json(
        output_dir / "nvarc_export_metadata.json",
        {
            "base_model": args.source_model,
            "numeric_tokenizer_repo": args.numeric_tokenizer_repo,
            "tokenizer_mode": "numeric_chars",
            "vision_tower_dropped": vision_tower_dropped,
            "source_vocab_keys": sorted(source_vocab_keys),
            "source_eoi_keys": sorted(source_eoi_keys),
            "vocab_size": vocab_size,
            "dtype": str(args.dtype),
            "row_map": row_map_details,
        },
    )

    notice = _download_file(args.numeric_tokenizer_repo, "NOTICE", token=True, cache_dir=cache_dir)
    if notice is not None:
        shutil.copy2(notice, output_dir / "NOTICE")

    (output_dir / "README.md").write_text(
        "\n".join(
            [
                "---",
                "license: gemma",
                "library_name: transformers",
                "pipeline_tag: text2text-generation",
                "tags:",
                "  - t5gemma",
                "  - text2text-generation",
                "  - arc",
                "  - nvarc",
                "  - numeric_chars",
                "---",
                "",
                f"# {output_dir.name}",
                "",
                f"Text-only numeric-chars derivative of `{args.source_model}`.",
                "",
                "Modifications:",
                "",
                "- copied the 16-token numeric character tokenizer from "
                f"`{args.numeric_tokenizer_repo}`",
                "- resized vocabulary-sized embedding/output tensors to 16 rows",
                "- initialized numeric rows from matching upstream tokenizer rows",
                "- omitted vision tower and multimodal projector weights when present",
                "",
                "For T5Gemma2 exports with dropped vision weights, use the repo runtime dropvision patch before loading.",
                "",
            ]
        )
    )

    print(f"Prepared T5Gemma numericchars checkpoint: {output_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a T5Gemma2 numericchars text-only checkpoint.")
    parser.add_argument("--source-model", default="google/t5gemma-2-4b-4b")
    parser.add_argument(
        "--numeric-tokenizer-repo",
        default="mindware/t5gemma2-1b-1b-custom-numericchars-dropvision",
    )
    parser.add_argument(
        "--output-dir",
        default="/media/jcole75/8T/arc2026-models/t5gemma2/t5gemma-2-4b-4b-numericchars-dropvision",
    )
    parser.add_argument("--cache-dir", default="/media/jcole75/8T/hf_cache")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
