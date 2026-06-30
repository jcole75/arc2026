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

ARC_NUMERIC_TOKENS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "\n", "=", ";"]
DEFAULT_PRESERVED_LOWERCASE = "abcdefghij"
PRESERVED_CONTROL_TOKENS = ("<start_of_turn>", "<end_of_turn>")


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


def _source_token_id(source_tokenizer: Any, token: str) -> int | None:
    try:
        token_id = source_tokenizer.convert_tokens_to_ids(token)
    except Exception:
        token_id = None
    unk_id = getattr(source_tokenizer, "unk_token_id", None)
    if token_id is not None and token_id != unk_id:
        return int(token_id)
    if token == getattr(source_tokenizer, "unk_token", None) and unk_id is not None:
        return int(unk_id)
    return None


def _add_unique_token(tokens: list[str], token: str | None) -> None:
    if token is not None and token and token not in tokens:
        tokens.append(token)


def _build_preserved_numeric_vocab(
    source_tokenizer: Any,
    *,
    lowercase_tokens: str,
    unused_count: int,
) -> tuple[dict[str, int], list[str], dict[str, Any]]:
    tokens: list[str] = []
    special_tokens: list[str] = []
    for attr in ("pad_token", "eos_token", "bos_token", "unk_token"):
        token = getattr(source_tokenizer, attr, None)
        _add_unique_token(tokens, token)
        _add_unique_token(special_tokens, token)
    mask_literal = "<mask>" if _source_token_id(source_tokenizer, "<mask>") is not None else None
    _add_unique_token(tokens, mask_literal)
    _add_unique_token(special_tokens, mask_literal)
    _add_unique_token(tokens, getattr(source_tokenizer, "mask_token", None))
    _add_unique_token(special_tokens, getattr(source_tokenizer, "mask_token", None))

    for token in ("<2mass>", "[@BOS@]"):
        if _source_token_id(source_tokenizer, token) is not None:
            _add_unique_token(tokens, token)
            _add_unique_token(special_tokens, token)
    for idx in range(max(0, int(unused_count))):
        token = f"<unused{idx}>"
        if _source_token_id(source_tokenizer, token) is not None:
            _add_unique_token(tokens, token)
            _add_unique_token(special_tokens, token)
    for token in PRESERVED_CONTROL_TOKENS:
        if _source_token_id(source_tokenizer, token) is not None:
            _add_unique_token(tokens, token)
            _add_unique_token(special_tokens, token)

    additional = getattr(source_tokenizer, "additional_special_tokens", None) or []
    for token in additional:
        _add_unique_token(tokens, str(token))
        _add_unique_token(special_tokens, str(token))
    for token in getattr(source_tokenizer, "all_special_tokens", None) or []:
        if str(token) not in {"<pad>", "<eos>", "<bos>", "<unk>"}:
            _add_unique_token(tokens, str(token))
            _add_unique_token(special_tokens, str(token))

    for token in ARC_NUMERIC_TOKENS:
        _add_unique_token(tokens, token)
    for token in lowercase_tokens:
        _add_unique_token(tokens, token)

    vocab = {token: idx for idx, token in enumerate(tokens)}
    metadata = {
        "arc_numeric_tokens": list(ARC_NUMERIC_TOKENS),
        "lowercase_tokens": list(lowercase_tokens),
        "unused_requested": int(unused_count),
        "unused_kept": [token for token in tokens if token.startswith("<unused")],
        "special_tokens_kept": list(special_tokens),
    }
    return vocab, special_tokens, metadata


def _write_wordlevel_tokenizer_files(
    output_dir: Path,
    vocab: dict[str, int],
    special_tokens: list[str],
    *,
    model_max_length: int,
) -> None:
    eos_id = vocab.get("<eos>")
    if eos_id is None:
        raise ValueError("Reduced tokenizer must contain <eos>")
    added_tokens = [
        {
            "id": int(vocab[token]),
            "content": token,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": token in special_tokens,
        }
        for token in sorted(vocab, key=vocab.get)
        if token in special_tokens
    ]
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": "[\\s\\S]"},
            "behavior": "Isolated",
            "invert": False,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "<eos>", "type_id": 0}}],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<eos>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 0}},
                {"SpecialToken": {"id": "<eos>", "type_id": 0}},
            ],
            "special_tokens": {"<eos>": {"id": "<eos>", "ids": [int(eos_id)], "tokens": ["<eos>"]}},
        },
        "decoder": {"type": "Replace", "pattern": {"String": " "}, "content": ""},
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
    }
    _write_json(output_dir / "tokenizer.json", tokenizer_json)

    tokenizer_config: dict[str, Any] = {
        "backend": "tokenizers",
        "eos_token": "<eos>",
        "model_max_length": int(model_max_length),
        "pad_token": "<pad>",
        "tokenizer_class": "TokenizersBackend",
        "unk_token": "<unk>",
    }
    special_map: dict[str, Any] = {
        "eos_token": "<eos>",
        "pad_token": "<pad>",
        "unk_token": "<unk>",
    }
    if "<bos>" in vocab:
        tokenizer_config["bos_token"] = "<bos>"
        special_map["bos_token"] = "<bos>"
    if "<mask>" in vocab:
        tokenizer_config["mask_token"] = "<mask>"
        special_map["mask_token"] = "<mask>"
    additional_special_tokens = [
        token
        for token in special_tokens
        if token not in {"<pad>", "<eos>", "<bos>", "<unk>", "<mask>"}
    ]
    tokenizer_config["additional_special_tokens"] = additional_special_tokens
    tokenizer_config["extra_special_tokens"] = additional_special_tokens
    special_map["additional_special_tokens"] = additional_special_tokens
    _write_json(output_dir / "tokenizer_config.json", tokenizer_config)
    _write_json(output_dir / "special_tokens_map.json", special_map)


def _build_row_map(source_tokenizer: Any, numeric_vocab: dict[str, int]) -> tuple[list[int], dict[str, Any]]:
    special_ids = {
        "<pad>": int(source_tokenizer.pad_token_id),
        "<eos>": int(source_tokenizer.eos_token_id),
        "<unk>": int(source_tokenizer.unk_token_id),
    }
    row_ids = [0] * len(numeric_vocab)
    details: dict[str, Any] = {}
    for token, numeric_id in sorted(numeric_vocab.items(), key=lambda item: item[1]):
        exact_source_id = _source_token_id(source_tokenizer, token)
        if exact_source_id is not None:
            source_ids = [exact_source_id]
        elif token in special_ids:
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
    token_ids: dict[str, int] | None = None,
) -> dict[str, Any]:
    config = json.loads(json.dumps(config))
    model_type = str(config.get("model_type") or "").lower()
    token_ids = token_ids or {}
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
        _set_if_present_or_forced(config, (*scope, "pad_token_id"), token_ids.get("<pad>", 0), force=force)
        _set_if_present_or_forced(config, (*scope, "eos_token_id"), token_ids.get("<eos>", 1), force=force)
        _set_if_present_or_forced(config, (*scope, "bos_token_id"), token_ids.get("<bos>", 2), force=force)
        if "<unk>" in token_ids:
            _set_if_present_or_forced(config, (*scope, "unk_token_id"), token_ids["<unk>"], force=force)
        if "<mask>" in token_ids:
            _set_if_present_or_forced(config, (*scope, "mask_token_id"), token_ids["<mask>"], force=force)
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

    from transformers import AutoTokenizer

    source_tokenizer = AutoTokenizer.from_pretrained(
        args.source_model,
        token=True,
        trust_remote_code=True,
        cache_dir=str(cache_dir),
    )
    tokenizer_metadata: dict[str, Any] = {}
    if args.tokenizer_mode == "preserve_ul2_numericchars":
        numeric_vocab, special_tokens, tokenizer_metadata = _build_preserved_numeric_vocab(
            source_tokenizer,
            lowercase_tokens=str(args.preserved_lowercase_tokens or ""),
            unused_count=int(args.preserved_unused_count),
        )
        _write_wordlevel_tokenizer_files(
            output_dir,
            numeric_vocab,
            special_tokens,
            model_max_length=int(args.model_max_length),
        )
    else:
        numeric_files: dict[str, Path] = {}
        for filename in NUMERIC_TOKENIZER_FILES:
            path = _download_file(args.numeric_tokenizer_repo, filename, token=True, cache_dir=cache_dir)
            if path is not None:
                numeric_files[filename] = path
                shutil.copy2(path, output_dir / filename)
        if "tokenizer.json" not in numeric_files or "tokenizer_config.json" not in numeric_files:
            raise RuntimeError(f"Missing numeric tokenizer files from {args.numeric_tokenizer_repo}")
        numeric_vocab = _numeric_vocab(numeric_files["tokenizer.json"])
        tokenizer_metadata = {"copied_tokenizer_files": sorted(str(k) for k in numeric_files)}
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
        token_ids=numeric_vocab,
    )
    model_type = str(config.get("model_type") or "").lower()
    _write_json(output_dir / "config.json", config)

    gen_config_path = source_dir / "generation_config.json"
    if gen_config_path.exists():
        gen_config = _read_json(gen_config_path)
        gen_config["pad_token_id"] = numeric_vocab.get("<pad>", 0)
        gen_config["eos_token_id"] = numeric_vocab.get("<eos>", 1)
        gen_config["bos_token_id"] = numeric_vocab.get("<bos>", 2)
        if "<mask>" in numeric_vocab:
            gen_config["mask_token_id"] = numeric_vocab["<mask>"]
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
            "tokenizer_mode": args.tokenizer_mode,
            "tokenizer_metadata": tokenizer_metadata,
            "vision_tower_dropped": vision_tower_dropped,
            "source_vocab_keys": sorted(source_vocab_keys),
            "source_eoi_keys": sorted(source_eoi_keys),
            "vocab_size": vocab_size,
            "dtype": str(args.dtype),
            "row_map": row_map_details,
        },
    )

    if args.tokenizer_mode == "repo_numericchars":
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
                (
                    "- copied the 16-token numeric character tokenizer from "
                    f"`{args.numeric_tokenizer_repo}`"
                    if args.tokenizer_mode == "repo_numericchars"
                    else "- built a reduced tokenizer preserving ARC numeric characters, source UL2/control tokens, "
                    "chat turn tokens, `<mask>`, and selected lowercase letters"
                ),
                f"- resized vocabulary-sized embedding/output tensors to {vocab_size} rows",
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
    parser.add_argument(
        "--tokenizer-mode",
        choices=["repo_numericchars", "preserve_ul2_numericchars"],
        default="repo_numericchars",
    )
    parser.add_argument("--preserved-unused-count", type=int, default=100)
    parser.add_argument("--preserved-lowercase-tokens", default=DEFAULT_PRESERVED_LOWERCASE)
    parser.add_argument("--model-max-length", type=int, default=8192)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
