#!/usr/bin/env python3
"""Prepare a text-only Qwen3.5 checkpoint with the QwenARC 16-token tokenizer.

The target tokenizer matches the existing QwenARC-T5 runtime:

  0..9 -> ids 0..9
  newline -> id 10
  user -> id 11
  assistant -> id 12
  <|endoftext|> / pad -> id 13
  <|im_start|> -> id 14
  <|im_end|> / eos -> id 15

For Qwen3.5 multimodal checkpoints, only ``text_config`` and language-model
weights are exported. Vision/projector/MTP tensors are skipped.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors
from transformers import AutoTokenizer, PreTrainedTokenizerFast


QWENARC16_VOCAB: dict[str, int] = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "Ċ": 10,
    "user": 11,
    "assistant": 12,
    "<|endoftext|>": 13,
    "<|im_start|>": 14,
    "<|im_end|>": 15,
}

TOKEN_TO_SOURCE_TEXT = {
    "Ċ": "\n",
    "<|endoftext|>": "<|endoftext|>",
    "<|im_start|>": "<|im_start|>",
    "<|im_end|>": "<|im_end|>",
}

DROP_PREFIXES = (
    "vision_tower.",
    "visual.",
    "multi_modal_projector.",
    "mm_projector.",
    "projector.",
    "model.vision_tower.",
    "model.visual.",
    "model.embed_audio.",
    "model.embed_vision.",
    "model.vision_embedder.",
    "model.audio_embedder.",
    "model.multi_modal_projector.",
    "model.mm_projector.",
    "model.projector.",
    "mtp.",
)


def _json_load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected JSON object in {path}")
    return data


def _json_dump(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _build_qwenarc16_tokenizer(model_max_length: int) -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(models.WordLevel(vocab=QWENARC16_VOCAB, unk_token="<|endoftext|>"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                pattern=Regex(
                    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                ),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    tokenizer.post_processor = processors.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    tokenizer.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<|endoftext|>",
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
        model_max_length=model_max_length,
        clean_up_tokenization_spaces=False,
    )
    fast.add_bos_token = False
    fast.add_prefix_space = False
    return fast


def _text_config_from_source(source_dir: Path, model_max_length: int) -> dict[str, Any]:
    raw = _json_load(source_dir / "config.json")
    text_cfg = raw.get("text_config")
    config = dict(text_cfg) if isinstance(text_cfg, dict) else dict(raw)
    for key in (
        "vision_config",
        "vision_start_token_id",
        "vision_end_token_id",
        "image_token_id",
        "video_token_id",
        "audio_token_id",
        "mm_config",
        "image_grid_pinpoints",
        "mtp_num_hidden_layers",
        "unsloth_fixed_mtp",
    ):
        config.pop(key, None)
    config["model_type"] = "qwen3_5_text"
    config["architectures"] = ["Qwen3_5ForCausalLM"]
    config["vocab_size"] = len(QWENARC16_VOCAB)
    config["pad_token_id"] = QWENARC16_VOCAB["<|endoftext|>"]
    config["eos_token_id"] = QWENARC16_VOCAB["<|im_end|>"]
    config["bos_token_id"] = None
    config["tie_word_embeddings"] = False
    config["model_max_length"] = int(model_max_length)
    return config


def _map_key(key: str) -> str | None:
    for prefix in DROP_PREFIXES:
        if key.startswith(prefix):
            return None
    if key.startswith("model.language_model."):
        return "model." + key[len("model.language_model.") :]
    if key.startswith("language_model."):
        return "model." + key[len("language_model.") :]
    return key


def _load_weight_map(source_dir: Path) -> tuple[dict[str, str], list[str]]:
    index_path = source_dir / "model.safetensors.index.json"
    if index_path.is_file():
        payload = _json_load(index_path)
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict):
            raise RuntimeError(f"Missing weight_map in {index_path}")
        shard_names = sorted(set(str(name) for name in weight_map.values()))
        return {str(key): str(value) for key, value in weight_map.items()}, shard_names

    single_path = source_dir / "model.safetensors"
    if single_path.is_file():
        with safe_open(single_path, framework="pt", device="cpu") as handle:
            weight_map = {key: single_path.name for key in handle.keys()}
        return weight_map, [single_path.name]

    raise FileNotFoundError(f"No safetensors checkpoint found in {source_dir}")


def _resolve_old_token_ids(tokenizer: Any, target_token: str) -> list[int]:
    text = TOKEN_TO_SOURCE_TEXT.get(target_token, target_token)
    try:
        converted = tokenizer.convert_tokens_to_ids(text)
    except Exception:
        converted = None
    if isinstance(converted, int) and converted >= 0:
        return [int(converted)]
    if text == "<|endoftext|>":
        ids = []
        for attr in ("unk_token_id", "eos_token_id"):
            token_id = getattr(tokenizer, attr, None)
            if token_id is not None:
                ids.append(int(token_id))
        return ids
    if text == "<|im_end|>":
        token_id = getattr(tokenizer, "eos_token_id", None)
        if token_id is not None:
            return [int(token_id)]
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except Exception:
        ids = []
    return [int(token_id) for token_id in ids if token_id is not None]


def _arc16_rows_from_source(
    source_tensor: torch.Tensor,
    source_tokenizer: Any,
    *,
    target_dtype: torch.dtype,
) -> tuple[torch.Tensor, dict[str, Any]]:
    rows: list[torch.Tensor] = []
    source_rows: dict[str, list[int]] = {}
    fallback = source_tensor.detach().float().mean(dim=0)
    for token, new_id in sorted(QWENARC16_VOCAB.items(), key=lambda kv: kv[1]):
        old_ids = [
            token_id
            for token_id in _resolve_old_token_ids(source_tokenizer, token)
            if 0 <= int(token_id) < int(source_tensor.shape[0])
        ]
        source_rows[token] = old_ids
        if old_ids:
            selected = source_tensor[torch.tensor(old_ids, dtype=torch.long, device=source_tensor.device)]
            row = selected.detach().float().mean(dim=0)
        else:
            row = fallback
        rows.append(row.to(dtype=target_dtype))
        assert len(rows) == new_id + 1
    return torch.stack(rows, dim=0).contiguous(), {"source_token_rows": source_rows}


def _read_tensor(source_dir: Path, source_key: str, weight_map: dict[str, str]) -> torch.Tensor:
    shard_path = source_dir / weight_map[source_key]
    with safe_open(shard_path, framework="pt", device="cpu") as handle:
        return handle.get_tensor(source_key)


def _find_mapped_key(weight_map: dict[str, str], wanted: str) -> str | None:
    for source_key in weight_map:
        if _map_key(source_key) == wanted:
            return source_key
    return None


def _copy_sidecars(source_dir: Path, output_dir: Path) -> None:
    for name in ("README.md", "LICENSE", "chat_template.jinja"):
        src = source_dir / name
        if src.is_file():
            shutil.copy2(src, output_dir / name)


def _resolve_source(args: argparse.Namespace) -> Path:
    if args.source_dir is not None:
        return args.source_dir.resolve()
    if not args.source_repo:
        raise SystemExit("Provide --source-repo or --source-dir")
    allow_patterns = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "README.md",
        "LICENSE",
        "model.safetensors",
        "model.safetensors.index.json",
        "model.safetensors-*.safetensors",
    ]
    return Path(
        snapshot_download(
            repo_id=args.source_repo,
            cache_dir=str(args.cache_dir),
            token=True,
            allow_patterns=allow_patterns,
        )
    )


def export_arc16_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    source_dir = _resolve_source(args)
    output_dir = args.output.resolve()
    if not (source_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {source_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    source_tokenizer = AutoTokenizer.from_pretrained(
        source_dir,
        trust_remote_code=True,
        local_files_only=True,
    )
    target_tokenizer = _build_qwenarc16_tokenizer(args.model_max_length)
    target_tokenizer.save_pretrained(output_dir)
    _json_dump(output_dir / "config.json", _text_config_from_source(source_dir, args.model_max_length))
    _json_dump(
        output_dir / "generation_config.json",
        {
            "eos_token_id": QWENARC16_VOCAB["<|im_end|>"],
            "pad_token_id": QWENARC16_VOCAB["<|endoftext|>"],
            "max_new_tokens": int(args.max_generation_length),
        },
    )
    _copy_sidecars(source_dir, output_dir)

    weight_map, shard_names = _load_weight_map(source_dir)
    embed_source_key = _find_mapped_key(weight_map, "model.embed_tokens.weight")
    lm_head_source_key = _find_mapped_key(weight_map, "lm_head.weight")
    if embed_source_key is None:
        raise RuntimeError("Could not locate source embed_tokens weight after key mapping")

    embed_source = _read_tensor(source_dir, embed_source_key, weight_map)
    lm_head_source = _read_tensor(source_dir, lm_head_source_key, weight_map) if lm_head_source_key else embed_source
    new_embed, embed_meta = _arc16_rows_from_source(
        embed_source,
        source_tokenizer,
        target_dtype=embed_source.dtype,
    )
    new_lm_head, head_meta = _arc16_rows_from_source(
        lm_head_source,
        source_tokenizer,
        target_dtype=lm_head_source.dtype,
    )
    if lm_head_source_key is not None:
        del lm_head_source
    del embed_source

    sources_by_shard: dict[str, list[str]] = defaultdict(list)
    for source_key, shard_name in weight_map.items():
        sources_by_shard[shard_name].append(source_key)

    output_weight_map: dict[str, str] = {}
    total_size = 0
    written_shards = 0
    max_shard_bytes = max(1, int(float(args.max_shard_size_gb) * 1024**3))
    pending_tensors: dict[str, torch.Tensor] = {}
    pending_size = 0

    def _tensor_size(tensor: torch.Tensor) -> int:
        return int(tensor.numel()) * int(tensor.element_size())

    def _flush_pending() -> None:
        nonlocal pending_tensors, pending_size, written_shards, total_size
        if not pending_tensors:
            return
        written_shards += 1
        out_name = f"model-{written_shards:05d}.safetensors"
        save_file(pending_tensors, output_dir / out_name, metadata={"format": "pt"})
        for key, tensor in pending_tensors.items():
            output_weight_map[key] = out_name
            total_size += _tensor_size(tensor)
        pending_tensors = {}
        pending_size = 0

    for shard_name in shard_names:
        source_path = source_dir / shard_name
        with safe_open(source_path, framework="pt", device="cpu") as handle:
            for source_key in sources_by_shard.get(shard_name, []):
                mapped_key = _map_key(source_key)
                if mapped_key is None:
                    continue
                if mapped_key == "model.embed_tokens.weight":
                    tensor = new_embed
                elif mapped_key == "lm_head.weight":
                    tensor = new_lm_head
                else:
                    tensor = handle.get_tensor(source_key)
                tensor_size = _tensor_size(tensor)
                if pending_tensors and pending_size + tensor_size > max_shard_bytes:
                    _flush_pending()
                pending_tensors[mapped_key] = tensor
                pending_size += tensor_size
        _flush_pending()

    if "lm_head.weight" not in output_weight_map:
        if pending_tensors and pending_size + _tensor_size(new_lm_head) > max_shard_bytes:
            _flush_pending()
        pending_tensors["lm_head.weight"] = new_lm_head
        pending_size += _tensor_size(new_lm_head)
        _flush_pending()

    if written_shards == 0:
        raise RuntimeError("No tensors were written; key mapping dropped the whole checkpoint")

    _json_dump(
        output_dir / "model.safetensors.index.json",
        {
            "metadata": {"total_size": total_size},
            "weight_map": output_weight_map,
        },
    )
    metadata = {
        "source_model": args.source_repo or str(source_dir),
        "source_dir": str(source_dir),
        "tokenizer_mode": "qwenarc16",
        "vocab_size": len(QWENARC16_VOCAB),
        "text_only": True,
        "dropped_prefixes": list(DROP_PREFIXES),
        "embed_source_key": embed_source_key,
        "lm_head_source_key": lm_head_source_key,
        "embed_init": embed_meta,
        "lm_head_init": head_meta,
        "output_shards": written_shards,
        "total_size": total_size,
    }
    _json_dump(output_dir / "qwenarc16_export_metadata.json", metadata)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo", default=None, help="HF repo id, e.g. unsloth/Qwen3.5-9B")
    parser.add_argument("--source-dir", type=Path, default=None, help="Local source checkpoint directory")
    parser.add_argument("--output", type=Path, required=True, help="Output text-only ARC-16 checkpoint directory")
    parser.add_argument("--cache-dir", type=Path, default=Path("/media/jcole75/8T/hf_cache"))
    parser.add_argument("--model-max-length", type=int, default=8192)
    parser.add_argument("--max-generation-length", type=int, default=930)
    parser.add_argument("--max-shard-size-gb", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    metadata = export_arc16_checkpoint(parse_args())
    print(json.dumps(metadata, indent=2, default=str))


if __name__ == "__main__":
    main()
