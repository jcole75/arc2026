#!/usr/bin/env python3
"""Export a text-only causal LM checkpoint with the 16-token ARC numericchars tokenizer.

This is intended for ARC experiments that mirror the T5Gemma2 numericchars setup:

  vocab = <pad>, <eos>, <unk>, 0..9, newline, =, ;

For multimodal checkpoints that contain a nested text model (for example
Qwen3.5 VL-style configs with ``text_config``), the exporter writes only the
text config and remaps language-model weights to the normal causal-LM key space.
Vision/projector/MTP tensors are dropped.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast


NUMERICCHARS_VOCAB: dict[str, int] = {
    "<pad>": 0,
    "<eos>": 1,
    "<unk>": 2,
    "0": 3,
    "1": 4,
    "2": 5,
    "3": 6,
    "4": 7,
    "5": 8,
    "6": 9,
    "7": 10,
    "8": 11,
    "9": 12,
    "\n": 13,
    "=": 14,
    ";": 15,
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


def _build_numericchars_tokenizer() -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(models.WordLevel(vocab=NUMERICCHARS_VOCAB, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    tokenizer.decoder = decoders.WordPiece(prefix="")
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        model_max_length=2048,
        clean_up_tokenization_spaces=False,
    )


def _normalise_architecture(config_dict: dict[str, Any]) -> dict[str, Any]:
    config = dict(config_dict)
    model_type = str(config.get("model_type") or "").strip().lower()
    arch_by_type = {
        "qwen3_5_text": "Qwen3_5ForCausalLM",
        "qwen3_5_moe_text": "Qwen3_5MoeForCausalLM",
        "gemma": "GemmaForCausalLM",
        "gemma2": "Gemma2ForCausalLM",
        "gemma3_text": "Gemma3ForCausalLM",
        "gemma4_text": "Gemma4ForCausalLM",
        "llama": "LlamaForCausalLM",
        "lfm2": "Lfm2ForCausalLM",
        "lfm2_moe": "Lfm2MoeForCausalLM",
    }
    if model_type in arch_by_type:
        config["architectures"] = [arch_by_type[model_type]]
    else:
        current = config.get("architectures")
        if not isinstance(current, list) or not current:
            config["architectures"] = ["AutoModelForCausalLM"]
    return config


def _text_config_from_source(source_dir: Path) -> dict[str, Any]:
    raw = _json_load(source_dir / "config.json")
    text_cfg = raw.get("text_config")
    if isinstance(text_cfg, dict):
        config = dict(text_cfg)
        if str(config.get("model_type") or "").strip().lower() == "gemma4_unified_text":
            config["model_type"] = "gemma4_text"
    else:
        config = dict(raw)
        for key in (
            "vision_config",
            "vision_start_token_id",
            "vision_end_token_id",
            "image_token_id",
            "video_token_id",
            "audio_token_id",
            "mm_config",
            "image_grid_pinpoints",
        ):
            config.pop(key, None)
    auto_map = config.get("auto_map")
    if isinstance(auto_map, dict):
        required_modules = {
            str(value).split(".", 1)[0]
            for value in auto_map.values()
            if isinstance(value, str) and value.strip()
        }
        if required_modules and not all((source_dir / f"{name}.py").is_file() for name in required_modules):
            config.pop("auto_map", None)
    config["vocab_size"] = len(NUMERICCHARS_VOCAB)
    config["pad_token_id"] = NUMERICCHARS_VOCAB["<pad>"]
    config["eos_token_id"] = NUMERICCHARS_VOCAB["<eos>"]
    config["bos_token_id"] = None
    config["tie_word_embeddings"] = False
    config = _normalise_architecture(config)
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


def _resolve_old_token_ids(tokenizer: Any, text: str) -> list[int]:
    if text == "<pad>":
        token_id = getattr(tokenizer, "pad_token_id", None)
        if token_id is not None:
            return [int(token_id)]
    if text == "<eos>":
        token_id = getattr(tokenizer, "eos_token_id", None)
        if token_id is not None:
            return [int(token_id)]
    if text == "<unk>":
        token_id = getattr(tokenizer, "unk_token_id", None)
        if token_id is not None:
            return [int(token_id)]
        token_id = getattr(tokenizer, "eos_token_id", None)
        if token_id is not None:
            return [int(token_id)]
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except Exception:
        ids = []
    return [int(token_id) for token_id in ids if token_id is not None]


def _numeric_rows_from_source(
    source_tensor: torch.Tensor,
    source_tokenizer: Any,
    *,
    target_dtype: torch.dtype,
) -> tuple[torch.Tensor, dict[str, Any]]:
    rows: list[torch.Tensor] = []
    source_rows: dict[str, list[int]] = {}
    fallback = source_tensor.detach().float().mean(dim=0)
    for token, new_id in sorted(NUMERICCHARS_VOCAB.items(), key=lambda kv: kv[1]):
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


def _find_mapped_key(weight_map: dict[str, str], wanted: str) -> str | None:
    for source_key in weight_map:
        if _map_key(source_key) == wanted:
            return source_key
    return None


def _read_tensor(source_dir: Path, source_key: str, weight_map: dict[str, str]) -> torch.Tensor:
    shard_path = source_dir / weight_map[source_key]
    with safe_open(shard_path, framework="pt", device="cpu") as handle:
        return handle.get_tensor(source_key)


def _copy_tokenizer_sidecars(source_dir: Path, output_dir: Path) -> None:
    for name in ("README.md", "LICENSE", "generation_config.json", "chat_template.jinja", "special_tokens_map.json"):
        src = source_dir / name
        if src.is_file() and not (output_dir / name).exists():
            shutil.copy2(src, output_dir / name)
    for src in source_dir.glob("*.py"):
        dst = output_dir / src.name
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)


def export_numericchars_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    source_dir = args.source.resolve()
    output_dir = args.output.resolve()
    if not (source_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {source_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        source_dir,
        trust_remote_code=True,
        local_files_only=True,
    )
    numeric_tokenizer = _build_numericchars_tokenizer()
    numeric_tokenizer.model_max_length = int(args.model_max_length)
    numeric_tokenizer.save_pretrained(output_dir)

    config = _text_config_from_source(source_dir)
    config["model_max_length"] = int(args.model_max_length)
    _json_dump(output_dir / "config.json", config)
    _json_dump(
        output_dir / "generation_config.json",
        {
            "eos_token_id": NUMERICCHARS_VOCAB["<eos>"],
            "pad_token_id": NUMERICCHARS_VOCAB["<pad>"],
            "max_new_tokens": int(args.max_generation_length),
        },
    )
    _copy_tokenizer_sidecars(source_dir, output_dir)

    weight_map, shard_names = _load_weight_map(source_dir)
    embed_source_key = _find_mapped_key(weight_map, "model.embed_tokens.weight")
    lm_head_source_key = _find_mapped_key(weight_map, "lm_head.weight")
    if embed_source_key is None:
        raise RuntimeError("Could not locate source embed_tokens weight after key mapping")

    embed_source = _read_tensor(source_dir, embed_source_key, weight_map)
    if lm_head_source_key is not None:
        lm_head_source = _read_tensor(source_dir, lm_head_source_key, weight_map)
    else:
        lm_head_source = embed_source
    new_embed, embed_meta = _numeric_rows_from_source(
        embed_source,
        tokenizer,
        target_dtype=embed_source.dtype,
    )
    new_lm_head, head_meta = _numeric_rows_from_source(
        lm_head_source,
        tokenizer,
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
        "source_model": str(source_dir),
        "tokenizer_mode": "numeric_chars",
        "vocab_size": len(NUMERICCHARS_VOCAB),
        "text_only": True,
        "dropped_prefixes": list(DROP_PREFIXES),
        "embed_source_key": embed_source_key,
        "lm_head_source_key": lm_head_source_key,
        "embed_init": embed_meta,
        "lm_head_init": head_meta,
        "output_shards": written_shards,
        "total_size": total_size,
    }
    _json_dump(output_dir / "numericchars_export_metadata.json", metadata)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="HF/Transformers source checkpoint directory")
    parser.add_argument("--output", type=Path, required=True, help="Output checkpoint directory")
    parser.add_argument("--model-max-length", type=int, default=2048)
    parser.add_argument("--max-generation-length", type=int, default=1024)
    parser.add_argument("--max-shard-size-gb", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    metadata = export_numericchars_checkpoint(parse_args())
    print(json.dumps(metadata, indent=2, default=str))


if __name__ == "__main__":
    main()
