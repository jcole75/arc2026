#!/usr/bin/env python3
"""Export iLLaDA with a reduced ARC numericchars tokenizer.

The output vocabulary is:

  <pad>, <eos>, <unk>, <[MASK]>, 0..9, newline, =, ;

The mask token is required for LLaDA/iLLaDA diffusion training and generation,
so this is a 17-token variant of the 16-token T5Gemma numericchars setup.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
from typing import Any

from huggingface_hub import snapshot_download
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast


ILLADA_NUMERICCHARS_VOCAB: dict[str, int] = {
    "<pad>": 0,
    "<eos>": 1,
    "<unk>": 2,
    "<[MASK]>": 3,
    "0": 4,
    "1": 5,
    "2": 6,
    "3": 7,
    "4": 8,
    "5": 9,
    "6": 10,
    "7": 11,
    "8": 12,
    "9": 13,
    "\n": 14,
    "=": 15,
    ";": 16,
}

DEFAULT_REPO = "GSAI-ML/iLLaDA-8B-Instruct"
DEFAULT_CACHE_DIR = "/media/jcole75/8T/hf-cache"
DEFAULT_OUTPUT_DIR = "/media/jcole75/8T/arc2026-models/llada/iLLaDA-8B-Instruct-numericchars"


def _json_load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected JSON object in {path}")
    return data


def _json_dump(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _build_tokenizer(model_max_length: int) -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(models.WordLevel(vocab=ILLADA_NUMERICCHARS_VOCAB, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    tokenizer.decoder = decoders.WordPiece(prefix="")
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        mask_token="<[MASK]>",
        model_max_length=int(model_max_length),
        clean_up_tokenization_spaces=False,
    )


def _resolve_source(source: str, cache_dir: Path) -> Path:
    source_path = Path(source).expanduser()
    if source_path.is_dir():
        return source_path.resolve()
    hf_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    return Path(
        snapshot_download(
            source,
            token=hf_token or None,
            cache_dir=str(cache_dir),
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "model-*.safetensors",
                "model.safetensors.index.json",
                "configuration_illada.py",
                "modeling_illada.py",
                "chat_template.jinja",
                "README.md",
                "LICENSE*",
                "SECURITY.md",
            ],
        )
    )


def _normalise_config(config: dict[str, Any], *, model_max_length: int) -> dict[str, Any]:
    config = json.loads(json.dumps(config))
    config["vocab_size"] = len(ILLADA_NUMERICCHARS_VOCAB)
    config["pad_token_id"] = ILLADA_NUMERICCHARS_VOCAB["<pad>"]
    config["eos_token_id"] = ILLADA_NUMERICCHARS_VOCAB["<eos>"]
    config["bos_token_id"] = None
    config["mask_token_id"] = ILLADA_NUMERICCHARS_VOCAB["<[MASK]>"]
    config["tie_word_embeddings"] = True
    config["model_max_length"] = int(model_max_length)
    config["arc_numericchars_diffusion"] = True
    config["arc_reduced_vocab_size"] = len(ILLADA_NUMERICCHARS_VOCAB)
    return config


def _copy_sidecars(source_dir: Path, output_dir: Path) -> None:
    for name in (
        "configuration_illada.py",
        "modeling_illada.py",
        "chat_template.jinja",
        "LICENSE",
        "LICENSE.txt",
        "SECURITY.md",
    ):
        src = source_dir / name
        if src.is_file():
            shutil.copy2(src, output_dir / src.name)
    modeling_path = output_dir / "modeling_illada.py"
    if modeling_path.is_file():
        text = modeling_path.read_text(encoding="utf-8")
        text = text.replace(
            '_tied_weights_keys = ["lm_head.weight"]',
            '_tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}',
        )
        modeling_path.write_text(text, encoding="utf-8")


def _load_weight_map(source_dir: Path) -> tuple[dict[str, str], list[str]]:
    index_path = source_dir / "model.safetensors.index.json"
    if index_path.is_file():
        payload = _json_load(index_path)
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict):
            raise RuntimeError(f"Missing weight_map in {index_path}")
        return {str(k): str(v) for k, v in weight_map.items()}, sorted(set(map(str, weight_map.values())))
    single_path = source_dir / "model.safetensors"
    if single_path.is_file():
        with safe_open(single_path, framework="pt", device="cpu") as handle:
            return {key: single_path.name for key in handle.keys()}, [single_path.name]
    raise FileNotFoundError(f"No safetensors checkpoint found in {source_dir}")


def _resolve_old_token_ids(tokenizer: Any, text: str, *, original_mask_id: int) -> list[int]:
    if text == "<pad>" and tokenizer.pad_token_id is not None:
        return [int(tokenizer.pad_token_id)]
    if text == "<eos>" and tokenizer.eos_token_id is not None:
        return [int(tokenizer.eos_token_id)]
    if text == "<unk>" and tokenizer.unk_token_id is not None:
        return [int(tokenizer.unk_token_id)]
    if text == "<[MASK]>":
        token_id = tokenizer.convert_tokens_to_ids("<[MASK]>")
        if token_id is not None and int(token_id) >= 0:
            return [int(token_id)]
        return [int(original_mask_id)]
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except Exception:
        ids = []
    return [int(token_id) for token_id in ids if token_id is not None]


def _reduced_rows_from_source(
    source_tensor: torch.Tensor,
    source_tokenizer: Any,
    *,
    original_mask_id: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    rows: list[torch.Tensor] = []
    source_rows: dict[str, list[int]] = {}
    fallback = source_tensor.detach().float().mean(dim=0)
    for token, new_id in sorted(ILLADA_NUMERICCHARS_VOCAB.items(), key=lambda kv: kv[1]):
        old_ids = [
            token_id
            for token_id in _resolve_old_token_ids(source_tokenizer, token, original_mask_id=original_mask_id)
            if 0 <= int(token_id) < int(source_tensor.shape[0])
        ]
        source_rows[token] = old_ids
        if old_ids:
            selected = source_tensor[torch.tensor(old_ids, dtype=torch.long, device=source_tensor.device)]
            row = selected.detach().float().mean(dim=0)
        else:
            row = fallback
        rows.append(row.to(dtype=source_tensor.dtype))
        assert len(rows) == new_id + 1
    return torch.stack(rows, dim=0).contiguous(), {"source_token_rows": source_rows}


def _read_tensor(source_dir: Path, key: str, weight_map: dict[str, str]) -> torch.Tensor:
    with safe_open(source_dir / weight_map[key], framework="pt", device="cpu") as handle:
        return handle.get_tensor(key)


def _tensor_size(tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def export_illada_numericchars(args: argparse.Namespace) -> dict[str, Any]:
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_dir = _resolve_source(args.source, cache_dir)
    output_dir = Path(args.output).expanduser().resolve()
    if output_dir.exists():
        if not args.force:
            raise FileExistsError(f"{output_dir} already exists; pass --force to overwrite")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_tokenizer = AutoTokenizer.from_pretrained(
        source_dir,
        trust_remote_code=True,
        local_files_only=True,
    )
    reduced_tokenizer = _build_tokenizer(int(args.model_max_length))
    reduced_tokenizer.save_pretrained(output_dir)

    source_config = _json_load(source_dir / "config.json")
    _json_dump(output_dir / "config.json", _normalise_config(source_config, model_max_length=args.model_max_length))
    _json_dump(
        output_dir / "generation_config.json",
        {
            "eos_token_id": ILLADA_NUMERICCHARS_VOCAB["<eos>"],
            "pad_token_id": ILLADA_NUMERICCHARS_VOCAB["<pad>"],
            "mask_token_id": ILLADA_NUMERICCHARS_VOCAB["<[MASK]>"],
            "max_new_tokens": int(args.max_generation_length),
        },
    )
    _copy_sidecars(source_dir, output_dir)

    weight_map, shard_names = _load_weight_map(source_dir)
    embed_key = "model.embed_tokens.weight"
    head_key = "lm_head.weight"
    if embed_key not in weight_map:
        raise RuntimeError(f"Missing required tensor: {embed_key}")

    original_mask_id = int(args.original_mask_id)
    embed_source = _read_tensor(source_dir, embed_key, weight_map)
    if head_key in weight_map:
        head_source = _read_tensor(source_dir, head_key, weight_map)
    else:
        head_source = embed_source
    new_embed, embed_meta = _reduced_rows_from_source(
        embed_source,
        source_tokenizer,
        original_mask_id=original_mask_id,
    )
    new_head, head_meta = _reduced_rows_from_source(
        head_source,
        source_tokenizer,
        original_mask_id=original_mask_id,
    )
    del embed_source
    if head_key in weight_map:
        del head_source

    sources_by_shard: dict[str, list[str]] = defaultdict(list)
    for key, shard in weight_map.items():
        sources_by_shard[shard].append(key)

    max_shard_bytes = max(1, int(float(args.max_shard_size_gb) * 1024**3))
    pending: dict[str, torch.Tensor] = {}
    pending_size = 0
    output_weight_map: dict[str, str] = {}
    total_size = 0
    shard_index = 0

    def flush_pending() -> None:
        nonlocal pending, pending_size, shard_index, total_size
        if not pending:
            return
        shard_index += 1
        out_name = f"model-{shard_index:05d}.safetensors"
        save_file(pending, output_dir / out_name, metadata={"format": "pt"})
        for out_key, tensor in pending.items():
            output_weight_map[out_key] = out_name
            total_size += _tensor_size(tensor)
        pending = {}
        pending_size = 0

    for shard_name in shard_names:
        with safe_open(source_dir / shard_name, framework="pt", device="cpu") as handle:
            for key in sources_by_shard.get(shard_name, []):
                if key == embed_key:
                    tensor = new_embed
                elif key == head_key:
                    tensor = new_head
                else:
                    tensor = handle.get_tensor(key)
                size = _tensor_size(tensor)
                if pending and pending_size + size > max_shard_bytes:
                    flush_pending()
                pending[key] = tensor
                pending_size += size
        flush_pending()

    if head_key not in output_weight_map:
        size = _tensor_size(new_head)
        if pending and pending_size + size > max_shard_bytes:
            flush_pending()
        pending[head_key] = new_head
        pending_size += size
        flush_pending()

    if not output_weight_map:
        raise RuntimeError("No tensors were written.")

    _json_dump(
        output_dir / "model.safetensors.index.json",
        {"metadata": {"total_size": total_size}, "weight_map": output_weight_map},
    )
    metadata = {
        "source": str(args.source),
        "source_dir": str(source_dir),
        "tokenizer_mode": "illada_numericchars_diffusion",
        "vocab_size": len(ILLADA_NUMERICCHARS_VOCAB),
        "mask_token": "<[MASK]>",
        "mask_token_id": ILLADA_NUMERICCHARS_VOCAB["<[MASK]>"],
        "original_mask_id": original_mask_id,
        "tie_word_embeddings": True,
        "embed_init": embed_meta,
        "lm_head_init": head_meta,
        "output_shards": shard_index,
        "total_size": total_size,
    }
    _json_dump(output_dir / "numericchars_export_metadata.json", metadata)
    (output_dir / "README.md").write_text(
        "\n".join(
            [
                "---",
                "license: apache-2.0",
                "library_name: transformers",
                "tags:",
                "  - illada",
                "  - llada",
                "  - masked-diffusion",
                "  - arc",
                "  - numeric_chars",
                "---",
                "",
                f"# {output_dir.name}",
                "",
                f"Reduced-vocabulary ARC derivative of `{args.source}`.",
                "",
                "Vocabulary: `<pad>`, `<eos>`, `<unk>`, `<[MASK]>`, digits `0`-`9`, newline, `=`, `;`.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_REPO, help="HF repo id or local source checkpoint directory")
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT_DIR), help="Output checkpoint directory")
    parser.add_argument("--cache-dir", type=Path, default=Path(DEFAULT_CACHE_DIR))
    parser.add_argument("--model-max-length", type=int, default=8192)
    parser.add_argument("--max-generation-length", type=int, default=1024)
    parser.add_argument("--max-shard-size-gb", type=float, default=5.0)
    parser.add_argument("--original-mask-id", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    metadata = export_illada_numericchars(parse_args())
    print(json.dumps(metadata, indent=2, default=str))


if __name__ == "__main__":
    main()
