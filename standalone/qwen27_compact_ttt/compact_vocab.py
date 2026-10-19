"""Runtime vocabulary compaction for the Qwen3.8 small TTT gate.

The compact model keeps the original tokenizer's tokens.  It only changes the
integer IDs presented to the model and selects the corresponding rows from
the input embedding and output head.  This is different from replacing the
tokenizer with a character tokenizer: BPE segmentation of the frozen prompts
and the JSON output grammar remains exactly the upstream segmentation.

The codec is deliberately small and runtime-only.  It is built from prompt
text, allowed output grammar text, and any already encoded visible training
rows.  An unseen upstream token is an error instead of silently mapping to an
unknown row, which keeps an incomplete compaction from producing misleading
TTT results.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence


def _flatten_ids(value: Any) -> Iterator[int]:
    """Yield integer token IDs from nested Python, tensor, or array values."""

    if value is None or isinstance(value, (str, bytes)):
        return
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        if value >= 0:
            yield int(value)
        return
    # Torch tensors and numpy arrays both expose tolist().  Keep this helper
    # optional so importing the codec does not import torch just for metadata.
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        yield from _flatten_ids(tolist())
        return
    if isinstance(value, Iterable):
        for item in value:
            yield from _flatten_ids(item)


def _one_or_many(value: Any) -> Iterator[int]:
    """Handle tokenizer special IDs that may be an int or a list of ints."""

    yield from _flatten_ids(value)


def _encode_source(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer.encode(str(text), add_special_tokens=False)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    return [int(value) for value in encoded]


def _special_token_ids(tokenizer: Any, token: str) -> list[int]:
    """Resolve a special-token string without accepting an unknown fallback."""

    converted = None
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        try:
            converted = convert(token)
        except Exception:
            converted = None
    values = [int(value) for value in _one_or_many(converted)]
    unk_id = getattr(tokenizer, "unk_token_id", None)
    # A tokenizer commonly returns unk_token_id for an unrecognised token.  If
    # the requested token is itself the tokenizer's unk token, retaining that
    # row is correct; otherwise use normal encode() below.
    if values and (token == getattr(tokenizer, "unk_token", None) or values[0] != unk_id):
        return values
    try:
        encoded = _encode_source(tokenizer, token)
    except Exception:
        encoded = []
    return encoded


@dataclass(frozen=True)
class CompactVocabCodec:
    """A reversible compact-ID view over one upstream tokenizer.

    ``compact_to_source[i]`` is the upstream ID represented by compact ID
    ``i``.  The order is deterministic and is recorded in the run metadata so
    model rows and token IDs can be audited together.
    """

    tokenizer: Any
    compact_to_source: tuple[int, ...]
    source_vocab_size: int | None = None

    def __post_init__(self) -> None:
        source = tuple(int(value) for value in self.compact_to_source)
        if any(value < 0 for value in source):
            raise ValueError("compact vocabulary contains a negative source ID")
        if len(set(source)) != len(source):
            raise ValueError("compact vocabulary contains duplicate source IDs")
        object.__setattr__(self, "compact_to_source", source)
        object.__setattr__(self, "source_to_compact", {value: i for i, value in enumerate(source)})

    @property
    def vocab_size(self) -> int:
        return len(self.compact_to_source)

    def __len__(self) -> int:
        return self.vocab_size

    def _missing(self, source_ids: Sequence[int], *, context: str | None = None) -> KeyError:
        missing = sorted({int(value) for value in source_ids if int(value) not in self.source_to_compact})
        suffix = f" while encoding {context!r}" if context is not None else ""
        return KeyError(f"source token IDs are absent from compact vocabulary{suffix}: {missing}")

    def map_ids(self, source_ids: Any, *, context: str | None = None) -> list[int]:
        """Map upstream IDs to compact IDs, rejecting an incomplete map."""

        values = [int(value) for value in _flatten_ids(source_ids)]
        missing = [value for value in values if value not in self.source_to_compact]
        if missing:
            raise self._missing(values, context=context)
        return [self.source_to_compact[value] for value in values]

    def unmap_ids(self, compact_ids: Any) -> list[int]:
        """Map compact IDs back to upstream IDs for the original decoder."""

        values = [int(value) for value in _flatten_ids(compact_ids)]
        invalid = [value for value in values if value < 0 or value >= self.vocab_size]
        if invalid:
            raise IndexError(f"compact token IDs out of range: {sorted(set(invalid))}")
        return [self.compact_to_source[value] for value in values]

    def encode(self, text: str, *, add_special_tokens: bool = False, **kwargs: Any) -> list[int]:
        """Encode with the original tokenizer and remap the resulting IDs."""

        encoded = self.tokenizer.encode(text, add_special_tokens=add_special_tokens, **kwargs)
        return self.map_ids(encoded, context=str(text))

    def decode(
        self,
        ids: Any,
        tokenizer: Any | None = None,
        *,
        skip_special_tokens: bool = False,
        **kwargs: Any,
    ) -> str:
        source_ids = self.unmap_ids(ids)
        decoder = tokenizer if tokenizer is not None else self.tokenizer
        return decoder.decode(source_ids, skip_special_tokens=skip_special_tokens, **kwargs)

    def batch_decode(self, batch_ids: Any, *, skip_special_tokens: bool = False, **kwargs: Any) -> list[str]:
        return [
            self.decode(ids, skip_special_tokens=skip_special_tokens, **kwargs)
            for ids in batch_ids
        ]

    def __call__(
        self,
        text: str | Sequence[str],
        *,
        add_special_tokens: bool = True,
        padding: bool | str = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors: str | None = None,
        return_attention_mask: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Small ``Tokenizer``-compatible batch adapter for ``model.generate``."""

        del kwargs
        rows = [self.encode(text, add_special_tokens=add_special_tokens) for text in [text] if isinstance(text, str)]
        if not rows:
            rows = [self.encode(value, add_special_tokens=add_special_tokens) for value in text]
        if truncation and max_length is not None:
            rows = [row[: int(max_length)] for row in rows]
        if not rows:
            raise ValueError("tokenizer input is empty")

        if padding:
            target = int(max_length) if isinstance(padding, str) and max_length is not None else max(
                len(row) for row in rows
            )
            if max_length is not None and isinstance(padding, str):
                target = int(max_length)
            padded = []
            masks = []
            for row in rows:
                if len(row) > target:
                    if truncation:
                        row = row[:target]
                    else:
                        raise ValueError(f"row length {len(row)} exceeds requested padding width {target}")
                pad_count = target - len(row)
                padded.append([*row, *([self.pad_token_id] * pad_count)])
                masks.append([1] * len(row) + [0] * pad_count)
            rows = padded
        result: dict[str, Any] = {"input_ids": rows if len(rows) > 1 else rows[0]}
        if return_attention_mask:
            if padding:
                mask_rows = masks
            else:
                mask_rows = [[1] * len(row) for row in rows]
            result["attention_mask"] = mask_rows if len(mask_rows) > 1 else mask_rows[0]
        if return_tensors is not None:
            if return_tensors != "pt":
                raise ValueError(f"unsupported return_tensors={return_tensors!r}")
            import torch

            ids = result["input_ids"]
            masks = result.get("attention_mask")
            if not isinstance(ids[0], list):
                ids = [ids]
                if masks is not None and not isinstance(masks[0], list):
                    masks = [masks]
            result["input_ids"] = torch.tensor(ids, dtype=torch.long)
            if masks is not None:
                result["attention_mask"] = torch.tensor(masks, dtype=torch.long)
        return result

    def apply_chat_template(self, *args: Any, tokenize: bool = False, **kwargs: Any) -> Any:
        rendered = self.tokenizer.apply_chat_template(*args, tokenize=tokenize, **kwargs)
        if tokenize:
            return self.map_ids(rendered, context="chat template")
        return rendered

    def convert_tokens_to_ids(self, tokens: str | Sequence[str]) -> int | list[int]:
        if isinstance(tokens, str):
            source_id = _special_token_ids(self.tokenizer, tokens)
            if len(source_id) != 1:
                raise KeyError(f"token does not resolve to one source ID: {tokens!r}")
            return self.map_ids(source_id, context=tokens)[0]
        return [int(self.convert_tokens_to_ids(token)) for token in tokens]

    def convert_ids_to_tokens(self, ids: int | Sequence[int]) -> str | list[str]:
        source_ids = self.unmap_ids(ids)
        converted = self.tokenizer.convert_ids_to_tokens(source_ids)
        if isinstance(ids, int):
            return converted
        return list(converted)

    def get_vocab(self) -> dict[str, int]:
        get_vocab = getattr(self.tokenizer, "get_vocab", None)
        if not callable(get_vocab):
            return {}
        result: dict[str, int] = {}
        for token, source_id in get_vocab().items():
            source_id = int(source_id)
            compact_id = self.source_to_compact.get(source_id)
            if compact_id is not None:
                result[str(token)] = compact_id
        return result

    @property
    def pad_token_id(self) -> int:
        return self._mapped_special_id("pad_token_id", fallback="eos_token_id")

    @property
    def eos_token_id(self) -> int:
        return self._mapped_special_id("eos_token_id")

    @property
    def bos_token_id(self) -> int | None:
        return self._mapped_special_id("bos_token_id", required=False)

    @property
    def unk_token_id(self) -> int | None:
        return self._mapped_special_id("unk_token_id", required=False)

    def _mapped_special_id(self, attr: str, *, fallback: str | None = None, required: bool = True) -> int | None:
        source_id = getattr(self.tokenizer, attr, None)
        if source_id is None and fallback is not None:
            source_id = getattr(self.tokenizer, fallback, None)
        values = list(_one_or_many(source_id))
        if not values:
            if required:
                raise ValueError(f"tokenizer has no {attr} (or fallback)")
            return None
        compact_id = self.source_to_compact.get(values[0])
        if compact_id is None:
            raise KeyError(f"special token ID {values[0]} is absent from compact vocabulary")
        return compact_id

    @property
    def pad_token(self) -> Any:
        return getattr(self.tokenizer, "pad_token", None) or getattr(self.tokenizer, "eos_token", None)

    @property
    def eos_token(self) -> Any:
        return getattr(self.tokenizer, "eos_token", None)

    @property
    def model_max_length(self) -> Any:
        return getattr(self.tokenizer, "model_max_length", None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "source_vocab_size": self.source_vocab_size,
            "compact_to_source": list(self.compact_to_source),
            "source_to_compact": {str(source): compact for source, compact in self.source_to_compact.items()},
        }

    def save(self, path: str | Path) -> None:
        """Compatibility alias used by the standalone runner."""
        self.save_json(path)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def encode_ids(self, source_ids: Any, *, allow_ignore: bool = False) -> list[int]:
        """Map a pre-encoded row, optionally preserving the Trainer -100 mask."""
        if not allow_ignore:
            return self.map_ids(source_ids)

        def values(value: Any) -> Iterator[int]:
            if isinstance(value, bool) or value is None or isinstance(value, (str, bytes)):
                return
            if isinstance(value, int):
                yield int(value)
                return
            tolist = getattr(value, "tolist", None)
            if callable(tolist):
                yield from values(tolist())
                return
            if isinstance(value, Iterable):
                for item in value:
                    yield from values(item)

        result: list[int] = []
        for value in values(source_ids):
            if int(value) == -100:
                result.append(-100)
            else:
                result.extend(self.map_ids([int(value)]))
        return result


def build_compact_codec(
    tokenizer: Any,
    *,
    texts: Iterable[str] = (),
    grammar_texts: Iterable[str] = (),
    token_ids: Iterable[Any] = (),
    special_tokens: Iterable[str] = (),
    include_special: bool = True,
) -> CompactVocabCodec:
    """Build a deterministic compact map from visible prompts and grammar.

    IDs already present in ``token_ids`` are added first.  This lets callers
    build the map directly from the exact encoded training rows, avoiding any
    accidental retokenization.  Prompt and grammar text then add any missing
    IDs in order of first appearance.  Special IDs are included first when
    requested, so padding/EOS configuration is always representable.
    """

    source_ids: list[int] = []
    seen: set[int] = set()

    def add(value: Any) -> None:
        for source_id in _flatten_ids(value):
            if source_id not in seen:
                seen.add(source_id)
                source_ids.append(source_id)

    if include_special:
        for attr in ("pad_token_id", "eos_token_id", "bos_token_id", "unk_token_id"):
            add(getattr(tokenizer, attr, None))
    for token in special_tokens:
        add(_special_token_ids(tokenizer, str(token)))
    for values in token_ids:
        add(values)
    for text in texts:
        add(_encode_source(tokenizer, str(text)))
    for text in grammar_texts:
        add(_encode_source(tokenizer, str(text)))

    if not source_ids:
        raise ValueError("compact vocabulary has no retained token IDs")
    source_vocab_size = getattr(tokenizer, "vocab_size", None)
    try:
        source_vocab_size = int(source_vocab_size) if source_vocab_size is not None else None
    except (TypeError, ValueError):
        source_vocab_size = None
    return CompactVocabCodec(tokenizer, tuple(source_ids), source_vocab_size)


def build_compact_vocab(tokenizer: Any, encoded_rows: Iterable[Any]) -> CompactVocabCodec:
    """Build from the runner's exact pre-tokenized rows.

    This preserves the caller's exact pre-tokenized rows and adds the fixed,
    label-free JSON-grid grammar so hidden query outputs can use BPE merges
    absent from visible rows.
    """

    return build_compact_codec(
        tokenizer,
        token_ids=encoded_rows,
        grammar_texts=default_json_grammar_texts(),
    )


def default_json_grammar_texts() -> tuple[str, ...]:
    """Return label-free JSON-grid strings covering common Qwen BPE merges."""

    values: list[str] = ["[[", "]]", "],[", "],\n[", "[", "]", ",", "\n"]
    for digit in "0123456789":
        values.extend(
            (
                f"[[{digit}]]",
                f"[[{digit},{digit}]]",
                f"[[{digit}],[{digit}]]",
                f"[[{digit},{digit}],[{digit},{digit}]]",
                f"[[{digit},0],[1,{digit}]]",
                f"[[ {digit} , {digit} ], [ {digit} , {digit} ]]",
                f"[\n[{digit},{digit}],\n[{digit},{digit}]\n]",
            )
        )
    values.extend(
        (
            "[[0,1,2,3,4,5,6,7,8,9]]",
            "[[9,8,7,6,5,4,3,2,1,0]]",
            "[[0,0,0,0,0,0,0,0,0,0]]",
            "[[ 0, 1 ], [ 2, 3 ]]",
            "[ [ 0 , 1 ] ]",
        )
    )
    return tuple(values)


def _module_path(root: Any, target: Any) -> str:
    for name, module in root.named_modules():
        if module is target:
            return name or "<root>"
    return type(target).__name__


def _find_embedding(model: Any) -> Any:
    getter = getattr(model, "get_input_embeddings", None)
    if callable(getter):
        try:
            module = getter()
            if module is not None and getattr(module, "weight", None) is not None:
                return module
        except Exception:
            pass
    candidates = [
        module
        for name, module in model.named_modules()
        if name.endswith("embed_tokens") and getattr(module, "weight", None) is not None
    ]
    if not candidates:
        raise RuntimeError("could not locate a Qwen input embedding module")
    return max(candidates, key=lambda module: int(module.weight.shape[0]))


def _find_lm_head(model: Any) -> Any:
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        try:
            module = getter()
            if module is not None and getattr(module, "weight", None) is not None:
                return module
        except Exception:
            pass
    candidates = [
        module
        for name, module in model.named_modules()
        if (name == "lm_head" or name.endswith(".lm_head")) and getattr(module, "weight", None) is not None
    ]
    if not candidates:
        raise RuntimeError("could not locate a Qwen lm_head module")
    return max(candidates, key=lambda module: int(module.weight.shape[0]))


def _data_ptr(weight: Any) -> int | None:
    try:
        return int(weight.data_ptr())
    except Exception:
        return None


def _assign_rows(module: Any, compact_to_source: Sequence[int], *, role: str) -> tuple[list[int], list[int]]:
    import torch
    from torch import nn

    old_weight = getattr(module, "weight", None)
    if old_weight is None or getattr(old_weight, "ndim", 0) != 2:
        raise RuntimeError(f"{role} module has no rank-2 weight")
    weight_type = type(old_weight).__name__.lower()
    if (
        getattr(old_weight, "is_meta", False)
        or getattr(old_weight, "quant_state", None) is not None
        or any(marker in weight_type for marker in ("4bit", "8bit", "int8", "quant"))
        or not torch.is_floating_point(old_weight)
    ):
        raise RuntimeError(f"{role} weight must be a materialized dense floating-point tensor; got {type(old_weight)!r}")
    source_count, width = int(old_weight.shape[0]), int(old_weight.shape[1])
    if not compact_to_source or max(compact_to_source) >= source_count:
        raise ValueError(
            f"{role} rows require source vocab >= {max(compact_to_source) + 1}, got {source_count}"
        )
    index = torch.tensor(compact_to_source, dtype=torch.long, device=old_weight.device)
    with torch.no_grad():
        new_weight = old_weight.detach().index_select(0, index).contiguous()
    new_parameter = nn.Parameter(new_weight, requires_grad=bool(getattr(old_weight, "requires_grad", True)))
    module.weight = new_parameter
    if hasattr(module, "num_embeddings"):
        module.num_embeddings = len(compact_to_source)
    if hasattr(module, "out_features"):
        module.out_features = len(compact_to_source)
    return [source_count, width], [len(compact_to_source), width]


def _assign_bias_rows(module: Any, compact_to_source: Sequence[int], *, source_count: int, role: str) -> bool:
    """Compact an output bias when a model exposes one alongside ``lm_head``."""

    import torch
    from torch import nn

    bias = getattr(module, "bias", None)
    if bias is None:
        return False
    if getattr(bias, "ndim", 0) == 0:
        return False
    if int(bias.ndim) != 1 or int(bias.shape[0]) != int(source_count):
        raise RuntimeError(
            f"{role} bias must have one row per source vocabulary item; got shape {tuple(bias.shape)}"
        )
    if (
        getattr(bias, "is_meta", False)
        or getattr(bias, "quant_state", None) is not None
        or any(marker in type(bias).__name__.lower() for marker in ("4bit", "8bit", "int8", "quant"))
        or not torch.is_floating_point(bias)
    ):
        raise RuntimeError(f"{role} bias must be a materialized dense floating-point tensor")
    index = torch.tensor(compact_to_source, dtype=torch.long, device=bias.device)
    with torch.no_grad():
        new_bias = bias.detach().index_select(0, index).contiguous()
    module.bias = nn.Parameter(new_bias, requires_grad=bool(getattr(bias, "requires_grad", True)))
    return True


def _remap_padding_idx(module: Any, codec: CompactVocabCodec) -> None:
    old_padding = getattr(module, "padding_idx", None)
    if old_padding is None:
        return
    try:
        old_padding = int(old_padding)
    except (TypeError, ValueError):
        module.padding_idx = None
        return
    module.padding_idx = codec.source_to_compact.get(old_padding)


def _update_vocab_attributes(model: Any, old_vocab_size: int, new_vocab_size: int) -> None:
    """Update cached architecture fields in addition to HF config objects."""

    objects = [model]
    try:
        objects.extend(module for _name, module in model.named_modules())
    except Exception:
        pass
    seen: set[int] = set()
    for obj in objects:
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        try:
            value = getattr(obj, "vocab_size", None)
            if isinstance(value, int) and value == int(old_vocab_size):
                setattr(obj, "vocab_size", int(new_vocab_size))
        except Exception:
            pass


def _update_config(config: Any, codec: CompactVocabCodec) -> None:
    if config is None:
        return
    values = {
        "vocab_size": codec.vocab_size,
        "pad_token_id": codec.pad_token_id,
        "eos_token_id": codec.eos_token_id,
    }
    for field in ("bos_token_id", "unk_token_id"):
        compact_id = getattr(codec, field)
        source_id = getattr(config, field, None)
        if compact_id is not None:
            values[field] = compact_id
        elif isinstance(source_id, int):
            if source_id not in codec.source_to_compact:
                raise ValueError(f"Configuration {field}={source_id} was not retained")
            values[field] = codec.source_to_compact[source_id]
    for name, value in values.items():
        try:
            setattr(config, name, value)
        except Exception:
            pass
    # Qwen3.8 stores language configuration under text_config.  Avoid
    # changing a vision config if a multimodal wrapper exposes one as well.
    for child_name in ("text_config", "language_config"):
        child = getattr(config, child_name, None)
        if child is not None and child is not config:
            _update_config(child, codec)


def compact_model_embeddings(model: Any, codec: CompactVocabCodec) -> dict[str, Any]:
    """Replace Qwen input/output vocabulary rows with codec-selected rows.

    The operation is exact for the retained rows.  If the source model tied
    input and output weights by storage, the compact rows remain tied.  If the
    source model kept them distinct, they remain distinct and are each copied
    from their own source tensor.
    """

    embedding = _find_embedding(model)
    lm_head = _find_lm_head(model)
    old_embedding_weight = embedding.weight
    old_lm_head_weight = lm_head.weight
    tied_before = _data_ptr(old_embedding_weight) == _data_ptr(old_lm_head_weight)
    old_vocab_size = int(old_embedding_weight.shape[0])
    if int(old_lm_head_weight.shape[0]) != old_vocab_size:
        raise ValueError(
            f"input/output vocabulary row counts differ: {old_vocab_size} vs {int(old_lm_head_weight.shape[0])}"
        )
    bias_compacted = False
    if tied_before:
        old_embedding_shape = [int(value) for value in old_embedding_weight.shape]
        old_lm_shape = [int(value) for value in old_lm_head_weight.shape]
        new_shape = _assign_rows(embedding, codec.compact_to_source, role="input embedding")[1]
        _remap_padding_idx(embedding, codec)
        # Assign the same Parameter object so both modules preserve the alias.
        lm_head.weight = embedding.weight
        if hasattr(lm_head, "out_features"):
            lm_head.out_features = codec.vocab_size
        bias_compacted = _assign_bias_rows(
            lm_head,
            codec.compact_to_source,
            source_count=old_vocab_size,
            role="lm_head",
        )
        new_lm_shape = [int(value) for value in lm_head.weight.shape]
    else:
        old_embedding_shape, new_shape = _assign_rows(
            embedding, codec.compact_to_source, role="input embedding"
        )
        _remap_padding_idx(embedding, codec)
        old_lm_shape, new_lm_shape = _assign_rows(lm_head, codec.compact_to_source, role="lm_head")
        bias_compacted = _assign_bias_rows(
            lm_head,
            codec.compact_to_source,
            source_count=old_vocab_size,
            role="lm_head",
        )

    _update_config(getattr(model, "config", None), codec)
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        _update_config(generation_config, codec)
    _update_vocab_attributes(model, old_vocab_size, codec.vocab_size)

    tied_after = _data_ptr(embedding.weight) == _data_ptr(lm_head.weight)
    return {
        "vocab_size_before": int(old_embedding_shape[0]),
        "vocab_size_after": codec.vocab_size,
        "compact_to_source": list(codec.compact_to_source),
        "embedding_path": _module_path(model, embedding),
        "lm_head_path": _module_path(model, lm_head),
        "embedding_shape_before": old_embedding_shape,
        "embedding_shape_after": [int(value) for value in new_shape],
        "lm_head_shape_before": old_lm_shape,
        "lm_head_shape_after": new_lm_shape,
        "tied_before": tied_before,
        "tied_after": tied_after,
        "lm_head_bias_compacted": bias_compacted,
        "padding_idx_after": getattr(embedding, "padding_idx", None),
        "embedding_requires_grad": bool(embedding.weight.requires_grad),
        "lm_head_requires_grad": bool(lm_head.weight.requires_grad),
    }


def compact_model_vocab(model: Any, codec: CompactVocabCodec) -> dict[str, Any]:
    """Compatibility alias for the standalone runner's model surgery call."""
    return compact_model_embeddings(model, codec)


__all__ = [
    "CompactVocabCodec",
    "build_compact_codec",
    "build_compact_vocab",
    "compact_model_embeddings",
    "compact_model_vocab",
    "default_json_grammar_texts",
]
