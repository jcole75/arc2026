"""Weight-shared recurrent decoder schedules for native seq2seq models.

The helper keeps only the selected decoder blocks registered in the module
tree, then presents them to the model as a longer repeated sequence.  This is
important for checkpointing: a saved model contains one copy of each selected
block, and the recurrent schedule is restored from config metadata on load.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import torch.nn as nn


_CONFIG_KEY = "arc_looped_decoder"


class LoopedDecoderBlocks(nn.ModuleList):
    """Register unique blocks once while iterating over a recurrent schedule."""

    def __init__(self, blocks: Sequence[nn.Module], schedule: Sequence[int]) -> None:
        if not blocks:
            raise ValueError("At least one decoder block must be selected")
        # ModuleList.extend() calls len(self), which intentionally reports the
        # effective schedule length here. Register compact children directly.
        nn.Module.__init__(self)
        self._schedule = tuple(int(index) for index in schedule)
        for index, block in enumerate(blocks):
            self.add_module(str(index), block)
        if not self._schedule:
            raise ValueError("The decoder schedule must not be empty")
        if min(self._schedule) < 0 or max(self._schedule) >= self.unique_layer_count:
            raise ValueError("Decoder schedule references an unregistered block")

    @property
    def unique_layer_count(self) -> int:
        return len(self._modules)

    @property
    def schedule(self) -> tuple[int, ...]:
        return self._schedule

    def __len__(self) -> int:
        return len(self._schedule)

    def __iter__(self) -> Iterator[nn.Module]:
        return (self._modules[str(index)] for index in self._schedule)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self._modules[str(i)] for i in self._schedule[index]]
        schedule_index = self._schedule[index]
        return self._modules[str(schedule_index)]


def _setting(settings: Mapping[str, Any] | None, name: str, default: Any = None) -> Any:
    if not isinstance(settings, Mapping):
        return default
    return settings.get(name, default)


def apply_looped_seq2seq_decoder(
    model: nn.Module,
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Select pretrained decoder blocks and recurrently reuse their weights.

    Explicit ``settings`` are used when converting the original checkpoint.
    For a saved looped checkpoint, callers may pass no settings; the schedule
    is then reconstructed from ``model.config.arc_looped_decoder``.
    """

    config = getattr(model, "config", None)
    saved = getattr(config, _CONFIG_KEY, None) if config is not None else None
    saved = saved if isinstance(saved, Mapping) else None

    requested = settings if isinstance(settings, Mapping) else None
    if requested is not None and not bool(_setting(requested, "enabled", True)):
        return None
    if requested is None and saved is None:
        return None

    decoder = getattr(model, "decoder", None)
    blocks = getattr(decoder, "block", None)
    if decoder is None or blocks is None:
        raise ValueError("Looped decoder requires a seq2seq model with decoder.block")
    if isinstance(blocks, LoopedDecoderBlocks):
        return dict(saved or {})

    if saved is not None:
        source_indices = [int(index) for index in saved["source_layer_indices"]]
        load_indices = [int(index) for index in saved["checkpoint_layer_indices"]]
        repeats = int(saved["repeats"])
    else:
        source_indices = [int(index) for index in _setting(requested, "source_layer_indices", [])]
        repeats = int(_setting(requested, "repeats", 1))
        load_indices = list(source_indices)

    if not source_indices:
        raise ValueError("looped_decoder.source_layer_indices must not be empty")
    if len(set(source_indices)) != len(source_indices):
        raise ValueError("looped_decoder.source_layer_indices must be unique")
    if repeats < 1:
        raise ValueError("looped_decoder.repeats must be at least one")

    physical_count = nn.ModuleList.__len__(blocks) if isinstance(blocks, nn.ModuleList) else len(blocks)
    invalid = [index for index in load_indices if index < 0 or index >= physical_count]
    if invalid:
        raise ValueError(
            f"Decoder block indices {invalid} are invalid for a checkpoint with {physical_count} layers"
        )

    selected = [blocks[index] for index in load_indices]
    schedule = list(range(len(selected))) * repeats
    decoder.block = LoopedDecoderBlocks(selected, schedule)

    metadata = {
        "version": 1,
        "enabled": True,
        "source_layer_indices": source_indices,
        "checkpoint_layer_indices": list(range(len(selected))),
        "repeats": repeats,
        "schedule": schedule,
        "unique_layer_count": len(selected),
        "effective_layer_count": len(schedule),
        "tokenizer_contract": "original_seq2seq_input_and_output",
        "use_cache": False,
    }
    setattr(config, _CONFIG_KEY, metadata)

    # The top-level config describes the compact checkpoint representation.
    # The decoder's private config describes the effective runtime depth.
    if hasattr(config, "num_decoder_layers"):
        config.num_decoder_layers = len(selected)
    decoder_config = getattr(decoder, "config", None)
    if decoder_config is not None:
        if hasattr(decoder_config, "num_layers"):
            decoder_config.num_layers = len(schedule)
        if hasattr(decoder_config, "use_cache"):
            decoder_config.use_cache = False
    if hasattr(config, "use_cache"):
        config.use_cache = False
    return metadata


__all__ = ["LoopedDecoderBlocks", "apply_looped_seq2seq_decoder"]
