#!/usr/bin/env python3
"""Unit tests for graph-constrained logits processor."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.modules.decode_graph import build_arc_decode_graph
from src.modules.generation.graph_logits_processor import GraphConstrainedLogitsProcessor


class DummyTokenizer:
    def __init__(self, mapping: dict[int, str], eos_token_id: int | None = None) -> None:
        self.mapping = mapping
        self.eos_token_id = eos_token_id

    def decode(self, ids, skip_special_tokens: bool = True, **_: object) -> str:  # noqa: D401
        if isinstance(ids, torch.Tensor):
            ids_iter = ids.tolist()
        else:
            ids_iter = list(ids)
        return "".join(self.mapping.get(int(i), "") for i in ids_iter)


def _build_dummy_processor(eos_token_id: int | None = None) -> GraphConstrainedLogitsProcessor:
    mapping = {
        1: "5",
        2: " ",
        3: "2",
        4: "0",
        5: "1",
    }
    tokenizer = DummyTokenizer(mapping, eos_token_id=eos_token_id)
    graph = build_arc_decode_graph()
    return GraphConstrainedLogitsProcessor(graph=graph, tokenizer=tokenizer, eos_token_id=eos_token_id)


def test_processor_accepts_valid_sequence():
    processor = _build_dummy_processor(eos_token_id=0)
    # Encodes "5 2 2 01 01 10"
    ids = torch.tensor([[1, 2, 3, 2, 3, 2, 4, 5, 2, 4, 5, 2, 5, 4]])
    scores = torch.zeros(ids.size(0), 6, dtype=torch.float32)
    updated = processor(ids, scores)
    assert not processor.sequence_states[0].failed
    assert torch.all(updated == scores)


def test_processor_marks_invalid_sequence():
    processor = _build_dummy_processor(eos_token_id=0)
    # Encodes "5 2 2 01 02 10" (invalid due to symbol "2" not in palette)
    ids = torch.tensor([[1, 2, 3, 2, 3, 2, 4, 5, 2, 4, 2, 2, 5, 4]])
    scores = torch.zeros(ids.size(0), 6, dtype=torch.float32)
    updated = processor(ids, scores)
    assert processor.sequence_states[0].failed
    assert torch.all(updated[0, 1:] == torch.finfo(scores.dtype).min)  # non-eos forced to -inf
    assert updated[0, 0] == 0.0


def test_processor_rejects_palette_out_of_order_usage():
    processor = _build_dummy_processor(eos_token_id=0)
    # Encodes "5 2 2 01 10 01" (first grid usage is "1" before "0")
    ids = torch.tensor([[1, 2, 3, 2, 3, 2, 4, 5, 2, 5, 4, 2, 4, 5]])
    scores = torch.zeros(ids.size(0), 6, dtype=torch.float32)
    processor(ids, scores)
    assert processor.sequence_states[0].failed


def test_processor_rejects_unused_palette_symbol():
    processor = _build_dummy_processor(eos_token_id=0)
    # Encodes "5 2 2 01 00 00" (palette declares "1" but grid never uses it)
    ids = torch.tensor([[1, 2, 3, 2, 3, 2, 4, 5, 2, 4, 4, 2, 4, 4]])
    scores = torch.zeros(ids.size(0), 6, dtype=torch.float32)
    processor(ids, scores)
    assert processor.sequence_states[0].failed
