"""Logits processor that prunes sequences violating ARC decode graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
from transformers import LogitsProcessor

from ..decode_graph import ArcDecodeGraph, DecodeState


@dataclass
class SequenceGraphState:
    state: DecodeState
    decoded_text: str = ""
    failed: bool = False


class GraphConstrainedLogitsProcessor(LogitsProcessor):
    """Mask sequences whose decoded text violates the ARC decode graph."""

    def __init__(
        self,
        graph: ArcDecodeGraph,
        tokenizer,
        *,
        eos_token_id: Optional[int],
    ) -> None:
        super().__init__()
        self.graph = graph
        self.tokenizer = tokenizer
        self.sequence_states: List[SequenceGraphState] = []
        self.eos_token_id = eos_token_id

    def set_batch_size(self, batch_size: int) -> None:
        self.sequence_states = [SequenceGraphState(self.graph.start_state()) for _ in range(batch_size)]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size = input_ids.shape[0]
        if len(self.sequence_states) != batch_size:
            self.set_batch_size(batch_size)

        for idx in range(batch_size):
            seq_state = self.sequence_states[idx]
            if seq_state.failed:
                self._mask_all(scores[idx])
                continue

            generated_ids = input_ids[idx]
            if generated_ids.numel() == 0:
                continue

            decoded = self._decode_ids(generated_ids)
            if not decoded.startswith(seq_state.decoded_text):
                seq_state.failed = True
                self._mask_all(scores[idx])
                continue

            new_fragment = decoded[len(seq_state.decoded_text) :]
            current_state = seq_state.state
            for ch in new_fragment:
                next_state = self.graph.advance(current_state, ch)
                if next_state is None:
                    seq_state.failed = True
                    self._mask_all(scores[idx])
                    break
                current_state = next_state
            else:
                seq_state.state = current_state
                seq_state.decoded_text = decoded
                continue

        return scores

    def _decode_ids(self, ids: torch.LongTensor) -> str:
        try:
            return self.tokenizer.decode(ids, skip_special_tokens=True)
        except Exception:
            return ""

    def _mask_all(self, score_row: torch.FloatTensor) -> None:
        score_row.fill_(torch.finfo(score_row.dtype).min)
        if self.eos_token_id is not None and 0 <= self.eos_token_id < score_row.numel():
            score_row[self.eos_token_id] = 0.0
