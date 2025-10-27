"""Logits processor that applies graph NN sequence validity scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
from transformers import LogitsProcessor

from ..graph_decode_nn import GraphNNRuntime, sanitize_text


@dataclass
class GraphNNSequenceState:
    decoded_text: str = ""
    last_input_length: int = 0
    failed: bool = False


class GraphNNSequenceValidator(LogitsProcessor):
    """Mask beams whose decoded text is rejected by the graph neural decoder."""

    def __init__(
        self,
        helper: GraphNNRuntime,
        tokenizer,
        *,
        min_confidence: float,
        apply_after: int,
        eos_token_id: Optional[int],
        prompt_vectors: Optional[List[Sequence[float]]] = None,
        metadata_vectors: Optional[List[Sequence[float]]] = None,
    ) -> None:
        super().__init__()
        self.helper = helper
        self.tokenizer = tokenizer
        self.min_confidence = min_confidence
        self.apply_after = max(0, int(apply_after))
        self.eos_token_id = eos_token_id
        self.sequence_states: List[GraphNNSequenceState] = []
        self.prompt_vectors = (
            [helper.normalize_prompt_vector(vec) for vec in prompt_vectors] if prompt_vectors else []
        )
        self.metadata_vectors = (
            [helper.normalize_metadata_vector(vec) for vec in metadata_vectors] if metadata_vectors else []
        )

    def set_batch_size(self, batch_size: int) -> None:
        self.sequence_states = [GraphNNSequenceState() for _ in range(batch_size)]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size = input_ids.shape[0]
        if len(self.sequence_states) != batch_size:
            self.set_batch_size(batch_size)

        for idx in range(batch_size):
            state = self.sequence_states[idx]
            if state.failed:
                self._mask_failure(scores[idx])
                continue

            generated_ids = input_ids[idx]
            if generated_ids.numel() == 0 or generated_ids.numel() == state.last_input_length:
                continue

            decoded = self._decode_ids(generated_ids)
            sanitized = sanitize_text(decoded)
            state.decoded_text = sanitized
            state.last_input_length = generated_ids.numel()

            if len(sanitized) < self.apply_after:
                continue

            prompt_vec = self.prompt_vectors[idx] if idx < len(self.prompt_vectors) else self.helper.zero_prompt_vector()
            metadata_vec = (
                self.metadata_vectors[idx]
                if idx < len(self.metadata_vectors)
                else self.helper.zero_metadata_vector()
            )
            confidence = self.helper.score(sanitized, prompt_vec, metadata_vec)
            if confidence < self.min_confidence:
                state.failed = True
                self._mask_failure(scores[idx])

        return scores

    def _decode_ids(self, ids: torch.LongTensor) -> str:
        try:
            return self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        except Exception:
            return ""

    def _mask_failure(self, score_row: torch.FloatTensor) -> None:
        score_row.fill_(torch.finfo(score_row.dtype).min)
        if self.eos_token_id is not None and 0 <= self.eos_token_id < score_row.numel():
            score_row[self.eos_token_id] = 0.0
