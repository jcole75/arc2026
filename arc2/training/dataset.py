"""PyTorch Dataset for ARC SFT.

Streams from arc2/training/data/sft_pool/train.jsonl (or val.jsonl), augments
on-the-fly, formats to NVARC-style Qwen prompts, tokenizes, and applies
loss-masking so only `<|im_start|>assistant\\n...` tokens contribute to loss.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from arc2.training.augment import ARCAugmenter, format_puzzle_qwen


# Token IDs that mark user / assistant turn boundaries (per NVARC's arc_solver.py)
USER_TOKEN_ID = 11
ASSISTANT_TOKEN_ID = 12
EOS_ID = 15
PAD_ID = 13


class ARCSftDataset(Dataset):
    """Loads jsonl, augments, tokenizes, returns {input_ids, labels} dicts.

    Key design — loss is masked everywhere EXCEPT inside
    `<|im_start|>assistant\\n...<|im_end|>` spans. This is the same scheme
    NVARC uses in QwenDataCollatorForCompletionOnlyLM.
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer,
        max_length: int = 8192,
        augment: bool = True,
        augment_seed: int = 42,
    ):
        self.path = Path(jsonl_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment = augment
        self._aug = ARCAugmenter(seed=augment_seed) if augment else None

        # Pre-load all lines into memory (small enough for our pool).
        with open(self.path) as f:
            self._lines = f.readlines()
        print(f"[ARCSftDataset] loaded {len(self._lines)} examples from {self.path}")

    def __len__(self) -> int:
        return len(self._lines)

    def __getitem__(self, idx: int) -> dict:
        puzzle = json.loads(self._lines[idx])
        if self.augment and self._aug is not None:
            # Use idx-based seed so augmentations are deterministic per epoch
            self._aug.rng.seed(idx + random.randint(0, 1_000_000))
            puzzle = self._aug.augment(puzzle)

        text = format_puzzle_qwen(puzzle, include_output=True)
        enc = self.tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        input_ids = enc["input_ids"][0]
        # Mask labels: -100 everywhere except inside assistant spans.
        labels = input_ids.clone()
        labels[:] = -100

        # Identify USER/ASSISTANT/EOS positions.
        ids_np = input_ids.numpy()
        user_idx = np.where(ids_np == USER_TOKEN_ID)[0].tolist()
        ast_idx = np.where(ids_np == ASSISTANT_TOKEN_ID)[0].tolist()
        eos_idx = np.where(ids_np == EOS_ID)[0].tolist()

        # Pair user/assistant starts with their EOS — same logic as NVARC's
        # QwenDataCollatorForCompletionOnlyLM. We label only assistant content.
        starts = sorted(user_idx + ast_idx)
        for j, (start, end) in enumerate(zip(starts, eos_idx)):
            if start >= end:
                continue
            if j % 2 == 1:  # assistant turn
                # NVARC's offset: +2 from start, +1 from end
                s = start + 2
                e = end + 1
                if s < e and e <= len(labels):
                    labels[s:e] = input_ids[s:e]

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": torch.ones_like(input_ids),
        }


def collate_pad(batch: list[dict], pad_id: int = PAD_ID) -> dict:
    """Right-pad a batch of variable-length tokens to longest in batch."""
    max_len = max(b["input_ids"].size(0) for b in batch)
    out_ids, out_lbl, out_msk = [], [], []
    for b in batch:
        n = b["input_ids"].size(0)
        pad = max_len - n
        out_ids.append(torch.cat([b["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
        out_lbl.append(torch.cat([b["labels"], torch.full((pad,), -100, dtype=torch.long)]))
        out_msk.append(torch.cat([b["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
    return {
        "input_ids": torch.stack(out_ids),
        "labels": torch.stack(out_lbl),
        "attention_mask": torch.stack(out_msk),
    }
