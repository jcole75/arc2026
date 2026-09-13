#!/usr/bin/env python3
"""Measure token-label balance for the exact deployed direct-grid SFT encoder."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

from transformers import AutoProcessor

from train_diffusiongemma_direct_pilot import encode_episode


MODEL = Path('/model')
DATA = Path('/data/train.jsonl')
CANVAS = 256


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tokenizer = processor.tokenizer
    eos = tokenizer.eos_token_id
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    target_lengths = []
    rejected = Counter()
    for line in DATA.read_text().splitlines():
        sample, reason = encode_episode(json.loads(line), processor, tokenizer, eos, CANVAS)
        if sample is None:
            rejected[reason] += 1
        else:
            target_lengths.append(len(sample[1]))
    if len(target_lengths) != 2052:
        raise ValueError(f'unexpected accepted rows: {len(target_lengths)}')
    sorted_lengths = sorted(target_lengths)
    canvas_tokens = CANVAS * len(target_lengths)
    target_tokens = sum(target_lengths)
    eos_labels = sum(CANVAS - length + 1 for length in target_lengths)
    result = {
        'schema': 'diffusiongemma-direct-sft-canvas-balance-v1',
        'train_sha256': sha256(DATA),
        'tokenizer_sha256': sha256(MODEL / 'tokenizer.json'),
        'accepted_rows': len(target_lengths),
        'rejected_rows_by_reason': dict(sorted(rejected.items())),
        'canvas_tokens': canvas_tokens,
        'target_tokens_including_first_eos': target_tokens,
        'eos_labels_including_first_and_fill': eos_labels,
        'eos_label_fraction': eos_labels / canvas_tokens,
        'mean_target_length': statistics.mean(target_lengths),
        'median_target_length': statistics.median(target_lengths),
        'p90_target_length': sorted_lengths[int(.9 * (len(sorted_lengths) - 1))],
        'min_target_length': min(target_lengths),
        'max_target_length': max(target_lengths),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
