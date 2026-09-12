#!/usr/bin/env python3
"""Check selected NVIDIA code examples against GH200 prompt/canvas limits."""

from __future__ import annotations

import json
from pathlib import Path
import statistics

from transformers import AutoProcessor


data = Path('/data/train.jsonl')
processor = AutoProcessor.from_pretrained(Path('/model'), local_files_only=True)
tokenizer = processor.tokenizer
rows = [json.loads(line) for line in data.read_text().splitlines() if line]
result = []
for row in rows:
    ids = processor.apply_chat_template(
        row['messages'], tokenize=True, add_generation_prompt=True, return_tensors='pt',
    )[0]
    target = tokenizer.encode(row['target_code'], add_special_tokens=False)
    result.append({'source_uuid': row['source_uuid'], 'prompt_tokens': int(ids.numel()),
                   'target_tokens': len(target) + 1,
                   'fits': ids.numel() <= 2048 and len(target) + 1 <= 256})
receipt = {'schema': 'diffusiongemma-code-pilot-token-audit-v1',
           'selected': len(rows), 'accepted': sum(r['fits'] for r in result),
           'median_prompt_tokens': statistics.median(r['prompt_tokens'] for r in result),
           'median_target_tokens': statistics.median(r['target_tokens'] for r in result),
           'max_prompt_tokens': max(r['prompt_tokens'] for r in result),
           'max_target_tokens': max(r['target_tokens'] for r in result),
           'rejected_prompt': sum(r['prompt_tokens'] > 2048 for r in result),
           'rejected_target': sum(r['target_tokens'] > 256 for r in result)}
Path('/output/CODE_TOKEN_AUDIT.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt))
