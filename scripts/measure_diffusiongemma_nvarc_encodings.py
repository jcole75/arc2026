#!/usr/bin/env python3
"""Compare DiffusionGemma token counts on actual NVARC v2 chat episodes."""

from __future__ import annotations

import glob
import json
from pathlib import Path
import statistics

import pyarrow.parquet as pq
from transformers import AutoProcessor


processor = AutoProcessor.from_pretrained(Path('/model'), local_files_only=True)
paths = sorted(glob.glob('/data/*.parquet'))
assert paths
rows = [
    pq.ParquetFile(path).read_row_group(0, columns=['puzzle_name', 'messages']).slice(0, 1).to_pylist()[0]
    for path in paths
]
result = []
for row in rows:
    counts = {}
    for name, alphabet in [('digits', '0123456789'), ('lowercase', 'abcdefghij'), ('uppercase', 'ABCDEFGHIJ')]:
        messages = [
            {'role': m['role'], 'content': ''.join(alphabet[int(c)] if c.isdigit() else c for c in m['content'])}
            for m in row['messages'][:-1]
        ]
        ids = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors='pt')[0]
        target = ''.join(alphabet[int(c)] if c.isdigit() else c for c in row['messages'][-1]['content'])
        counts[name] = {'prompt_tokens': int(ids.numel()),
                        'target_tokens': len(processor.tokenizer.encode(target, add_special_tokens=False)) + 1}
    result.append({'puzzle_name': row['puzzle_name'], 'counts': counts})
summary = {name: {
    'median_prompt_tokens': statistics.median(r['counts'][name]['prompt_tokens'] for r in result),
    'median_target_tokens': statistics.median(r['counts'][name]['target_tokens'] for r in result),
    'max_prompt_tokens': max(r['counts'][name]['prompt_tokens'] for r in result),
} for name in ('digits', 'lowercase', 'uppercase')}
print(json.dumps({'source': 'first row of each parquet shard', 'n': len(result), 'summary': summary,
                  'first': result[0]}, indent=2))
