#!/usr/bin/env python3
"""Measure actual DiffusionGemma prompt tokens for frozen ARC text variants."""

from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoProcessor


model = Path('/model')
variants = json.loads(Path('/samples/encoding_variants.json').read_text())
processor = AutoProcessor.from_pretrained(model, local_files_only=True)
result = {}
for name, prompt in variants.items():
    ids = processor.apply_chat_template(
        [{'role': 'user', 'content': prompt}], tokenize=True,
        add_generation_prompt=True, return_tensors='pt',
    )[0]
    result[name] = {'characters': len(prompt), 'prompt_tokens': int(ids.numel())}
print(json.dumps(result, indent=2, sort_keys=True))
