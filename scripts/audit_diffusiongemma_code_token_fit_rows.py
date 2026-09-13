#!/usr/bin/env python3
"""CPU-only, per-row DiffusionGemma code prompt and canvas fit audit."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from transformers import AutoProcessor


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--corpus', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--max-prompt', type=int, default=2048)
    parser.add_argument('--canvas', type=int, default=256)
    args = parser.parse_args()
    root = args.output_root
    root.mkdir(parents=True, exist_ok=True)
    rows_path = root / 'TOKEN_ROWS.jsonl'
    receipt_path = root / 'TOKEN_AUDIT.json'
    if rows_path.exists() or receipt_path.exists():
        raise FileExistsError('token-fit audit outputs already exist')
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    tokenizer = processor.tokenizer
    counts = Counter()
    seen = set()
    with rows_path.open('w') as stream:
        for line in args.corpus.open():
            row = json.loads(line)
            uuid = str(row['source_uuid'])
            if uuid in seen:
                raise ValueError(f'duplicate source UUID {uuid}')
            seen.add(uuid)
            ids = processor.apply_chat_template(
                row['messages'], tokenize=True, add_generation_prompt=True,
                return_tensors='pt',
            )[0]
            target_tokens = len(tokenizer.encode(
                row['target_code'], add_special_tokens=False,
            )) + 1
            prompt_tokens = int(ids.numel())
            prompt_ok = prompt_tokens <= args.max_prompt
            target_ok = target_tokens <= args.canvas
            counts['rows'] += 1
            counts['prompt_fit'] += prompt_ok
            counts['target_fit'] += target_ok
            counts['both_fit'] += prompt_ok and target_ok
            stream.write(json.dumps({
                'source_uuid': uuid, 'prompt_tokens': prompt_tokens,
                'target_tokens': target_tokens,
                'prompt_fit': prompt_ok, 'target_fit': target_ok,
                'fits': prompt_ok and target_ok,
            }, separators=(',', ':')) + '\n')
    model_files = ('chat_template.jinja', 'processor_config.json',
                   'tokenizer.json', 'tokenizer_config.json')
    receipt = {
        'schema': 'diffusiongemma-code-token-fit-rows-v1',
        'corpus_sha256': sha(args.corpus), 'model': str(args.model),
        'processor_file_sha256': {name: sha(args.model / name)
                                  for name in model_files},
        'max_prompt_tokens': args.max_prompt, 'canvas_tokens': args.canvas,
        'counts': dict(counts), 'token_rows_sha256': sha(rows_path),
        'gpu_used': False, 'query_labels_read': False,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt['counts']), flush=True)


if __name__ == '__main__':
    main()
