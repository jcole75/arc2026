#!/usr/bin/env python3
"""Freeze short executable-code examples from NVIDIA Nemotron ARC SFT JSONL."""

from __future__ import annotations

import argparse
import ast
import hashlib
import heapq
import json
from pathlib import Path
import re


CODE_BLOCK = re.compile(r'```(?:python)?\s*\n(.*?)```', re.IGNORECASE | re.DOTALL)
GRID_ROW = re.compile(r'(?m)^\s*(?:[0-9] +){2,}[0-9] *$')
PREFIX = ('Find the ARC transformation from the examples. Write Python '
          'def transform(grid) that returns a grid of integer colors.\n'
          'Grid symbols encode color integers: '
          + ', '.join(f'{"abcdefghij"[i]}={i}' for i in range(10))
          + '.\n\n')


def compact_grid_rows(text: str) -> tuple[str, int]:
    return GRID_ROW.subn(
        lambda match: ''.join('abcdefghij'[int(char)] for char in match.group(0) if char.isdigit()),
        text,
    )


def executable_code(content: str) -> str | None:
    for block in reversed(CODE_BLOCK.findall(content)):
        if 'def transform' not in block:
            continue
        try:
            tree = ast.parse(block)
        except SyntaxError:
            continue
        if any(isinstance(node, ast.FunctionDef) and node.name == 'transform' for node in tree.body):
            return block.strip() + '\n'
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--examples', type=int, default=128)
    parser.add_argument('--max-prompt-characters', type=int, default=5000)
    parser.add_argument('--max-code-characters', type=int, default=900)
    args = parser.parse_args()
    assert args.source.exists()
    chosen: list[tuple[int, str, dict]] = []
    scanned = 0
    code_rows = 0
    eligible = 0
    for line in args.source.open():
        scanned += 1
        row = json.loads(line)
        messages = row.get('messages') or []
        if len(messages) < 3 or messages[-1].get('role') != 'assistant':
            continue
        code = executable_code(messages[-1].get('content') or '')
        if code is None:
            continue
        code_rows += 1
        user = messages[-2].get('content') or ''
        compact, converted = compact_grid_rows(user)
        prompt = PREFIX + compact
        if not converted or len(prompt) > args.max_prompt_characters or len(code) > args.max_code_characters:
            continue
        eligible += 1
        uuid = str(row.get('uuid') or scanned)
        rank = int(hashlib.sha256(('diffusiongemma-code-20260912:' + uuid).encode()).hexdigest(), 16)
        record = {'source_uuid': uuid, 'messages': [{'role': 'user', 'content': prompt}],
                  'target_code': code, 'converted_grid_rows': converted}
        # Retain the lowest deterministic hash ranks without holding source data.
        item = (-rank, uuid, record)
        if len(chosen) < args.examples:
            heapq.heappush(chosen, item)
        elif rank < -chosen[0][0]:
            heapq.heapreplace(chosen, item)
    assert len(chosen) == args.examples, (len(chosen), eligible)
    records = [record for _, _, record in sorted(chosen, key=lambda x: -x[0])]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    receipt = {
        'schema': 'diffusiongemma-code-pilot-corpus-v1',
        'source': str(args.source), 'source_rows_scanned': scanned,
        'rows_with_executable_transform': code_rows,
        'eligible_short_rows': eligible, 'selected_rows': len(records),
        'encoding': 'lowercase a=0,...,j=9',
        'max_prompt_characters': args.max_prompt_characters,
        'max_code_characters': args.max_code_characters,
        'output': str(args.output),
        'output_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
        'caveat': 'Task IDs are absent from these NVIDIA rows; task-content holdout audit remains required before scored claims.',
    }
    args.output.with_suffix('.receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
