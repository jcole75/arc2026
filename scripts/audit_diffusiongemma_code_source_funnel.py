#!/usr/bin/env python3
"""Stream the NVIDIA code source once to quantify short-code SFT exclusions."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from prepare_diffusiongemma_code_pilot import PREFIX, compact_grid_rows, executable_code


def bucket(length: int, bounds: tuple[int, ...]) -> str:
    for limit in bounds:
        if length <= limit:
            return f'<= {limit}'
    return f'> {bounds[-1]}'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-prompt-characters', type=int, default=5000)
    parser.add_argument('--max-code-characters', type=int, default=900)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    digest = hashlib.sha256()
    counts = Counter()
    prompt_bins = Counter()
    code_bins = Counter()
    crosses = Counter()
    unique_short_uuids = set()
    for line in args.source.open('rb'):
        digest.update(line)
        counts['source_rows'] += 1
        row = json.loads(line)
        messages = row.get('messages') or []
        if len(messages) < 3 or messages[-1].get('role') != 'assistant':
            continue
        counts['assistant_last_rows'] += 1
        code = executable_code(messages[-1].get('content') or '')
        if code is None:
            continue
        counts['ast_valid_transform_rows'] += 1
        prompt, converted = compact_grid_rows(messages[-2].get('content') or '')
        prompt_len = len(PREFIX + prompt)
        code_len = len(code)
        if converted:
            counts['code_rows_with_numeric_grid_conversion'] += 1
        prompt_ok = prompt_len <= args.max_prompt_characters
        code_ok = code_len <= args.max_code_characters
        if prompt_ok:
            counts['code_rows_with_short_prompt'] += 1
        if code_ok:
            counts['code_rows_with_short_code'] += 1
        if prompt_ok and code_ok:
            counts['code_rows_with_both_short'] += 1
        if converted and prompt_ok and code_ok:
            counts['eligible_short_rows'] += 1
            unique_short_uuids.add(str(row.get('uuid') or counts['source_rows']))
        prompt_bins[bucket(prompt_len, (5000, 10000, 20000))] += 1
        code_bins[bucket(code_len, (900, 1800, 3600))] += 1
        crosses[f'converted={bool(converted)},prompt_short={prompt_ok},code_short={code_ok}'] += 1
        if counts['source_rows'] % 5000 == 0:
            print(json.dumps({'source_rows': counts['source_rows'],
                              'ast_valid_transform_rows': counts['ast_valid_transform_rows']}),
                  flush=True)
    payload = {
        'schema': 'diffusiongemma-code-source-funnel-v1',
        'source': str(args.source), 'source_sha256': digest.hexdigest(),
        'max_prompt_characters': args.max_prompt_characters,
        'max_code_characters': args.max_code_characters,
        'counts': dict(counts),
        'unique_eligible_short_uuids': len(unique_short_uuids),
        'prompt_character_bins_among_ast_valid': dict(prompt_bins),
        'code_character_bins_among_ast_valid': dict(code_bins),
        'filter_cross_tab_among_ast_valid': dict(crosses),
        'no_query_labels_read': True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(payload['counts']), flush=True)


if __name__ == '__main__':
    main()
