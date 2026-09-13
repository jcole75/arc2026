#!/usr/bin/env python3
"""Measure and materialize AST-canonical short programs from NVIDIA ARC SFT."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path

from prepare_diffusiongemma_code_pilot import PREFIX, compact_grid_rows, executable_code


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--max-prompt-characters', type=int, default=5000)
    parser.add_argument('--max-code-characters', type=int, default=900)
    args = parser.parse_args()
    root = args.output_root
    root.mkdir(parents=True, exist_ok=True)
    corpus = root / 'train-ast-shortened-extra.jsonl'
    receipt_path = root / 'AST_SHORTENING_RECEIPT.json'
    if corpus.exists() or receipt_path.exists():
        raise FileExistsError('immutable AST-shortening audit already exists')
    digest = hashlib.sha256()
    counts = Counter()
    improvement_bins = Counter()
    source_uuids = set()
    with corpus.open('w') as stream:
        for line in args.source.open('rb'):
            digest.update(line)
            counts['source_rows'] += 1
            row = json.loads(line)
            messages = row.get('messages') or []
            if len(messages) < 3 or messages[-1].get('role') != 'assistant':
                continue
            code = executable_code(messages[-1].get('content') or '')
            if code is None:
                continue
            counts['ast_valid_source_code'] += 1
            prompt, converted = compact_grid_rows(messages[-2].get('content') or '')
            if not converted or len(PREFIX + prompt) > args.max_prompt_characters:
                continue
            counts['prompt_short_source_code'] += 1
            if len(code) <= args.max_code_characters:
                continue
            counts['original_code_too_long'] += 1
            try:
                shortened = ast.unparse(ast.parse(code)).strip() + '\n'
                parsed = ast.parse(shortened)
                if not any(isinstance(node, ast.FunctionDef) and node.name == 'transform'
                           for node in parsed.body):
                    raise ValueError('transform function lost')
            except (RecursionError, SyntaxError, ValueError, TypeError) as exc:
                counts['ast_shortening_failed'] += 1
                continue
            improvement = len(code) - len(shortened)
            improvement_bins['shorter' if improvement > 0 else 'same_or_longer'] += 1
            if len(shortened) > args.max_code_characters:
                continue
            counts['newly_short_by_ast'] += 1
            uuid = str(row.get('uuid') or counts['source_rows'])
            if uuid in source_uuids:
                raise ValueError(f'duplicate source UUID {uuid}')
            source_uuids.add(uuid)
            record = {'source_uuid': uuid,
                      'messages': [{'role': 'user', 'content': PREFIX + prompt}],
                      'target_code': shortened,
                      'source_code_sha256': hashlib.sha256(code.encode()).hexdigest(),
                      'source_code_characters': len(code),
                      'target_code_characters': len(shortened),
                      'shortening_method': 'ast.unparse; visible-pair verification required'}
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = {
        'schema': 'diffusiongemma-code-ast-shortening-audit-v1',
        'source': str(args.source), 'source_sha256': digest.hexdigest(),
        'max_prompt_characters': args.max_prompt_characters,
        'max_code_characters': args.max_code_characters,
        'counts': dict(counts), 'improvement_bins': dict(improvement_bins),
        'corpus': str(corpus), 'corpus_sha256': sha(corpus),
        'code_semantics_verified': False, 'query_labels_read': False,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt['counts']), flush=True)


if __name__ == '__main__':
    main()
