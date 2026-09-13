#!/usr/bin/env python3
"""Confirm shortened NVIDIA targets retain the original Python AST."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

from prepare_diffusiongemma_code_pilot import executable_code


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--shortened-corpus', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = {row['source_uuid']: row for row in (
        json.loads(line) for line in args.shortened_corpus.open()
    )}
    if len(rows) != sum(1 for _ in args.shortened_corpus.open()):
        raise ValueError('duplicate shortened source UUID')
    source_digest = hashlib.sha256()
    matched = set()
    failures = []
    ast_equal = 0
    for index, line in enumerate(args.source.open('rb'), 1):
        source_digest.update(line)
        original = json.loads(line)
        uuid = str(original.get('uuid') or index)
        if uuid not in rows:
            continue
        row = rows[uuid]
        code = executable_code(original['messages'][-1]['content'])
        if code is None or hashlib.sha256(code.encode()).hexdigest() != row['source_code_sha256']:
            failures.append({'source_uuid': uuid, 'reason': 'source_code_sha_mismatch'})
            continue
        original_ast = ast.parse(code)
        shortened_ast = ast.parse(row['target_code'])
        equivalent = (ast.dump(original_ast, include_attributes=False)
                      == ast.dump(shortened_ast, include_attributes=False))
        if not equivalent:
            failures.append({'source_uuid': uuid, 'reason': 'ast_dump_mismatch'})
        else:
            ast_equal += 1
        matched.add(uuid)
    missing = sorted(set(rows) - matched)
    receipt = {
        'schema': 'diffusiongemma-code-ast-roundtrip-audit-v1',
        'source_sha256': source_digest.hexdigest(),
        'shortened_corpus_sha256': sha(args.shortened_corpus),
        'shortened_rows': len(rows), 'ast_equal_rows': ast_equal,
        'failures': failures, 'missing_source_uuids': missing,
        'comparison': 'ast.dump(include_attributes=False) on original and shortened code',
        'query_labels_read': False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'shortened_rows': len(rows),
                      'ast_equal_rows': receipt['ast_equal_rows'],
                      'failures': len(failures), 'missing': len(missing)}), flush=True)


if __name__ == '__main__':
    main()
