#!/usr/bin/env python3
"""Freeze only executable, visible-pair-verified code targets for code SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--normalized-corpus', type=Path, required=True)
    parser.add_argument('--verification-audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    corpus = [json.loads(line) for line in args.normalized_corpus.read_text().splitlines()]
    audit = json.loads(args.verification_audit.read_text())
    assert audit['schema'] == 'diffusiongemma-code-sft-visible-pair-verification-audit-v1'
    assert audit['corpus_sha256'] == sha(args.normalized_corpus)
    assert audit['sample_count'] == len(corpus) == len(audit['outcomes'])
    assert len({outcome['source_index'] for outcome in audit['outcomes']}) == len(corpus)
    assert all(corpus[outcome['source_index']]['source_uuid'] == outcome['source_uuid']
               for outcome in audit['outcomes'])
    keep = {outcome['source_index'] for outcome in audit['outcomes']
            if outcome['parseable_code'] and outcome['training_ok']
            and not outcome.get('timed_out')}
    assert len(keep) >= 32
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w') as stream:
        for index, row in enumerate(corpus):
            if index in keep:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    receipt = {
        'schema': 'diffusiongemma-code-verified-sft-v1',
        'normalized_corpus_sha256': sha(args.normalized_corpus),
        'verification_audit_sha256': sha(args.verification_audit),
        'selected_rows': len(keep), 'source_rows': len(corpus),
        'rejected_unverified_rows': len(corpus) - len(keep),
        'verification_timeouts': audit['verification_timeouts'],
        'output_sha256': sha(args.output),
        'target_code_modified': False,
        'prompt_uses_lowercase_grids': True,
        'query_answers_read': False,
    }
    args.output.with_suffix('.receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
