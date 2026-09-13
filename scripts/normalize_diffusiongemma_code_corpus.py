#!/usr/bin/env python3
"""Repair short numeric grid rows in the frozen NVIDIA-derived code corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_diffusiongemma_code_pair_overlap import parse_visible_pairs
from scripts.prepare_diffusiongemma_code_pilot import compact_grid_rows


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = changed = converted_rows = parsed_before = parsed_after = 0
    with args.source.open() as source, args.output.open('w') as output:
        for line in source:
            row = json.loads(line)
            prompt = row['messages'][0]['content']
            before, _ = parse_visible_pairs(prompt)
            normalized, converted = compact_grid_rows(prompt)
            after, rejected = parse_visible_pairs(normalized)
            if rejected:
                raise ValueError(f'invalid normalized grid for {row["source_uuid"]}')
            if len(after) < len(before):
                raise ValueError(f'lost parsed training pairs for {row["source_uuid"]}')
            row['messages'][0]['content'] = normalized
            row['additional_short_grid_rows_normalized'] = converted
            output.write(json.dumps(row, ensure_ascii=False) + '\n')
            rows += 1
            changed += bool(converted)
            converted_rows += converted
            parsed_before += len(before)
            parsed_after += len(after)
    receipt = {
        'schema': 'diffusiongemma-code-corpus-normalization-v1',
        'source_sha256': sha(args.source), 'output_sha256': sha(args.output),
        'rows': rows, 'changed_prompts': changed,
        'additional_short_grid_rows_normalized': converted_rows,
        'parsed_visible_pairs_before': parsed_before,
        'parsed_visible_pairs_after': parsed_after,
        'target_code_modified': False,
    }
    args.output.with_suffix('.receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
