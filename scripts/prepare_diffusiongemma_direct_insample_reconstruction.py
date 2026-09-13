#!/usr/bin/env python3
"""Freeze a tiny training-row reconstruction check with targets kept host-side."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-insample-recon15-20260913')
SOURCE = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-allfamilies2-20260913/train.jsonl')
GENERATOR = Path('/home/jcole75/arc2026/scripts/eval_diffusiongemma_direct_insample_reconstruction.py')
ADAPTER_SHA256 = '989ccdbf7e745359e89ed5bf4f92a71389a5a30ca6617b71ec052a79cc3fc0f4'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def letters(text: str) -> str:
    assert re.fullmatch(r'[0-9\n]+', text)
    return ''.join('abcdefghij'[int(char)] if char.isdigit() else char for char in text)


def grid(text: str) -> list[list[int]]:
    lines = text.strip().splitlines()
    assert 1 <= len(lines) <= 30 and len({len(line) for line in lines}) == 1
    assert 1 <= len(lines[0]) <= 30
    assert all(re.fullmatch(r'[0-9]+', line) for line in lines)
    return [[int(char) for char in line] for line in lines]


def main() -> None:
    assert not ROOT.exists(), 'use a fresh immutable run root'
    source_rows = [json.loads(line) for line in SOURCE.read_text().splitlines()]
    eligible = []
    for row in source_rows:
        messages = row['messages']
        if len(messages) < 3 or messages[-1]['role'] != 'assistant':
            continue
        if sum(len(m['content']) for m in messages[:-1]) > 600:
            continue
        if len(messages[-1]['content']) > 150:
            continue
        try:
            target = grid(messages[-1]['content'])
            converted = [{'role': m['role'], 'content': letters(m['content'])}
                         for m in messages[:-1]]
        except (AssertionError, KeyError, ValueError):
            continue
        if [m['role'] for m in converted] != ['user', 'assistant'] * (len(converted) // 2) + ['user']:
            continue
        rank = hashlib.sha256(('20260913:' + row['source_id'] + ':' + row['puzzle_name']).encode()).hexdigest()
        eligible.append((rank, row, converted, target))
    eligible.sort(key=lambda item: item[0])
    selected = []
    seen_source = set()
    for _, row, converted, target in eligible:
        if row['source_id'] in seen_source:
            continue
        seen_source.add(row['source_id'])
        selected.append((row, converted, target))
        if len(selected) == 15:
            break
    assert len(selected) == 15
    prompts = []
    targets = {}
    for index, (row, converted, target) in enumerate(selected):
        item_id = f'train_{index:02d}'
        prompts.append({'item_id': item_id, 'source_id': row['source_id'],
                        'puzzle_name': row['puzzle_name'], 'messages': converted,
                        'target_available_to_generator': False})
        targets[item_id] = target
    ROOT.mkdir(parents=True)
    data = ROOT / 'data'
    data.mkdir()
    (data / 'PROMPTS.json').write_text(json.dumps(prompts, indent=2) + '\n')
    (ROOT / 'TARGETS_HOST_ONLY.json').write_text(json.dumps(targets, indent=2) + '\n')
    plan = {'schema': 'diffusiongemma-direct-insample-reconstruction-v1',
            'run_id': 'opencode_diffusiongemma_direct_insample_recon15_20260913',
            'source_corpus_sha256': sha(SOURCE),
            'prompts_sha256': sha(data / 'PROMPTS.json'),
            'generator_sha256': sha(GENERATOR),
            'adapter_sha256': ADAPTER_SHA256,
            'item_count': 15, 'samples_per_item': 16, 'batch_size': 12,
            'max_new_tokens': 256, 'max_denoising_steps': 64,
            'source_ids': [row['source_id'] for row, _, _ in selected],
            'query_targets_available_to_generator': False,
            'interpretation': 'in-sample reconstruction diagnostic only; not an ARC eval score'}
    (ROOT / 'PLAN.json').write_text(json.dumps(plan, indent=2) + '\n')
    (data / 'PLAN.json').write_text((ROOT / 'PLAN.json').read_text())
    (ROOT / 'HOST_RECEIPT.json').write_text(json.dumps({
        'schema': 'diffusiongemma-direct-insample-reconstruction-host-v1',
        'target_sha256': sha(ROOT / 'TARGETS_HOST_ONLY.json'),
        'source_corpus_sha256': sha(SOURCE),
        'selected_source_count': len(seen_source),
        'query_targets_deployed': False,
    }, indent=2) + '\n')
    print(json.dumps({'run_root': str(ROOT), 'prompt_sha256': plan['prompts_sha256'],
                      'target_sha256': sha(ROOT / 'TARGETS_HOST_ONLY.json'),
                      'source_ids': plan['source_ids']}, indent=2))


if __name__ == '__main__':
    main()
