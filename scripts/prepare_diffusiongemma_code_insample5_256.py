#!/usr/bin/env python3
"""Freeze five previously trained code episodes for an optimistic fit gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import tempfile

from scripts.score_diffusiongemma_code_multisample_holdout15 import verify_one


SRC = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-verified-expanded-20260913')
ROOT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-insample5-256-20260913')
ALPHABET = 'abcdefghij'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: object) -> None:
    assert not path.exists(), f'immutable path already exists: {path}'
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def grid(text: str) -> list[list[int]]:
    lines = text.strip().splitlines()
    assert 1 <= len(lines) <= 30
    assert all(1 <= len(line) <= 30 and len(line) == len(lines[0])
               and set(line) <= set(ALPHABET) for line in lines)
    return [[ALPHABET.index(cell) for cell in line] for line in lines]


def challenge_from_prompt(message: str) -> dict:
    assert 'target_code' not in message
    body = message.split('Please solve this ARC-AGI problem:\n\n', 1)[1]
    examples, test = body.rsplit('\nTest Input:\n', 1)
    blocks = re.split(r'Train Example \d+:\n\n', examples)[1:]
    assert 2 <= len(blocks) <= 12
    train = []
    for block in blocks:
        prefix, output = block.split('\n\nOutput:\n', 1)
        inp = prefix.split('Input:\n', 1)[1]
        train.append({'input': grid(inp), 'output': grid(output)})
    return {'train': train, 'test': [{'input': grid(test)}]}


def main() -> None:
    assert not ROOT.exists(), 'fresh immutable run root required'
    metadata = [json.loads(line) for line in (SRC / 'TOKEN_ROWS.jsonl').read_text().splitlines()]
    eligible = [row for row in metadata if row['fits']
                and 300 <= row['prompt_tokens'] <= 800
                and 50 <= row['target_tokens'] <= 150]
    eligible.sort(key=lambda row: (row['target_tokens'], row['prompt_tokens'], row['source_uuid']))
    selected = eligible[:5]
    assert len(selected) == 5 and len({row['source_uuid'] for row in selected}) == 5
    wanted = {row['source_uuid'] for row in selected}
    source_rows = {row['source_uuid']: row for row in
                   (json.loads(line) for line in (SRC / 'train.jsonl').read_text().splitlines())
                   if row['source_uuid'] in wanted}
    assert len(source_rows) == 5
    prompts = []
    challenges = {}
    targets = {}
    panel_rows = []
    with tempfile.TemporaryDirectory(prefix='arc-code-train-sentinel-') as scratch:
        for rank, row in enumerate(selected):
            source = source_rows[row['source_uuid']]
            item_id = f'train_{rank:02d}'
            assert len(source['messages']) == 1 and source['messages'][0]['role'] == 'user'
            assert len(source['target_code']) > 0
            challenge = challenge_from_prompt(source['messages'][0]['content'])
            assert len(challenge['train']) >= 2
            outcome = verify_one({'task_id': item_id, 'sample_index': 999999,
                                  'elapsed_seconds_since_start': 0,
                                  'raw_code': source['target_code']},
                                 {item_id: challenge}, Path(scratch),
                                 str(Path(__file__).resolve().parent / 'bwrap_arc_python_deps.py'))
            assert outcome['parseable_code'] and outcome['training_ok'], (item_id, outcome['error'])
            prompts.append({'item_id': item_id, 'source_uuid': row['source_uuid'],
                            'messages': source['messages'], 'prompt_tokens': row['prompt_tokens']})
            challenges[item_id] = challenge
            targets[item_id] = source['target_code']
            panel_rows.append({'item_id': item_id, 'source_uuid': row['source_uuid'],
                               'prompt_tokens': row['prompt_tokens'],
                               'target_tokens': row['target_tokens'],
                               'visible_train_pairs': len(challenge['train']),
                               'target_source_sha256': hashlib.sha256(source['target_code'].encode()).hexdigest()})

    (ROOT / 'data').mkdir(parents=True)
    (ROOT / 'generation').mkdir()
    write(ROOT / 'data/PROMPTS.json', prompts)
    write(ROOT / 'data/challenges.json', challenges)
    write(ROOT / 'HOST_TARGET_CODE.json', targets)
    write(ROOT / 'PANEL.json', {
        'schema': 'diffusiongemma-code-insample5-panel-v1',
        'selection': 'five shortest target-token episodes among 91 accepted rows with 300-800 prompt and 50-150 target tokens',
        'source_corpus_sha256': sha(SRC / 'train.jsonl'),
        'token_rows_sha256': sha(SRC / 'TOKEN_ROWS.jsonl'),
        'rows': panel_rows, 'not_an_arc_evaluation': True,
        'target_code_mounted_to_generator': False,
    })
    write(ROOT / 'PLAN.json', {
        'schema': 'diffusiongemma-code-insample5-256-v1',
        'run_id': 'opencode_diffusiongemma_code_insample5_256_20260913',
        'parent_training_run_id': 'opencode_diffusiongemma_code_verified_expanded_4ep_20260913',
        'training_plan_sha256': '453010bb6638ea0a50c5f67bba8a314c9f06a42ea0a34f8521d18f9d1a6d3945',
        'adapter_sha256': '18574f57db63f11d76a509ee08f904220ed39a0558fcf95fde0961fcc347cd47',
        'model_config_sha256': '13b11d2fe87302cc2332c64eb9eb4ac305d9b8a123ffe9c5cb5b1920fc70c506',
        'source_corpus_sha256': sha(SRC / 'train.jsonl'),
        'token_rows_sha256': sha(SRC / 'TOKEN_ROWS.jsonl'),
        'panel_sha256': sha(ROOT / 'PANEL.json'),
        'prompts_sha256': sha(ROOT / 'data/PROMPTS.json'),
        'challenge_sha256': sha(ROOT / 'data/challenges.json'),
        'host_target_code_sha256': sha(ROOT / 'HOST_TARGET_CODE.json'),
        'generator_sha256': sha(Path(__file__).resolve().parent / 'eval_diffusiongemma_code_insample5_256.py'),
        'runner_sha256': sha(Path(__file__).resolve().parent / 'queue_diffusiongemma_code_insample5_256_20260913.sh'),
        'item_count': 5, 'samples_per_item': 256, 'batch_size': 8,
        'max_denoising_steps': 64, 'max_new_tokens': 256,
        'target_code_available_to_generator': False,
        'query_labels_available_to_generator': False,
        'interpretation': 'optimistic in-sample code fit diagnostic only; not ARC evaluation or competition score',
    })
    print(json.dumps({'root': str(ROOT), 'plan_sha256': sha(ROOT / 'PLAN.json'),
                      'prompts_sha256': sha(ROOT / 'data/PROMPTS.json'),
                      'host_target_code_sha256': sha(ROOT / 'HOST_TARGET_CODE.json'),
                      'source_ids': [row['source_uuid'] for row in selected]}, indent=2))


if __name__ == '__main__':
    main()
