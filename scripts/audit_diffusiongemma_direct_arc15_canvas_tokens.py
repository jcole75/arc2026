#!/usr/bin/env python3
"""CPU-only input-only prompt and visible-output canvas audit for DiffusionGemma."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from transformers import AutoProcessor


MODEL = Path('/model')
CHALLENGES = Path('/data/challenges.json')
PANEL = Path('/data/PANEL.json')
OUT = Path('/output/TOKEN_FIT.json')


def letters(grid):
    return '\n'.join(''.join('abcdefghij'[int(cell)] for cell in row)
                     for row in grid)


def main() -> None:
    panel = json.loads(PANEL.read_text())
    challenges = json.loads(CHALLENGES.read_text())
    assert panel['schema'] == 'diffusiongemma-direct-arc15-canvas-panel-v1'
    assert set(panel['task_ids']) == set(challenges) and len(challenges) == 15
    assert hashlib.sha256(CHALLENGES.read_bytes()).hexdigest() == panel['challenges_sha256']
    assert all(all(set(q) == {'input'} for q in task['test'])
               for task in challenges.values())
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tokenizer = processor.tokenizer
    eos = tokenizer.eos_token_id
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    rows = []
    for task_id in panel['task_ids']:
        task = challenges[task_id]
        output_tokens = [len(tokenizer.encode(letters(pair['output']),
                                              add_special_tokens=False)) + 1
                         for pair in task['train']]
        for query_index, query in enumerate(task['test']):
            messages = []
            for pair in task['train']:
                messages.extend(({'role': 'user', 'content': letters(pair['input'])},
                                 {'role': 'assistant', 'content': letters(pair['output'])}))
            messages.append({'role': 'user', 'content': letters(query['input'])})
            kept = list(messages)
            dropped = 0
            while True:
                ids = processor.apply_chat_template(
                    kept, tokenize=True, add_generation_prompt=True,
                    return_tensors='pt',
                )[0]
                if ids.numel() <= 2048:
                    break
                if len(kept) >= 3 and [m['role'] for m in kept[:2]] == ['user', 'assistant']:
                    kept = kept[2:]
                    dropped += 1
                else:
                    ids = None
                    break
            rows.append({
                'task_id': task_id, 'query_index': query_index,
                'full_visible_pair_count': len(task['train']),
                'retained_visible_pair_count': len(task['train']) - dropped,
                'dropped_visible_pairs': dropped,
                'prompt_tokens': int(ids.numel()) if ids is not None else None,
                'visible_output_target_tokens': output_tokens,
                'all_visible_outputs_fit_256_canvas': all(n <= 256 for n in output_tokens),
            })
    receipt = {
        'schema': 'diffusiongemma-direct-arc15-token-fit-v1',
        'panel_sha256': hashlib.sha256(PANEL.read_bytes()).hexdigest(),
        'challenge_sha256': panel['challenges_sha256'],
        'model_processor': str(MODEL),
        'task_count': 15, 'query_count': len(rows),
        'prompts_fitting_2048': sum(r['prompt_tokens'] is not None for r in rows),
        'prompts_retaining_all_visible_pairs': sum(r['dropped_visible_pairs'] == 0 for r in rows),
        'queries_with_all_visible_outputs_fitting_256':
            sum(r['all_visible_outputs_fit_256_canvas'] for r in rows),
        'rows': rows,
        'query_labels_read': False,
        'limit': 'Visible output token fit does not reveal or guarantee unseen test-output size.',
    }
    assert not OUT.exists(), 'immutable audit output exists'
    OUT.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in (
        'prompts_fitting_2048', 'prompts_retaining_all_visible_pairs',
        'queries_with_all_visible_outputs_fitting_256')}, indent=2))


if __name__ == '__main__':
    main()
