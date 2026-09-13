#!/usr/bin/env python3
"""CPU-only exact-token audit of the frozen code-search prompt contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from transformers import AutoProcessor

from eval_diffusiongemma_code_multisample_holdout15 import PREFIX, fit_prompt, letters


DATA = Path('/data')
OUT = Path('/output/TOKEN_FIT.json')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def full_prompt(task: dict) -> str:
    parts = [PREFIX, 'Please solve this ARC-AGI problem:\n\n']
    for number, pair in enumerate(task['train'], 1):
        parts.append(f'Train Example {number}:\n\nInput:\n{letters(pair["input"])}'
                     f'\n\nOutput:\n{letters(pair["output"])}\n\n')
    parts.append(f'\nTest Input:\n{letters(task["test"][0]["input"])}\n\n')
    return ''.join(parts)


def main() -> None:
    panel = json.loads((DATA / 'PANEL.json').read_text())
    plan = json.loads((DATA / 'PLAN.json').read_text())
    challenges = json.loads((DATA / 'challenges.json').read_text())
    assert plan['panel_ids'] == panel['task_ids']
    assert set(challenges) == set(panel['task_ids']) and len(challenges) == 15
    assert sha(DATA / 'challenges.json') == plan['challenge_sha256']
    assert all(all(set(query) == {'input'} for query in task['test'])
               for task in challenges.values())
    processor = AutoProcessor.from_pretrained('/model', local_files_only=True)
    rows = []
    for task_id in panel['task_ids']:
        task = challenges[task_id]
        full = full_prompt(task)
        full_ids = processor.apply_chat_template(
            [{'role': 'user', 'content': full}], tokenize=True,
            add_generation_prompt=True, return_tensors='pt',
        )[0]
        ids, prompt, skipped = fit_prompt(processor, task)
        assert ids is not None and prompt is not None
        assert 0 <= skipped <= len(task['train'])
        if skipped == 0:
            assert prompt == full and ids.numel() == full_ids.numel()
        rows.append({
            'task_id': task_id,
            'full_prompt_tokens': int(full_ids.numel()),
            'generation_prompt_tokens': int(ids.numel()),
            'visible_pairs': len(task['train']),
            'visible_pairs_skipped': skipped,
            'test_queries': len(task['test']),
            'full_prompt_sha256': hashlib.sha256(full.encode()).hexdigest(),
            'generation_prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
        })
    receipt = {
        'schema': 'diffusiongemma-code-arc1-prompt-fit-v1',
        'run_id': 'opencode_diffusiongemma_code_expanded_arc1eval15_20260913',
        'panel_sha256': sha(DATA / 'PANEL.json'),
        'plan_sha256': sha(DATA / 'PLAN.json'),
        'challenge_sha256': plan['challenge_sha256'],
        'task_count': 15,
        'query_count': sum(row['test_queries'] for row in rows),
        'full_prompt_fit_count': sum(row['visible_pairs_skipped'] == 0 for row in rows),
        'rows': rows,
        'query_labels_read': False,
    }
    assert not OUT.exists(), 'immutable audit output exists'
    OUT.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'full_prompt_fit_count': receipt['full_prompt_fit_count'],
                      'task_count': 15, 'max_full_tokens': max(r['full_prompt_tokens'] for r in rows),
                      'max_skipped_pairs': max(r['visible_pairs_skipped'] for r in rows)}))


if __name__ == '__main__':
    main()
