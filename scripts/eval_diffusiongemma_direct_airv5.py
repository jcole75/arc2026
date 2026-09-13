#!/usr/bin/env python3
"""Frozen five-task direct-grid AIRV pilot using only visible ARC demonstrations."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import torch
from peft import PeftModel
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from eval import fit_prompt, parse_board, prompt_messages


MODEL = Path('/model')
ADAPTER = Path('/adapter')
DATA = Path('/data')
OUT = Path('/output')
VIEWS = ('identity', 'rot90', 'rot180', 'hmirror')
INVERSE = {'identity': 'identity', 'rot90': 'rot270',
           'rot180': 'rot180', 'hmirror': 'hmirror'}


def view_grid(grid: list[list[int]], view: str) -> list[list[int]]:
    value = [list(row) for row in grid]
    if view == 'identity':
        return value
    if view == 'rot90':
        return [list(row) for row in zip(*value[::-1])]
    if view == 'rot180':
        return [row[::-1] for row in value[::-1]]
    if view == 'rot270':
        return [list(row) for row in zip(*value)][::-1]
    if view == 'hmirror':
        return value[::-1]
    raise ValueError(view)


def view_task(task: dict, view: str) -> dict:
    return {
        'train': [{'input': view_grid(pair['input'], view),
                   'output': view_grid(pair['output'], view)} for pair in task['train']],
        'test': [{'input': view_grid(pair['input'], view)} for pair in task['test']],
    }


def choose_two(attempts: list[dict]) -> dict:
    votes: dict[str, dict] = {}
    for rank, attempt in enumerate(attempts):
        grid = attempt['prediction']
        if grid is None:
            continue
        key = json.dumps(grid, separators=(',', ':'))
        if key not in votes:
            votes[key] = {'grid': grid, 'count': 0, 'first_rank': rank}
        votes[key]['count'] += 1
    ordered = sorted(votes.values(), key=lambda value: (-value['count'], value['first_rank']))
    return {'attempt_1': ordered[0]['grid'] if ordered else [],
            'attempt_2': ordered[1]['grid'] if len(ordered) > 1 else []}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists(), 'immutable evaluation run ID already started'
    panel = json.loads((DATA / 'PANEL.json').read_text())
    challenges = json.loads((DATA / 'challenges.json').read_text())
    task_ids = panel['task_ids'][:5]
    assert len(task_ids) == 5 and set(task_ids).issubset(challenges)
    (OUT / 'CONFIG.json').write_text(json.dumps({
        'schema': 'diffusiongemma-direct-airv5-v1', 'task_ids': task_ids,
        'views': VIEWS, 'model': str(MODEL), 'adapter': str(ADAPTER),
        'selection': 'top two distinct grids by vote count, then fixed view order',
        'label_access': 'none', 'max_denoising_steps': 64,
        'max_new_tokens': 256,
    }, indent=2) + '\n')
    (OUT / 'STARTED').write_text(str(time.time()) + '\n')
    started = time.time()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    base = DiffusionGemmaForBlockDiffusion.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, ADAPTER, is_trainable=False)
    model.eval()
    generation = copy.deepcopy(model.generation_config)
    generation.max_denoising_steps = 64
    generation.max_new_tokens = 256
    records = []
    submission = {}
    for task_id in task_ids:
        task = challenges[task_id]
        slots = []
        for query_index in range(len(task['test'])):
            attempts = []
            for view_index, view in enumerate(VIEWS):
                ids, dropped = fit_prompt(processor,
                                          prompt_messages(view_task(task, view), query_index))
                if ids is None:
                    attempts.append({'view': view, 'prediction': None,
                                     'raw_text': '', 'error': 'prompt_too_long',
                                     'dropped_demo_pairs': dropped, 'elapsed_seconds': 0})
                    continue
                torch.manual_seed(20260912 + 1000 * query_index + view_index + 1)
                t0 = time.time()
                try:
                    with torch.inference_mode():
                        result = model.generate(input_ids=ids.unsqueeze(0).to('cuda'),
                                                generation_config=generation)
                    sequences = result.sequences if hasattr(result, 'sequences') else result
                    raw = processor.tokenizer.decode(
                        sequences[0, ids.numel():].tolist(), skip_special_tokens=True)
                    grid = parse_board(raw)
                    prediction = view_grid(grid, INVERSE[view]) if grid is not None else None
                    error = None
                except Exception as exc:
                    raw, prediction, error = '', None, repr(exc)
                attempts.append({'view': view, 'prediction': prediction,
                                 'raw_text': raw, 'error': error,
                                 'dropped_demo_pairs': dropped,
                                 'prompt_tokens': int(ids.numel()),
                                 'elapsed_seconds': time.time() - t0})
            record = {'task_id': task_id, 'test_index': query_index,
                      'attempts': attempts, 'elapsed_seconds_since_start': time.time() - started}
            records.append(record)
            slots.append(choose_two(attempts))
            (OUT / 'records.json').write_text(json.dumps(records, indent=2) + '\n')
            (OUT / 'submission.json').write_text(json.dumps(submission | {task_id: slots}, indent=2) + '\n')
            print(json.dumps({'task_id': task_id, 'test_index': query_index,
                              'parsed': [a['prediction'] is not None for a in attempts],
                              'errors': [a['error'] for a in attempts],
                              'elapsed_seconds': time.time() - started}), flush=True)
        submission[task_id] = slots
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
