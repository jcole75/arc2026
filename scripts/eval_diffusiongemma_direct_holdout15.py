#!/usr/bin/env python3
"""Prompt-only DiffusionGemma direct-grid holdout15 evaluation on GH200."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import time

import torch
from peft import PeftModel
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion


MODEL = Path('/model')
ADAPTER = Path('/adapter')
CHALLENGES = Path('/data/challenges.json')
PANEL = Path('/data/PANEL.json')
OUT = Path('/output')
MAX_PROMPT = 2048


def letters(grid):
    return '\n'.join(''.join('abcdefghij'[int(cell)] for cell in row) for row in grid)


def prompt_messages(task, test_index):
    messages = []
    for pair in task['train']:
        messages.append({'role': 'user', 'content': letters(pair['input'])})
        messages.append({'role': 'assistant', 'content': letters(pair['output'])})
    messages.append({'role': 'user', 'content': letters(task['test'][test_index]['input'])})
    return messages


def fit_prompt(processor, messages):
    kept = list(messages)
    dropped = 0
    while kept:
        ids = processor.apply_chat_template(
            kept, tokenize=True, add_generation_prompt=True, return_tensors='pt',
        )[0]
        if ids.numel() <= MAX_PROMPT:
            return ids, dropped
        if len(kept) >= 3 and [m['role'] for m in kept[:2]] == ['user', 'assistant']:
            kept = kept[2:]
            dropped += 1
        else:
            return None, dropped
    return None, dropped


def parse_board(raw: str):
    candidates = []
    current = []
    for line in raw.splitlines() + ['']:
        row = line.strip().lower()
        if re.fullmatch(r'[a-j]{1,30}', row):
            if current and len(row) != len(current[0]):
                candidates.append(current)
                current = []
            current.append(row)
        elif current:
            candidates.append(current)
            current = []
    if not candidates:
        return None
    block = max(candidates, key=lambda value: (len(value) * len(value[0]), len(value)))
    if len(block) > 30:
        return None
    return [[ord(char) - ord('a') for char in row] for row in block]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists(), 'immutable evaluation run ID already started'
    panel = json.loads(PANEL.read_text())
    challenges = json.loads(CHALLENGES.read_text())
    assert len(panel['task_ids']) == 15 and set(panel['task_ids']) == set(challenges)
    (OUT / 'STARTED').write_text(str(time.time()) + '\n')
    started = time.time()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tokenizer = processor.tokenizer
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
    for task_id in panel['task_ids']:
        task = challenges[task_id]
        slots = []
        for query_index, _ in enumerate(task['test']):
            ids, dropped = fit_prompt(processor, prompt_messages(task, query_index))
            attempts = []
            for attempt in (1, 2):
                if ids is None:
                    attempts.append({'raw_text': '', 'prediction': None,
                                     'error': 'prompt_too_long', 'elapsed_seconds': 0})
                    continue
                torch.manual_seed(20260912 + 1000 * query_index + attempt)
                t0 = time.time()
                try:
                    with torch.inference_mode():
                        result = model.generate(
                            input_ids=ids.unsqueeze(0).to('cuda'),
                            generation_config=generation,
                        )
                    sequences = result.sequences if hasattr(result, 'sequences') else result
                    output = sequences[0, ids.numel():]
                    raw = tokenizer.decode(output.tolist(), skip_special_tokens=True)
                    prediction = parse_board(raw)
                    error = None
                except Exception as exc:
                    raw, prediction, error = '', None, repr(exc)
                attempts.append({'raw_text': raw, 'prediction': prediction,
                                 'error': error, 'elapsed_seconds': time.time() - t0})
            record = {'task_id': task_id, 'test_index': query_index,
                      'prompt_tokens': int(ids.numel()) if ids is not None else None,
                      'dropped_demo_pairs': dropped, 'attempts': attempts,
                      'elapsed_seconds_since_start': time.time() - started}
            records.append(record)
            slots.append({'attempt_1': attempts[0]['prediction'] or [],
                          'attempt_2': attempts[1]['prediction'] or []})
            (OUT / 'records.json').write_text(json.dumps(records, indent=2) + '\n')
            (OUT / 'submission.json').write_text(json.dumps(submission | {task_id: slots}, indent=2) + '\n')
            print(json.dumps({'task_id': task_id, 'test_index': query_index,
                              'attempts': [a['prediction'] is not None for a in attempts],
                              'errors': [a['error'] for a in attempts],
                              'elapsed_seconds': time.time() - started}), flush=True)
        submission[task_id] = slots
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
