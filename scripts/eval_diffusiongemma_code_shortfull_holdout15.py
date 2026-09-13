#!/usr/bin/env python3
"""Generate raw short-code candidates on prompt-only ARC-2 holdout15 inputs."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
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
PREFIX = ('Find the ARC transformation from the examples. Write Python '
          'def transform(grid) that returns a grid of integer colors.\n'
          'Grid symbols encode color integers: '
          + ', '.join(f'{"abcdefghij"[i]}={i}' for i in range(10)) + '.\n\n')


def letters(grid):
    return '\n'.join(''.join('abcdefghij'[int(cell)] for cell in row) for row in grid)


def prompt_text(task, test_index, skip_demos=0):
    parts = [PREFIX, 'Please solve this ARC-AGI problem:\n\n']
    for number, pair in enumerate(task['train'][skip_demos:], 1):
        parts.append(f'Train Example {number}:\n\nInput:\n{letters(pair["input"])}'
                     f'\n\nOutput:\n{letters(pair["output"])}\n\n')
    parts.append(f'\nTest Input:\n{letters(task["test"][test_index]["input"])}\n\n')
    return ''.join(parts)


def fit_prompt(processor, task, test_index):
    for skip in range(len(task['train']) + 1):
        prompt = prompt_text(task, test_index, skip)
        ids = processor.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=True,
            add_generation_prompt=True, return_tensors='pt',
        )[0]
        if ids.numel() <= MAX_PROMPT:
            return ids, prompt, skip
    return None, None, len(task['train'])


def atomic_json(path, payload):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2) + '\n')
    temp.replace(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists(), 'immutable run ID already started'
    panel = json.loads(PANEL.read_text())
    challenges = json.loads(CHALLENGES.read_text())
    assert len(panel['task_ids']) == 15 and set(panel['task_ids']) == set(challenges)
    assert all(all(set(item) == {'input'} for item in task['test'])
               for task in challenges.values()), 'query labels in generator input'
    started = time.time()
    (OUT / 'STARTED').write_text(str(started) + '\n')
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
    for task_id in panel['task_ids']:
        task = challenges[task_id]
        for test_index in range(len(task['test'])):
            ids, prompt, skipped = fit_prompt(processor, task, test_index)
            raw = ''
            error = None
            t0 = time.time()
            if ids is None:
                error = 'prompt_too_long'
            else:
                torch.manual_seed(20260913 + int(task_id, 16) + test_index)
                try:
                    with torch.inference_mode():
                        result = model.generate(
                            input_ids=ids.unsqueeze(0).to('cuda'),
                            generation_config=generation,
                        )
                    sequences = result.sequences if hasattr(result, 'sequences') else result
                    raw = tokenizer.decode(sequences[0, ids.numel():].tolist(),
                                           skip_special_tokens=True)
                except Exception as exc:
                    error = repr(exc)
            record = {
                'task_id': task_id, 'test_index': test_index,
                'prompt_sha256': hashlib.sha256((prompt or '').encode()).hexdigest(),
                'prompt_tokens': int(ids.numel()) if ids is not None else None,
                'skipped_demo_pairs': skipped, 'raw_code': raw, 'error': error,
                'generation_seconds': time.time() - t0,
                'elapsed_seconds_since_start': time.time() - started,
            }
            records.append(record)
            atomic_json(OUT / 'records.json', records)
            print(json.dumps({k: record[k] for k in (
                'task_id', 'test_index', 'prompt_tokens', 'skipped_demo_pairs',
                'error', 'generation_seconds')}), flush=True)
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
