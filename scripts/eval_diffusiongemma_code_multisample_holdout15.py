#!/usr/bin/env python3
"""Sample one task-level code pool per ARC task; never read query labels."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from peft import PeftModel
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

MODEL = Path('/model')
ADAPTER = Path('/adapter')
CHALLENGES = Path('/data/challenges.json')
PANEL = Path('/data/PANEL.json')
PLAN = Path('/data/PLAN.json')
OUT = Path('/output')
MAX_PROMPT = 2048
PREFIX = ('Find the ARC transformation from the examples. Write Python '
          'def transform(grid) that returns a grid of integer colors.\n'
          'Grid symbols encode color integers: '
          + ', '.join(f'{"abcdefghij"[i]}={i}' for i in range(10)) + '.\n\n')


def letters(grid):
    return '\n'.join(''.join('abcdefghij'[int(cell)] for cell in row) for row in grid)


def fit_prompt(processor, task):
    for skip in range(len(task['train']) + 1):
        parts = [PREFIX, 'Please solve this ARC-AGI problem:\n\n']
        for number, pair in enumerate(task['train'][skip:], 1):
            parts.append(f'Train Example {number}:\n\nInput:\n{letters(pair["input"])}'
                         f'\n\nOutput:\n{letters(pair["output"])}\n\n')
        parts.append(f'\nTest Input:\n{letters(task["test"][0]["input"])}\n\n')
        prompt = ''.join(parts)
        ids = processor.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=True,
            add_generation_prompt=True, return_tensors='pt',
        )[0]
        if ids.numel() <= MAX_PROMPT:
            return ids, prompt, skip
    return None, None, len(task['train'])


def atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2) + '\n')
    temp.replace(path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists(), 'immutable run ID already started'
    plan = json.loads(PLAN.read_text())
    panel = json.loads(PANEL.read_text())
    challenges = json.loads(CHALLENGES.read_text())
    assert plan['schema'] in {
        'diffusiongemma-code-multisample-holdout15-v1',
        'diffusiongemma-code-multisample-panel-v1',
    }
    assert len(panel['task_ids']) == 15 and plan['panel_ids'] == panel['task_ids']
    assert set(challenges) == set(panel['task_ids'])
    assert hashlib.sha256(CHALLENGES.read_bytes()).hexdigest() == plan['challenge_sha256']
    assert all(all(set(item) == {'input'} for item in task['test'])
               for task in challenges.values()), 'query labels in generator input'
    samples_per_task = int(plan['samples_per_task'])
    if plan.get('batch_size_policy') == 'benchmark':
        selection = json.loads((Path('/data') / 'BATCH_SELECTION.json').read_text())
        assert selection['schema'] == 'diffusiongemma-code-batch-benchmark-v1'
        assert selection['source_run_id'] == plan['benchmark_run_id']
        requested_batch = int(selection['selected_batch_size'])
    else:
        requested_batch = int(plan['batch_size'])
    assert 1 <= requested_batch <= 64 and samples_per_task >= 2

    started = time.time()
    (OUT / 'STARTED').write_text(str(started) + '\n')
    atomic_json(OUT / 'CONFIG.json', {
        'run_id': plan['run_id'], 'requested_batch_size': requested_batch,
        'samples_per_task': samples_per_task, 'task_count': len(panel['task_ids']),
        'benchmark_run_id': plan.get('benchmark_run_id'),
    })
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
    count = 0
    with (OUT / 'records.jsonl').open('a') as records:
        for task_id in panel['task_ids']:
            task = challenges[task_id]
            ids, prompt, skipped = fit_prompt(processor, task)
            if ids is None:
                raise RuntimeError(f'prompt does not fit even after dropping demos: {task_id}')
            prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
            index = 0
            while index < samples_per_task:
                batch_size = min(requested_batch, samples_per_task - index)
                seed = 20260913 + int(task_id, 16) * 1009 + index
                attempt_started = time.time()
                fallback_reason = None
                while True:
                    torch.manual_seed(seed)
                    try:
                        with torch.inference_mode():
                            result = model.generate(
                                input_ids=ids.unsqueeze(0).repeat(batch_size, 1).to('cuda'),
                                generation_config=generation,
                            )
                        break
                    except torch.cuda.OutOfMemoryError as exc:
                        if batch_size == 1:
                            raise
                        fallback_reason = f'{type(exc).__name__}: {str(exc)[:200]}'
                        torch.cuda.empty_cache()
                        batch_size = max(size for size in (1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64)
                                         if size < batch_size)
                        requested_batch = batch_size
                sequences = result.sequences if hasattr(result, 'sequences') else result
                assert sequences.shape[0] == batch_size
                batch_seconds = time.time() - attempt_started
                for j in range(batch_size):
                    raw = tokenizer.decode(
                        sequences[j, ids.numel():].tolist(), skip_special_tokens=True,
                    )
                    row = {
                        'task_id': task_id, 'sample_index': index + j,
                        'prompt_sha256': prompt_hash, 'prompt_tokens': int(ids.numel()),
                        'skipped_demo_pairs': skipped, 'seed_batch': seed,
                        'raw_code': raw, 'batch_size': batch_size,
                        'batch_fallback_reason': fallback_reason,
                        'batch_generation_seconds': batch_seconds,
                        'elapsed_seconds_since_start': time.time() - started,
                    }
                    records.write(json.dumps(row, separators=(',', ':')) + '\n')
                    count += 1
                records.flush()
                os.fsync(records.fileno())
                index += batch_size
                atomic_json(OUT / 'PROGRESS.json', {
                    'task_id': task_id, 'samples_this_task': index,
                    'samples_total': count, 'planned_samples': 15 * samples_per_task,
                    'elapsed_seconds': time.time() - started,
                    'last_batch_seconds': batch_seconds, 'last_batch_size': batch_size,
                    'last_batch_fallback_reason': fallback_reason,
                })
                print(json.dumps({'task_id': task_id, 'samples_this_task': index,
                                  'samples_total': count, 'batch_seconds': batch_seconds,
                                  'batch_size': batch_size}), flush=True)
    assert count == 15 * samples_per_task
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
