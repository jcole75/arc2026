#!/usr/bin/env python3
"""Small prompt-only reconstruction diagnostic for already-trained episodes."""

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

from eval_diffusiongemma_direct_holdout15 import parse_board


DATA = Path('/data')
OUT = Path('/output')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main() -> None:
    assert not (OUT / 'STARTED').exists(), 'immutable run already started'
    plan = json.loads((DATA / 'PLAN.json').read_text())
    prompts = json.loads((DATA / 'PROMPTS.json').read_text())
    assert plan['schema'] == 'diffusiongemma-direct-insample-reconstruction-v1'
    assert sha(DATA / 'PROMPTS.json') == plan['prompts_sha256']
    assert len(prompts) == plan['item_count'] == 15
    assert plan['samples_per_item'] == 16 and plan['batch_size'] == 12
    assert len({row['item_id'] for row in prompts}) == len(prompts)
    assert all(row['messages'][-1]['role'] == 'user' for row in prompts)
    assert all(row['target_available_to_generator'] is False for row in prompts)
    assert all(set(msg['content']) <= set('abcdefghij\n')
               for row in prompts for msg in row['messages'])

    model_load_started = time.time()
    processor = AutoProcessor.from_pretrained('/model', local_files_only=True)
    tokenizer = processor.tokenizer
    base = DiffusionGemmaForBlockDiffusion.from_pretrained(
        '/model', torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, '/adapter', is_trainable=False)
    model.eval()
    generation = copy.deepcopy(model.generation_config)
    generation.max_denoising_steps = 64
    generation.max_new_tokens = 256
    encoded = []
    for row in prompts:
        ids = processor.apply_chat_template(
            row['messages'], tokenize=True, add_generation_prompt=True,
            return_tensors='pt',
        )[0]
        assert ids.numel() <= 2048, f'prompt too long: {row["item_id"]}'
        encoded.append((row['item_id'], ids))

    started = time.time()
    (OUT / 'STARTED').write_text(str(started) + '\n')
    atomic_json(OUT / 'CONFIG.json', {
        'run_id': plan['run_id'], 'item_count': len(prompts),
        'samples_per_item': 16, 'batch_size': 12,
        'model_load_and_prompt_fit_seconds': started - model_load_started,
        'max_new_tokens': 256, 'max_denoising_steps': 64,
        'query_targets_available': False,
    })
    count = 0
    with (OUT / 'records.jsonl').open('w') as stream:
        for rank, (item_id, ids) in enumerate(encoded):
            for index in (0, 12):
                batch = min(12, 16 - index)
                seed = 31060913 + rank * 1000 + index
                torch.manual_seed(seed)
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.inference_mode():
                    result = model.generate(
                        input_ids=ids.unsqueeze(0).repeat(batch, 1).to('cuda'),
                        generation_config=generation,
                    )
                torch.cuda.synchronize()
                seconds = time.time() - t0
                sequences = result.sequences if hasattr(result, 'sequences') else result
                assert sequences.shape[0] == batch
                for offset in range(batch):
                    raw = tokenizer.decode(
                        sequences[offset, ids.numel():].tolist(), skip_special_tokens=True,
                    )
                    stream.write(json.dumps({
                        'item_id': item_id, 'sample_index': index + offset,
                        'prompt_tokens': int(ids.numel()), 'seed_batch': seed,
                        'raw_text': raw, 'prediction': parse_board(raw),
                        'batch_seconds': seconds,
                        'elapsed_seconds_since_start': time.time() - started,
                    }, separators=(',', ':')) + '\n')
                    count += 1
                stream.flush()
                os.fsync(stream.fileno())
                atomic_json(OUT / 'PROGRESS.json', {
                    'completed_samples': count, 'planned_samples': 240,
                    'item_id': item_id, 'elapsed_seconds': time.time() - started,
                })
                print(json.dumps({'item_id': item_id, 'completed_samples': count,
                                  'batch_seconds': seconds}), flush=True)
    assert count == 240
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
