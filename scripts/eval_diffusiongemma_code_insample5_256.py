#!/usr/bin/env python3
"""Prompt-only in-sample code-generation fit check; no target code mounted."""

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


DATA = Path('/data')
OUT = Path('/output')
MODEL = Path('/model')
ADAPTER = Path('/adapter')
SAMPLES = 256
BATCH = 8


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists(), 'immutable run already started'
    plan = json.loads((DATA / 'PLAN.json').read_text())
    prompts = json.loads((DATA / 'PROMPTS.json').read_text())
    assert plan['schema'] == 'diffusiongemma-code-insample5-256-v1'
    assert plan['item_count'] == len(prompts) == 5
    assert plan['samples_per_item'] == SAMPLES and plan['batch_size'] == BATCH
    assert plan['target_code_available_to_generator'] is False
    assert sha(DATA / 'PROMPTS.json') == plan['prompts_sha256']
    assert all(set(row) == {'item_id', 'source_uuid', 'messages', 'prompt_tokens'} for row in prompts)
    assert all(len(row['messages']) == 1 and row['messages'][0]['role'] == 'user'
               and 'target_code' not in row['messages'][0]['content'] for row in prompts)
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tokenizer = processor.tokenizer
    base = DiffusionGemmaForBlockDiffusion.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True)
    model = PeftModel.from_pretrained(base, ADAPTER, is_trainable=False)
    model.eval()
    generation = copy.deepcopy(model.generation_config)
    generation.max_denoising_steps = 64
    generation.max_new_tokens = 256
    encoded = []
    for row in prompts:
        ids = processor.apply_chat_template(row['messages'], tokenize=True,
                                            add_generation_prompt=True, return_tensors='pt')[0]
        assert ids.numel() == row['prompt_tokens'] <= 2048
        encoded.append((row['item_id'], ids))
    started = time.time()
    (OUT / 'STARTED').write_text(str(started) + '\n')
    atomic_json(OUT / 'CONFIG.json', {
        'run_id': plan['run_id'], 'item_count': 5, 'samples_per_item': SAMPLES,
        'batch_size': BATCH, 'max_new_tokens': 256, 'max_denoising_steps': 64,
        'target_code_available': False,
    })
    count = 0
    requested_batch = BATCH
    with (OUT / 'records.jsonl').open('w') as stream:
        for rank, (item_id, ids) in enumerate(encoded):
            index = 0
            while index < SAMPLES:
                batch = min(requested_batch, SAMPLES - index)
                seed = 31060913 + rank * 10000 + index
                t0 = time.time()
                while True:
                    torch.manual_seed(seed)
                    try:
                        with torch.inference_mode():
                            result = model.generate(
                                input_ids=ids.unsqueeze(0).repeat(batch, 1).to('cuda'),
                                generation_config=generation)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if batch == 1:
                            raise
                        torch.cuda.empty_cache()
                        batch = max(1, batch // 2)
                        requested_batch = batch
                sequences = result.sequences if hasattr(result, 'sequences') else result
                assert sequences.shape[0] == batch
                seconds = time.time() - t0
                for offset in range(batch):
                    raw = tokenizer.decode(sequences[offset, ids.numel():].tolist(),
                                           skip_special_tokens=True)
                    stream.write(json.dumps({
                        'item_id': item_id, 'sample_index': index + offset,
                        'prompt_tokens': int(ids.numel()), 'seed_batch': seed,
                        'raw_code': raw, 'batch_size': batch,
                        'batch_seconds': seconds,
                        'elapsed_seconds_since_start': time.time() - started,
                    }, separators=(',', ':')) + '\n')
                    count += 1
                stream.flush()
                os.fsync(stream.fileno())
                atomic_json(OUT / 'PROGRESS.json', {
                    'item_id': item_id, 'completed_samples': count,
                    'planned_samples': len(encoded) * SAMPLES,
                    'last_batch_seconds': seconds, 'last_batch_size': batch,
                    'elapsed_seconds': time.time() - started,
                })
                print(json.dumps({'item_id': item_id, 'completed_samples': count,
                                  'batch_seconds': seconds, 'batch_size': batch}), flush=True)
                index += batch
    assert count == len(encoded) * SAMPLES
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
