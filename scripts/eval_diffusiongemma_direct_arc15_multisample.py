#!/usr/bin/env python3
"""Generate a frozen direct-grid candidate pool; query labels stay host-side."""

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

from eval_diffusiongemma_direct_holdout15 import fit_prompt, parse_board, prompt_messages


DATA = Path('/data')
OUT = Path('/output')
SIZES = (1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64)


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main() -> None:
    assert not (OUT / 'STARTED').exists(), 'immutable direct-grid run already started'
    plan = json.loads((DATA / 'PLAN.json').read_text())
    panel = json.loads((DATA / 'PANEL.json').read_text())
    challenges = json.loads((DATA / 'challenges.json').read_text())
    selection = json.loads((DATA / 'BATCH_SELECTION.json').read_text())
    assert plan['schema'] == 'diffusiongemma-direct-arc15-multisample-v1'
    assert plan['run_id'] == 'opencode_diffusiongemma_direct_arc15_multisample256_20260913'
    assert plan['samples_per_task'] == 256 and plan['task_ids'] == panel['task_ids']
    assert plan['challenge_sha256'] == panel['challenges_sha256'] \
        == hashlib.sha256((DATA / 'challenges.json').read_bytes()).hexdigest()
    assert plan['panel_sha256'] == hashlib.sha256((DATA / 'PANEL.json').read_bytes()).hexdigest()
    assert selection['schema'] == 'diffusiongemma-direct-arc15-batch-benchmark-v1'
    assert selection['run_id'] == plan['batch_benchmark_run_id']
    batch = int(selection['selected_batch_size'])
    assert batch in SIZES
    assert len(panel['task_ids']) == 15 and set(panel['task_ids']) == set(challenges)
    assert all(len(task['test']) == 1 and set(task['test'][0]) == {'input'}
               for task in challenges.values())
    started = time.time()
    (OUT / 'STARTED').write_text(str(started) + '\n')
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
    atomic_json(OUT / 'CONFIG.json', {
        'run_id': plan['run_id'], 'batch_size': batch,
        'samples_per_task': 256, 'task_count': 15,
        'max_denoising_steps': 64, 'max_new_tokens': 256,
        'batch_benchmark_run_id': plan['batch_benchmark_run_id'],
        'query_labels_available': False,
    })
    count = 0
    with (OUT / 'records.jsonl').open('a') as stream:
        for task_id in panel['task_ids']:
            ids, dropped = fit_prompt(processor, prompt_messages(challenges[task_id], 0))
            assert ids is not None and dropped == 0
            prompt_hash = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
            index = 0
            while index < 256:
                requested_batch = min(batch, 256 - index)
                actual_batch = requested_batch
                seed = 31060913 + int(task_id.split('_')[-1]) * 10000 + index
                t0 = time.time()
                fallback = None
                while True:
                    torch.manual_seed(seed)
                    try:
                        with torch.inference_mode():
                            generated = model.generate(
                                input_ids=ids.unsqueeze(0).repeat(actual_batch, 1).to('cuda'),
                                generation_config=generation,
                            )
                        break
                    except torch.cuda.OutOfMemoryError as exc:
                        if actual_batch == 1:
                            raise
                        fallback = f'{type(exc).__name__}: {str(exc)[:200]}'
                        torch.cuda.empty_cache()
                        actual_batch = max(size for size in SIZES if size < actual_batch)
                        batch = actual_batch
                sequences = generated.sequences if hasattr(generated, 'sequences') else generated
                assert sequences.shape[0] == actual_batch
                batch_seconds = time.time() - t0
                for offset in range(actual_batch):
                    raw = tokenizer.decode(
                        sequences[offset, ids.numel():].tolist(), skip_special_tokens=True,
                    )
                    record = {
                        'task_id': task_id, 'query_index': 0,
                        'sample_index': index + offset,
                        'prompt_tokens': int(ids.numel()),
                        'prompt_token_ids_sha256': prompt_hash,
                        'dropped_visible_pairs': dropped,
                        'seed_batch': seed,
                        'raw_text': raw, 'prediction': parse_board(raw),
                        'batch_size': actual_batch,
                        'batch_fallback_reason': fallback,
                        'batch_seconds': batch_seconds,
                        'elapsed_seconds_since_start': time.time() - started,
                    }
                    stream.write(json.dumps(record, separators=(',', ':')) + '\n')
                    count += 1
                stream.flush()
                os.fsync(stream.fileno())
                index += actual_batch
                atomic_json(OUT / 'PROGRESS.json', {
                    'task_id': task_id, 'samples_this_task': index,
                    'completed_samples': count, 'planned_samples': 3840,
                    'elapsed_seconds': time.time() - started,
                    'batch_size': actual_batch,
                    'last_batch_seconds': batch_seconds,
                    'last_batch_fallback_reason': fallback,
                })
                print(json.dumps({'task_id': task_id, 'samples_this_task': index,
                                  'completed_samples': count,
                                  'batch_size': actual_batch,
                                  'batch_seconds': batch_seconds}), flush=True)
    assert count == 3840
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
