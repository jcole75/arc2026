#!/usr/bin/env python3
"""Measure direct-grid generation batch throughput on clean ARC-1.5 prompts."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch
from peft import PeftModel
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from eval_diffusiongemma_direct_holdout15 import fit_prompt, prompt_messages


OUT = Path('/output')
DATA = Path('/data')


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main() -> None:
    assert not (OUT / 'STARTED').exists(), 'immutable batch run already started'
    panel = json.loads((DATA / 'PANEL.json').read_text())
    challenges = json.loads((DATA / 'challenges.json').read_text())
    assert panel['schema'] == 'diffusiongemma-direct-arc15-canvas-panel-v1'
    assert len(panel['task_ids']) == 15 and set(panel['task_ids']) == set(challenges)
    assert hashlib.sha256((DATA / 'challenges.json').read_bytes()).hexdigest() \
        == panel['challenges_sha256']
    assert all(all(set(q) == {'input'} for q in t['test']) for t in challenges.values())
    started = time.time()
    (OUT / 'STARTED').write_text(str(started) + '\n')
    processor = AutoProcessor.from_pretrained('/model', local_files_only=True)
    base = DiffusionGemmaForBlockDiffusion.from_pretrained(
        '/model', torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, '/adapter', is_trainable=False)
    model.eval()
    generation = copy.deepcopy(model.generation_config)
    generation.max_denoising_steps = 64
    generation.max_new_tokens = 256
    prompts = []
    for task_id in panel['task_ids']:
        ids, dropped = fit_prompt(processor, prompt_messages(challenges[task_id], 0))
        assert ids is not None and dropped == 0
        prompts.append((int(ids.numel()), task_id, ids))
    prompts.sort(key=lambda row: row[0])
    cases = [prompts[len(prompts) // 2], prompts[-1]]
    total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    result = {
        'schema': 'diffusiongemma-direct-arc15-batch-benchmark-v1',
        'run_id': 'opencode_diffusiongemma_direct_arc15_batch_20260913',
        'panel_sha256': hashlib.sha256((DATA / 'PANEL.json').read_bytes()).hexdigest(),
        'challenge_sha256': panel['challenges_sha256'],
        'max_new_tokens': 256, 'max_denoising_steps': 64,
        'gpu_total_gib': total_gib,
        'prompt_cases': [{'task_id': tid, 'tokens': n} for n, tid, _ in cases],
        'trials': [], 'selected_batch_size': None,
    }
    atomic_json(OUT / 'BENCHMARK.json', result)
    for batch_size in (1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64):
        case_rows = []
        failure = None
        for n, task_id, ids in cases:
            times = []
            torch.cuda.reset_peak_memory_stats()
            try:
                for trial in range(4):
                    torch.manual_seed(31060913 + batch_size * 1000 + trial)
                    torch.cuda.synchronize()
                    t0 = time.time()
                    with torch.inference_mode():
                        generated = model.generate(
                            input_ids=ids.unsqueeze(0).repeat(batch_size, 1).to('cuda'),
                            generation_config=generation,
                        )
                    torch.cuda.synchronize()
                    sequences = generated.sequences if hasattr(generated, 'sequences') else generated
                    assert sequences.shape[0] == batch_size
                    if trial:
                        times.append(time.time() - t0)
                median = statistics.median(times)
                case_rows.append({
                    'task_id': task_id, 'prompt_tokens': n,
                    'timed_batch_seconds': times,
                    'median_batch_seconds': median,
                    'samples_per_second': batch_size / median,
                    'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30,
                })
            except torch.cuda.OutOfMemoryError as exc:
                failure = f'{type(exc).__name__}: {str(exc)[:300]}'
                torch.cuda.empty_cache()
                break
        result['trials'].append({'batch_size': batch_size, 'cases': case_rows,
                                 'failure': failure})
        atomic_json(OUT / 'BENCHMARK.json', result)
        print(json.dumps(result['trials'][-1]), flush=True)
        if failure:
            break
    eligible = [row for row in result['trials'] if not row['failure']
                and len(row['cases']) == 2
                and max(case['peak_gpu_gib'] for case in row['cases']) < total_gib * 0.90]
    assert eligible, 'no batch size passes memory and prompt cases'
    best = max(eligible, key=lambda row: min(
        case['samples_per_second'] for case in row['cases']))
    result['selected_batch_size'] = best['batch_size']
    result['selection_rule'] = ('highest worst-case samples/s across median and longest '
                                'prompt with at least 10% GPU memory reserve')
    result['elapsed_seconds'] = time.time() - started
    atomic_json(OUT / 'BENCHMARK.json', result)
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')
    print(json.dumps({'selected_batch_size': best['batch_size']}), flush=True)


if __name__ == '__main__':
    main()
