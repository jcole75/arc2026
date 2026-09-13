#!/usr/bin/env python3
"""Measure actual code-generation throughput at representative prompt lengths."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import statistics
import time

import torch
from peft import PeftModel
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from eval_diffusiongemma_code_multisample_holdout15 import fit_prompt


OUT = Path('/output')


def write(payload: dict) -> None:
    temp = OUT / 'BENCHMARK.tmp'
    temp.write_text(json.dumps(payload, indent=2) + '\n')
    temp.replace(OUT / 'BENCHMARK.json')


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists()
    challenges = json.loads(Path('/data/challenges.json').read_text())
    panel = json.loads(Path('/data/PANEL.json').read_text())
    assert set(challenges) == set(panel['task_ids']) and len(challenges) == 15
    assert all(all(set(q) == {'input'} for q in task['test']) for task in challenges.values())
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
        ids, _text, skipped = fit_prompt(processor, challenges[task_id])
        assert ids is not None
        prompts.append((int(ids.numel()), task_id, ids, skipped))
    prompts.sort(key=lambda row: row[0])
    # Median and longest prompt bracket the typical and high-memory cases.
    representatives = [prompts[len(prompts) // 2], prompts[-1]]
    total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    receipt = {'schema': 'diffusiongemma-code-batch-benchmark-v1',
               'source_run_id': 'opencode_diffusiongemma_code_batch_benchmark_20260913',
               'prompt_cases': [{'task_id': tid, 'tokens': length, 'skipped_demo_pairs': skipped}
                                for length, tid, _ids, skipped in representatives],
               'max_new_tokens': 256, 'max_denoising_steps': 64,
               'gpu_total_gib': total_gib, 'trials': [], 'selected_batch_size': None}
    write(receipt)
    # Continue beyond 16 if capacity permits; a sample-search throughput optimum
    # is not necessarily the batch size that merely fits in memory.
    for batch_size in (1, 2, 4, 8, 16, 24, 32, 48, 64):
        case_results = []
        failed = None
        for prompt_tokens, task_id, ids, _skipped in representatives:
            times = []
            torch.cuda.reset_peak_memory_stats()
            try:
                for trial in range(3):
                    torch.manual_seed(30260913 + batch_size * 1000 + trial)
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
                case_results.append({
                    'task_id': task_id, 'prompt_tokens': prompt_tokens,
                    'timed_batch_seconds': times,
                    'median_batch_seconds': statistics.median(times),
                    'samples_per_second': batch_size / statistics.median(times),
                    'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30,
                })
            except (torch.cuda.OutOfMemoryError, RuntimeError, ValueError, AssertionError) as exc:
                failed = f'{type(exc).__name__}: {str(exc)[:300]}'
                torch.cuda.empty_cache()
                break
        receipt['trials'].append({'batch_size': batch_size, 'cases': case_results,
                                  'failure': failed})
        write(receipt)
        print(json.dumps(receipt['trials'][-1]), flush=True)
        if failed:
            break
    eligible = [row for row in receipt['trials'] if not row['failure']
                and len(row['cases']) == len(representatives)
                and max(case['peak_gpu_gib'] for case in row['cases']) < total_gib * 0.90]
    if not eligible:
        raise RuntimeError('no batch size passed both prompt cases with 10% GPU memory reserve')
    best = max(eligible, key=lambda row: min(case['samples_per_second'] for case in row['cases']))
    receipt['selected_batch_size'] = best['batch_size']
    receipt['selection_rule'] = 'highest worst-case samples/s across median and longest prompt, >=10% GPU memory reserve'
    receipt['elapsed_seconds'] = time.time() - started
    write(receipt)
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')
    print(json.dumps({'selected_batch_size': receipt['selected_batch_size'],
                      'elapsed_seconds': receipt['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
