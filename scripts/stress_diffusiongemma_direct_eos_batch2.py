#!/usr/bin/env python3
"""Stress measured batch two on the longest direct-grid SFT prompt."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from benchmark_diffusiongemma_direct_eos_batch import step
from train_diffusiongemma_direct_pilot import encode_episode


OUT = Path('/output')
DATA = Path('/data/train.jsonl')
PLAN = Path('/data/PLAN.json')
MODEL = Path('/model')


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists()
    plan = json.loads(PLAN.read_text())
    assert plan['schema'] == 'diffusiongemma-direct-eos-batch2-stress-v1'
    assert plan['batch_size'] == 2 and plan['steps'] == 50
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == plan['train_sha256']
    assert hashlib.sha256((MODEL / 'config.json').read_bytes()).hexdigest() == plan['model_config_sha256']
    (OUT / 'STARTED').write_text(str(time.time()) + '\n')
    started = time.time()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tokenizer = processor.tokenizer
    eos = tokenizer.eos_token_id
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, bias='none',
        target_modules=(r'.*(?:encoder\.language_model|decoder)\..*'
                        r'(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$'),
    ))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    raw = [json.loads(line) for line in DATA.read_text().splitlines() if line]
    prepared = []
    for row in raw:
        item, _ = encode_episode(row, processor, tokenizer, eos, 256)
        if item is not None:
            prepared.append(item)
    assert len(prepared) >= 32
    ids, target, source_id, _ = max(prepared, key=lambda item: item[0].numel())
    assert ids.numel() >= 2040
    torch.cuda.reset_peak_memory_stats()
    times = []
    losses = []
    for index in range(plan['steps']):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            loss = step(model, optimizer, ids, target, eos, 2, plan['seed'] + index)
        except torch.cuda.OutOfMemoryError as exc:
            atomic_json(OUT / 'OOM.json', {
                'schema': plan['schema'], 'run_id': plan['run_id'],
                'failed_step': index + 1, 'error': str(exc)[-500:],
                'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
            })
            raise
        times.append(time.perf_counter() - t0)
        losses.append(loss)
        if (index + 1) % 5 == 0:
            atomic_json(OUT / 'PROGRESS.json', {
                'completed_steps': index + 1, 'planned_steps': plan['steps'],
                'median_step_seconds': statistics.median(times[1:]) if index else None,
                'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
            })
    result = {
        'schema': plan['schema'], 'run_id': plan['run_id'],
        'batch_size': 2, 'steps': len(times), 'prompt_tokens': int(ids.numel()),
        'target_tokens': len(target), 'source_id': source_id,
        'warm_step_seconds': times[0],
        'median_step_seconds': statistics.median(times[1:]),
        'p95_step_seconds': sorted(times[1:])[int(len(times[1:]) * 0.95)],
        'samples_per_second': 2 / statistics.median(times[1:]),
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
        'physical_gib': torch.cuda.get_device_properties(0).total_memory / 2**30,
        'loss_first': losses[0], 'loss_last': losses[-1],
        'elapsed_seconds': time.time() - started,
        'interpretation': 'memory/throughput stress only; repeated one training episode is not a quality result',
    }
    atomic_json(OUT / 'STRESS.json', result)
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
