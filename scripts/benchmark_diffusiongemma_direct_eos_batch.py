#!/usr/bin/env python3
"""Benchmark GH200 training microbatches for an EOS-filled direct-grid SFT ablation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from train_diffusiongemma_direct_pilot import encode_episode


DATA = Path('/data/train.jsonl')
PLAN = Path('/data/PLAN.json')
MODEL = Path('/model')
OUT = Path('/output')


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def step(model, optimizer, ids: torch.Tensor, target: list[int], eos: int,
         batch_size: int, seed: int) -> float:
    torch.manual_seed(seed)
    canvas = 256
    x0 = torch.tensor(target + [eos] * (canvas - len(target)), device='cuda')
    x0 = x0.unsqueeze(0).expand(batch_size, -1)
    t = torch.empty(batch_size, 1, device='cuda').uniform_(1e-4, 1 - 1e-4)
    noisy = torch.rand(batch_size, canvas, device='cuda') < t
    corrupt = torch.where(noisy,
        torch.randint(int(model.base_model.model.config.text_config.vocab_size),
                      (batch_size, canvas), device='cuda'), x0)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(input_ids=ids.unsqueeze(0).expand(batch_size, -1).to('cuda'),
                       decoder_input_ids=corrupt, self_conditioning_logits=None).logits
        loss = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), x0.reshape(-1))
    if not torch.isfinite(loss):
        raise RuntimeError('nonfinite loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
    optimizer.step()
    torch.cuda.synchronize()
    return float(loss.detach())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists(), 'immutable run ID already started'
    plan = json.loads(PLAN.read_text())
    assert plan['schema'] == 'diffusiongemma-direct-eos-train-batch-v1'
    assert plan['batch_sizes'] == [1, 2, 4]
    assert plan['train_sha256'] == hashlib.sha256(DATA.read_bytes()).hexdigest()
    assert plan['canvas'] == 256 and plan['objective'] == 'eos-fill/full-canvas-ce-only'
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
    prepared.sort(key=lambda item: item[0].numel())
    examples = {'short': prepared[len(prepared) // 4], 'long': prepared[-1]}
    physical_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    trials = []
    for batch_size in plan['batch_sizes']:
        for kind, (ids, target, _source, _dropped) in examples.items():
            times = []
            losses = []
            status = 'ok'
            error = None
            torch.cuda.reset_peak_memory_stats()
            try:
                for repetition in range(3):  # first step warms the path
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    loss = step(model, optimizer, ids, target, eos, batch_size,
                                plan['seed'] + batch_size * 100 + repetition)
                    seconds = time.perf_counter() - t0
                    if repetition:
                        times.append(seconds)
                        losses.append(loss)
            except torch.cuda.OutOfMemoryError as exc:
                status, error = 'oom', str(exc)[-300:]
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            trial = {
                'batch_size': batch_size, 'kind': kind, 'status': status,
                'prompt_tokens': int(ids.numel()), 'target_tokens': len(target),
                'measured_step_seconds': times,
                'samples_per_second': batch_size / statistics.median(times) if times else None,
                'losses': losses, 'error': error,
                'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
            }
            trials.append(trial)
            atomic_json(OUT / 'PROGRESS.json', {'trials': len(trials), 'last': trial})
            print(json.dumps(trial), flush=True)
        if any(trial['status'] == 'oom' for trial in trials[-2:]):
            break
    speeds = {}
    for size in plan['batch_sizes']:
        matches = [trial for trial in trials if trial['batch_size'] == size]
        if (len(matches) == 2 and all(trial['status'] == 'ok' for trial in matches)
                and max(trial['peak_reserved_gib'] for trial in matches) <= 0.9 * physical_gib):
            speeds[size] = min(trial['samples_per_second'] for trial in matches)
    selected = max(speeds, key=speeds.get) if speeds else None
    result = {'schema': plan['schema'], 'run_id': plan['run_id'],
              'objective': plan['objective'], 'train_sha256': plan['train_sha256'],
              'physical_gib': physical_gib, 'trials': trials,
              'selected_batch_size': selected, 'selection_metric': 'maximum worst-prompt samples/s with <=90% physical memory reserved',
              'elapsed_seconds': time.time() - started}
    atomic_json(OUT / 'BENCHMARK.json', result)
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
