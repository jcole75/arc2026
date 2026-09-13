#!/usr/bin/env python3
"""Measure TTT optimizer microbatches on source-disjoint visible ARC pairs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import time

import torch
from peft import PeftModel
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from diffusiongemma_arc_aug256 import VIEWS, view_task
from eval_diffusiongemma_direct_holdout15 import fit_prompt, letters, prompt_messages
from train_diffusiongemma_direct_eos_batch2 import collate


OUT = Path('/output')
DATA = Path('/data')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def episode(task: dict, processor, view: str, heldout: int, eos: int):
    transformed = view_task(task, view)
    pairs = transformed['train']
    synthetic = {'train': [pair for i, pair in enumerate(pairs) if i != heldout],
                 'test': [{'input': pairs[heldout]['input']}]}
    ids, dropped = fit_prompt(processor, prompt_messages(synthetic, 0))
    target = processor.tokenizer.encode(letters(pairs[heldout]['output']),
                                        add_special_tokens=False) + [eos]
    if ids is None or dropped or len(target) > 256:
        return None
    return ids, target, view, heldout


def step(model, optimizer, items, pad: int, eos: int, seed: int) -> float:
    torch.manual_seed(seed)
    ids, cache_mask, decoder_mask, positions, x0 = collate(items, pad, eos)
    batch = len(items)
    t = torch.empty(batch, 1, device='cuda').uniform_(0.5, 1.0)
    noisy = torch.rand(batch, 256, device='cuda') < t
    random_tokens = torch.randint(int(model.base_model.model.config.text_config.vocab_size),
                                  (batch, 256), device='cuda')
    corrupted = torch.where(noisy, random_tokens, x0)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=cache_mask,
                       decoder_input_ids=corrupted, decoder_attention_mask=decoder_mask,
                       decoder_position_ids=positions,
                       self_conditioning_logits=None).logits.float()
        per_token = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), x0.reshape(-1), reduction='none'
        ).reshape(batch, 256)
        # Approximate equal aggregate pressure on board content and EOS while
        # supervising only tokens actually corrupted by this diffusion step.
        weight = torch.where(x0 == eos, 1.0, 12.0) * noisy
        loss = (per_token * weight).sum() / weight.sum().clamp_min(1)
    if not torch.isfinite(loss):
        raise RuntimeError('nonfinite TTT loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
    optimizer.step()
    torch.cuda.synchronize()
    return float(loss.detach())


def main() -> None:
    assert not (OUT / 'STARTED').exists(), 'immutable benchmark was already started'
    plan = json.loads((DATA / 'PLAN.json').read_text())
    panel = json.loads((DATA / 'PANEL.json').read_text())
    challenges = json.loads((DATA / 'challenges.json').read_text())
    assert plan['schema'] == 'diffusiongemma-visible-ttt-batch-v1'
    assert plan['batch_sizes'] == [1, 2, 4]
    assert sha(DATA / 'PANEL.json') == plan['panel_sha256']
    assert sha(DATA / 'challenges.json') == plan['challenges_sha256']
    assert sha(Path('/adapter') / 'adapter_model.safetensors') == plan['adapter_sha256']
    assert set(panel['task_ids']) == set(challenges)
    assert all(all(set(query) == {'input'} for query in task['test'])
               for task in challenges.values())
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    (OUT / 'STARTED').write_text(str(started) + '\n')
    processor = AutoProcessor.from_pretrained('/model', local_files_only=True)
    tokenizer = processor.tokenizer
    eos = tokenizer.eos_token_id
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    base = DiffusionGemmaForBlockDiffusion.from_pretrained(
        '/model', torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, '/adapter', is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-5)
    candidates = []
    for task_id in panel['task_ids']:
        task = challenges[task_id]
        for heldout in range(len(task['train'])):
            entries = [episode(task, processor, view, heldout, eos) for view in VIEWS[:4]]
            if all(entry is not None for entry in entries):
                candidates.append((int(entries[0][0].numel()), task_id, heldout, entries))
    candidates.sort(key=lambda row: row[0])
    assert len(candidates) >= 4
    cases = {'median': candidates[len(candidates) // 2], 'long': candidates[-1]}
    physical_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    receipt = {'schema': plan['schema'], 'run_id': plan['run_id'],
               'panel_sha256': plan['panel_sha256'], 'challenges_sha256': plan['challenges_sha256'],
               'adapter_sha256': plan['adapter_sha256'], 'physical_gib': physical_gib,
               'objective': 'corrupted-position CE; board-content weight 12, EOS weight 1; t uniform 0.5..1.0',
               'cases': {name: {'task_id': row[1], 'heldout_pair': row[2],
                                'prompt_tokens': [int(x[0].numel()) for x in row[3]],
                                'target_tokens': [len(x[1]) for x in row[3]]}
                         for name, row in cases.items()}, 'trials': []}
    atomic_json(OUT / 'BENCHMARK.json', receipt)
    for size in plan['batch_sizes']:
        failed = False
        for name, row in cases.items():
            times = []
            status = 'ok'
            error = None
            torch.cuda.reset_peak_memory_stats()
            try:
                for repetition in range(4):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    step(model, optimizer, row[3][:size], pad, eos,
                         plan['seed'] + size * 100 + repetition)
                    if repetition:
                        times.append(time.perf_counter() - t0)
            except torch.cuda.OutOfMemoryError as exc:
                status, error, failed = 'oom', str(exc)[-300:], True
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            result = {'size': size, 'case': name, 'status': status,
                      'median_step_seconds': statistics.median(times) if times else None,
                      'samples_per_second': size / statistics.median(times) if times else None,
                      'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                      'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
                      'error': error}
            receipt['trials'].append(result)
            atomic_json(OUT / 'BENCHMARK.json', receipt)
            print(json.dumps(result), flush=True)
            if failed:
                break
        if failed:
            break
    eligible = []
    for size in plan['batch_sizes']:
        rows = [row for row in receipt['trials'] if row['size'] == size]
        if len(rows) == 2 and all(row['status'] == 'ok' and
                row['peak_reserved_gib'] <= physical_gib * .95 for row in rows):
            eligible.append((min(row['samples_per_second'] for row in rows), size))
    receipt['selected_batch_size'] = max(eligible)[1] if eligible else None
    receipt['selection_rule'] = 'maximum worst-case samples/s with <=95% physical GPU memory reserved'
    receipt['elapsed_seconds'] = time.time() - started
    atomic_json(OUT / 'BENCHMARK.json', receipt)
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
