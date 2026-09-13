#!/usr/bin/env python3
"""EOS-filled direct-grid SFT with exact-length pairs and singleton leftovers."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time
from collections import defaultdict

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from train_diffusiongemma_direct_pilot import encode_episode


MODEL = Path('/model')
DATA = Path('/data/train.jsonl')
HOLDOUT = Path('/data/holdout30_ids.json')
PLAN = Path('/data/PLAN.json')
OUT = Path('/output')
CANVAS = 256
stopping = False


def handle_stop(_signum, _frame):
    global stopping
    stopping = True


signal.signal(signal.SIGTERM, handle_stop)
signal.signal(signal.SIGINT, handle_stop)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def collate(items, pad: int, eos: int):
    lengths = torch.tensor([int(item[0].numel()) for item in items], device='cuda')
    maxlen = int(lengths.max().item())
    batch = len(items)
    input_ids = torch.full((batch, maxlen), pad, dtype=torch.long, device='cuda')
    for i, item in enumerate(items):
        ids = item[0]
        input_ids[i, :ids.numel()] = ids.to('cuda')
    cache_mask = torch.arange(maxlen, device='cuda')[None, :] < lengths[:, None]
    canvas_mask = torch.ones((batch, CANVAS), dtype=torch.bool, device='cuda')
    decoder_positions = lengths[:, None] + torch.arange(CANVAS, device='cuda')[None, :]
    x0 = torch.tensor([item[1] + [eos] * (CANVAS - len(item[1])) for item in items],
                      dtype=torch.long, device='cuda')
    return input_ids, cache_mask, torch.cat([cache_mask, canvas_mask], dim=1), decoder_positions, x0


def forward_kwargs(items, model, pad: int, eos: int):
    ids, cache_mask, decoder_mask, positions, x0 = collate(items, pad, eos)
    batch = len(items)
    t = torch.empty(batch, 1, device='cuda').uniform_(1e-4, 1 - 1e-4)
    noisy = torch.rand(batch, CANVAS, device='cuda') < t
    random_tokens = torch.randint(int(model.base_model.model.config.text_config.vocab_size),
                                  (batch, CANVAS), device='cuda')
    corrupt = torch.where(noisy, random_tokens, x0)
    kwargs = {'input_ids': ids, 'attention_mask': cache_mask,
              'decoder_input_ids': corrupt,
              'decoder_attention_mask': decoder_mask,
              'decoder_position_ids': positions,
              'self_conditioning_logits': None}
    return kwargs, x0


def train_batch(items, model, optimizer, pad: int, eos: int, seed: int) -> float:
    torch.manual_seed(seed)
    kwargs, target = forward_kwargs(items, model, pad, eos)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(**kwargs).logits
        loss = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1))
    if not torch.isfinite(loss):
        raise RuntimeError('nonfinite EOS-filled SFT loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
    optimizer.step()
    torch.cuda.synchronize()
    return float(loss.detach())


def smoke_compare(items, model, pad: int, eos: int) -> dict:
    assert len(items) == 2
    model.eval()
    torch.manual_seed(117)
    kwargs, _ = forward_kwargs(items, model, pad, eos)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        batched = model(**kwargs).logits.detach()
        singles = []
        for index in range(2):
            solo_kwargs = {key: value[index:index + 1]
                           for key, value in kwargs.items() if isinstance(value, torch.Tensor)}
            solo_kwargs['self_conditioning_logits'] = None
            # Keep the padded encoder length for the comparison so only batch
            # interactions, not input shape, can change the result.
            singles.append(model(**solo_kwargs).logits.detach())
    differences = [(batched[i:i + 1].float() - singles[i].float()).abs()
                   for i in range(2)]
    model.train()
    return {'mean_abs_logit_delta': [float(d.mean()) for d in differences],
            'max_abs_logit_delta': [float(d.max()) for d in differences]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists(), 'immutable run ID already started'
    plan = json.loads(PLAN.read_text())
    assert plan['schema'] == 'diffusiongemma-direct-eos-exact2-sft-v1'
    assert plan['mode'] in {'smoke', 'train'}
    assert plan['batch_size'] == 2 and plan['epochs'] == 4
    assert plan['objective'] == 'eos-fill/full-canvas-ce-only'
    assert sha(DATA) == plan['train_sha256']
    assert sha(HOLDOUT) == plan['holdout_ids_sha256']
    assert sha(MODEL / 'config.json') == plan['model_config_sha256']
    holdout_payload = json.loads(HOLDOUT.read_text())
    holdout = set(holdout_payload['task_ids'] if isinstance(holdout_payload, dict)
                  else holdout_payload)
    raw = [json.loads(line) for line in DATA.read_text().splitlines() if line]
    assert raw and all(row['source_id'] not in holdout for row in raw)
    (OUT / 'STARTED').write_text(str(time.time()) + '\n')
    started = time.time()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tokenizer = processor.tokenizer
    eos = tokenizer.eos_token_id
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    base = DiffusionGemmaForBlockDiffusion.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True)
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, bias='none',
        target_modules=(r'.*(?:encoder\.language_model|decoder)\..*'
                        r'(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$'),
    ))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.train()
    prepared = []
    rejected = {}
    for row in raw:
        sample, reason = encode_episode(row, processor, tokenizer, eos, CANVAS)
        if sample is None:
            rejected[reason] = rejected.get(reason, 0) + 1
        else:
            prepared.append(sample)
    assert len(prepared) >= 32
    assert len(prepared) == plan['accepted_rows']
    groups = defaultdict(list)
    for index, item in enumerate(prepared):
        groups[int(item[0].numel())].append(index)
    pairable_rows = sum(2 * (len(group) // 2) for group in groups.values())
    config = {'schema': plan['schema'], 'run_id': plan['run_id'], 'mode': plan['mode'],
              'batch_size': 2, 'epochs': 4, 'accepted_rows': len(prepared),
              'pairable_rows_each_epoch': pairable_rows,
              'singleton_rows_each_epoch': len(prepared) - pairable_rows,
              'batching': 'same tokenized prompt length only; singleton leftovers',
              'rejected_rows': rejected, 'objective': plan['objective'],
              'self_conditioning': False, 'encoder_ar_loss': False,
              'padding': 'right with prompt attention mask and per-row decoder positions',
              'source_disjoint_holdout_count': len(holdout),
              'max_prompt_tokens': max(item[0].numel() for item in prepared),
              'seed': plan['seed'], 'learning_rate': 1e-4}
    atomic_json(OUT / 'CONFIG.json', config)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    if plan['mode'] == 'smoke':
        pair_group = max((group for group in groups.values() if len(group) >= 2),
                         key=lambda group: int(prepared[group[0]][0].numel()))
        items = [prepared[index] for index in pair_group[:2]]
        comparison = smoke_compare(items, model, pad, eos)
        if max(comparison['max_abs_logit_delta']) > 0.02:
            raise RuntimeError(f'exact-length batched logits differ from singles: {comparison}')
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        loss = train_batch(items, model, optimizer, pad, eos, plan['seed'])
        atomic_json(OUT / 'SMOKE.json', {
            **config, **comparison, 'loss': loss,
            'step_seconds': time.perf_counter() - t0,
            'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
            'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
            'physical_gib': torch.cuda.get_device_properties(0).total_memory / 2**30,
            'elapsed_seconds': time.time() - started})
        (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')
        return

    rng = random.Random(plan['seed'])
    step_index = 0
    fallbacks = 0
    with (OUT / 'LOSS.jsonl').open('w', buffering=1) as log:
        for epoch in range(1, 5):
            pairs = []
            for group in groups.values():
                shuffled = group.copy()
                rng.shuffle(shuffled)
                pairs.extend(shuffled[i:i + 2] for i in range(0, len(shuffled), 2))
            rng.shuffle(pairs)
            losses = []
            for pair in pairs:
                items = [prepared[index] for index in pair]
                t0 = time.perf_counter()
                try:
                    loss = train_batch(items, model, optimizer, pad, eos,
                                       plan['seed'] + step_index)
                    delivered = [(len(items), loss, False)]
                except torch.cuda.OutOfMemoryError:
                    if len(items) != 2:
                        raise
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    fallbacks += 1
                    delivered = [(1, train_batch([item], model, optimizer, pad, eos,
                                                  plan['seed'] + step_index + offset), True)
                                 for offset, item in enumerate(items)]
                for count, loss, fallback in delivered:
                    step_index += 1
                    losses.append(loss)
                    record = {'epoch': epoch, 'step': step_index,
                              'samples': count, 'loss': loss, 'oom_fallback': fallback,
                              'elapsed_seconds': time.time() - started,
                              'batch_seconds': time.perf_counter() - t0,
                              'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30}
                    log.write(json.dumps(record) + '\n')
                    if step_index % 25 == 0:
                        print(json.dumps(record), flush=True)
                if stopping:
                    break
            checkpoint = OUT / f'adapter-epoch-{epoch:02d}'
            model.save_pretrained(checkpoint)
            state = OUT / f'optimizer-epoch-{epoch:02d}.pt'
            torch.save(optimizer.state_dict(), state)
            atomic_json(OUT / f'EPOCH_{epoch:02d}.json', {
                'epoch': epoch, 'step_total': step_index,
                'steps_in_epoch': len(losses), 'mean_loss': sum(losses) / len(losses),
                'oom_fallback_batches': fallbacks,
                'optimizer_sha256': sha(state),
                'elapsed_seconds': time.time() - started,
                'stopped': stopping})
            if stopping:
                (OUT / 'STOPPED').write_text(str(time.time()) + '\n')
                return
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
