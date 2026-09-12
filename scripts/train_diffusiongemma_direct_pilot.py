#!/usr/bin/env python3
"""Four-epoch, task-disjoint single-GH200 DiffusionGemma direct-grid LoRA pilot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import signal
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion


MODEL = Path('/model')
DATA = Path('/data/train.jsonl')
HOLDOUT = Path('/data/holdout30_ids.json')
OUT = Path('/output')
EPOCHS = 4
MAX_PROMPT = 2048
SEED = 20260912
LR = 1e-4
stop_requested = False


def stop_handler(_signum, _frame):
    global stop_requested
    stop_requested = True


signal.signal(signal.SIGTERM, stop_handler)
signal.signal(signal.SIGINT, stop_handler)


def atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def letters(content: str) -> str:
    return ''.join('abcdefghij'[int(char)] if char.isdigit() else char for char in content)


def encode_episode(row: dict, processor, tokenizer, eos: int, canvas: int):
    raw = row['messages']
    if len(raw) < 2 or raw[-1]['role'] != 'assistant':
        return None, 'bad_episode'
    messages = [{'role': str(m['role']), 'content': letters(str(m['content']))} for m in raw]
    target = tokenizer.encode(messages[-1]['content'].strip(), add_special_tokens=False) + [eos]
    if not 1 <= len(target) <= canvas:
        return None, 'target_too_long'
    prompt_messages = messages[:-1]
    dropped_pairs = 0
    while prompt_messages:
        ids = processor.apply_chat_template(
            prompt_messages, tokenize=True, add_generation_prompt=True, return_tensors='pt',
        )[0]
        if ids.numel() <= MAX_PROMPT:
            return (ids, target, row['source_id'], dropped_pairs), None
        if len(prompt_messages) >= 3 and [m['role'] for m in prompt_messages[:2]] == ['user', 'assistant']:
            prompt_messages = prompt_messages[2:]
            dropped_pairs += 1
        else:
            return None, 'prompt_too_long'
    return None, 'prompt_too_long'


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists(), 'immutable run ID already started'
    holdout_payload = json.loads(HOLDOUT.read_text())
    holdout = set(holdout_payload['task_ids'] if isinstance(holdout_payload, dict) else holdout_payload)
    raw_rows = [json.loads(line) for line in DATA.read_text().splitlines() if line]
    assert raw_rows and all(row['source_id'] not in holdout for row in raw_rows)
    data_sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
    config = {
        'schema': 'diffusiongemma-direct-sft-pilot-v1', 'model': str(MODEL),
        'data_sha256': data_sha, 'raw_rows': len(raw_rows),
        'unique_source_tasks': len({row['source_id'] for row in raw_rows}),
        'epochs': EPOCHS, 'max_prompt_tokens': MAX_PROMPT, 'encoding': 'a=0,...,j=9',
        'canvas': 256, 'lora_rank': 8, 'lr': LR, 'seed': SEED,
        'loss': 'single-canvas uniform-random corruption, flat CE on supervised positions',
        'self_conditioning': False, 'encoder_ar_loss': False,
        'holdout30_source_overlap': 0,
    }
    atomic_json(OUT / 'CONFIG.json', config)
    (OUT / 'STARTED').write_text(str(time.time()) + '\n')
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tokenizer = processor.tokenizer
    eos = tokenizer.eos_token_id
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True,
    )
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, bias='none',
        target_modules=(r'.*(?:encoder\.language_model|decoder)\..*'
                        r'(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$'),
    ))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.train()
    canvas = int(model.base_model.model.config.canvas_length)
    assert canvas == 256
    prepared = []
    rejected: dict[str, int] = {}
    for row in raw_rows:
        sample, reason = encode_episode(row, processor, tokenizer, eos, canvas)
        if sample is not None:
            prepared.append(sample)
        else:
            rejected[reason] = rejected.get(reason, 0) + 1
    assert len(prepared) >= 32, f'too few usable episodes: {len(prepared)}, {rejected}'
    config.update({'accepted_rows': len(prepared), 'rejected_rows': rejected,
                   'prompt_tokens_min': min(item[0].numel() for item in prepared),
                   'prompt_tokens_max': max(item[0].numel() for item in prepared),
                   'target_tokens_max': max(len(item[1]) for item in prepared),
                   'dropped_demo_pairs': sum(item[3] for item in prepared)})
    atomic_json(OUT / 'CONFIG.json', config)
    print(json.dumps(config), flush=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LR)
    rng = random.Random(SEED)
    started = time.time()
    step = 0
    with (OUT / 'LOSS.jsonl').open('a', buffering=1) as log:
        for epoch in range(1, EPOCHS + 1):
            order = list(range(len(prepared)))
            rng.shuffle(order)
            losses = []
            for index in order:
                ids, target, source_id, _dropped = prepared[index]
                x0 = torch.tensor(target + [pad] * (canvas - len(target)), device='cuda')
                mask = torch.arange(canvas, device='cuda') < len(target)
                t = rng.uniform(0.001, 1.0)
                corrupt = x0.clone()
                noisy = torch.rand(canvas, device='cuda') < t
                random_tokens = torch.randint(
                    0, int(model.base_model.model.config.text_config.vocab_size),
                    (canvas,), device='cuda',
                )
                corrupt[noisy] = random_tokens[noisy]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    output = model(input_ids=ids.unsqueeze(0).to('cuda'),
                                   decoder_input_ids=corrupt.unsqueeze(0),
                                   self_conditioning_logits=None)
                    logits = output.logits[0].float()
                    loss = torch.nn.functional.cross_entropy(logits[mask], x0[mask])
                if not torch.isfinite(loss):
                    raise RuntimeError(f'nonfinite loss at epoch {epoch}, step {step + 1}')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad), 1.0,
                )
                optimizer.step()
                step += 1
                losses.append(float(loss.detach()))
                record = {'epoch': epoch, 'step': step, 'source_id': source_id,
                          'loss': losses[-1], 'elapsed_seconds': time.time() - started,
                          'prompt_tokens': int(ids.numel()), 'target_tokens': len(target),
                          'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30}
                log.write(json.dumps(record) + '\n')
                if step % 10 == 0:
                    print(json.dumps(record), flush=True)
                del output, logits, loss
                if stop_requested:
                    break
            epoch_receipt = {'epoch': epoch, 'steps_total': step,
                             'steps_in_epoch': len(losses),
                             'mean_loss': sum(losses) / len(losses) if losses else None,
                             'elapsed_seconds': time.time() - started,
                             'stopped': stop_requested}
            checkpoint = OUT / f'adapter-epoch-{epoch:02d}'
            model.save_pretrained(checkpoint)
            atomic_json(OUT / f'EPOCH_{epoch:02d}.json', epoch_receipt)
            print(json.dumps(epoch_receipt), flush=True)
            if stop_requested:
                (OUT / 'STOPPED').write_text(str(time.time()) + '\n')
                return
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
