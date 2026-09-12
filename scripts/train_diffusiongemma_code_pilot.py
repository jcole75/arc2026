#!/usr/bin/env python3
"""Four-epoch single-GH200 DiffusionGemma executable-code LoRA pilot."""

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
HOLDOUT_AUDIT = Path('/data/train.holdout_audit.json')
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


def encode_episode(row: dict, processor, tokenizer, eos: int, canvas: int):
    messages = row['messages']
    if len(messages) != 1 or messages[0]['role'] != 'user':
        return None, 'bad_episode'
    target = tokenizer.encode(row['target_code'], add_special_tokens=False) + [eos]
    if not 1 <= len(target) <= canvas:
        return None, 'target_too_long'
    ids = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors='pt',
    )[0]
    if ids.numel() > MAX_PROMPT:
        return None, 'prompt_too_long'
    return (ids, target, row['source_uuid'], 0), None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists(), 'immutable run ID already started'
    holdout_audit = json.loads(HOLDOUT_AUDIT.read_text())
    assert not holdout_audit['flagged_rows'], 'exact holdout30 grid match in code corpus'
    raw_rows = [json.loads(line) for line in DATA.read_text().splitlines() if line]
    assert raw_rows
    assert holdout_audit['selected_code_rows'] == len(raw_rows)
    data_sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
    config = {
        'schema': 'diffusiongemma-code-sft-pilot-v1', 'model': str(MODEL),
        'data_sha256': data_sha, 'raw_rows': len(raw_rows),
        'unique_source_uuids': len({row['source_uuid'] for row in raw_rows}),
        'epochs': EPOCHS, 'max_prompt_tokens': MAX_PROMPT, 'encoding': 'a=0,...,j=9',
        'canvas': 256, 'lora_rank': 8, 'lr': LR, 'seed': SEED,
        'loss': 'single-canvas uniform-random corruption, flat CE on supervised positions',
        'self_conditioning': False, 'encoder_ar_loss': False,
        'holdout30_exact_grid_matches': 0,
        'holdout30_audit_limit': 'does not rule out transformed or paraphrased task overlap',
        'scope_note': 'short-code training pilot only; long code targets need multi-block training before full-corpus SFT',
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
                ids, target, source_uuid, _dropped = prepared[index]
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
                record = {'epoch': epoch, 'step': step, 'source_uuid': source_uuid,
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
