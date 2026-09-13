#!/usr/bin/env python3
"""Three-task visible-demo TTT plus fixed AIRV views; held-out labels never deployed."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import time

import torch
from peft import PeftModel
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from airv import INVERSE, VIEWS, choose_two, view_grid, view_task
from eval import fit_prompt, letters, parse_board, prompt_messages


MODEL = Path('/model')
ADAPTER = Path('/adapter')
DATA = Path('/data')
OUT = Path('/output')
TASK_IDS = ('16de56c4', '247ef758', '36a08778')
STEPS_PER_TASK = 32
LEARNING_RATE = 2e-5


def make_episodes(task: dict, processor, canvas: int):
    tokenizer = processor.tokenizer
    eos = tokenizer.eos_token_id
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    accepted = []
    rejected = []
    for view in VIEWS:
        transformed = view_task(task, view)
        demos = transformed['train']
        for heldout_index, pair in enumerate(demos):
            remaining = [row for i, row in enumerate(demos) if i != heldout_index]
            synthetic = {'train': remaining, 'test': [{'input': pair['input']}]}
            ids, dropped = fit_prompt(processor, prompt_messages(synthetic, 0))
            target = tokenizer.encode(letters(pair['output']), add_special_tokens=False) + [eos]
            if ids is None or not 1 <= len(target) <= canvas:
                rejected.append({'view': view, 'heldout_index': heldout_index,
                                 'reason': 'prompt_too_long' if ids is None else 'target_too_long'})
                continue
            accepted.append((ids, target, view, heldout_index, dropped))
    return accepted, rejected


def adapt(model, episodes, task_seed: int, canvas: int, pad: int):
    rng = random.Random(task_seed)
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    assert trainable and episodes
    saved = {name: param.detach().cpu().clone() for name, param in trainable}
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.train()
    optimizer = torch.optim.AdamW((param for _, param in trainable), lr=LEARNING_RATE)
    losses = []
    started = time.time()
    try:
        for step in range(STEPS_PER_TASK):
            ids, target, _view, _heldout, _dropped = episodes[step % len(episodes)]
            torch.manual_seed(task_seed + step)
            x0 = torch.tensor(target + [pad] * (canvas - len(target)), device='cuda')
            mask = torch.arange(canvas, device='cuda') < len(target)
            corruption = rng.uniform(0.001, 1.0)
            noisy = torch.rand(canvas, device='cuda') < corruption
            random_tokens = torch.randint(
                0, int(model.base_model.model.config.text_config.vocab_size),
                (canvas,), device='cuda')
            corrupted = x0.clone()
            corrupted[noisy] = random_tokens[noisy]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                output = model(input_ids=ids.unsqueeze(0).to('cuda'),
                               decoder_input_ids=corrupted.unsqueeze(0),
                               self_conditioning_logits=None)
                logits = output.logits[0].float()
                loss = torch.nn.functional.cross_entropy(logits[mask], x0[mask])
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite TTT loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_((param for _, param in trainable), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            if (step + 1) % 8 == 0:
                print(json.dumps({'ttt_step': step + 1, 'loss': losses[-1],
                                  'elapsed_seconds': time.time() - started}), flush=True)
            del output, logits, loss
        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        return saved, {'steps': STEPS_PER_TASK, 'episodes': len(episodes),
                       'mean_loss': sum(losses) / len(losses),
                       'elapsed_seconds': time.time() - started}
    except BaseException:
        with torch.no_grad():
            for name, param in trainable:
                param.copy_(saved[name].to(param.device))
        raise


def restore(model, saved):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in saved:
                param.copy_(saved[name].to(param.device))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists(), 'immutable evaluation run ID already started'
    panel = json.loads((DATA / 'PANEL.json').read_text())
    challenges = json.loads((DATA / 'challenges.json').read_text())
    assert all(task_id in panel['task_ids'] and task_id in challenges for task_id in TASK_IDS)
    (OUT / 'CONFIG.json').write_text(json.dumps({
        'schema': 'diffusiongemma-direct-ttt-airv3-v1', 'task_ids': TASK_IDS,
        'steps_per_task': STEPS_PER_TASK, 'learning_rate': LEARNING_RATE,
        'ttt_data': 'leave-one-out visible training pairs under four fixed D4 views',
        'ttt_label_access': 'visible train outputs only',
        'generation_views': VIEWS,
        'selection': 'top two distinct grids by vote count, then fixed view order',
        'max_denoising_steps': 64, 'max_new_tokens': 256,
    }, indent=2) + '\n')
    (OUT / 'STARTED').write_text(str(time.time()) + '\n')
    started = time.time()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    base = DiffusionGemmaForBlockDiffusion.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True)
    model = PeftModel.from_pretrained(base, ADAPTER, is_trainable=True)
    tokenizer = processor.tokenizer
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if isinstance(pad, (list, tuple)):
        pad = pad[0]
    canvas = int(model.base_model.model.config.canvas_length)
    assert canvas == 256
    generation = copy.deepcopy(model.generation_config)
    generation.max_denoising_steps = 64
    generation.max_new_tokens = 256
    records = []
    submission = {}
    for task_rank, task_id in enumerate(TASK_IDS):
        task = challenges[task_id]
        episodes, rejected = make_episodes(task, processor, canvas)
        print(json.dumps({'task_id': task_id, 'ttt_episodes': len(episodes),
                          'ttt_rejected': rejected}), flush=True)
        if not episodes:
            raise RuntimeError(f'no visible-demo TTT episodes for {task_id}')
        saved, ttt_receipt = adapt(model, episodes, 20260912 + task_rank * 10000, canvas, pad)
        try:
            slots = []
            for query_index in range(len(task['test'])):
                attempts = []
                for view_index, view in enumerate(VIEWS):
                    ids, dropped = fit_prompt(
                        processor, prompt_messages(view_task(task, view), query_index))
                    if ids is None:
                        attempts.append({'view': view, 'prediction': None, 'raw_text': '',
                                         'error': 'prompt_too_long', 'elapsed_seconds': 0})
                        continue
                    torch.manual_seed(20260912 + 1000 * query_index + view_index + 1)
                    t0 = time.time()
                    try:
                        with torch.inference_mode():
                            result = model.generate(input_ids=ids.unsqueeze(0).to('cuda'),
                                                    generation_config=generation)
                        sequences = result.sequences if hasattr(result, 'sequences') else result
                        raw = tokenizer.decode(sequences[0, ids.numel():].tolist(),
                                               skip_special_tokens=True)
                        grid = parse_board(raw)
                        prediction = view_grid(grid, INVERSE[view]) if grid is not None else None
                        error = None
                    except Exception as exc:
                        raw, prediction, error = '', None, repr(exc)
                    attempts.append({'view': view, 'prediction': prediction, 'raw_text': raw,
                                     'error': error, 'dropped_demo_pairs': dropped,
                                     'prompt_tokens': int(ids.numel()),
                                     'elapsed_seconds': time.time() - t0})
                record = {'task_id': task_id, 'test_index': query_index,
                          'ttt_receipt': ttt_receipt, 'ttt_rejected': rejected,
                          'attempts': attempts,
                          'elapsed_seconds_since_start': time.time() - started}
                records.append(record)
                slots.append(choose_two(attempts))
                (OUT / 'records.json').write_text(json.dumps(records, indent=2) + '\n')
                (OUT / 'submission.json').write_text(
                    json.dumps(submission | {task_id: slots}, indent=2) + '\n')
                print(json.dumps({'task_id': task_id, 'test_index': query_index,
                                  'parsed': [a['prediction'] is not None for a in attempts],
                                  'errors': [a['error'] for a in attempts],
                                  'elapsed_seconds': time.time() - started}), flush=True)
            submission[task_id] = slots
        finally:
            restore(model, saved)
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
