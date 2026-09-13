#!/usr/bin/env python3
"""Task-disjoint ARC-1 mechanism check: AIRV64 or visible-demo TTT256 + AIRV64."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import time

import torch
from peft import PeftModel
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from airv import choose_two
from aug64 import VIEWS, inverse_grid, view_task
from eval import fit_prompt, parse_board, prompt_messages
import ttt_old


MODEL = Path('/model')
ADAPTER = Path('/adapter')
DATA = Path('/data')
OUT = Path('/output')
MODE = os.environ.get('ARC_AUG64_MODE')
STEPS = 256


def main() -> None:
    assert MODE in ('airv64', 'ttt256_airv64')
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists(), 'immutable evaluation run ID already started'
    panel = json.loads((DATA / 'PANEL.json').read_text())
    challenges = json.loads((DATA / 'challenges.json').read_text())
    assert panel['schema'] == 'diffusiongemma-direct-arc1-training-mechanism15-v1'
    assert len(panel['task_ids']) == 15 and set(challenges) == set(panel['task_ids'])
    task_ids = panel['task_ids'][:5 if MODE == 'airv64' else 3]
    config = {'schema': 'diffusiongemma-direct-arc1-aug64-v1',
              'mode': MODE, 'task_ids': task_ids, 'views': VIEWS,
              'geometric_views': 8, 'color_maps': 8,
              'color_map_policy': '0 fixed; 1..9 shuffled deterministically',
              'ttt_steps_per_task': STEPS if MODE == 'ttt256_airv64' else 0,
              'ttt_data': 'leave-one-out visible training pairs only',
              'selection': 'top two distinct grids by vote count and fixed view order',
              'max_denoising_steps': 64, 'max_new_tokens': 256,
              'panel_challenge_sha256': panel['challenge_sha256'],
              'solutions_remote': False}
    (OUT / 'CONFIG.json').write_text(json.dumps(config, indent=2) + '\n')
    (OUT / 'STARTED').write_text(str(time.time()) + '\n')
    started = time.time()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tokenizer = processor.tokenizer
    base = DiffusionGemmaForBlockDiffusion.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True)
    trainable = MODE == 'ttt256_airv64'
    model = PeftModel.from_pretrained(base, ADAPTER, is_trainable=trainable)
    model.eval()
    generation = copy.deepcopy(model.generation_config)
    generation.max_denoising_steps = 64
    generation.max_new_tokens = 256
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if isinstance(pad, (tuple, list)):
        pad = pad[0]
    canvas = int(model.base_model.model.config.canvas_length)
    assert canvas == 256
    if trainable:
        ttt_old.VIEWS = VIEWS
        ttt_old.view_task = view_task
        ttt_old.STEPS_PER_TASK = STEPS
    records = []
    submission = {}
    for task_rank, task_id in enumerate(task_ids):
        task = challenges[task_id]
        saved = None
        ttt_receipt = None
        rejected = None
        if trainable:
            episodes, rejected = ttt_old.make_episodes(task, processor, canvas)
            print(json.dumps({'task_id': task_id, 'ttt_episodes': len(episodes),
                              'ttt_rejected': len(rejected)}), flush=True)
            if not episodes:
                raise RuntimeError(f'no visible-demo TTT episodes for {task_id}')
            saved, ttt_receipt = ttt_old.adapt(
                model, episodes, 20260912 + task_rank * 10000, canvas, pad)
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
                            output = model.generate(input_ids=ids.unsqueeze(0).to('cuda'),
                                                    generation_config=generation)
                        sequences = output.sequences if hasattr(output, 'sequences') else output
                        raw = tokenizer.decode(sequences[0, ids.numel():].tolist(),
                                               skip_special_tokens=True)
                        grid = parse_board(raw)
                        prediction = inverse_grid(grid, view) if grid is not None else None
                        error = None
                    except Exception as exc:
                        raw, prediction, error = '', None, repr(exc)
                    attempts.append({'view': view, 'prediction': prediction,
                                     'raw_text': raw, 'error': error,
                                     'prompt_tokens': int(ids.numel()),
                                     'dropped_demo_pairs': dropped,
                                     'elapsed_seconds': time.time() - t0})
                    if (view_index + 1) % 16 == 0:
                        print(json.dumps({'task_id': task_id, 'test_index': query_index,
                                          'views_done': view_index + 1,
                                          'elapsed_seconds': time.time() - started}), flush=True)
                record = {'task_id': task_id, 'test_index': query_index,
                          'attempts': attempts, 'ttt_receipt': ttt_receipt,
                          'ttt_rejected': rejected,
                          'elapsed_seconds_since_start': time.time() - started}
                records.append(record)
                slots.append(choose_two(attempts))
                (OUT / 'records.json').write_text(json.dumps(records, indent=2) + '\n')
                (OUT / 'submission.json').write_text(
                    json.dumps(submission | {task_id: slots}, indent=2) + '\n')
                print(json.dumps({'task_id': task_id, 'test_index': query_index,
                                  'parsed': sum(a['prediction'] is not None for a in attempts),
                                  'errors': sum(a['error'] is not None for a in attempts),
                                  'elapsed_seconds': time.time() - started}), flush=True)
            submission[task_id] = slots
        finally:
            if saved is not None:
                ttt_old.restore(model, saved)
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
