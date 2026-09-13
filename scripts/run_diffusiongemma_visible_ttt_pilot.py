#!/usr/bin/env python3
"""Paired 256-candidate search before/after visible-only TTT on clean ARC-1.5."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from peft import PeftModel
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from benchmark_diffusiongemma_visible_ttt_batch import episode, step
from diffusiongemma_arc_aug256 import VIEWS, inverse_grid, view_task
from eval_diffusiongemma_direct_holdout15 import fit_prompt, parse_board, prompt_messages


ROOT = Path('/data')
OUT = Path('/output')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def generation_arm(model, processor, task_id: str, task: dict, views: list[str],
                   config, seed: int, arm: str, started: float) -> list[dict]:
    tokenizer = processor.tokenizer
    records = []
    batch_size = 12
    with (OUT / f'{task_id}-{arm}.jsonl').open('w', buffering=1) as journal:
        for view_index, view in enumerate(views):
            transformed = view_task(task, view)
            for query_index in range(len(task['test'])):
                ids, dropped = fit_prompt(processor, prompt_messages(transformed, query_index))
                assert ids is not None and dropped == 0
                for offset, count in ((0, batch_size), (batch_size, 16 - batch_size)):
                    torch.manual_seed(seed + 10000 * view_index + 100 * query_index + offset)
                    t0 = time.time()
                    with torch.inference_mode():
                        output = model.generate(input_ids=ids.unsqueeze(0).repeat(count, 1).to('cuda'),
                                                generation_config=config)
                    sequences = output.sequences if hasattr(output, 'sequences') else output
                    assert sequences.shape[0] == count
                    for row_index in range(count):
                        raw = tokenizer.decode(sequences[row_index, ids.numel():].tolist(),
                                               skip_special_tokens=True)
                        parsed = parse_board(raw)
                        prediction = inverse_grid(parsed, view) if parsed is not None else None
                        row = {'task_id': task_id, 'arm': arm, 'query_index': query_index,
                               'view': view, 'view_index': view_index,
                               'sample_index': offset + row_index, 'prompt_tokens': int(ids.numel()),
                               'raw_text': raw, 'prediction': prediction,
                               'generation_batch_size': count, 'batch_seconds': time.time() - t0,
                               'elapsed_seconds_since_start': time.time() - started}
                        journal.write(json.dumps(row, separators=(',', ':')) + '\n')
                        records.append(row)
    return records


def main() -> None:
    assert not (OUT / 'STARTED').exists(), 'immutable run already started'
    plan = json.loads((ROOT / 'PLAN.json').read_text())
    challenges = json.loads((ROOT / 'challenges.json').read_text())
    assert plan['schema'] == 'diffusiongemma-visible-ttt-paired-pilot-v1'
    assert plan['task_ids'] == ['task_93', 'task_72', 'task_14']
    assert plan['optimizer_steps_per_task'] == 512
    assert plan['optimizer_batch_size'] == 2
    assert plan['generation_batch_size'] == 12
    assert plan['views'] == [VIEWS[g * 32 + p] for g in range(8) for p in (0, 8)]
    assert sha(ROOT / 'challenges.json') == plan['challenge_sha256']
    assert sha(Path('/adapter/adapter_model.safetensors')) == plan['adapter_sha256']
    assert all(all(set(q) == {'input'} for q in task['test']) for task in challenges.values())
    assert set(plan['task_ids']).issubset(challenges)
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
    model = PeftModel.from_pretrained(base, '/adapter', is_trainable=True)
    saved = {name: value.detach().cpu().clone() for name, value in model.named_parameters()
             if value.requires_grad}
    assert saved
    generation = copy.deepcopy(model.generation_config)
    generation.max_denoising_steps = 64
    generation.max_new_tokens = 256
    summary = {'schema': plan['schema'], 'run_id': plan['run_id'],
               'not_an_arc2_evaluation_score': True, 'task_ids': plan['task_ids'],
               'source_disjoint_arc15_challenge_sha256': plan['challenge_sha256'],
               'arms': [], 'started': started}
    write_json(OUT / 'PROGRESS.json', summary)
    for rank, task_id in enumerate(plan['task_ids']):
        task = challenges[task_id]
        with torch.no_grad():
            for name, value in model.named_parameters():
                if name in saved:
                    value.copy_(saved[name].to(value.device))
        model.eval()
        model.config.use_cache = True
        model.gradient_checkpointing_disable()
        baseline = generation_arm(model, processor, task_id, task, plan['views'],
                                  generation, plan['seed'] + rank * 1000000,
                                  'baseline', started)
        summary['arms'].append({'task_id': task_id, 'arm': 'baseline',
                                'candidates': len(baseline),
                                'parsed': sum(x['prediction'] is not None for x in baseline),
                                'elapsed_seconds': time.time() - started})
        write_json(OUT / 'PROGRESS.json', summary)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
        model.train()
        episodes = []
        for view in VIEWS:
            for heldout in range(len(task['train'])):
                item = episode(task, processor, view, heldout, eos)
                if item is not None:
                    episodes.append(item)
        if len(episodes) < 32:
            raise RuntimeError(f'{task_id}: too few fitting visible-only TTT episodes')
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-5)
        rng = random.Random(plan['seed'] + rank)
        loss_rows = []
        torch.cuda.reset_peak_memory_stats()
        for update in range(plan['optimizer_steps_per_task']):
            pair = rng.sample(episodes, 2)
            loss = step(model, optimizer, pair, pad, eos,
                        plan['seed'] + rank * 100000 + update)
            if (update + 1) % 32 == 0:
                row = {'task_id': task_id, 'update': update + 1, 'loss': loss,
                       'elapsed_seconds': time.time() - started,
                       'peak_gpu_gib': torch.cuda.max_memory_reserved() / 2**30}
                loss_rows.append(row)
                write_json(OUT / f'{task_id}-ttt-progress.json',
                           {'fitting_episodes': len(episodes), 'updates': loss_rows})
                print(json.dumps(row), flush=True)
        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        adapted = generation_arm(model, processor, task_id, task, plan['views'],
                                 generation, plan['seed'] + rank * 1000000,
                                 'ttt512', started)
        summary['arms'].append({'task_id': task_id, 'arm': 'ttt512',
                                'fitting_visible_episodes': len(episodes),
                                'optimizer_updates': 512, 'optimizer_batch_size': 2,
                                'candidates': len(adapted),
                                'parsed': sum(x['prediction'] is not None for x in adapted),
                                'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
                                'elapsed_seconds': time.time() - started})
        write_json(OUT / 'PROGRESS.json', summary)
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
