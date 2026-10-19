"""Frozen 500-update task-disjoint pretraining, 128-update TTT and AIRV32.

Only public challenge train pairs are supervised. No solution input exists.
"""
from __future__ import annotations
import hashlib
import json
import random

from standalone.qwen27_compact_ttt.protocol import chat_prompt
from src.modules.arc_tools import GEOM_TRANSFORMS
from src.modules.qwen38_light_ttt_airv import direct_grid_prompt, normalize_grid

GEOMETRIES = tuple(GEOM_TRANSFORMS)


def color_map(seed):
    if seed is None:
        return list(range(10))
    colors = list(range(1, 10))
    random.Random(seed).shuffle(colors)
    return [0] + colors


def transform(grid, geometry, colors):
    return [[colors[x] for x in row] for row in GEOM_TRANSFORMS[geometry][0](grid)]


def canonical_prediction(grid, geometry, colors):
    grid = normalize_grid(grid)
    if grid is None:
        return None
    inverse = {v: i for i, v in enumerate(colors)}
    return GEOM_TRANSFORMS[geometry][1]([[inverse[x] for x in row] for row in grid])


def encode_example(tokenizer, task_id, task, heldout, geometry, colors, order_seed,
                   test_index=None, view=None):
    pairs = task['train']
    indices = [i for i in range(len(pairs)) if i != heldout]
    if order_seed is not None:
        random.Random(order_seed).shuffle(indices)
    support = [{k: transform(pairs[i][k], geometry, colors) for k in ('input', 'output')}
               for i in indices]
    query = pairs[heldout]['input'] if heldout is not None else task['test'][test_index]['input']
    prompt = chat_prompt(tokenizer, direct_grid_prompt(support, transform(query, geometry, colors)))
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    result = {'task_id': task_id, 'heldout_train_index': heldout, 'geometry': geometry,
              'color_map': colors, 'support_order': indices, 'view': view or geometry,
              'prompt_text': prompt, 'input_ids': ids}
    if heldout is not None:
        target = transform(pairs[heldout]['output'], geometry, colors)
        target_ids = tokenizer.encode(json.dumps(target, separators=(',', ':'))[2:],
                                      add_special_tokens=False) + [tokenizer.eos_token_id]
        result['labels'] = [-100] * len(ids) + target_ids
        result['input_ids'] = ids + target_ids
    else:
        result['test_index'] = test_index
    return result


def row_key(row):
    return hashlib.sha256(json.dumps([row['input_ids'], row.get('labels')]).encode()).hexdigest()


def build_extended_rows(tokenizer, challenges, task_id, max_length, max_new_tokens, seed,
                        pretrain_max_length=384):
    if len(GEOMETRIES) != 8:
        raise ValueError('Expected exactly eight dihedral geometries')
    for task in challenges.values():
        if any(set(row) != {'input'} for row in task['test']):
            raise ValueError('Test rows must contain input only')
    # Seeded round-robin tasks; one new accepted sequence per task per round.
    task_ids = sorted(k for k, v in challenges.items()
                      if k != task_id and len(v['train']) >= 2)
    random.Random(seed).shuffle(task_ids)
    pretraining, seen = [], set()
    for round_index in range(64):
        for source_id in task_ids:
            task = challenges[source_id]
            task_seed = seed + int(hashlib.sha256(source_id.encode()).hexdigest()[:8], 16)
            row = encode_example(tokenizer, source_id, task,
                round_index % len(task['train']), GEOMETRIES[round_index % 8],
                color_map(None if round_index == 0 else task_seed + round_index),
                task_seed + round_index)
            key = row_key(row)
            if len(row['input_ids']) <= min(max_length, pretrain_max_length) and key not in seen:
                row['phase'] = 'pretraining'
                pretraining.append(row)
                seen.add(key)
            if len(pretraining) == 500:
                break
        if len(pretraining) == 500:
            break
    if len(pretraining) != 500:
        raise ValueError(f'Only {len(pretraining)} distinct eligible pretraining rows')
    task = challenges[task_id]
    ttt, ttt_seen = [], set()
    for attempt in range(4096):
        row = encode_example(tokenizer, task_id, task, attempt % len(task['train']),
            GEOMETRIES[attempt % 8], color_map(seed + 100000 + attempt // 8),
            seed + 200000 + attempt)
        key = row_key(row)
        if key in ttt_seen:
            continue
        if len(row['input_ids']) > max_length:
            raise ValueError('TTT row exceeds context cap')
        row['phase'] = 'ttt'
        ttt.append(row)
        ttt_seen.add(key)
        if len(ttt) == 128:
            break
    if len(ttt) != 128:
        raise ValueError('Could not construct 128 distinct TTT rows')
    inference = []
    for test_index in range(len(task['test'])):
        for color_index in range(4):
            colors = color_map(None if color_index == 0 else seed + 300000 + color_index)
            for geometry in GEOMETRIES:
                row = encode_example(tokenizer, task_id, task, None, geometry, colors, None,
                    test_index=test_index, view=f'{geometry}_color{color_index}')
                if len(row['input_ids']) + max_new_tokens > max_length:
                    raise ValueError('Inference exceeds context cap')
                inference.append(row)
    return pretraining + ttt, inference
