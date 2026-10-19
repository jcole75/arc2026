"""Label-free small-system gate for compact-vocabulary Qwen QLoRA."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.modules.qwen38_light_ttt_airv import (
    DEFAULT_VIEWS, build_inference_rows, build_leave_one_out_ttt_rows,
)

TASK_ID = '0520fde7'
SYSTEM = ('You solve ARC-AGI grid transformations. Infer the one rule shared by all '
          'training examples. Return only the final query output as a JSON 2D integer array.')

def sha256(path: Path) -> str:
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()

def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)

def make_rows(challenges: dict, task_id: str = TASK_ID):
    task = challenges[task_id]
    if any(set(row) != {'input'} for row in task['test']):
        raise ValueError('Test rows must have input only; no solution access is allowed')
    training = build_leave_one_out_ttt_rows(challenges, [task_id])
    # Four distinct supervised examples, one per rotation. Exactly four updates;
    # no accumulation, no wrap, and no extra adaptation after scoring.
    chosen = [next(row for row in training if row.view == view and
                   row.heldout_train_index == i % len(task['train']))
              for i, view in enumerate(DEFAULT_VIEWS)]
    inference = build_inference_rows(challenges, [task_id])
    return chosen, inference

def chat_prompt(tokenizer, user_prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{'role':'system', 'content':SYSTEM}, {'role':'user','content':user_prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ) + '[['

def encode_rows(tokenizer, challenges: dict, task_id: str, max_length: int,
                max_new_tokens: int):
    training, inference = make_rows(challenges, task_id)
    train_rows, inference_rows = [], []
    for row in training:
        prompt = chat_prompt(tokenizer, row.prompt)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        target = json.dumps(row.target, separators=(',', ':'))
        assert target.startswith('[[')
        target_ids = tokenizer.encode(target[2:], add_special_tokens=False) + [tokenizer.eos_token_id]
        ids = prompt_ids + target_ids
        if len(ids) > max_length:
            raise ValueError(f'Training sequence exceeds {max_length}: {len(ids)}')
        train_rows.append({**asdict(row), 'prompt_text': prompt, 'input_ids': ids,
                           'labels': [-100] * len(prompt_ids) + target_ids})
    for row in inference:
        prompt = chat_prompt(tokenizer, row.prompt)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) + max_new_tokens > max_length:
            raise ValueError(f'Inference sequence exceeds {max_length}')
        inference_rows.append({**asdict(row), 'prompt_text':prompt, 'input_ids':ids})
    return train_rows, inference_rows
