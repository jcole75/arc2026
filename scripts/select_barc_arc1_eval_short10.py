#!/usr/bin/env python3
"""Freeze ten ARC-1 evaluation tasks with the shortest BARC inference prompts."""
import argparse
import importlib.metadata
import json
from pathlib import Path

import eval_barc_arc15_hard10 as barc

CHALLENGES = barc.ROOT / 'data/arc-agi-1_evaluation_challenges.json'
OUTPUT = barc.ROOT / 'docs/experiments/barc_arc1_eval_short10_panel_20260912.json'


def select(output):
    from transformers import AutoTokenizer
    challenges = json.loads(CHALLENGES.read_text())
    tokenizer = AutoTokenizer.from_pretrained(barc.MODEL, local_files_only=True)
    ranking = []
    for task_id, task in challenges.items():
        assert len(task['train']) >= 2, f'{task_id}: LOO requires two training examples'
        assert all(set(pair) == {'input'} for pair in task['test']), f'{task_id}: test output in challenges'
        counts = []
        for index in range(len(task['test'])):
            prompt = tokenizer.apply_chat_template(barc.messages(task, index), tokenize=False,
                                                   add_generation_prompt=True)
            counts.append(len(tokenizer.encode(prompt, add_special_tokens=False)))
        ranking.append({'task_id': task_id, 'test_queries': len(task['test']),
                        'training_pairs': len(task['train']), 'prompt_tokens_per_query': counts,
                        'total_prompt_tokens': sum(counts), 'max_prompt_tokens': max(counts)})
    ranking.sort(key=lambda row: (row['total_prompt_tokens'], row['task_id']))
    receipt = {
        'selection': 'Ten tasks with lowest sum of tokenized BARC test prompt lengths across all test inputs; ties by task ID',
        'challenge_sha256': barc.digest(CHALLENGES),
        'tokenizer_config_sha256': barc.digest(barc.MODEL / 'tokenizer_config.json'),
        'transformers_version': importlib.metadata.version('transformers'),
        'test_outputs_read': False, 'count': 10,
        'selected': ranking[:10], 'all_task_lengths': ranking,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    barc.save(output, receipt)
    print(json.dumps({'selected': receipt['selected'], 'output': str(output)}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    select(parser.parse_args().output)
