#!/usr/bin/env python3
"""Freeze an ARC-1 panel disjoint from the direct-grid SFT pilot's source IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--challenges', type=Path, required=True)
    parser.add_argument('--direct-sft-source-ids', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    tasks = json.loads(args.challenges.read_text())
    source_ids = set(json.loads(args.direct_sft_source_ids.read_text()))
    assert len(tasks) == 400 and len(source_ids) == 128
    assert all(all(set(query) == {'input'} for query in task['test'])
               for task in tasks.values())
    eligible = sorted(set(tasks) - source_ids)
    task_ids = random.Random(1846).sample(eligible, 15)
    subset = {task_id: tasks[task_id] for task_id in task_ids}
    challenge_bytes = json.dumps(subset, sort_keys=True, separators=(',', ':')).encode()
    receipt = {
        'schema': 'diffusiongemma-direct-arc1-training-mechanism15-v1',
        'task_ids': task_ids,
        'query_count': sum(len(subset[task_id]['test']) for task_id in task_ids),
        'source': 'ARC-AGI-1 training challenges',
        'seed': 1846,
        'eligible_task_count': len(eligible),
        'excluded_direct_sft_source_ids': len(source_ids & set(tasks)),
        'challenge_sha256': hashlib.sha256(challenge_bytes).hexdigest(),
        'solutions_remote': False,
        'selection': ('uniform sample of 15 task IDs after excluding direct SFT '
                      'source IDs; no answer-size or score filter'),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'challenges.json').write_bytes(challenge_bytes)
    (args.output_dir / 'PANEL.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
