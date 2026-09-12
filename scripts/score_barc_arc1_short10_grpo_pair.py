#!/usr/bin/env python3
"""Open ARC-1 short10 test labels only after base, GRPO, and adapted runs complete."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import eval_barc_arc15_hard10 as barc
import eval_barc_arc1_short10_airv64 as short10
import train_barc_arc1_short10_loo_grpo as grpo

BASE = short10.RUN
ADAPTED = barc.BASE / 'arc2026-runs/barc/arc1_eval_short10_airv64_grpo_20260912'
OUTPUT = grpo.RUN / 'test_comparison_score.json'


def main(args):
    assert (args.base / 'generation_complete.json').exists(), 'Base selections incomplete'
    assert (args.adapted / 'generation_complete.json').exists(), 'Adapted selections incomplete'
    assert (args.training / 'TRAINING_COMPLETE.json').exists(), 'GRPO training incomplete'
    base_protocol = json.loads((args.base / 'protocol.json').read_text())
    adapted_protocol = json.loads((args.adapted / 'protocol.json').read_text())
    training = json.loads((args.training / 'TRAINING_COMPLETE.json').read_text())
    assert base_protocol['task_ids'] == adapted_protocol['task_ids'] == short10.task_ids(args.panel)
    assert base_protocol['panel_sha256'] == adapted_protocol['panel_sha256'] == barc.digest(args.panel)
    for key in ('challenge_sha256', 'model_revision', 'model_path', 'views', 'color_shifts',
                'candidates_per_query', 'temperature', 'max_new_tokens', 'color_alias_worker_sha256',
                'selection'):
        assert base_protocol[key] == adapted_protocol[key], key
    assert base_protocol['adapter'] is None
    assert adapted_protocol['adapter']['weights_sha256'] == training['adapter_weights_sha256']
    assert training['protocol_sha256'] == barc.digest(args.training / 'protocol.json')
    short10.score(SimpleNamespace(run_root=args.base, panel=args.panel))
    short10.score(SimpleNamespace(run_root=args.adapted, panel=args.panel))
    base = json.loads((args.base / 'score.json').read_text())
    adapted = json.loads((args.adapted / 'score.json').read_text())
    summary = {
        'panel_sha256': barc.digest(args.panel),
        'solutions_sha256': base['solutions_sha256'],
        'base_score_sha256': barc.digest(args.base / 'score.json'),
        'adapted_score_sha256': barc.digest(args.adapted / 'score.json'),
        'training_complete_sha256': barc.digest(args.training / 'TRAINING_COMPLETE.json'),
        'base': {key: value for key, value in base.items() if key != 'records'},
        'adapted': {key: value for key, value in adapted.items() if key != 'records'},
        'per_task': [
            {'task_id': b['task_id'], 'base_top1_exact': b['top1']['exact'],
             'adapted_top1_exact': a['top1']['exact'],
             'base_top2_exact': b['top2_any'], 'adapted_top2_exact': a['top2_any'],
             'base_pixels': b['top1']['matches'], 'adapted_pixels': a['top1']['matches'],
             'pixels': b['top1']['pixels']}
            for b, a in zip(base['records'], adapted['records'])
        ],
    }
    assert all(row['task_id'] == base['records'][i]['task_id'] == adapted['records'][i]['task_id']
               for i, row in enumerate(summary['per_task']))
    barc.save(args.output, summary)
    print(json.dumps({key: value for key, value in summary.items() if key != 'per_task'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, default=short10.PANEL)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--adapted', type=Path, default=ADAPTED)
    parser.add_argument('--training', type=Path, default=grpo.RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    main(parser.parse_args())
