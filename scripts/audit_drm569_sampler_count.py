"""Reproduce completed cohort batch count from support-index arrays only."""
import ast
import json
from pathlib import Path

import numpy as np

ROOT = Path('/media/jcole75/8T/arc2026-runs/drm569_local_reproduction_20260904')


def main():
    tree = ast.parse((ROOT / 'runtime/puzzle_dataset.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_sample_batch')
    scope = {'np': np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<archived-sampler>', 'exec'), scope)
    data = ROOT / 'output/cohorts/cohort_0000/data/ttt/train'
    groups = np.load(data / 'all__group_indices.npy')
    spans = np.load(data / 'all__puzzle_indices.npy')
    rng = np.random.Generator(np.random.Philox(seed=1))
    order = np.concatenate([rng.permutation(groups.size - 1) for _ in range(1750)])
    start = full = 0
    while start < len(order):
        start, rows, _ = scope['_sample_batch'](rng, order, spans, groups, start, 12)
        if len(rows) < 12:
            break
        full += 1
    report_path = next((ROOT / 'output/cohorts/cohort_0000/runs').glob('*/adapt/finetune_report.json'))
    report = json.loads(report_path.read_text())
    actual = report['adaptation']['optimizer_steps']
    assert full == actual == 1356
    print(json.dumps({'cpu_full_batches': full, 'actual_updates': actual,
        'scope': 'Support-index packing only; no grids or query solutions opened',
        'qualification': 'Online augmentation RNG omitted; task support lengths are constant across views, so fixed group order determines packing count'}, indent=2))


if __name__ == '__main__':
    main()
