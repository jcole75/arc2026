#!/usr/bin/env python3
"""Re-execute saved BARC programs with prompt-color aliases; never regenerate code."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import time

import eval_barc_arc15_hard10 as barc
import eval_barc_airv8_arc15_hard10 as airv
import rerank_barc_partial as partial

BASELINE_OUTPUT = barc.RUN / 'color_alias_partial'
AIRV_OUTPUT = airv.RUN / 'color_alias_partial'
ALIASES = {'PURPLE': 'TEAL', 'BROWN': 'MAROON'}
WORKER = partial.WORKER.replace(
    'from common import *\npayload',
    'from common import *\nColor.PURPLE = Color.TEAL\nColor.BROWN = Color.MAROON\npayload',
)
assert WORKER != partial.WORKER


def protocol(source, kind):
    return {
        'kind': kind, 'source': str(source), 'source_protocol_sha256': barc.digest(source / 'protocol.json'),
        'script_sha256': barc.digest(__file__), 'common_library_sha256': barc.digest(barc.SOURCE / 'seeds/common.py'),
        'aliases': ALIASES, 'samples': 'Saved programs only; no model invocation or code edits',
        'selection': 'Same partial-verification rank and top-two grouping as source experiment',
        'test_labels': 'Only score mode opens them, after both compatibility selections are complete',
    }


def preflight(output, source, kind):
    assert (source / 'generation_complete.json').exists()
    output.mkdir(parents=True, exist_ok=True)
    receipt = protocol(source, kind)
    target = output / 'protocol.json'
    if target.exists():
        assert json.loads(target.read_text()) == receipt, 'Resume protocol changed'
    barc.save(target, receipt)
    barc.WORKER = WORKER
    return json.loads(barc.CHALLENGES.read_text())


def baseline():
    data = preflight(BASELINE_OUTPUT, barc.RUN, 'baseline_temperature64')
    for tid in barc.TASKS:
        for qi in range(len(data[tid]['test'])):
            target = BASELINE_OUTPUT / f'{tid}_{qi}.json'
            if target.exists():
                continue
            original = json.loads((barc.RUN / f'{tid}_{qi}.json').read_text())
            start = time.time()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                executions = list(pool.map(lambda row: barc.execute(row['code'], data[tid], qi, BASELINE_OUTPUT), original['samples']))
            barc.save(target, {'task_id': tid, 'test_index': qi, 'executions': executions,
                               'top2': partial.select(executions), 'seconds': time.time() - start})
            print('BASELINE', tid, 'eligible', sum(e.get('prediction') is not None for e in executions), flush=True)
    barc.save(BASELINE_OUTPUT / 'selection_complete.json', {'finished_at': time.time()})


def airv_views():
    data = preflight(AIRV_OUTPUT, airv.RUN, 'airv8_greedy')
    for tid in barc.TASKS:
        for qi in range(len(data[tid]['test'])):
            target = AIRV_OUTPUT / f'{tid}_{qi}.json'
            if target.exists():
                continue
            rows = []
            start = time.time()
            for view in airv.VIEWS:
                original = json.loads((airv.RUN / f'{tid}_{qi}_{view}.json').read_text())
                transformed = airv.transform_task(data[tid], view)
                execution = barc.execute(original['code'], transformed, qi, AIRV_OUTPUT)
                rows.append({'view': view, 'execution': execution,
                             'canonical_prediction': airv.inverse_prediction(execution.get('prediction'), view)})
            barc.save(target, {'task_id': tid, 'test_index': qi, 'views': rows,
                               'top2': airv.rank_views(rows), 'seconds': time.time() - start})
            print('AIRV', tid, 'eligible', sum(r['canonical_prediction'] is not None for r in rows), flush=True)
    barc.save(AIRV_OUTPUT / 'selection_complete.json', {'finished_at': time.time()})


def metric(grid, answer):
    height = len(answer)
    width = len(answer[0])
    area = height * width
    if grid is None or len(grid) != height or any(len(row) != width for row in grid):
        return {'shape': False, 'matches': 0, 'pixels': area, 'accuracy': 0.0, 'exact': False}
    matches = sum(grid[y][x] == answer[y][x] for y in range(height) for x in range(width))
    return {'shape': True, 'matches': matches, 'pixels': area,
            'accuracy': matches / area, 'exact': matches == area}


def score():
    assert (BASELINE_OUTPUT / 'selection_complete.json').exists()
    assert (AIRV_OUTPUT / 'selection_complete.json').exists()
    gold = json.loads(barc.SOLUTIONS.read_text())
    rows = []
    for tid in barc.TASKS:
        answer = gold[tid][0]
        base = json.loads((BASELINE_OUTPUT / f'{tid}_0.json').read_text())
        air = json.loads((AIRV_OUTPUT / f'{tid}_0.json').read_text())
        identity = next(r['canonical_prediction'] for r in air['views'] if r['view'] == 'identity')
        record = {'task_id': tid, 'baseline_top1': metric(base['top2'][0]['grid'] if base['top2'] else None, answer),
                  'baseline_top2_any': any(item['grid'] == answer for item in base['top2']),
                  'greedy_identity': metric(identity, answer),
                  'airv_top1': metric(air['top2'][0]['grid'] if air['top2'] else None, answer),
                  'airv_top2_any': any(item['grid'] == answer for item in air['top2']),
                  'airv_selected_ranks': [item['training_rank'] for item in air['top2']]}
        rows.append(record)
    summary = {}
    for key in ('baseline_top1', 'greedy_identity', 'airv_top1'):
        values = [r[key] for r in rows]
        summary[key] = {'exact_tasks': sum(v['exact'] for v in values),
                        'correct_shapes': sum(v['shape'] for v in values),
                        'matching_pixels': sum(v['matches'] for v in values),
                        'total_pixels': sum(v['pixels'] for v in values),
                        'pooled_pixel_accuracy': sum(v['matches'] for v in values) / sum(v['pixels'] for v in values),
                        'mean_task_pixel_accuracy': sum(v['accuracy'] for v in values) / len(values)}
    summary['baseline_top2_tasks'] = sum(r['baseline_top2_any'] for r in rows)
    summary['airv_top2_tasks'] = sum(r['airv_top2_any'] for r in rows)
    summary['solutions_sha256'] = barc.digest(barc.SOLUTIONS)
    summary['records'] = rows
    barc.save(AIRV_OUTPUT / 'comparison_score.json', summary)
    print(json.dumps({key: value for key, value in summary.items() if key != 'records'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('baseline', 'airv', 'score'))
    mode = parser.parse_args().mode
    {'baseline': baseline, 'airv': airv_views, 'score': score}[mode]()
