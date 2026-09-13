#!/usr/bin/env python3
"""Host-only visible-pair verification, then top-2 scoring of frozen code pools."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import eval_opencode_precommit_reconcile_arc2 as protocol  # noqa: E402
from scripts.score_diffusiongemma_code_shortfull_holdout15 import source_from_raw  # noqa: E402
from src.modules import opencode_arc_runner as harness  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_verified(outcomes: list[dict], panel_ids: list[str]) -> dict[str, list[dict]]:
    """Use visible training success and sample order; never use solution labels."""
    selected = {tid: [] for tid in panel_ids}
    seen = {tid: set() for tid in panel_ids}
    for row in outcomes:
        tid = row['task_id']
        predictions = row.get('predictions')
        if not row['training_ok'] or not isinstance(predictions, list):
            continue
        key = json.dumps(predictions, separators=(',', ':'))
        if key in seen[tid]:
            continue
        seen[tid].add(key)
        if len(selected[tid]) < 2:
            selected[tid].append({
                'sample_index': row['sample_index'],
                'source_sha256': row['source_sha256'],
                'elapsed_seconds_since_generator_start': row['elapsed_seconds_since_start'],
                'predictions': predictions,
            })
    return selected


def score_choices(choices_by_task: dict[str, list[dict]], solutions: dict,
                  panel_ids: list[str]) -> tuple[int, int]:
    top1 = top2 = 0
    for tid in panel_ids:
        choices = choices_by_task[tid]
        if any(len(entry['predictions']) != len(solutions[tid]) for entry in choices):
            raise ValueError(f'incomplete test predictions for {tid}')
        for test_index, label in enumerate(solutions[tid]):
            hits = [entry['predictions'][test_index] == label for entry in choices]
            top1 += bool(hits and hits[0])
            top2 += any(hits)
    return top1, top2


def verify_one(row: dict, challenges: dict, scratch_root: Path, bwrap_bin: str) -> dict:
    code = source_from_raw(row.get('raw_code') or '')
    result = {
        'task_id': row['task_id'], 'sample_index': row['sample_index'],
        'elapsed_seconds_since_start': row['elapsed_seconds_since_start'],
        'parseable_code': bool(code), 'source_sha256': sha_bytes(code.encode()) if code else None,
        'training_ok': False, 'predictions': None, 'error': None,
    }
    if code is None:
        result['error'] = 'unparseable_transform'
        return result
    transform = next(node for node in ast.parse(code).body
                     if isinstance(node, ast.FunctionDef) and node.name == 'transform')
    if not any(isinstance(node, ast.Return) for node in ast.walk(transform)):
        result['error'] = 'missing_return_statement'
        return result
    scratch = scratch_root / f'{row["task_id"]}-{row["sample_index"]:04d}'
    assert not scratch.exists(), 'verification scratch must be fresh'
    try:
        harness.seed_task_code_workspace(
            challenges[row['task_id']], scratch, base_url='http://127.0.0.1:1',
            model_id='host-only', include_test_inputs=True,
        )
        (scratch / 'solver.py').write_text(code)
        try:
            checked = protocol.execute_task_solver(
                scratch, bwrap_bin=bwrap_bin, sandbox=True,
                sandbox_network_mode='isolated',
                timeout_s=20,
            )
        except subprocess.TimeoutExpired as exc:
            # An individual generated program can loop forever. The sandbox
            # timeout invalidates that candidate, not the entire frozen run.
            result['error'] = 'candidate_execution_timeout'
            result['verification_timeout_seconds'] = float(exc.timeout)
            return result
        error = checked.get('error') or ''
        if error.startswith('bwrap:'):
            raise RuntimeError(f'host sandbox infrastructure failed: {error[:400]}')
        result['training_ok'] = bool(checked.get('training_ok'))
        predictions = checked.get('candidates')
        if (result['training_ok'] and isinstance(predictions, list)
                and len(predictions) == len(challenges[row['task_id']]['test'])
                and all(protocol.valid_grid(grid) for grid in predictions)):
            result['predictions'] = predictions
        result['error'] = checked.get('error')
        if result['training_ok'] and result['predictions'] is None and not result['error']:
            result['error'] = 'invalid_or_incomplete_test_predictions'
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return result


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--generated-root', required=True, type=Path)
    parser.add_argument('--challenges', required=True, type=Path)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--solutions', default=ROOT / 'data/arc-agi-2_evaluation_solutions.json', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--scratch-root', required=True, type=Path)
    parser.add_argument('--bwrap-bin', default=str(ROOT / 'scripts/bwrap_arc_python_deps.py'))
    args = parser.parse_args()
    assert (args.generated_root / 'COMPLETED').is_file(), 'generation must finish before scoring'
    plan = json.loads(args.plan.read_text())
    challenges = json.loads(args.challenges.read_text())
    assert plan['schema'] in {
        'diffusiongemma-code-multisample-holdout15-v1',
        'diffusiongemma-code-multisample-panel-v1',
    }
    assert sha(args.challenges) == plan['challenge_sha256']
    assert len(plan['panel_ids']) == 15 and set(challenges) == set(plan['panel_ids'])
    assert all(all(set(q) == {'input'} for q in task['test']) for task in challenges.values())
    records_path = args.generated_root / 'records.jsonl'
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    assert len(records) == 15 * plan['samples_per_task']
    expected = {(tid, i) for tid in plan['panel_ids'] for i in range(plan['samples_per_task'])}
    assert {(r['task_id'], r['sample_index']) for r in records} == expected
    assert len({(r['task_id'], r['sample_index']) for r in records}) == len(records)
    assert [r['task_id'] for r in records] == [tid for tid in plan['panel_ids']
                                                 for _ in range(plan['samples_per_task'])]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.scratch_root.mkdir(parents=True, exist_ok=True)
    probe = protocol._run_solver_command(
        args.scratch_root, ['/usr/bin/python3', '-c', 'import numpy, scipy; print("ARC_DEPS_OK")'],
        bwrap_bin=args.bwrap_bin, sandbox=True, sandbox_network_mode='isolated', timeout_s=20,
    )
    if probe.returncode != 0 or 'ARC_DEPS_OK' not in probe.stdout:
        raise RuntimeError('sandbox Python lacks NumPy/SciPy: ' + (probe.stdout + probe.stderr)[-800:])

    verified_path = args.output.with_name('VERIFICATION.jsonl')
    prior = [json.loads(line) for line in verified_path.read_text().splitlines()] if verified_path.exists() else []
    assert len(prior) <= len(records)
    assert all((x['task_id'], x['sample_index']) == (y['task_id'], y['sample_index'])
               for x, y in zip(prior, records))
    assert all(old['source_sha256'] == (
        sha_bytes(code.encode()) if (code := source_from_raw(row.get('raw_code') or '')) else None
    ) for old, row in zip(prior, records))
    cache = {}
    for old in prior:
        if old.get('source_sha256'):
            cache[(old['task_id'], old['source_sha256'])] = old
    with verified_path.open('a') as stream:
        for index, row in enumerate(records[len(prior):], len(prior)):
            code = source_from_raw(row.get('raw_code') or '')
            key = (row['task_id'], sha_bytes(code.encode())) if code else None
            if key and key in cache:
                outcome = dict(cache[key])
                outcome['sample_index'] = row['sample_index']
                outcome['elapsed_seconds_since_start'] = row['elapsed_seconds_since_start']
                outcome['duplicate_source'] = True
            else:
                outcome = verify_one(row, challenges, args.scratch_root, args.bwrap_bin)
                if key:
                    cache[key] = outcome
            stream.write(json.dumps(outcome, separators=(',', ':')) + '\n')
            stream.flush()
            prior.append(outcome)
            if (index + 1) % 64 == 0:
                print(json.dumps({'verified_samples': index + 1, 'total': len(records),
                                  'training_ok': sum(x['training_ok'] for x in prior)}), flush=True)

    selected = select_verified(prior, plan['panel_ids'])
    skipped_by_task = {tid: {int(row['skipped_demo_pairs']) for row in records
                             if row['task_id'] == tid} for tid in plan['panel_ids']}
    assert all(len(values) == 1 for values in skipped_by_task.values())
    # The only use of host-side query labels is this final scoring step.
    solutions = json.loads(args.solutions.read_text())
    top1 = top2 = 0
    query_count = sum(len(challenges[tid]['test']) for tid in plan['panel_ids'])
    per_task = []
    for tid in plan['panel_ids']:
        choices = selected[tid]
        hits1 = hits2 = 0
        for test_index, label in enumerate(solutions[tid]):
            correct = [entry['predictions'][test_index] == label for entry in choices]
            hits1 += bool(correct and correct[0])
            hits2 += any(correct)
        top1 += hits1
        top2 += hits2
        per_task.append({'task_id': tid,
                         'skipped_demo_pairs': next(iter(skipped_by_task[tid])),
                         'verified_distinct_candidates': len(choices),
                         'top1_query_hits': hits1, 'top2_query_hits': hits2,
                         'query_count': len(challenges[tid]['test']), 'selected': choices})
    assert (top1, top2) == score_choices(selected, solutions, plan['panel_ids'])
    complete_context = [row for row in per_task if row['skipped_demo_pairs'] == 0]
    truncated_context = [row for row in per_task if row['skipped_demo_pairs'] > 0]
    strata = {
        'all_demos_present': {
            'task_count': len(complete_context),
            'query_count': sum(row['query_count'] for row in complete_context),
            'top1_query_hits': sum(row['top1_query_hits'] for row in complete_context),
            'top2_query_hits': sum(row['top2_query_hits'] for row in complete_context),
        },
        'demos_skipped': {
            'task_count': len(truncated_context),
            'query_count': sum(row['query_count'] for row in truncated_context),
            'top1_query_hits': sum(row['top1_query_hits'] for row in truncated_context),
            'top2_query_hits': sum(row['top2_query_hits'] for row in truncated_context),
        },
    }
    timeline_selected = {tid: [] for tid in plan['panel_ids']}
    timeline_seen = {tid: set() for tid in plan['panel_ids']}
    curve = [{'elapsed_seconds_since_generator_start': 0.0,
              'generated_samples': 0, 'top1_query_hits': 0,
              'top2_query_hits': 0, 'query_denominator': query_count}]
    for index, row in enumerate(prior):
        tid = row['task_id']
        predictions = row.get('predictions')
        if not row['training_ok'] or not isinstance(predictions, list):
            continue
        key = json.dumps(predictions, separators=(',', ':'))
        if key in timeline_seen[tid]:
            continue
        timeline_seen[tid].add(key)
        if len(timeline_selected[tid]) >= 2:
            continue
        timeline_selected[tid].append({'predictions': predictions})
        at_top1, at_top2 = score_choices(timeline_selected, solutions, plan['panel_ids'])
        curve.append({'elapsed_seconds_since_generator_start': row['elapsed_seconds_since_start'],
                      'generated_samples': index + 1, 'top1_query_hits': at_top1,
                      'top2_query_hits': at_top2, 'query_denominator': query_count})
    assert (top1, top2) == score_choices(timeline_selected, solutions, plan['panel_ids'])
    assert not args.output.exists()
    generation_seconds = float((args.generated_root / 'COMPLETED').read_text()) \
        - float((args.generated_root / 'STARTED').read_text())
    curve.append({'elapsed_seconds_since_generator_start': generation_seconds,
                  'generated_samples': len(records), 'top1_query_hits': top1,
                  'top2_query_hits': top2, 'query_denominator': query_count,
                  'terminal': True})
    args.output.write_text(json.dumps({
        'schema': 'diffusiongemma-code-multisample-host-score-v1',
        'run_id': plan['run_id'], 'task_count': 15, 'query_count': query_count,
        'samples_per_task': plan['samples_per_task'], 'sample_count': len(records),
        'generator_records_sha256': sha(records_path),
        'challenge_sha256': sha(args.challenges),
        'solutions_sha256_host_only': sha(args.solutions),
        'verification_records_sha256': sha(verified_path),
        'sandbox_numpy_scipy_verified': True,
        'parseable_samples': sum(x['parseable_code'] for x in prior),
        'training_verified_samples': sum(x['training_ok'] for x in prior),
        'top1_query_hits': top1, 'top2_query_hits': top2,
        'selection': plan['selection'],
        'clock_basis': 'generator STARTED to COMPLETED; offline verification and container startup excluded',
        'generation_seconds': generation_seconds,
        'curve': curve, 'per_task': per_task, 'prompt_fit_strata': strata,
    }, indent=2) + '\n')
    print(json.dumps({'top1_query_hits': top1, 'top2_query_hits': top2,
                      'query_count': query_count,
                      'training_verified_samples': sum(x['training_ok'] for x in prior)}))


if __name__ == '__main__':
    main()
