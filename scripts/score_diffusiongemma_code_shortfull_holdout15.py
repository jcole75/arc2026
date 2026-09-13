#!/usr/bin/env python3
"""Host-only sandboxed training verification and official-query scoring."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import eval_opencode_precommit_reconcile_arc2 as protocol  # noqa: E402
from src.modules import opencode_arc_runner as harness  # noqa: E402


CODE_BLOCK = re.compile(r'```(?:python)?\s*\n(.*?)```', re.IGNORECASE | re.DOTALL)


def source_from_raw(raw: str) -> str | None:
    options = [raw, *CODE_BLOCK.findall(raw)]
    for option in options:
        try:
            tree = ast.parse(option)
        except SyntaxError:
            continue
        if any(isinstance(node, ast.FunctionDef) and node.name == 'transform'
               and any(isinstance(child, ast.Return) for child in ast.walk(node))
               for node in tree.body):
            return option.rstrip() + '\n'
    return None


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generated-root', required=True, type=Path)
    parser.add_argument('--challenges', required=True, type=Path)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--solutions', default=ROOT / 'data/arc-agi-2_evaluation_solutions.json', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--scratch-root', required=True, type=Path)
    parser.add_argument('--bwrap-bin', default=str(ROOT / 'scripts/bwrap_arc_python_deps.py'))
    args = parser.parse_args()
    assert (args.generated_root / 'COMPLETED').is_file(), 'generation must finish before host scoring'
    records_path = args.generated_root / 'records.json'
    records = json.loads(records_path.read_text())
    challenges = json.loads(args.challenges.read_text())
    plan = json.loads(args.plan.read_text())
    assert sha(args.challenges) == plan['challenge_sha256']
    assert set(challenges) == set(plan['panel_ids'])
    assert len(challenges) == 15 and len(records) == sum(len(t['test']) for t in challenges.values())
    assert len(records) == plan['query_count'] and len(challenges) == plan['task_count']
    assert all(all(set(q) == {'input'} for q in task['test']) for task in challenges.values())
    keys = [(row['task_id'], row['test_index']) for row in records]
    assert len(set(keys)) == len(keys)
    assert set(keys) == {(tid, i) for tid, task in challenges.items()
                         for i in range(len(task['test']))}
    # The model cannot receive any of these labels: generation is already frozen.
    solutions = json.loads(args.solutions.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.scratch_root.mkdir(parents=True, exist_ok=True)
    probe = protocol._run_solver_command(
        args.scratch_root,
        ['/usr/bin/python3', '-c', 'import numpy, scipy; print("ARC_DEPS_OK")'],
        bwrap_bin=args.bwrap_bin, sandbox=True,
        sandbox_network_mode='isolated', timeout_s=20,
    )
    if probe.returncode != 0 or 'ARC_DEPS_OK' not in probe.stdout:
        raise RuntimeError('sandbox Python lacks the approved NumPy/SciPy runtime: '
                           + (probe.stdout + probe.stderr)[-800:])
    outcomes = []
    curve = []
    last_elapsed = 0.0
    for index, row in enumerate(records):
        tid, test_index = row['task_id'], row['test_index']
        code = source_from_raw(row.get('raw_code') or '')
        item = {'task_id': tid, 'test_index': test_index, 'parseable_code': bool(code),
                'training_ok': False, 'top1_hit': False, 'top2_hit': False,
                'error': row.get('error'), 'source_sha256': hashlib.sha256(
                    code.encode()).hexdigest() if code else None}
        if code:
            scratch = args.scratch_root / f'{index:02d}-{tid}-{test_index}'
            assert not scratch.exists(), 'score scratch must be fresh'
            try:
                harness.seed_task_code_workspace(
                    challenges[tid], scratch, base_url='http://127.0.0.1:1',
                    model_id='host-only', include_test_inputs=True,
                )
                (scratch / 'solver.py').write_text(code)
                result = protocol.execute_task_solver(
                    scratch, bwrap_bin=args.bwrap_bin, sandbox=True,
                    sandbox_network_mode='isolated',
                )
                item['training_ok'] = bool(result.get('training_ok'))
                item['error'] = result.get('error')
                candidates = result.get('candidates')
                if item['training_ok'] and candidates:
                    prediction = candidates[test_index]
                    item['top1_hit'] = prediction == solutions[tid][test_index]
                    item['top2_hit'] = item['top1_hit']
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
        outcomes.append(item)
        elapsed = float(row['elapsed_seconds_since_start'])
        if elapsed < last_elapsed:
            raise ValueError('generation timeline is not monotone')
        last_elapsed = elapsed
        curve.append({'elapsed_seconds_since_generator_start': elapsed,
                      'generated_queries': len(outcomes),
                      'top1_query_hits': sum(x['top1_hit'] for x in outcomes),
                      'top2_query_hits': sum(x['top2_hit'] for x in outcomes),
                      'query_denominator': len(records)})
    terminal_elapsed = float((args.generated_root / 'COMPLETED').read_text()) - float(
        (args.generated_root / 'STARTED').read_text())
    if terminal_elapsed + 1e-3 < last_elapsed:
        raise ValueError('terminal clock precedes last prediction')
    curve.append({'elapsed_seconds_since_generator_start': terminal_elapsed,
                  'generated_queries': len(records),
                  'top1_query_hits': sum(x['top1_hit'] for x in outcomes),
                  'top2_query_hits': sum(x['top2_hit'] for x in outcomes),
                  'query_denominator': len(records), 'terminal': True})
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps({
        'schema': 'diffusiongemma-code-shortfull-host-score-v1',
        'run_id': plan['run_id'],
        'task_count': 15, 'query_count': len(records),
        'generation_records_sha256': sha(records_path),
        'challenge_sha256': sha(args.challenges),
        'solutions_sha256_host_only': sha(args.solutions),
        'sandbox_bwrap_bin': args.bwrap_bin,
        'sandbox_numpy_scipy_verified': True,
        'top1_query_hits': sum(x['top1_hit'] for x in outcomes),
        'top2_query_hits': sum(x['top2_hit'] for x in outcomes),
        'clock_basis': 'generator STARTED to COMPLETED; excludes container launch and host scoring',
        'generation_seconds': terminal_elapsed,
        'curve': curve, 'outcomes': outcomes,
    }, indent=2) + '\n')
    print(json.dumps({'top1_query_hits': sum(x['top1_hit'] for x in outcomes),
                      'top2_query_hits': sum(x['top2_hit'] for x in outcomes),
                      'query_count': len(records),
                      'training_ok': sum(x['training_ok'] for x in outcomes),
                      'parseable_code': sum(x['parseable_code'] for x in outcomes)}))


if __name__ == '__main__':
    main()
