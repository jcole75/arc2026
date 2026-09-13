#!/usr/bin/env python3
"""Check whether a fixed sample of source code targets fits their visible pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_diffusiongemma_code_pair_overlap import parse_visible_pairs  # noqa: E402
from scripts import eval_opencode_precommit_reconcile_arc2 as protocol  # noqa: E402
from scripts.score_diffusiongemma_code_shortfull_holdout15 import source_from_raw  # noqa: E402
from src.modules import opencode_arc_runner as harness  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--scratch-root', required=True, type=Path)
    parser.add_argument('--sample-count', type=int, default=50)
    parser.add_argument('--accepted-loss-log', type=Path)
    args = parser.parse_args()
    assert not args.output.exists() and not args.scratch_root.exists()
    corpus_bytes = args.corpus.read_bytes()
    rows = [json.loads(line) for line in corpus_bytes.splitlines()]
    accepted = None
    if args.accepted_loss_log:
        accepted = {row['source_uuid'] for row in (
            json.loads(line) for line in args.accepted_loss_log.read_text().splitlines()
        ) if row['epoch'] == 1}
        assert accepted and len(accepted) == 592
    eligible = []
    for index, row in enumerate(rows):
        if accepted is not None and row['source_uuid'] not in accepted:
            continue
        pairs, rejected = parse_visible_pairs(row['messages'][0]['content'])
        if not rejected and len(pairs) >= 2:
            eligible.append((index, row, pairs))
    assert len(eligible) >= args.sample_count
    selected = (eligible if args.sample_count == 0
                else random.Random(20260913).sample(eligible, args.sample_count))
    args.scratch_root.mkdir(parents=True)
    probe = protocol._run_solver_command(
        args.scratch_root, ['/usr/bin/python3', '-c', 'import numpy, scipy; print("ARC_DEPS_OK")'],
        bwrap_bin=str(ROOT / 'scripts/bwrap_arc_python_deps.py'),
        sandbox=True, sandbox_network_mode='isolated', timeout_s=20,
    )
    if probe.returncode != 0 or 'ARC_DEPS_OK' not in probe.stdout:
        raise RuntimeError('sandbox dependencies unavailable')
    outcomes = []
    try:
        for index, row, pairs in selected:
            code = source_from_raw(row['target_code'])
            outcome = {'source_index': index, 'source_uuid': row['source_uuid'],
                       'parsed_visible_pairs': len(pairs), 'parseable_code': bool(code),
                       'training_ok': False, 'error': None,
                       'target_code_sha256': hashlib.sha256(row['target_code'].encode()).hexdigest()}
            if code:
                task = {'train': [{'input': source, 'output': target}
                                  for source, target in pairs],
                        'test': [{'input': pairs[0][0]}]}
                scratch = args.scratch_root / f'{index:04d}'
                try:
                    harness.seed_task_code_workspace(
                        task, scratch, base_url='http://127.0.0.1:1',
                        model_id='host-only', include_test_inputs=True,
                    )
                    (scratch / 'solver.py').write_text(code)
                    try:
                        result = protocol._run_solver_command(
                            scratch, ['/usr/bin/python3', 'tests.py'],
                            bwrap_bin=str(ROOT / 'scripts/bwrap_arc_python_deps.py'),
                            sandbox=True, sandbox_network_mode='isolated', timeout_s=10,
                        )
                        outcome['training_ok'] = result.returncode == 0
                        outcome['error'] = None if result.returncode == 0 else (
                            result.stdout + '\n' + result.stderr).strip()[-2000:]
                    except subprocess.TimeoutExpired:
                        outcome['timed_out'] = True
                        outcome['error'] = 'training_verification_timeout_10s'
                finally:
                    shutil.rmtree(scratch, ignore_errors=True)
            else:
                outcome['error'] = 'unparseable_transform'
            outcomes.append(outcome)
    finally:
        shutil.rmtree(args.scratch_root, ignore_errors=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        'schema': 'diffusiongemma-code-sft-visible-pair-verification-audit-v1',
        'corpus_sha256': hashlib.sha256(corpus_bytes).hexdigest(),
        'corpus_rows': len(rows), 'eligible_rows_with_2plus_parsed_pairs': len(eligible),
        'accepted_loss_sha256': (hashlib.sha256(args.accepted_loss_log.read_bytes()).hexdigest()
                                 if args.accepted_loss_log else None),
        'accepted_uuids_count': len(accepted) if accepted is not None else None,
        'sample_seed': 20260913 if args.sample_count else None,
        'sample_count': len(outcomes),
        'parseable_code': sum(item['parseable_code'] for item in outcomes),
        'training_ok': sum(item['training_ok'] for item in outcomes),
        'verification_timeouts': sum(item.get('timed_out', False) for item in outcomes),
        'limit': ('all trained rows with at least two strictly parsed visible pairs' if args.sample_count == 0 and accepted is not None
                  else 'fixed sample from rows with at least two strictly parsed visible pairs; includes some rows possibly rejected by tokenizer fit in SFT')
                 + '; no evaluation query labels read',
        'outcomes': outcomes,
    }
    args.output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({key: receipt[key] for key in (
        'corpus_rows', 'eligible_rows_with_2plus_parsed_pairs',
        'sample_count', 'parseable_code', 'training_ok')}))


if __name__ == '__main__':
    main()
