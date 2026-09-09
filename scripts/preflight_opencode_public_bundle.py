#!/usr/bin/env python3
"""Check a public RLM bundle against its frozen parser and the host observer.

This performs no inference, scoring, SSH, queue writes or GPU actions. Run it
before transfer/dispatch. The child interpreter is isolated from the checkout
so missing frozen dependencies cannot be supplied accidentally by local code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from observe_opencode_eval15_pair import arm_names
from run_rlm_vision_pair import validate_public_inputs


def verify_manifest(bundle):
    files = {}
    for line in (bundle / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip('*')
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or name in files:
            raise ValueError(f'Invalid or duplicate manifest path: {name}')
        source = (bundle / path).resolve()
        if not source.is_relative_to(bundle):
            raise ValueError(f'Manifest symlink escapes bundle: {name}')
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Manifest mismatch: {name}')
        files[name] = digest
    required = {'PLAN.json', 'challenges.json', 'empty_baseline.json',
                'scripts/run_rlm_vision_pair.py', 'scripts/run_nvarc_opencode_fallback.py'}
    if not required <= files.keys():
        raise ValueError(f'Manifest omits required files: {sorted(required - files.keys())}')
    return files


CHILD = r'''
import json, sys
from pathlib import Path
bundle = Path(sys.argv[1]).resolve()
remote_bundle = Path(sys.argv[2])
sys.path[:0] = [str(bundle / 'scripts'), str(bundle)]
import run_rlm_vision_pair as runner
import run_nvarc_opencode_fallback as generator
plan = json.loads((bundle / 'PLAN.json').read_text())
rows = []
for arm in plan['arms']:
    output = Path(plan['remote_output']) / arm['name']
    command = runner.generation_command(plan, arm, output, remote_bundle)
    sys.argv = command[2:]
    args = generator.parse_args()
    for key, expected in [('model_id', plan['model_id']),
                          ('concurrency', plan['concurrency']),
                          ('context_size', plan['root_context_size']),
                          ('output_limit', plan['root_output_limit'])]:
        if getattr(args, key) != expected:
            raise ValueError(f'Frozen parser disagrees with plan: {key}')
    for key, expected in [('challenges', remote_bundle / 'challenges.json'),
                          ('nvarc_submission', remote_bundle / 'empty_baseline.json'),
                          ('output', output / 'pilot/submission.json'),
                          ('records_output', output / 'pilot/records.json')]:
        if Path(getattr(args, key)) != expected:
            raise ValueError(f'Frozen parser disagrees with observer layout: {key}')
    if not args.prompt_only_test_inputs:
        raise ValueError('Query inputs must remain prompt-only')
    rows.append({'name': arm['name'], 'command': command,
                 'model_id': args.model_id, 'concurrency': args.concurrency,
                 'context_size': args.context_size, 'output_limit': args.output_limit,
                 'no_task_timeout': args.no_task_timeout,
                 'compaction_policy': getattr(args, 'rlm_compaction_policy', None),
                 'compaction_policy_cli_supported': hasattr(args, 'rlm_compaction_policy')})
sources = {}
for name, module in list(sys.modules.items()):
    if (name.startswith('src.') or name in ('run_rlm_vision_pair',
            'run_nvarc_opencode_fallback', 'eval_opencode_precommit_reconcile_arc2',
            'opencode_matched_eval_policy', 'arc_eval_parse')):
        source = getattr(module, '__file__', None)
        if source:
            path = Path(source).resolve()
            if not path.is_relative_to(bundle):
                raise ValueError(f'Runtime module escaped frozen bundle: {name}')
            sources[name] = str(path.relative_to(bundle))
print(json.dumps({'arms': rows, 'runtime_module_paths': sources}))
'''


def preflight(bundle, remote_bundle, control=None):
    bundle = bundle.resolve()
    files = verify_manifest(bundle)
    plan = json.loads((bundle / 'PLAN.json').read_text())
    if not (plan.get('public_eval_comparison') is True or plan.get('public_eval_single_arm') is True):
        raise ValueError('Expected an explicitly declared public evaluation')
    names = arm_names(plan)
    validate_public_inputs(plan, bundle)
    if control is not None:
        for name in ('PLAN.json', 'challenges.json'):
            if (control / name).read_bytes() != (bundle / name).read_bytes():
                raise ValueError(f'Host observer control differs from frozen bundle: {name}')
    result = subprocess.run([sys.executable, '-I', '-c', CHILD, str(bundle), str(remote_bundle)],
                            capture_output=True, text=True, check=True, timeout=60)
    parsed = json.loads(result.stdout)
    if any(path not in files for path in parsed['runtime_module_paths'].values()):
        raise ValueError('Imported runtime module is absent from frozen manifest')
    if tuple(a['name'] for a in parsed['arms']) != names:
        raise ValueError('Frozen generator and host observer disagree on arms')
    return {'status': 'passed', 'run_id': plan['run_id'], 'bundle': str(bundle),
            'remote_bundle': str(remote_bundle), 'manifest_files': len(files),
            'manifest_sha256': hashlib.sha256((bundle / 'SHA256SUMS').read_bytes()).hexdigest(),
            'plan_sha256': files['PLAN.json'], 'panel_input_validation': 'passed',
            'observer_arm_schema': list(names), 'host_control_validated': control is not None,
            'inference_executed': False,
            'query_solutions_read': False, **parsed}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--remote-bundle', required=True, type=Path)
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--control', type=Path, help='Also check the host observer PLAN and challenge copies')
    options = parser.parse_args()
    result = preflight(options.bundle, options.remote_bundle, options.control)
    if options.receipt:
        with options.receipt.open('x') as handle:
            json.dump(result, handle, indent=2)
            handle.write('\n')
    print(json.dumps({'status': result['status'], 'run_id': result['run_id'],
                      'observer_arm_schema': result['observer_arm_schema']}))
