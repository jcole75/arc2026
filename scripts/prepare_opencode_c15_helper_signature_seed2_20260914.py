#!/usr/bin/env python3
"""Freeze a helper-call interface correction paired to the queued seed-2 control.

Preparation is local and does not dispatch or alter an active/frozen bundle.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_RUNS = Path('/lambda/nfs/east-3/arc2026-drm/runs')
CONTROL = 'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1'
TREATMENT = 'opencode_rlm27_ctx65k_n30_c15_helper_signature_seed20260911_20260914_v1'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


PATCHES = (
    (
        'You can call `llm_query(question, context)` from a cell to ask a helper model',
        'You can call `llm_query(question, context="", max_tokens=None)` from a cell to ask a helper model',
    ),
    (
        'list or dictionary; only that context and your question reach the helper. Its\n'
        'response is a dictionary with content, reasoning, error and finish_reason.',
        'list or dictionary; only that context and your question reach the helper.\n'
        'The context may be omitted when the question contains the selected evidence.\n'
        'Set max_tokens to an integer from 1 to 8192 when a shorter helper answer is enough;\n'
        'omitting it uses 8192. Its response has content, reasoning, error and finish_reason.',
    ),
    ('def query_impl(question, context):', 'def query_impl(question, context, requested_max_tokens):'),
    (
        "        context_text = context if isinstance(context, str) else json.dumps(context)",
        "        if requested_max_tokens is None:\n"
        "            output_cap = MAX_TOKENS\n"
        "        elif (isinstance(requested_max_tokens, bool) or not isinstance(requested_max_tokens, int)\n"
        "              or not 0 < requested_max_tokens <= MAX_TOKENS):\n"
        "            raise ValueError(f'max_tokens must be an integer from 1 to {MAX_TOKENS}')\n"
        "        else:\n"
        "            output_cap = requested_max_tokens\n"
        "        if thinking_budget is not None and thinking_budget >= output_cap:\n"
        "            raise ValueError('max_tokens must leave room for a final answer after helper thinking')\n"
        "        context_text = context if isinstance(context, str) else json.dumps(context)",
    ),
    ("'max_tokens': MAX_TOKENS, 'temperature': 0.6,", "'max_tokens': output_cap, 'temperature': 0.6,"),
    ("'error': None, 'max_tokens': MAX_TOKENS,", "'error': None, 'max_tokens': output_cap,"),
    ('def llm_query(question, context):', 'def llm_query(question, context="", max_tokens=None):'),
    ('return query_impl(question, context)', 'return query_impl(question, context, max_tokens)'),
)


def patched_source(source: str) -> str:
    for old, new in PATCHES:
        if source.count(old) != 1:
            raise ValueError(f'frozen helper source changed; patch does not match: {old[:80]!r}')
        source = source.replace(old, new, 1)
    return source


def manifest(bundle: Path) -> None:
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n'
        for path in sorted(bundle.rglob('*'))
        if path.is_file() and path.name != 'SHA256SUMS'
    ))


def main() -> None:
    source = RUNS / f'{CONTROL}_prepared/bundle'
    target = RUNS / f'{TREATMENT}_prepared'
    if target.exists():
        raise FileExistsError(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    base = json.loads((source / 'PLAN.json').read_text())
    if (base['run_id'] != CONTROL or base['seed'] != 20260911 or base['task_order_seed'] != 20260912
            or base.get('job_order') == 'visible-sjf' or base['concurrency'] != 15
            or base['external_budget_seconds'] != 3600 or base.get('query_labels_deployed') is not False):
        raise ValueError('source is not the frozen seed-2 c15 challenge-order control')
    bundle = target / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    helper = bundle / 'scripts/arc_rlm_support.py'
    helper.write_text(patched_source((source / 'scripts/arc_rlm_support.py').read_text()))
    compile(helper.read_text(), str(helper), 'exec')
    remote = REMOTE_RUNS / TREATMENT
    plan = json.loads(json.dumps(base))
    plan.update({
        'run_id': TREATMENT, 'experiment': TREATMENT,
        'remote_output': str(remote), 'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-c15-helper-signature-seed20260911-20260914',
        'predecessor': str(REMOTE_RUNS / CONTROL),
        'source_run_id': CONTROL, 'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'purpose': 'Test a truthful helper signature and optional per-call output cap; no other agent or serving change.',
        'comparison_scope': ('Same model, panel, prompt except helper API README, challenge admission, '
                             'sampling/order seeds, c15 and 3600s clock as queued control. '
                             'Only scripts/arc_rlm_support.py and run identity change.'),
    })
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    manifest(bundle)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    source_files = {str(p.relative_to(source)) for p in source.rglob('*')
                    if p.is_file() and '__pycache__' not in p.parts and p.suffix not in {'.pyc', '.pyo'}}
    target_files = {str(p.relative_to(bundle)) for p in bundle.rglob('*')
                    if p.is_file() and '__pycache__' not in p.parts and p.suffix not in {'.pyc', '.pyo'}}
    if source_files != target_files:
        raise ValueError('bundle file inventory changed')
    for relative in source_files - {'PLAN.json', 'SHA256SUMS', 'scripts/arc_rlm_support.py'}:
        if sha(source / relative) != sha(bundle / relative):
            raise ValueError(f'unintended source change: {relative}')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    from run_opencode_fixed_run_budget import validate_bundle
    import run_rlm_vision_pair as pair
    frozen_plan, _ = validate_bundle(bundle)
    pair.validate_public_inputs(frozen_plan, bundle)
    argv = pair.generation_command(frozen_plan, frozen_plan['arms'][0], remote / 'text', remote / 'bundle')
    original = pair.generation_command(base, base['arms'][0],
                                       Path(base['remote_output']) / 'text', Path(base['remote_bundle']))
    expected = [word.replace(str(REMOTE_RUNS / CONTROL), str(remote)) for word in original]
    if argv != expected:
        raise ValueError('generation command differs beyond run paths')
    receipt = {
        'run_id': TREATMENT, 'status': 'prepared_not_dispatched',
        'control_run_id': CONTROL, 'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'), 'plan_sha256': sha(bundle / 'PLAN.json'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'source_helper_sha256': sha(source / 'scripts/arc_rlm_support.py'),
        'patched_helper_sha256': sha(helper), 'generation_argv': argv,
        'query_labels_deployed': False,
    }
    (target / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(TREATMENT, 'prepared', receipt['manifest_sha256'])


if __name__ == '__main__':
    main()
