#!/usr/bin/env python3
"""Prepare, but do not dispatch, a one-sentence prompt add-back experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess


ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
SOURCE_ID = 'opencode_rlm27_prompt_short_n30_c16_20260913_v1'
RUN_ID = 'opencode_rlm27_prompt_short_batch_n30_c16_20260913_v1'
SOURCE = ARCHIVE / f'{SOURCE_ID}_prepared/bundle'
DESTINATION = ARCHIVE / f'{RUN_ID}_prepared'
REMOTE = Path('/lambda/nfs/east-3/arc2026-drm/runs') / RUN_ID
PROMPT_FILE = Path(__file__).resolve().parents[1] / 'docs/experiments/opencode_prompt_short_plus_batched_reads_candidate_20260913.txt'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / 'PLAN.json').read_text())
    assert source_plan['run_id'] == SOURCE_ID
    assert source_plan['concurrency'] == 16 and source_plan['task_count'] == 30
    assert source_plan['query_count'] == 43 and source_plan['external_budget_seconds'] == 3600
    prompt = PROMPT_FILE.read_text().rstrip('\n')
    assert prompt.startswith(source_plan['system_prompt_override'] + '\n')
    assert prompt.count('\n') == 1
    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)

    bundle = DESTINATION / 'bundle'
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    plan = json.loads(json.dumps(source_plan))
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(REMOTE), 'remote_bundle': str(REMOTE / 'bundle'),
        'container': 'arc-rlm27-prompt-short-batch-20260913',
        'predecessor': str(REMOTE.parent / 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'),
        'predecessor_success_marker': 'TERMINAL',
        'dispatch_status': 'prepared_not_dispatched',
        'source_run_id': SOURCE_ID,
        'source_bundle': str(SOURCE),
        'prompt_ablation': 'short_plus_one_batching_sentence',
        'purpose': 'Test whether batching independent tool reads saves a model round without reducing official output score',
        'comparison_scope': 'Same short c16 bundle, panel, model, tool surface, seed schedule, and clock; one added system-prompt sentence.',
        'system_prompt_override': prompt,
        'system_prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
        'query_labels_deployed': False,
        'query_outputs_on_remote': False,
    })
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    (bundle / 'SHA256SUMS').unlink()
    files = sorted(p for p in bundle.rglob('*') if p.is_file()
                   and '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.pyo'))
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(p)}  {p.relative_to(bundle)}\n' for p in files))
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(bundle)
    (DESTINATION / 'PREPARATION_RECEIPT.json').write_text(json.dumps({
        'run_id': RUN_ID,
        'source_run_id': SOURCE_ID,
        'source_manifest_sha256': sha(SOURCE / 'SHA256SUMS'),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
        'dispatch_status': 'prepared_not_dispatched',
        'query_labels_deployed': False,
    }, indent=2, sort_keys=True) + '\n')
    print(DESTINATION)


if __name__ == '__main__':
    main()
