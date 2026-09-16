#!/usr/bin/env python3
"""Freeze an infrastructure-only repeat of the stripped-system-prompt arm."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_prompt_short_stripped_n30_c16_20260913_v1'
RUN_ID = 'opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1'
PREDECESSOR_ID = 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source = ARCHIVE / f'{SOURCE_ID}_prepared/bundle'
    destination = ARCHIVE / f'{RUN_ID}_prepared'
    if destination.exists():
        raise FileExistsError(destination)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    source_plan = json.loads((source / 'PLAN.json').read_text())
    assert source_plan['run_id'] == SOURCE_ID
    assert source_plan['task_count'] == 30 and source_plan['query_count'] == 43
    assert source_plan['concurrency'] == 16
    assert float(source_plan['external_budget_seconds']) == 3600.0
    assert source_plan['capture_strip_opencode_boilerplate'] is True

    bundle = destination / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    remote = REMOTE_BASE / RUN_ID
    plan = json.loads(json.dumps(source_plan))
    plan.update({
        'run_id': RUN_ID,
        'experiment': RUN_ID,
        'remote_output': str(remote),
        'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-rlm27-prompt-stripped-repeat-20260914',
        'predecessor': str(REMOTE_BASE / PREDECESSOR_ID),
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'dispatch_status': 'prepared_not_dispatched',
        'source_run_id': SOURCE_ID,
        'source_bundle': str(source),
        'purpose': 'Repeat the stripped prompt after the first attempt was cut off by a queue-inclusive systemd lifetime.',
        'comparison_scope': 'Same frozen model, panel, order, prompts, tools, c16, seed and 3600-second external budget; only run identity and predecessor differ.',
        'query_labels_deployed': False,
        'query_outputs_on_remote': False,
    })
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    (bundle / 'SHA256SUMS').unlink()
    files = sorted(p for p in bundle.rglob('*') if p.is_file())
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(p)}  {p.relative_to(bundle)}\n' for p in files
    ))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    import run_rlm_vision_pair as pair
    from run_opencode_fixed_run_budget import validate_bundle

    pair.validate_public_inputs(plan, bundle)
    command = pair.generation_command(plan, plan['arms'][0], remote / 'text', remote / 'bundle')
    assert command[command.index('--concurrency') + 1] == '16'
    validate_bundle(bundle)
    receipt = {
        'run_id': RUN_ID,
        'source_run_id': SOURCE_ID,
        'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'generation_argv': command,
        'query_labels_deployed': False,
    }
    (destination / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RUN_ID, 'prepared', receipt['manifest_sha256'])


if __name__ == '__main__':
    main()
