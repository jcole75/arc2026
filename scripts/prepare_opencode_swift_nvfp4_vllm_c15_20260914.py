#!/usr/bin/env python3
"""Freeze a matched GH200 c15 OpenCode run with Swift NVFP4 in vLLM."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'
PREDECESSOR_ID = 'opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1'
RUN_ID = 'opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1'
MODEL_DIR = '/lambda/nfs/east-3/arc2026-drm/models/swift_qwen38_27b_nvfp4_20260914'
CONTAINER_MODEL_DIR = '/models/Swift-Qwen3.8-27B-NVFP4'
SOURCE_CONTAINER = 'swift-qwen38-nvfp4-opencode-template-20260914'
MODEL_REVISION = 'c282aa2636bd4f7efbbced64b55271d62b326f9b'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    source = ARCHIVE / f'{SOURCE_ID}_prepared/bundle'
    destination = ARCHIVE / f'{RUN_ID}_prepared'
    if destination.exists():
        raise FileExistsError(destination)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    source_plan = json.loads((source / 'PLAN.json').read_text())
    assert source_plan['run_id'] == SOURCE_ID
    assert source_plan['concurrency'] == 15
    assert source_plan['task_count'] == 30 and source_plan['query_count'] == 43
    assert float(source_plan['external_budget_seconds']) == 3600.0

    bundle = destination / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    remote = REMOTE_BASE / RUN_ID
    plan = json.loads(json.dumps(source_plan))
    command = plan['expected_source_command']
    command[command.index('--model') + 1] = CONTAINER_MODEL_DIR
    plan.update({
        'run_id': RUN_ID,
        'experiment': RUN_ID,
        'remote_output': str(remote),
        'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-swift-nvfp4-opencode-c15-20260914',
        'source_container': SOURCE_CONTAINER,
        'expected_source_mounts': [[MODEL_DIR, CONTAINER_MODEL_DIR, 'bind']],
        'model': 'Swift Qwen3.8-27B NVFP4 in vLLM',
        'model_repo': 'ukisai/Swift-Qwen3.8-27B-NVFP4',
        'model_revision': MODEL_REVISION,
        'model_ready_receipt': MODEL_DIR + '/MODEL_READY.json',
        'predecessor': str(REMOTE_BASE / PREDECESSOR_ID),
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'dispatch_status': 'prepared_not_dispatched',
        'source_run_id': SOURCE_ID,
        'source_bundle': str(source),
        'purpose': 'Measure Swift NVFP4/vLLM score-time on the same OpenCode ARC-2 public30 panel as the current base c15 repeat.',
        'comparison_scope': 'Panel, task order, seed, prompt, OpenCode and RLM policy, vLLM image, c15, 65k root context and 3600s clock match the base c15 repeat. Model weights and their quantization calibration differ.',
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
    generation = pair.generation_command(plan, plan['arms'][0], remote / 'text', remote / 'bundle')
    assert generation[generation.index('--concurrency') + 1] == '15'
    validate_bundle(bundle)
    receipt = {
        'run_id': RUN_ID, 'source_run_id': SOURCE_ID,
        'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'model_repo': plan['model_repo'], 'model_revision': MODEL_REVISION,
        'generation_argv': generation, 'query_labels_deployed': False,
    }
    (destination / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RUN_ID, 'prepared', receipt['manifest_sha256'])


if __name__ == '__main__':
    main()
