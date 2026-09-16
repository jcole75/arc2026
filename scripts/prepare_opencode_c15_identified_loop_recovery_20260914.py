#!/usr/bin/env python3
"""Freeze a matched, undispatched guard-12 recovery-message candidate."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_RUNS = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_repetition_guard_20260914_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_20260914_v1'
SOURCE_MODULE_SHA256 = '215436fdbac3bde567e71031d9392b05897050b2ca1fab87dfd56f5e2a1359d2'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unchanged_remainder(source: str, candidate: str) -> bool:
    """Permit edits only to the recovery prompt and the guard's observe method."""
    def stripped(code: str) -> str:
        tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == 'recovery_prompt':
                node.body = [ast.Pass()]
            if isinstance(node, ast.ClassDef) and node.name == 'RepeatedObservationGuard':
                for method in node.body:
                    if isinstance(method, ast.FunctionDef) and method.name == 'observe':
                        method.body = [ast.Pass()]
        return ast.dump(tree, include_attributes=False)
    return stripped(source) == stripped(candidate)


def main() -> None:
    source = RUNS / f'{SOURCE_ID}_prepared/bundle'
    target = RUNS / f'{RUN_ID}_prepared'
    if target.exists():
        raise FileExistsError(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    base = json.loads((source / 'PLAN.json').read_text())
    if not (base['run_id'] == SOURCE_ID and base['repeated_observation_guard'] is True
            and base['task_count'] == 30 and base['query_count'] == 43
            and base['concurrency'] == 15 and base['seed'] == 20260910
            and base['query_labels_deployed'] is False):
        raise ValueError('source control identity changed')
    old_module = source / 'src/modules/opencode_arc_efficiency.py'
    new_module = ROOT / 'src/modules/opencode_arc_efficiency.py'
    if sha(old_module) != SOURCE_MODULE_SHA256 or not unchanged_remainder(
            old_module.read_text(), new_module.read_text()):
        raise ValueError('local module changes extend beyond the intended treatment')
    bundle = target / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    shutil.copy2(new_module, bundle / 'src/modules/opencode_arc_efficiency.py')
    remote = REMOTE_RUNS / RUN_ID
    plan = json.loads(json.dumps(base))
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(remote), 'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-rlm27-ctx65-c15-identified-loop-recovery-20260914',
        'predecessor': str(REMOTE_RUNS / SOURCE_ID),
        'source_run_id': SOURCE_ID, 'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'repeated_observation_guard_policy': (
            'same six-in-twelve exact-observation detector and one same-session recovery; '
            'recovery names the repeated call arguments and avoids only that unchanged call'
        ),
        'purpose': 'Test whether identifying the stalled call improves recovery without a forced early write.',
        'comparison_scope': (
            'Matched guard-12 control: same model, vLLM image, prompt, 30-task/43-query '
            'panel, order, seed, c15, context and 3600-second clock. Only the recovery '
            'receipt/message implementation changes.'
        ),
    })
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    (bundle / 'SHA256SUMS').unlink()
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n'
        for path in sorted(bundle.rglob('*')) if path.is_file()
    ))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    import run_rlm_vision_pair as pair
    from run_opencode_fixed_run_budget import validate_bundle

    pair.validate_public_inputs(plan, bundle)
    generation = pair.generation_command(plan, plan['arms'][0], remote / 'text', remote / 'bundle')
    original = pair.generation_command(base, base['arms'][0],
                                       Path(base['remote_output']) / 'text',
                                       Path(base['remote_bundle']))
    expected = [word.replace(str(REMOTE_RUNS / SOURCE_ID), str(remote)) for word in original]
    if generation != expected:
        raise RuntimeError('generation command differs beyond run paths')
    validate_bundle(bundle)
    receipt = {
        'run_id': RUN_ID, 'source_run_id': SOURCE_ID,
        'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'source_module_sha256': sha(old_module),
        'treatment_module_sha256': sha(bundle / 'src/modules/opencode_arc_efficiency.py'),
        'generation_argv': generation, 'query_labels_deployed': False,
        'status': 'prepared_not_dispatched',
    }
    (target / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RUN_ID, 'prepared', receipt['manifest_sha256'])


if __name__ == '__main__':
    main()
