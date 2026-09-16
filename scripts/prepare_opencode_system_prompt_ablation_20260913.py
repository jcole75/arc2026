#!/usr/bin/env python3
"""Freeze paired NVFP4/OpenCode system-prompt runs on the disjoint public30 panel.

The short arm changes only agent.build.prompt.  A queued legacy repeat measures
run-to-run variation under the same model, seed, panel, admission, and clock.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_BASE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c16_disjoint_20260913_v4'
SOURCE = ARCHIVE / f'{SOURCE_ID}_prepared/bundle'
ARMS = (
    ('short', 'opencode_rlm27_prompt_short_n30_c16_20260913_v1'),
    ('legacy_repeat', 'opencode_rlm27_prompt_legacy_repeat_n30_c16_20260913_v1'),
)
PROMPT = (
    'Solve the ARC grid transformation from the training examples. Implement a '
    'general Python transform(grid) in solver.py; grids are rectangular lists '
    'of lists of integers 0–9. The workspace has arc_data.json with training '
    'input/output grids and tests.py to verify the saved solver on training '
    'pairs. Inspect the examples, reason about the rule, write a candidate, '
    'and use training verification to improve it. Query inputs are for '
    'reasoning only: do not save or execute them. The host applies your final '
    'solver to those inputs. Stop when the training examples pass.'
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(path: Path, before: str, after: str) -> None:
    source = path.read_text()
    if source.count(before) != 1:
        raise RuntimeError(f'Expected one anchor in {path}: {before[:60]!r}')
    path.write_text(source.replace(before, after, 1))


def prepare(kind: str, run_id: str, source_plan: dict, predecessor: str) -> None:
    destination = ARCHIVE / f'{run_id}_prepared'
    if destination.exists():
        raise FileExistsError(destination)
    bundle = destination / 'bundle'
    remote = REMOTE_BASE / run_id
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    plan = json.loads(json.dumps(source_plan))
    plan.update({
        'run_id': run_id, 'experiment': run_id,
        'remote_output': str(remote), 'remote_bundle': str(remote / 'bundle'),
        'container': f'arc-rlm27-prompt-{kind}-20260913',
        'predecessor': predecessor,
        'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal',
        'dispatch_status': 'prepared_not_dispatched',
        'source_run_id': SOURCE_ID, 'source_bundle': str(SOURCE),
        'prompt_ablation': kind,
        'comparison_scope': ('Only the OpenCode build system prompt changes from the '
                             'frozen c16 control in the short arm; tools, task prompt, '
                             'model, sampling seed, queue order and clock stay fixed.'),
        'purpose': ('Measure prompt reduction on NVFP4/vLLM' if kind == 'short'
                    else 'Repeat legacy control to estimate stochastic variation'),
        'query_labels_deployed': False, 'query_outputs_on_remote': False,
    })
    if kind == 'short':
        plan['system_prompt_override'] = PROMPT
        plan['system_prompt_sha256'] = hashlib.sha256(PROMPT.encode()).hexdigest()
        evaluator = bundle / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
        anchor = '    native_compaction_receipt = stage_native_compaction_continue_plugin(scratch_dir, args)\n'
        source = evaluator.read_text()
        if source.count(anchor) != 2:
            raise RuntimeError('Unexpected evaluator config hook count')
        hook = (
            "    prompt_override = os.environ.get('ARC_PROMPT_ABLATION_TEXT')\n"
            "    if prompt_override:\n"
            "        config_path = scratch_dir / 'opencode.json'\n"
            "        prompt_config = json.loads(config_path.read_text())\n"
            "        prompt_config.setdefault('agent', {}).setdefault('build', {})['prompt'] = prompt_override\n"
            "        config_path.write_text(json.dumps(prompt_config, indent=2) + '\\n')\n"
            "        workspace_preflight['system_prompt_override_sha256'] = hashlib.sha256(prompt_override.encode()).hexdigest()\n"
        )
        evaluator.write_text(source.replace(anchor, hook + anchor))
        compile(evaluator.read_text(), str(evaluator), 'exec')
        runner = bundle / 'scripts/run_rlm_vision_pair.py'
        replace_once(runner,
            "env = {**os.environ, 'ARC_OPENCODE_SAMPLING_SEED': str(plan['seed']),\n",
            "env = {**os.environ, 'ARC_OPENCODE_SAMPLING_SEED': str(plan['seed']),\n"
            "                       'ARC_PROMPT_ABLATION_TEXT': plan['system_prompt_override'],\n")
        compile(runner.read_text(), str(runner), 'exec')
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    (bundle / 'SHA256SUMS').unlink()
    files = sorted(path for path in bundle.rglob('*') if path.is_file()
                   and '__pycache__' not in path.parts and path.suffix not in ('.pyc', '.pyo'))
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n' for path in files))
    sys.path.insert(0, str(bundle / 'scripts'))
    sys.modules.pop('run_rlm_vision_pair', None)
    import run_rlm_vision_pair as pair
    pair.validate_public_inputs(plan, bundle)
    command = pair.generation_command(plan, plan['arms'][0], remote / 'text', remote / 'bundle')
    assert command[command.index('--concurrency') + 1] == '16'
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(bundle)
    destination.joinpath('PREPARATION_RECEIPT.json').write_text(json.dumps({
        'run_id': run_id, 'arm': kind, 'source_run_id': SOURCE_ID,
        'source_manifest_sha256': sha(SOURCE / 'SHA256SUMS'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'generation_argv': command, 'query_labels_deployed': False,
    }, indent=2, sort_keys=True) + '\n')
    print(f'{run_id}: prepared')


def main() -> None:
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=SOURCE, check=True)
    plan = json.loads((SOURCE / 'PLAN.json').read_text())
    assert plan['run_id'] == SOURCE_ID and plan['task_count'] == 30
    assert plan['query_count'] == 43 and plan['concurrency'] == 16
    assert plan['external_budget_seconds'] == 3600
    assert sha(SOURCE / 'challenges.json') == plan['challenge_sha256']
    challenges = json.loads((SOURCE / 'challenges.json').read_text())
    assert all(all(set(query) == {'input'} for query in task['test'])
               for task in challenges.values())
    predecessor = str(REMOTE_BASE / SOURCE_ID)
    for kind, run_id in ARMS:
        prepare(kind, run_id, plan, predecessor)
        predecessor = str(REMOTE_BASE / run_id)


if __name__ == '__main__':
    main()
