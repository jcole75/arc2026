#!/usr/bin/env python3
"""Freeze the user's exact system-prompt treatment on the current best route."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
REMOTE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260918_pair_20260915_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_user_system_prompt_seed20260918_20260915_v1'
SOURCE = ARCHIVE / f'{SOURCE_ID}_prepared/bundle'
DESTINATION = ARCHIVE / f'{RUN_ID}_prepared'
PROMPT_PATH = ROOT / 'docs/experiments/opencode_user_system_prompt_20260915.txt'
RECEIPT = ROOT / 'docs/experiments/opencode_user_system_prompt_preparation_20260915.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(path: Path, before: str, after: str) -> None:
    source = path.read_text()
    if source.count(before) != 1:
        raise RuntimeError(f'expected one anchor in {path}: {before[:80]!r}')
    path.write_text(source.replace(before, after, 1))


def rebuild_manifest(bundle: Path) -> None:
    (bundle / 'SHA256SUMS').unlink(missing_ok=True)
    files = sorted(
        path for path in bundle.rglob('*')
        if path.is_file() and '__pycache__' not in path.parts
        and path.suffix not in ('.pyc', '.pyo')
    )
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n' for path in files
    ))


def generated_command(bundle: Path, plan: dict) -> list[str]:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    try:
        spec = importlib.util.spec_from_file_location(
            'user_prompt_pair', bundle / 'scripts/run_rlm_vision_pair.py')
        if spec is None or spec.loader is None:
            raise RuntimeError('frozen runner unavailable')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.validate_public_inputs(plan, bundle)
        return module.generation_command(
            plan, plan['arms'][0], Path(plan['remote_output']) / 'text',
            Path(plan['remote_bundle']))
    finally:
        sys.path.pop(0)


def main() -> None:
    if DESTINATION.exists() or RECEIPT.exists():
        raise FileExistsError('user system-prompt treatment is already prepared')
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=SOURCE, check=True)
    prompt = PROMPT_PATH.read_text(encoding='utf-8')
    if not prompt.endswith('\n'):
        raise ValueError('prompt artifact must end with a newline')
    prompt = prompt[:-1]
    bundle = DESTINATION / 'bundle'
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    plan = json.loads((bundle / 'PLAN.json').read_text())
    if (plan.get('run_id') != SOURCE_ID or plan.get('concurrency') != 15
            or plan.get('task_count') != 30 or plan.get('query_count') != 49
            or plan.get('external_budget_seconds') != 3600
            or plan.get('no_write_rescue_timeout') != 'inf'
            or plan.get('no_write_rescue_disable_thinking') is not True
            or plan.get('query_labels_deployed') is not False):
        raise RuntimeError('current best source contract changed')
    remote_run = REMOTE / RUN_ID
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(remote_run), 'remote_bundle': str(remote_run / 'bundle'),
        'container': 'arc-c15-user-system-prompt-s18',
        'predecessor': str(REMOTE / SOURCE_ID),
        'source_run_id': SOURCE_ID, 'source_bundle': str(SOURCE),
        'dispatch_status': 'prepared_not_dispatched',
        'system_prompt_override': prompt,
        'system_prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
        'system_prompt_source': str(PROMPT_PATH.relative_to(ROOT)),
        'purpose': 'Test the user-supplied concise competition system prompt on the current best route.',
        'comparison_scope': (
            'Same exposed transfer30/49, seed 20260918, Qwen3.8-27B NVFP4/vLLM, '
            'c15 continuous admission, task prompt, tools, rescue and repair, 65K context, '
            'and 3600-second startup-through-cleanup clock. Only agent.build.prompt changes.'
        ),
        'query_labels_deployed': False, 'promotion_authorized': False,
    })
    evaluator = bundle / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    anchor = '    native_compaction_receipt = stage_native_compaction_continue_plugin(scratch_dir, args)\n'
    source = evaluator.read_text()
    if source.count(anchor) != 2:
        raise RuntimeError('unexpected evaluator prompt-hook count')
    hook = (
        "    prompt_override = os.environ.get('ARC_USER_SYSTEM_PROMPT_TEXT')\n"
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
    replace_once(
        runner,
        "env = {**os.environ, 'ARC_OPENCODE_SAMPLING_SEED': str(plan['seed']),\n",
        "env = {**os.environ, 'ARC_OPENCODE_SAMPLING_SEED': str(plan['seed']),\n"
        "                       'ARC_USER_SYSTEM_PROMPT_TEXT': plan['system_prompt_override'],\n",
    )
    compile(runner.read_text(), str(runner), 'exec')
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    rebuild_manifest(bundle)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(bundle)
    command = generated_command(bundle, plan)
    receipt = {
        'schema': 'opencode-user-system-prompt-preparation-v1',
        'status': 'prepared_not_dispatched', 'prepared_unix': time.time(),
        'run_id': RUN_ID, 'source_run_id': SOURCE_ID,
        'source_manifest_sha256': sha(SOURCE / 'SHA256SUMS'),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'plan_sha256': sha(bundle / 'PLAN.json'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'system_prompt_path': str(PROMPT_PATH.relative_to(ROOT)),
        'system_prompt_sha256': plan['system_prompt_sha256'],
        'system_prompt_characters': len(prompt),
        'generation_argv': command,
        'single_changed_factor': 'agent.build.prompt',
        'query_labels_deployed': False, 'promotion_authorized': False,
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
