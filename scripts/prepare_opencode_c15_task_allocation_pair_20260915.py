#!/usr/bin/env python3
"""Freeze a conditional two-seed challenge/random admission experiment."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from prepare_opencode_c15_rescue_replications_20260915 import set_frozen_sampling_seed
from prepare_opencode_c15_tool_visibility_pair_20260914 import manifest
from prepare_opencode_task_order_manifests import build_manifests


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1'
SOURCE = RUNS / f'{SOURCE_ID}_prepared/bundle'
SEEDS = (20260917, 20260918)
ORDER = (
    ('challenge', SEEDS[0]), ('random', SEEDS[0]),
    ('reverse_random', SEEDS[1]), ('challenge', SEEDS[1]),
)
RECEIPT = ROOT / 'docs/experiments/opencode_c15_task_allocation_pair_preparation_20260915.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f'{path}: expected one patch anchor, found {text.count(old)}')
    path.write_text(text.replace(old, new, 1))
    compile(path.read_text(), str(path), 'exec')


def patch_explicit_order_support(bundle: Path) -> None:
    fallback = bundle / 'scripts/run_nvarc_opencode_fallback.py'
    replace_once(fallback,
        '    *,\n    policy: str,\n) -> list[dict[str, Any]]:\n',
        '    *,\n    policy: str,\n    explicit_task_ids: list[str] | None = None,\n) -> list[dict[str, Any]]:\n')
    replace_once(fallback,
        '    if policy == "challenge":\n        return list(jobs)\n    if policy != "visible-sjf":\n',
        '    if policy == "challenge":\n        return list(jobs)\n'
        '    if policy == "explicit":\n'
        '        if explicit_task_ids is None:\n'
        '            raise ValueError("explicit job order requires task IDs")\n'
        '        if len(explicit_task_ids) != len(set(explicit_task_ids)):\n'
        '            raise ValueError("explicit job order contains duplicate task IDs")\n'
        '        by_id = {str(job["task_id"]): job for job in jobs}\n'
        '        if len(by_id) != len(jobs):\n'
        '            raise ValueError("jobs contain duplicate task IDs")\n'
        '        missing = sorted(set(by_id) - set(explicit_task_ids))\n'
        '        if missing:\n'
        '            raise ValueError(f"explicit job order omits eligible task IDs: {missing}")\n'
        '        return [by_id[task_id] for task_id in explicit_task_ids if task_id in by_id]\n'
        '    if policy != "visible-sjf":\n')
    replace_once(fallback,
        '\n\ndef load_task_panel(\n',
        '\n\ndef load_explicit_job_order(path: Path, challenges_path: Path) -> tuple[list[str], dict[str, Any]]:\n'
        '    raw = path.read_bytes()\n'
        '    payload = json.loads(raw)\n'
        '    if not isinstance(payload, dict) or payload.get("schema") != "opencode-label-free-explicit-job-order-v1":\n'
        '        raise ValueError("unsupported explicit job-order manifest schema")\n'
        '    expected = hashlib.sha256(challenges_path.read_bytes()).hexdigest()\n'
        '    if payload.get("challenges_sha256") != expected:\n'
        '        raise ValueError("explicit job-order challenge hash mismatch")\n'
        '    for key in ("query_outputs_read", "scores_read", "outcomes_read"):\n'
        '        if payload.get(key) is not False:\n'
        '            raise ValueError(f"explicit job-order manifest does not prove {key}=false")\n'
        '    task_ids = payload.get("task_ids")\n'
        '    if (not isinstance(task_ids, list) or not task_ids\n'
        '            or any(not isinstance(task_id, str) or not task_id for task_id in task_ids)\n'
        '            or len(task_ids) != len(set(task_ids))):\n'
        '        raise ValueError("explicit job-order task_ids must be a nonempty unique string list")\n'
        '    challenges = json.loads(challenges_path.read_text(encoding="utf-8"))\n'
        '    unknown = sorted(set(task_ids) - set(challenges))\n'
        '    if unknown:\n'
        '        raise ValueError(f"explicit job-order manifest contains unknown task IDs: {unknown}")\n'
        '    if not isinstance(payload.get("order_seed"), int):\n'
        '        raise ValueError("explicit job-order order_seed must be an integer")\n'
        '    if not isinstance(payload.get("order_role"), str) or not payload["order_role"].strip():\n'
        '        raise ValueError("explicit job-order order_role must be a nonempty string")\n'
        '    return task_ids, {"schema": payload["schema"], "manifest_sha256": hashlib.sha256(raw).hexdigest(),\n'
        '        "challenges_sha256": expected, "task_count": len(task_ids),\n'
        '        "order_seed": payload["order_seed"], "order_role": payload["order_role"],\n'
        '        "query_outputs_read": False, "scores_read": False, "outcomes_read": False}\n'
        '\n\ndef load_task_panel(\n')
    replace_once(fallback,
        '        choices=("challenge", "visible-sjf"),\n',
        '        choices=("challenge", "visible-sjf", "explicit"),\n')
    replace_once(fallback,
        '    parser.add_argument(\n        "--single-code-only",\n',
        '    parser.add_argument("--job-order-manifest", type=Path)\n'
        '    parser.add_argument(\n        "--single-code-only",\n')
    replace_once(fallback,
        '    jobs = order_jobs(jobs, challenges, policy=args.job_order)\n',
        '    explicit_task_ids = None\n'
        '    args.job_order_manifest_receipt = None\n'
        '    if args.job_order == "explicit":\n'
        '        if args.job_order_manifest is None:\n'
        '            raise SystemExit("--job-order explicit requires --job-order-manifest")\n'
        '        try:\n'
        '            explicit_task_ids, args.job_order_manifest_receipt = load_explicit_job_order(\n'
        '                args.job_order_manifest, args.challenges)\n'
        '        except (OSError, ValueError, json.JSONDecodeError) as exc:\n'
        '            raise SystemExit(f"invalid explicit job-order manifest: {exc}") from exc\n'
        '    elif args.job_order_manifest is not None:\n'
        '        raise SystemExit("--job-order-manifest requires --job-order explicit")\n'
        '    jobs = order_jobs(jobs, challenges, policy=args.job_order, explicit_task_ids=explicit_task_ids)\n')
    replace_once(fallback,
        '            "job_order": getattr(args, "job_order", "challenge"),\n',
        '            "job_order": getattr(args, "job_order", "challenge"),\n'
        '            "job_order_manifest": getattr(args, "job_order_manifest_receipt", None),\n')
    replace_once(fallback,
        '        "job_order": args.job_order,\n',
        '        "job_order": args.job_order,\n'
        '        "job_order_manifest": args.job_order_manifest_receipt,\n')

    pair_runner = bundle / 'scripts/run_rlm_vision_pair.py'
    replace_once(pair_runner,
        "    if plan.get('public_eval_comparison'):\n"
        "        from opencode_matched_eval_policy import build_generation_command\n"
        "        return build_generation_command(plan, arm, folder, bundle)\n",
        "    if plan.get('public_eval_comparison'):\n"
        "        from opencode_matched_eval_policy import build_generation_command\n"
        "        run = build_generation_command(plan, arm, folder, bundle)\n"
        "        order_manifest = plan.get('job_order_manifest')\n"
        "        if order_manifest != 'task_order_manifest.json':\n"
        "            raise ValueError('public allocation run requires the frozen task-order manifest')\n"
        "        run.extend(['--job-order', 'explicit', '--job-order-manifest', str(bundle / order_manifest)])\n"
        "        return run\n")
    replace_once(pair_runner,
        '        if plan.get("prune_unused_opencode_tools") is True:\n'
        '            run.insert(run.index("--detailed-training-feedback"), "--prune-unused-opencode-tools")\n'
        '        return run\n',
        '        if plan.get("prune_unused_opencode_tools") is True:\n'
        '            run.insert(run.index("--detailed-training-feedback"), "--prune-unused-opencode-tools")\n'
        '        order_manifest = plan.get("job_order_manifest")\n'
        '        if order_manifest != "task_order_manifest.json":\n'
        '            raise ValueError("allocation run requires the frozen task-order manifest")\n'
        '        run.extend(["--job-order", "explicit", "--job-order-manifest", str(bundle / order_manifest)])\n'
        '        return run\n')


def generated_command(bundle: Path, plan: dict) -> list[str]:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    try:
        spec = importlib.util.spec_from_file_location('allocation_pair', bundle / 'scripts/run_rlm_vision_pair.py')
        if spec is None or spec.loader is None:
            raise RuntimeError('frozen runner unavailable')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.validate_public_inputs(plan, bundle)
        return module.generation_command(plan, plan['arms'][0],
                                         Path(plan['remote_output']) / 'text',
                                         Path(plan['remote_bundle']))
    finally:
        sys.path.pop(0)
        sys.modules.pop('opencode_matched_eval_policy', None)


def run_id(role: str, seed: int) -> str:
    return f'opencode_rlm27_ctx65k_n30_c15_allocation_{role}_seed{seed}_20260915_v1'


def prepare_one(role: str, seed: int, predecessor: str) -> dict:
    rid = run_id(role, seed)
    target = RUNS / f'{rid}_prepared/bundle'
    if target.parent.exists():
        raise FileExistsError(target.parent)
    shutil.copytree(SOURCE, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    patch_explicit_order_support(target)
    set_frozen_sampling_seed(target, seed)
    random_manifest, reverse_manifest = build_manifests(target / 'challenges.json', seed)
    challenges = json.loads((target / 'challenges.json').read_text())
    if role == 'challenge':
        order_manifest = {**random_manifest, 'order_role': 'challenge', 'task_ids': list(challenges)}
    elif role == 'random':
        order_manifest = random_manifest
    elif role == 'reverse_random':
        order_manifest = reverse_manifest
    else:
        raise ValueError(role)
    (target / 'task_order_manifest.json').write_text(
        json.dumps(order_manifest, indent=2, sort_keys=True) + '\n')
    plan = json.loads((target / 'PLAN.json').read_text())
    plan.update({
        'run_id': rid, 'experiment': rid, 'seed': seed,
        'remote_output': str(REMOTE / rid), 'remote_bundle': str(REMOTE / rid / 'bundle'),
        'container': f'arc-c15-alloc-{role.replace("_", "-")}-s{str(seed)[-2:]}',
        'predecessor': str(REMOTE / predecessor), 'source_run_id': SOURCE_ID,
        'source_bundle': str(SOURCE), 'dispatch_status': 'conditional_prepared_not_dispatched',
        'job_order': 'explicit', 'job_order_manifest': 'task_order_manifest.json',
        'order_role': role, 'order_seed': seed,
        'purpose': 'Two-seed counterbalanced challenge versus seeded-random admission comparison.',
        'comparison_scope': ('Same exposed public30/43, frozen rescue-ON solver, Qwen3.8-27B NVFP4/vLLM, '
                             'c15 continuous admission, prompts/tools, 65K context and 3600-second full clock. '
                             'Within each pair only the label-free task permutation varies.'),
        'query_labels_deployed': False,
    })
    (target / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    manifest(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=target, check=True)
    from run_opencode_fixed_run_budget import validate_bundle
    validate_bundle(target)
    argv = generated_command(target, plan)
    manifest_path = str(REMOTE / rid / 'bundle/task_order_manifest.json')
    if argv[-4:] != ['--job-order', 'explicit', '--job-order-manifest', manifest_path]:
        raise ValueError('generated command lacks exact frozen explicit-order suffix')
    fallback_spec = importlib.util.spec_from_file_location('allocation_fallback', target / 'scripts/run_nvarc_opencode_fallback.py')
    fallback = importlib.util.module_from_spec(fallback_spec)
    assert fallback_spec and fallback_spec.loader
    fallback_spec.loader.exec_module(fallback)
    ids, order_receipt = fallback.load_explicit_job_order(
        target / 'task_order_manifest.json', target / 'challenges.json')
    jobs = [{'task_id': task_id} for task_id in challenges]
    actual = [row['task_id'] for row in fallback.order_jobs(
        jobs, challenges, policy='explicit', explicit_task_ids=ids)]
    if actual != order_manifest['task_ids']:
        raise ValueError('frozen runner does not reproduce manifest order')
    return {
        'role': role, 'seed': seed, 'run_id': rid, 'predecessor': predecessor,
        'bundle': str(target), 'manifest_sha256': sha(target / 'SHA256SUMS'),
        'task_order_manifest_sha256': sha(target / 'task_order_manifest.json'),
        'task_order_head': actual[:5], 'task_order_tail': actual[-5:],
        'order_receipt': order_receipt, 'argv': argv,
    }


def main() -> None:
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=SOURCE, check=True)
    source_plan = json.loads((SOURCE / 'PLAN.json').read_text())
    if (source_plan.get('run_id') != SOURCE_ID or source_plan.get('concurrency') != 15
            or source_plan.get('task_count') != 30 or source_plan.get('query_count') != 43
            or source_plan.get('external_budget_seconds') != 3600
            or source_plan.get('query_labels_deployed') is not False):
        raise ValueError('frozen rescue-ON source identity changed')
    predecessor = 'opencode_rlm27_ctx65k_n30_c15_onoff_off_seed20260916_replication_20260915_v1'
    rows = []
    for role, seed in ORDER:
        row = prepare_one(role, seed, predecessor)
        rows.append(row)
        predecessor = row['run_id']
    for left, right in ((rows[0], rows[1]), (rows[2], rows[3])):
        if left['seed'] != right['seed']:
            raise ValueError('paired arms do not share sampling seed')
        left_files = {p.relative_to(Path(left['bundle'])).as_posix(): sha(p)
                      for p in Path(left['bundle']).rglob('*') if p.is_file()}
        right_files = {p.relative_to(Path(right['bundle'])).as_posix(): sha(p)
                       for p in Path(right['bundle']).rglob('*') if p.is_file()}
        changed = {name for name in left_files if left_files[name] != right_files.get(name)}
        if changed != {'PLAN.json', 'SHA256SUMS', 'task_order_manifest.json'}:
            raise ValueError(f'paired bundle content differs beyond order metadata: {sorted(changed)}')
    payload = {
        'schema': 'opencode-c15-task-allocation-pair-preparation-v1',
        'status': 'conditional_prepared_not_uploaded_queued_or_scored',
        'prepared_unix': time.time(), 'source_run_id': SOURCE_ID,
        'source_manifest_sha256': sha(SOURCE / 'SHA256SUMS'),
        'source_selected_condition': ('Use only if the fresh rescue ON/OFF replication selects the '
                                      'rescue-ON solver as the frozen reference.'),
        'execution_order': [f'{role}_seed{seed}' for role, seed in ORDER],
        'runs': rows, 'task_count': 30, 'query_count': 43, 'concurrency': 15,
        'budget_seconds_each': 3600, 'all_outputs_remain_in_denominator': True,
        'primary_endpoint': 'pooled correct top-2 outputs per startup-through-cleanup charged hour',
        'development_gate': {'minimum_pooled_gain_outputs_per_hour': 1.0,
                             'both_paired_rate_differences_must_be_positive': True},
        'query_outputs_read': False, 'scores_read': False, 'outcomes_read': False,
        'query_labels_deployed': False, 'promotion_authorized': False,
        'limit': ('Conditional exposed-panel preparation only. Do not upload or dispatch unless the '
                  'fresh rescue replication freezes this source policy.'),
    }
    RECEIPT.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print(RECEIPT)


if __name__ == '__main__':
    main()
