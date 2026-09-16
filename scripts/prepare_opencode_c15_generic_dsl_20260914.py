#!/usr/bin/env python3
"""Freeze a minimal generic ARC-DSL interface against the unguarded c15 arm."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_RUNS = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1'
PINNED_SOURCE = Path('/media/jcole75/8T/arc2026-cache/arc-dsl-generic-635de490')
GENERIC_FILES = ('arc_types.py', 'constants.py', 'dsl.py', 'LICENSE')
BRIDGE_FILES = ('arc_generic_dsl_bridge.py', 'arc_dsl_bridge_runtime.py', 'arc_dsl_quickstart.md')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def replace_once(path: Path, old: str, new: str) -> None:
    content = path.read_text()
    if content.count(old) != 1:
        raise RuntimeError(f'{path}: expected one reviewed insertion point, found {content.count(old)}')
    path.write_text(content.replace(old, new, 1))


def patch_evaluator(path: Path) -> None:
    definitions = '''HOST_FIXTURE_FILES = ("README.md", "arc_data.json", "tests.py", "opencode.json")
GENERIC_ARC_DSL_FILES = (
    'arc_types.py', 'constants.py', 'dsl.py', 'ARC_DSL_LICENSE',
    'arc_dsl_bridge.py', 'arc_dsl_quickstart.md',
)
GENERIC_ARC_DSL_PROMPT = (
    'Optional generic grid primitives are available in dsl.py. '
    'arc_dsl_quickstart.md gives brief coordinate, grid-conversion, and object '
    'contracts with synthetic examples. Read it only if a primitive could help '
    'your current hypothesis. Ordinary Python remains available.'
)


def stage_optional_generic_arc_dsl(scratch_dir: Path, args: argparse.Namespace) -> dict[str, Any] | None:
    source = getattr(args, 'generic_arc_dsl_source', None)
    if source is None:
        return None
    from src.modules.arc_generic_dsl_bridge import stage_generic_dsl
    return stage_generic_dsl(scratch_dir, Path(source))'''
    replace_once(path,
        'HOST_FIXTURE_FILES = ("README.md", "arc_data.json", "tests.py", "opencode.json")',
        definitions)
    replace_once(path,
        '    for name in protected_names:\n        source = _protected_path(scratch, name)',
        '''    generic_present = [name for name in GENERIC_ARC_DSL_FILES if (scratch / name).exists()]
    if generic_present:
        if len(generic_present) != len(GENERIC_ARC_DSL_FILES):
            raise RuntimeError('partial generic ARC-DSL fixture')
        protected_names.extend(GENERIC_ARC_DSL_FILES)
    for name in protected_names:
        source = _protected_path(scratch, name)''')
    replace_once(path,
        '    source_sink = prepare_task_snapshot_sink(task_id, task, scratch_dir, args)',
        '''    generic_dsl_receipt = stage_optional_generic_arc_dsl(scratch_dir, args)
    if generic_dsl_receipt is not None:
        workspace_preflight['generic_arc_dsl'] = generic_dsl_receipt
    source_sink = prepare_task_snapshot_sink(task_id, task, scratch_dir, args)''')
    replace_once(path,
        '    if atomic_commit_tool:\n        solver_prompt_used += "\\n\\n" + ATOMIC_COMMIT_PROMPT_ADDENDUM\n    delivery_reserve, solver_timeout = _code_delivery_budget(',
        '''    if atomic_commit_tool:
        solver_prompt_used += "\\n\\n" + ATOMIC_COMMIT_PROMPT_ADDENDUM
    if generic_dsl_receipt is not None:
        solver_prompt_used += '\\n\\n' + GENERIC_ARC_DSL_PROMPT
    delivery_reserve, solver_timeout = _code_delivery_budget(''')
    replace_once(path,
        '    parser.add_argument("--scratch-root", type=Path, required=True)',
        '''    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--generic-arc-dsl-source", type=Path)''')
    replace_once(path,
        '    args.code_only = bool(args.code_only or args.single_code_only)',
        '''    args.code_only = bool(args.code_only or args.single_code_only)
    if getattr(args, 'generic_arc_dsl_source', None) is not None and not args.single_code_only:
        raise SystemExit('--generic-arc-dsl-source requires --single-code-only')''')
    compile(path.read_text(), str(path), 'exec')


def patch_dispatcher(path: Path) -> None:
    old = "        return run\n    run = [plan['python'], '-u', str(bundle / 'scripts/run_nvarc_opencode_fallback.py'),"
    new = ("        if plan.get('generic_arc_dsl_bundle_subdir') is not None:\n"
           "            source = Path(bundle) / plan['generic_arc_dsl_bundle_subdir']\n"
           "            run.extend(['--generic-arc-dsl-source', str(source)])\n"
           "        return run\n"
           "    run = [plan['python'], '-u', str(bundle / 'scripts/run_nvarc_opencode_fallback.py'),")
    replace_once(path, old, new)
    compile(path.read_text(), str(path), 'exec')


def patch_fallback(path: Path) -> None:
    # The baseline dispatcher calls this outer runner, which owns the CLI
    # namespace passed directly to the evaluator. Both layers need the opt-in.
    replace_once(path,
        '    parser.add_argument("--code-delivery-reserve-seconds", type=float, default=0,',
        '''    parser.add_argument('--generic-arc-dsl-source', type=Path,
                        help='Pinned optional generic DSL source for single-code-only tasks')
    parser.add_argument("--code-delivery-reserve-seconds", type=float, default=0,''')
    replace_once(path,
        '    if args.single_code_only and args.airv_mode != "single":',
        '''    if args.generic_arc_dsl_source is not None and not args.single_code_only:
        raise SystemExit('--generic-arc-dsl-source requires --single-code-only')
    if args.single_code_only and args.airv_mode != "single":''')
    compile(path.read_text(), str(path), 'exec')


def main() -> None:
    source = RUNS / f'{SOURCE_ID}_prepared/bundle'
    target = RUNS / f'{RUN_ID}_prepared'
    if target.exists():
        raise FileExistsError(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    base = json.loads((source / 'PLAN.json').read_text())
    assert base['run_id'] == SOURCE_ID and base['concurrency'] == 15
    assert base['task_count'] == 30 and base['query_count'] == 43
    assert base['external_budget_seconds'] == 3600 and base.get('generic_arc_dsl_bundle_subdir') is None
    pinned = json.loads((PINNED_SOURCE / 'SOURCE_RECEIPT.json').read_text())
    if (pinned.get('commit') != '635de4902a5fb4e376f27333feaa396d3f5dfdcb'
            or {entry['name'] for entry in pinned['files']} != set(GENERIC_FILES)
            or not {'solvers.py', 'tests.py'}.issubset(pinned.get('excluded') or [])):
        raise RuntimeError('generic source receipt is not the pinned, solver-excluded revision')
    for entry in pinned['files']:
        path = PINNED_SOURCE / entry['name']
        if path.is_symlink() or path.stat().st_size != entry['bytes'] or sha(path) != entry['sha256']:
            raise RuntimeError(f"generic source mismatch: {entry['name']}")

    bundle = target / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    generic = bundle / 'generic_arc_dsl'
    generic.mkdir()
    for name in (*GENERIC_FILES, 'SOURCE_RECEIPT.json'):
        shutil.copy2(PINNED_SOURCE / name, generic / name)
    for name in BRIDGE_FILES:
        shutil.copy2(Path(__file__).resolve().parents[1] / 'src/modules' / name,
                     bundle / 'src/modules' / name)
    evaluator = bundle / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    dispatcher = bundle / 'scripts/run_rlm_vision_pair.py'
    fallback = bundle / 'scripts/run_nvarc_opencode_fallback.py'
    patch_evaluator(evaluator)
    patch_dispatcher(dispatcher)
    patch_fallback(fallback)
    remote = REMOTE_RUNS / RUN_ID
    plan = json.loads(json.dumps(base))
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID,
        'remote_output': str(remote), 'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-rlm27-ctx65-disjoint30-c15-generic-dsl-20260914',
        'predecessor': str(REMOTE_RUNS / 'opencode_rlm27_ctx65k_n30_c15_visible_sjf_20260914_v1'),
        'source_run_id': SOURCE_ID, 'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'generic_arc_dsl_bundle_subdir': 'generic_arc_dsl',
        'generic_arc_dsl_source_commit': pinned['commit'],
        'purpose': 'Single-factor generic ARC-DSL availability plus concise optional disclosure.',
        'comparison_scope': 'Same weights, vLLM image, panel/order/seed, c15 and 3600s clock as unguarded control; only generic primitives, protected bridge/guide and optional prompt hint are added.',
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
    expected += ['--generic-arc-dsl-source', str(remote / 'bundle/generic_arc_dsl')]
    if generation != expected:
        raise RuntimeError('generation command differs beyond run paths and generic DSL flag')
    validate_bundle(bundle)
    receipt = {
        'run_id': RUN_ID, 'source_run_id': SOURCE_ID,
        'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'challenge_sha256': sha(bundle / 'challenges.json'),
        'pinned_dsl_receipt_sha256': sha(generic / 'SOURCE_RECEIPT.json'),
        'control_evaluator_sha256': sha(source / 'scripts/eval_opencode_precommit_reconcile_arc2.py'),
        'treatment_evaluator_sha256': sha(evaluator),
        'treatment_fallback_sha256': sha(fallback),
        'generation_argv': generation,
        'query_labels_deployed': False,
    }
    (target / 'PREPARATION_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RUN_ID, 'prepared', receipt['manifest_sha256'])


if __name__ == '__main__':
    main()
