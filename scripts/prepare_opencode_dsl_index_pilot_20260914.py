#!/usr/bin/env python3
"""Prepare an undispatched generic-DSL index pilot from the sealed DSL bundle.

This changes only the optional prompt hint to a source-checked primitive index.
It does not run inference or turn an unmeasured discoverability idea into a
public30 score claim.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.run_opencode_fixed_run_budget import validate_bundle


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE_RUNS = Path('/lambda/nfs/east-3/arc2026-drm/runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_generic_dsl_index_pilot_20260914_v1'
INDEX = ROOT / 'src/modules/arc_dsl_primitive_index.md'
RECEIPT = ROOT / 'docs/experiments/opencode_dsl_index_pilot_preparation_20260914.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_hint(evaluator: Path, index: str) -> str:
    content = evaluator.read_text()
    module = ast.parse(content)
    candidates = [node for node in module.body
                  if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == 'GENERIC_ARC_DSL_PROMPT'
                          for target in node.targets)]
    if len(candidates) != 1:
        raise ValueError('expected exactly one generic DSL prompt assignment')
    node = candidates[0]
    previous = ast.literal_eval(node.value)
    if not isinstance(previous, str) or len(previous) < 100:
        raise ValueError('unexpected baseline DSL hint')
    if content.count("solver_prompt_used += '\\n\\n' + GENERIC_ARC_DSL_PROMPT") != 1:
        raise ValueError('expected exactly one prompt injection site')
    lines = content.splitlines(keepends=True)
    lines[node.lineno - 1:node.end_lineno] = [f'GENERIC_ARC_DSL_PROMPT = {index!r}\n']
    updated = ''.join(lines)
    compile(updated, str(evaluator), 'exec')
    evaluator.write_text(updated)
    return previous


def write_manifest(bundle: Path) -> None:
    (bundle / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n'
        for path in sorted(bundle.rglob('*'))
        if path.is_file() and path.name != 'SHA256SUMS'
    ))


def generation_argv(bundle: Path) -> list[str]:
    sys.path.insert(0, str(bundle / 'scripts'))
    try:
        spec = importlib.util.spec_from_file_location(
            f'dsl_index_policy_{bundle.parent.name}',
            bundle / 'scripts/run_rlm_vision_pair.py',
        )
        if spec is None or spec.loader is None:
            raise RuntimeError('could not load frozen policy builder')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        plan = json.loads((bundle / 'PLAN.json').read_text())
        module.validate_public_inputs(plan, bundle)
        return module.generation_command(
            plan, plan['arms'][0], Path(plan['remote_output']) / 'text',
            Path(plan['remote_bundle']),
        )
    finally:
        sys.path.pop(0)


def main() -> None:
    source = RUNS / f'{SOURCE_ID}_prepared/bundle'
    target = RUNS / f'{RUN_ID}_prepared'
    if target.exists():
        raise FileExistsError(target)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source, check=True)
    index = INDEX.read_text()
    if sha(INDEX) != '4550598bd1427de924081421b786ef30a57db7c5c891bec448f53ba5b18ee74b':
        raise ValueError('pinned primitive index changed')
    if any(term in index for term in ('solvers.py', 'oracle_output', 'test_output')):
        raise ValueError('primitive index contains a task-answer reference')
    bundle = target / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    evaluator = bundle / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    previous = replace_hint(evaluator, index)
    base = json.loads((source / 'PLAN.json').read_text())
    if (base['run_id'] != SOURCE_ID or base['task_count'] != 30
            or base['query_count'] != 43 or base['concurrency'] != 15
            or base['external_budget_seconds'] != 3600
            or base.get('query_labels_deployed') is not False
            or base.get('generic_arc_dsl_bundle_subdir') != 'generic_arc_dsl'):
        raise ValueError('source plan does not match pinned generic DSL run')
    remote = REMOTE_RUNS / RUN_ID
    plan = json.loads(json.dumps(base))
    plan.update({
        'run_id': RUN_ID,
        'experiment': RUN_ID,
        'remote_output': str(remote),
        'remote_bundle': str(remote / 'bundle'),
        'container': 'arc-c15-generic-dsl-index-pilot-20260914-v1',
        'source_run_id': SOURCE_ID,
        'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'pilot_gate': 'First inspect actual prompt exposure, DSL reads/imports and charged cost on a preselected small task batch; no full public30 dispatch without gate.',
        'purpose': 'Test explicit generic primitive discovery with no task-indexed DSL solvers.',
        'comparison_scope': 'Relative to generic DSL availability, only the optional hint becomes a pinned primitive index.',
    })
    (bundle / 'PLAN.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
    write_manifest(bundle)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)
    validate_bundle(bundle)
    def inventory(root: Path) -> set[str]:
        return {p.relative_to(root).as_posix() for p in root.rglob('*')
                if p.is_file() and '__pycache__' not in p.parts
                and p.suffix not in ('.pyc', '.pyo')}

    source_files = inventory(source)
    target_files = inventory(bundle)
    if source_files != target_files:
        raise ValueError('source/target file inventories differ')
    changed = sorted(name for name in source_files if sha(source / name) != sha(bundle / name))
    if changed != ['PLAN.json', 'SHA256SUMS', 'scripts/eval_opencode_precommit_reconcile_arc2.py']:
        raise ValueError(f'unexpected code differences: {changed}')
    source_argv, pilot_argv = generation_argv(source), generation_argv(bundle)
    if [item.replace(SOURCE_ID, RUN_ID) for item in source_argv] != pilot_argv:
        raise ValueError('generation argv differs beyond run-ID paths')
    receipt = {
        'schema': 'opencode-dsl-index-pilot-preparation-v1',
        'status': 'prepared_not_dispatched_or_scored',
        'source_run_id': SOURCE_ID,
        'run_id': RUN_ID,
        'source_manifest_sha256': sha(source / 'SHA256SUMS'),
        'pilot_manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'index_sha256': sha(INDEX),
        'baseline_hint_characters': len(previous),
        'index_hint_characters': len(index),
        'changed_files': changed,
        'generation_argv_differs_only_in_run_id_paths': True,
        'generation_argv_length': len(pilot_argv),
        'query_labels_deployed': False,
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(RECEIPT)


if __name__ == '__main__':
    main()
