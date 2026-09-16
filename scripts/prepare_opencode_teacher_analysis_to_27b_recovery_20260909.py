#!/usr/bin/env python3
"""Prepare the existing terminal recovery as a single-factor frozen comparison.

No model calls, dispatch, scoring, or solution reads. Selectively imports only
the previously tested recovery additions, never the newer unrelated policies.
"""
import ast
import difflib
import hashlib
import json
from pathlib import Path
import shutil

import prepare_opencode_teacher_analysis_to_27b_toolfirst_20260909 as control

RUN_ID = 'opencode_teacher_analysis_to_27b_recovery_random15_20260909'
SOURCE_ID = control.SOURCE_RUN_ID
OUTPUT = Path('/media/jcole75/8T/arc2026-runs') / (RUN_ID + '_prepared')
CONTAINER = 'arc-teacher-analysis-coder27-20260909-recovery'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def transplant(source, current, target):
    old = source.read_text().splitlines(True)
    new = current.read_text().splitlines(True)
    output, changes = [], []
    for tag, i, j, k, l in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        text = ''.join(new[k:l])
        feature = 'terminal_artifact' in text or 'terminal-artifact' in text
        if text == 'import math\n':
            feature = True
        if tag != 'equal' and feature:
            if tag != 'insert':
                raise RuntimeError('Recovery port unexpectedly modifies existing behavior')
            # This insertion shares a location with two unrelated new flags.
            text = text.replace('    native_compaction_continue_identity(args)\n', '')
            text = text.replace('    helper_settings = rlm_helper_identity(args)\n', '')
            output.append(text)
            changes.append({'source_line': i + 1, 'inserted_sha256': hashlib.sha256(text.encode()).hexdigest(),
                            'inserted_text': text})
        else:
            output.extend(old[i:j])
    if not changes:
        raise RuntimeError('No recovery feature found')
    text = ''.join(output)
    ast.parse(text)
    target.write_text(text)
    return changes


def main():
    source = control.SOURCE_BUNDLE
    control._source_plan(source)
    if OUTPUT.exists():
        raise RuntimeError(f'Refusing to replace existing preparation: {OUTPUT}')
    OUTPUT.mkdir()
    bundle = OUTPUT / 'bundle'
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    changes = {}
    for name in ('eval_opencode_precommit_reconcile_arc2.py', 'run_nvarc_opencode_fallback.py'):
        rel = Path('scripts') / name
        changes[str(rel)] = transplant(source / rel, Path(__file__).parent / name, bundle / rel)
    for name, patcher in [('run_teacher_analysis_to_27b_coder.py', control._patch_coder),
                          ('run_teacher_analysis_to_27b_server_controller.py', control._patch_controller)]:
        path = bundle / 'scripts' / name
        patcher(path)
        text = path.read_text().replace('solver_tool_first', 'terminal_artifact_recovery')
        text = text.replace('--solver-tool-first', '--terminal-artifact-recovery').replace('tool-first treatment', 'terminal recovery treatment')
        ast.parse(text)
        path.write_text(text)
    for name in ('PLAN.json', 'SERVER_COMMAND.json', 'run_metadata.json'):
        path = bundle / name
        text = path.read_text().replace(SOURCE_ID, RUN_ID).replace('arc-teacher-analysis-coder27-20260909-control', CONTAINER)
        data = json.loads(text)
        data.update({'terminal_artifact_recovery': True, 'matched_control_run_id': SOURCE_ID,
                     'single_factor': 'one terminal artifact recovery continuation; original stages retained',
                     'query_labels_deployed': False, 'source_control_plan_sha256': sha(source / 'PLAN.json')})
        if name == 'SERVER_COMMAND.json':
            data['coder_argv'].append('--terminal-artifact-recovery')
        if name == 'PLAN.json':
            data['purpose'] = 'Recover undelivered programs once after the original native stage ends, under the same global budget.'
            data['matched_pair_role'] = 'treatment'
        write(path, data)
    changed = []
    for path in sorted(bundle.rglob('*')):
        if not path.is_file() or path.name == 'SHA256SUMS':
            continue
        rel = path.relative_to(bundle)
        if sha(path) != sha(source / rel):
            changed.append(str(rel))
    allowed = {'PLAN.json', 'SERVER_COMMAND.json', 'run_metadata.json',
               'scripts/eval_opencode_precommit_reconcile_arc2.py', 'scripts/run_nvarc_opencode_fallback.py',
               'scripts/run_teacher_analysis_to_27b_coder.py', 'scripts/run_teacher_analysis_to_27b_server_controller.py'}
    assert set(changed) == allowed, changed
    manifest = control._rewrite_manifest(bundle)
    write(OUTPUT / 'NORMALIZED_DIFF_RECEIPT.json', {'changed_paths': changed, 'selective_insertions': changes,
          'network_parser_unchanged': True, 'native_compaction_unchanged': True,
          'panel_handoff_model_seed_budget_unchanged': True})
    receipt = {'run_id': RUN_ID, 'status': 'prepared_not_dispatched', 'bundle': str(bundle),
               'plan_sha256': sha(bundle / 'PLAN.json'), 'bundle_manifest_sha256': manifest,
               'source_control_plan_sha256': sha(source / 'PLAN.json'),
               'no_task_timeout': True, 'coder_startup_inclusive_budget_seconds': 3600,
               'teacher_charge_seconds': 771.322264, 'owned_container': CONTAINER,
               'query_labels_deployed': False, 'inference_executed': False}
    write(OUTPUT / 'PREPARATION_RECEIPT.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
