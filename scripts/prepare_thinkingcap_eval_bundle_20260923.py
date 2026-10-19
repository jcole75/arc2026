#!/usr/bin/env python3
"""Freeze the R50 harness with only reviewed evaluation fixes, not other research edits."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
from rlvr_eval_policy import POLICY, validate_evaluation_source

REPO = Path(__file__).resolve().parents[1]


def function(text, name):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(text.splitlines(keepends=True)[node.lineno-1:node.end_lineno])


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('expected exactly one frozen replacement: ' + old[:70])
    return text.replace(old, new, 1)


def prepare(output):
    old = REPO/'eval_out/arc2_rlvr_firstcandidate_ablation_r50_20260923_prepared/bundle'
    shutil.copytree(old, output, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    evaluator = output/'harness/scripts/eval_opencode_precommit_reconcile_arc2.py'
    text = evaluator.read_text()
    current = (REPO/'scripts'/evaluator.name).read_text()
    helpers = '\n\n'.join(function(current, name) for name in (
        'validated_code_only_task_budget', 'rescue_captures_first_candidate'))
    text = replace_once(text, 'def evaluate_code_only_task(', helpers+'\n\ndef evaluate_code_only_task(')
    text = replace_once(text, 'task_budget_seconds = getattr(args, "task_budget_seconds", None)',
                        'task_budget_seconds = validated_code_only_task_budget(args)')
    text = replace_once(text, '        task_budget_seconds = float(task_budget_seconds)\n        if not math.isfinite(task_budget_seconds) or task_budget_seconds < 60:\n            raise ValueError("task_budget_seconds must be finite and at least 60 seconds")\n', '')
    text = '\n'.join(line for line in text.split('\n') if 'Work under a small time budget. Form one concrete rule quickly' not in line)
    text = replace_once(text, 'stop_after_first_nonstub=bool(getattr(args, "no_write_rescue_disable_thinking", False))',
                        'stop_after_first_nonstub=rescue_captures_first_candidate(args)')
    marker = '            "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),\n'
    text = replace_once(text, marker, marker+'            "rescue_capture_first_candidate": rescue_captures_first_candidate(args),\n')
    marker = '    parser.add_argument(\n        "--raw-tool-recovery-rounds",'
    text = replace_once(text, marker, '    parser.add_argument("--rescue-capture-first-candidate", action=argparse.BooleanOptionalAction, default=None)\n'+marker)
    # Host verification must share the run deadline; it cannot silently add
    # another 120 seconds after generation has used the experiment clock.
    text = text.replace(function(text, 'execute_task_solver'), function(current, 'execute_task_solver'), 1)
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    for call in sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                        and n.func.id == 'execute_task_solver'), key=lambda n: n.end_lineno, reverse=True):
        indent = len(lines[call.end_lineno-1])-len(lines[call.end_lineno-1].lstrip())
        lines.insert(call.end_lineno-1, ' '*(indent+4)+'deadline_unix=getattr(args, "stop_at_unix", None),\n')
    evaluator.write_text(''.join(lines))
    scheduler = output/'harness/scripts/run_nvarc_opencode_fallback.py'
    text = scheduler.read_text()
    current = (REPO/'scripts'/scheduler.name).read_text()
    text = text.replace(function(text, '_bounded_worker_args'), function(current, '_bounded_worker_args'), 1)
    start = current.index('    if float(getattr(args, "stop_at_unix", float("inf"))) - time.time() <= 10.0:')
    end = current.index('    needs_two_candidates', start)
    text = replace_once(text, '    needs_two_candidates =', current[start:end]+'    needs_two_candidates =')
    marker = '    parser.add_argument("--no-write-rescue-disable-thinking", action="store_true")\n'
    text = replace_once(text, marker, marker+'    parser.add_argument("--rescue-capture-first-candidate", action=argparse.BooleanOptionalAction, default=None)\n')
    scheduler.write_text(text)
    for name in ('rlvr_harness_contract.py', 'rlvr_integrity.py', 'rlvr_eval_policy.py',
                 'rlvr_eval_capture.py', 'run_arc2_model_comparison_20260923.py'):
        shutil.copy2(REPO/'scripts'/name, output/'rlvr'/name)
    # Keep the old source-plan as historical provenance, never as an effective
    # command manifest: it described a different panel and compaction policy.
    parent = output/'harness/SOURCE_PLAN.json'
    parent.rename(output/'harness/PARENT_SOURCE_PLAN.json')
    parent.write_text(json.dumps({'purpose': 'corrected matched model evaluation',
        'effective_policy': POLICY, 'panel': 'existing public holdout30',
        'clock': '3600 seconds per arm, startup through cleanup',
        'concurrency': 15, 'historical_plan': 'PARENT_SOURCE_PLAN.json',
        'runtime_plan_and_commands_are_authoritative': True}, indent=2)+'\n')
    receipt = validate_evaluation_source(output/'harness')
    write_sums(output/'harness', 'SOURCE_SHA256SUMS')
    write_sums(output, 'SHA256SUMS')
    receipt['bundle_sha256'] = sha(output/'SHA256SUMS')
    receipt['changes'] = [str(p.relative_to(output)) for p in output.rglob('*') if p.is_file()
                          and (not (old/p.relative_to(output)).is_file() or sha(p) != sha(old/p.relative_to(output)))]
    (output.parent/'PREPARATION.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_sums(root, filename):
    paths = sorted(p for p in root.rglob('*') if p.is_file() and p != root/filename
                   and '__pycache__' not in p.parts and p.suffix != '.pyc')
    (root/filename).write_text(''.join(f'{sha(p)}  {p.relative_to(root)}\n' for p in paths))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    prepare(parser.parse_args().output)
