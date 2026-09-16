#!/usr/bin/env python3
"""Audit the frozen rescue-only arm's argument, capture, and exporter contract."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
SOURCE_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1'
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_only_seed20260910_20260915_v1'
SOURCE = RUNS / f'{SOURCE_ID}_prepared/bundle'
TARGET = RUNS / f'{RUN_ID}_prepared/bundle'
PREPARATION = ROOT / 'docs/experiments/opencode_c15_rescue_only_preparation_20260915.json'
OUT = ROOT / 'docs/experiments/opencode_c15_rescue_only_contract_audit_20260915.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def function_text(path: Path, name: str) -> str:
    text = path.read_text()
    tree = ast.parse(text)
    node = next(item for item in tree.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                and item.name == name)
    lines = text.splitlines(keepends=True)
    return ''.join(lines[node.lineno - 1:node.end_lineno])


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    prepared = json.loads(PREPARATION.read_text())
    argv = list(prepared['generation_argv'])
    source_files = {path.relative_to(SOURCE).as_posix() for path in SOURCE.rglob('*') if path.is_file()}
    target_files = {path.relative_to(TARGET).as_posix() for path in TARGET.rglob('*') if path.is_file()}
    if source_files != target_files:
        raise ValueError('bundle inventories differ')
    changed = sorted(name for name in source_files if sha(SOURCE / name) != sha(TARGET / name))
    expected_changed = sorted([
        'PLAN.json', 'SHA256SUMS',
        'scripts/eval_opencode_precommit_reconcile_arc2.py',
        'scripts/run_nvarc_opencode_fallback.py',
        'scripts/run_rlm_vision_pair.py',
    ])
    if changed != expected_changed:
        raise ValueError(f'unexpected changed files: {changed}')

    source_eval = SOURCE / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    target_eval = TARGET / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    unchanged_functions = {}
    for name in ('run_stage', 'execute_task_solver', '_finalize_submission_attempts'):
        source_text = function_text(source_eval, name)
        target_text = function_text(target_eval, name)
        unchanged_functions[name] = {
            'identical': source_text == target_text,
            'sha256': hashlib.sha256(target_text.encode()).hexdigest(),
        }
        if source_text != target_text:
            raise ValueError(f'{name} changed')

    sys.path.insert(0, str(TARGET / 'scripts'))
    old_argv = sys.argv
    try:
        fallback = load(TARGET / 'scripts/run_nvarc_opencode_fallback.py', 'rescue_only_fallback_audit')
        sys.argv = [argv[2], *argv[3:]]
        parsed = fallback.parse_args()
        protocol = load(target_eval, 'rescue_only_protocol_audit')
    finally:
        sys.argv = old_argv
        sys.path.pop(0)
    if parsed.disable_first_candidate_thinking_repair is not True:
        raise ValueError('repair-disable flag did not reach parsed task arguments')
    if not math.isinf(parsed.no_write_rescue_timeout):
        raise ValueError('rescue timeout changed')
    if parsed.no_write_rescue_disable_thinking is not True:
        raise ValueError('rescue thinking policy changed')
    if parsed.stop_on_training_pass is not True:
        raise ValueError('training-pass stop changed')
    parsed.stop_at_unix = float('inf')
    bounded = fallback._bounded_worker_args(parsed, 'http://127.0.0.1:8043')
    if bounded.disable_first_candidate_thinking_repair is not True:
        raise ValueError('repair-disable flag was lost at worker dispatch')

    candidate = {'captured': True, 'training_passed': False, 'source_sha256': 'candidate'}
    control = argparse.Namespace(disable_first_candidate_thinking_repair=False)
    treatment = argparse.Namespace(disable_first_candidate_thinking_repair=True)
    if not protocol.should_run_first_candidate_thinking_repair(control, candidate):
        raise ValueError('control no longer enters repair')
    if protocol.should_run_first_candidate_thinking_repair(treatment, candidate):
        raise ValueError('treatment still enters repair')
    if candidate != {'captured': True, 'training_passed': False, 'source_sha256': 'candidate'}:
        raise ValueError('gate mutated candidate')

    source_plan = json.loads((SOURCE / 'PLAN.json').read_text())
    target_plan = json.loads((TARGET / 'PLAN.json').read_text())
    allowed_plan_changes = {
        'run_id', 'experiment', 'remote_output', 'remote_bundle', 'container', 'predecessor',
        'source_run_id', 'dispatch_status', 'disable_first_candidate_thinking_repair',
        'purpose', 'comparison_scope', 'comparison_limit',
    }
    plan_differences = sorted(key for key in set(source_plan) | set(target_plan)
                              if source_plan.get(key) != target_plan.get(key))
    if set(plan_differences) - allowed_plan_changes:
        raise ValueError(f'unexpected plan drift: {plan_differences}')

    receipt = {
        'schema': 'opencode-c15-rescue-only-contract-audit-v1',
        'status': 'local_contract_verified_not_dispatched_or_scored',
        'source_run_id': SOURCE_ID,
        'run_id': RUN_ID,
        'bundle_inventory_equal': True,
        'changed_files': changed,
        'plan_differences': plan_differences,
        'only_generated_command_difference': '--disable-first-candidate-thinking-repair',
        'parsed_arguments': {
            'disable_first_candidate_thinking_repair': parsed.disable_first_candidate_thinking_repair,
            'no_write_rescue_timeout': 'inf',
            'no_write_rescue_disable_thinking': parsed.no_write_rescue_disable_thinking,
            'stop_on_training_pass': parsed.stop_on_training_pass,
        },
        'worker_argument_preserved': True,
        'candidate_boundary_fixture': {
            'candidate_unchanged': True,
            'control_enters_repair': True,
            'treatment_enters_repair': False,
        },
        'unchanged_functions': unchanged_functions,
        'candidate_capture_changed': False,
        'host_execution_and_exporter_changed': False,
        'query_labels_deployed': False,
        'limit': ('Local source, command and deterministic boundary evidence. Live batching, capture identity, '
                  'slot release, score and replication remain unobserved.'),
    }
    OUT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(OUT)


if __name__ == '__main__':
    main()
