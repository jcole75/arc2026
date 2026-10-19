"""Rescue must share elapsed task time, not forfeit unused primary time."""
import argparse
import ast
import copy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_functions(path, names, clock):
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    namespace = dict(argparse=argparse, copy=copy, math=math, time=clock)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


@pytest.mark.parametrize('elapsed,configured,expected', [
    (40, float('inf'), 250),  # Return unused primary time to rescue.
    (225, float('inf'), 65),  # Full primary stage still preserves rescue.
    (290, float('inf'), 0),   # Host finalization remains inside the envelope.
    (310, float('inf'), 0),
    (40, 60, 60),            # An explicit finite rescue cap remains a cap.
    (275, 60, 15),
    (40, 0, 0),
])
def test_actual_remaining_time_controls_rescue(elapsed, configured, expected):
    clock = SimpleNamespace(time=lambda: 700.0)
    scheduler = load_functions(ROOT/'scripts/run_nvarc_opencode_fallback.py',
                               ['_bounded_worker_args'], clock)
    evaluator = load_functions(ROOT/'scripts/eval_opencode_precommit_reconcile_arc2.py',
                               ['available_no_write_rescue_seconds'], clock)
    args = argparse.Namespace(stop_at_unix=1010.0, task_budget_seconds=300.0,
                              stage_timeout=float('inf'), no_task_timeout=True,
                              no_write_rescue_timeout=configured)
    worker = scheduler['_bounded_worker_args'](args, 'http://localhost:1')
    assert worker.stage_timeout + worker.no_write_rescue_timeout <= 300
    assert evaluator['available_no_write_rescue_seconds'](
        worker, 700 + worker.task_budget_seconds, now=700 + elapsed) == expected
    assert args.no_write_rescue_timeout == configured


def test_no_enclosing_deadline_retains_static_scheduler_limit():
    evaluator = load_functions(ROOT/'scripts/eval_opencode_precommit_reconcile_arc2.py',
                               ['available_no_write_rescue_seconds'], SimpleNamespace(time=lambda: 700))
    args = argparse.Namespace(no_write_rescue_timeout=75,
                              configured_no_write_rescue_timeout=float('inf'))
    assert evaluator['available_no_write_rescue_seconds'](args, None) == 75


def test_legacy_direct_caller_keeps_explicit_rescue_cap():
    evaluator = load_functions(ROOT/'scripts/eval_opencode_precommit_reconcile_arc2.py',
                               ['available_no_write_rescue_seconds'], SimpleNamespace(time=lambda: 700))
    assert evaluator['available_no_write_rescue_seconds'](
        argparse.Namespace(no_write_rescue_timeout=75), 1000) == 75


@pytest.mark.parametrize('remaining', [0.5, 1, 10, 45, 59, 60, 90])
def test_late_queue_worker_retains_its_shortened_deadline(remaining):
    clock = SimpleNamespace(time=lambda: 700.0)
    scheduler = load_functions(ROOT/'scripts/run_nvarc_opencode_fallback.py',
                               ['_bounded_worker_args'], clock)
    evaluator = load_functions(ROOT/'scripts/eval_opencode_precommit_reconcile_arc2.py',
                               ['validated_code_only_task_budget'], clock)
    config = argparse.Namespace(stop_at_unix=710 + remaining, task_budget_seconds=3600,
                                stage_timeout=float('inf'), no_task_timeout=True,
                                no_write_rescue_timeout=float('inf'))
    worker = scheduler['_bounded_worker_args'](config, 'http://localhost:1')
    assert evaluator['validated_code_only_task_budget'](worker) == remaining
    assert worker.stage_timeout + worker.no_write_rescue_timeout <= remaining
    assert config.task_budget_seconds == 3600


def test_expired_queue_budget_is_not_rounded_up():
    clock = SimpleNamespace(time=lambda: 700.0)
    scheduler = load_functions(ROOT/'scripts/run_nvarc_opencode_fallback.py',
                               ['_bounded_worker_args'], clock)
    worker = scheduler['_bounded_worker_args'](argparse.Namespace(
        stop_at_unix=705.0, task_budget_seconds=3600,
        stage_timeout=float('inf'), no_write_rescue_timeout=float('inf')), 'local')
    assert worker.task_budget_seconds == worker.stage_timeout == worker.no_write_rescue_timeout == 0


@pytest.mark.parametrize('overrides', [
    {},
    {'configured_task_budget_seconds': 3600},
    {'configured_task_budget_seconds': 3600, 'scheduler_deadline_clamped': True},
    {'configured_task_budget_seconds': 3600, 'scheduler_deadline_clamped': True,
     'scheduler_remaining_seconds_at_dispatch': 20},
])
def test_direct_short_budget_cannot_claim_unverified_scheduler_clamp(overrides):
    evaluator = load_functions(ROOT/'scripts/eval_opencode_precommit_reconcile_arc2.py',
                               ['validated_code_only_task_budget'], SimpleNamespace(time=lambda: 700))
    with pytest.raises(ValueError):
        evaluator['validated_code_only_task_budget'](
            argparse.Namespace(task_budget_seconds=45, **overrides))
