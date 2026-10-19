"""Model identity contract shared by the RL server and OpenCode harness."""

import os
import argparse
import ast
import copy
import math
import time
from pathlib import Path


HARNESS_MODEL_ID = os.environ.get("ARC2_RLVR_HARNESS_MODEL_ID", "qwen38-nvfp4")
BASE_MODEL_ID = os.environ.get("ARC2_RLVR_BASE_MODEL_ID", "qwen38-rlvr-base")


def vllm_identity_args(adapter: Path) -> list[str]:
    """Expose the current LoRA under the exact ID pinned by the harness."""
    return [
        "--served-model-name", BASE_MODEL_ID,
        "--lora-modules", f"{HARNESS_MODEL_ID}={adapter}",
    ]


def validate_scheduler_contract(source: Path):
    """Exercise the frozen scheduler's budget function before reserving the GPU."""
    code = (source / 'scripts/run_nvarc_opencode_fallback.py').read_text()
    functions = [node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef)
                 and node.name == '_bounded_worker_args']
    if len(functions) != 1:
        raise ValueError('missing scheduler budget contract')
    namespace = dict(argparse=argparse, copy=copy, math=math, time=time)
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<frozen scheduler budget>', 'exec'), namespace)
    for deadline in (float('inf'), time.time() + 300):
        config = argparse.Namespace(stop_at_unix=deadline, stage_timeout=float('inf'),
            no_task_timeout=True, no_write_rescue_timeout=float('inf'), task_budget_seconds=300)
        actual = namespace['_bounded_worker_args'](config, 'http://127.0.0.1:1')
        if not (0 < actual.stage_timeout < 300 and 0 < actual.no_write_rescue_timeout <= 300
                and actual.stage_timeout + actual.no_write_rescue_timeout <= 300.001):
            raise ValueError('frozen scheduler disables rescue or exceeds the task budget')
        if getattr(actual, 'configured_no_write_rescue_timeout', None) != float('inf'):
            raise ValueError('frozen scheduler loses the configured rescue ceiling')
    evaluator_code = (source / 'scripts/eval_opencode_precommit_reconcile_arc2.py').read_text()
    evaluator_nodes = ast.parse(evaluator_code).body
    helper_names = {'available_no_write_rescue_seconds', 'validated_code_only_task_budget'}
    helpers = [node for node in evaluator_nodes if isinstance(node, ast.FunctionDef)
               and node.name in helper_names]
    entries = [node for node in evaluator_nodes if isinstance(node, ast.FunctionDef)
               and node.name == 'evaluate_code_only_task']
    if len(helpers) != 2 or len(entries) != 1 or not any(
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == 'available_no_write_rescue_seconds'
            for node in ast.walk(entries[0])):
        raise ValueError('frozen evaluator lacks rescue reclaim or late-dispatch budget validation')
    if not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id == 'validated_code_only_task_budget'
               for node in ast.walk(entries[0])):
        raise ValueError('frozen evaluator bypasses late-dispatch budget validation')
    exec(compile(ast.Module(body=helpers, type_ignores=[]), '<frozen rescue allowance>', 'exec'), namespace)
    allowance = namespace['available_no_write_rescue_seconds']
    # A primary returning after 40 seconds must leave 250 of a 300-second
    # envelope (10 seconds reserved for host finalization), not only 75.
    if not math.isclose(allowance(actual, 1000.0, now=740.0), 250.0):
        raise ValueError('frozen evaluator strands unused primary time')
    if not math.isclose(allowance(actual, 1000.0, now=999.0), 0.0):
        raise ValueError('frozen rescue can exceed the enclosing deadline')
    late = argparse.Namespace(stop_at_unix=time.time() + 55, stage_timeout=float('inf'),
        no_task_timeout=True, no_write_rescue_timeout=float('inf'), task_budget_seconds=3600)
    late_worker = namespace['_bounded_worker_args'](late, 'http://127.0.0.1:1')
    budget = namespace['validated_code_only_task_budget'](late_worker)
    if not 0 < budget < 60 or late_worker.stage_timeout + late_worker.no_write_rescue_timeout > budget + 0.001:
        raise ValueError('frozen scheduler rejects or extends a late-dispatched task')
    try:
        namespace['validated_code_only_task_budget'](argparse.Namespace(task_budget_seconds=45))
    except ValueError:
        pass
    else:
        raise ValueError('frozen evaluator accepts an unreceipted short task configuration')
