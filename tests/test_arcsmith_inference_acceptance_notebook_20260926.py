"""Run the notebook's actual acceptance and clock cells on CPU fixtures."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from arcsmith_nvarc_inference_receipts_20260926 import patch_arc_solver_source  # noqa: E402
from arcsmith_repl_deadline_20260926 import patch_repl_idle_timeout  # noqa: E402
import repair_arcsmith_inference_acceptance_20260926 as repair  # noqa: E402


def load_test(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tests' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def candidate():
    return repair.build(json.loads(repair.DEFAULT_SOURCE.read_text()),
                        patch_arc_solver_source, patch_repl_idle_timeout)


def test_actual_clock_cells_accept_changed_solver_and_manifest(candidate, tmp_path):
    clock_test = load_test('test_arcsmith_execution_repair_20260926')
    for public in (True, False):
        result = clock_test._execute_clock_gate(candidate, tmp_path / str(public), public=public)
        assert result['rejected'] is False


@pytest.mark.parametrize('damage', [None, 'empty_candidate', 'inference_missing',
                                   'inference_error', 'inference_timeout', 'inference_cap_possible',
                                   'partial_batch', 'one_view_missing',
                                   'duplicate_view', 'primary_changed', 'missing_health',
                                   'stale_receipt', 'invalid_receipt_time', 'future_receipt'])
def test_actual_embedded_acceptance_cell(candidate, tmp_path, monkeypatch, damage):
    text = next(repair.source(c) for c in candidate['cells']
                if 'def finish_inline_acceptance(' in repair.source(c))
    tree = ast.parse(text)
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
            and target.id == 'INLINE_VALIDATION_INFO' for target in node.targets))]
    scope = {}
    exec(compile(tree, 'frozen-notebook-public-acceptance', 'exec'), scope)
    test = load_test('test_arcsmith_public_eval_acceptance_20260925')
    monkeypatch.setattr(test, 'acceptance', SimpleNamespace(**scope))
    test.test_component_scoring_and_real_acceptance_failures(tmp_path, monkeypatch, damage)


def test_inference_algorithm_and_hidden_settings_preserved(candidate):
    original = json.loads(repair.DEFAULT_SOURCE.read_text())

    def cell_body(notebook, suffix):
        return next(repair.source(c).split('\n', 1)[1] for c in notebook['cells']
                    if repair.source(c).startswith('%%writefile ')
                    and repair.source(c).splitlines()[0].endswith(suffix))

    old = cell_body(original, 'arc_solver.py')
    new = cell_body(candidate, 'arc_solver.py')
    for name in ('turbo_dfs', 'inference_turbo_dfs', 'make_train_args', 'compute_model_aug_scores'):
        assert repair.function(old, name) == repair.function(new, name)
    assert cell_body(original, 'settings.py') == cell_body(candidate, 'settings.py')
    old_runner = next(repair.source(c) for c in original['cells']
                      if 'def runner_command(' in repair.source(c)
                      and not repair.source(c).startswith('%%writefile '))
    new_runner = next(repair.source(c) for c in candidate['cells']
                      if 'def runner_command(' in repair.source(c)
                      and not repair.source(c).startswith('%%writefile '))
    assert repair.function(old_runner, 'runner_command') == repair.function(new_runner, 'runner_command')
