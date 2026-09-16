"""Opt-in generic ARC-DSL files are protected like the training verifier."""
from argparse import Namespace
from pathlib import Path

import pytest

from scripts import eval_opencode_precommit_reconcile_arc2 as evaluator
from src.modules import opencode_arc_runner as harness


SOURCE = Path('/media/jcole75/8T/arc2026-cache/arc-dsl-generic-635de490')
TASK = {'train': [{'input': [[1, 0]], 'output': [[0, 1]]}], 'test': [{'input': [[1, 0]]}]}


def test_generic_dsl_is_opt_in_and_fixture_protected(tmp_path):
    if not SOURCE.is_dir():
        pytest.skip('pinned generic ARC-DSL source unavailable')
    workspace = tmp_path / 'scratch_demo'
    harness.seed_task_code_workspace(
        TASK, workspace, base_url='http://127.0.0.1:1', model_id='test',
        include_test_inputs=False,
    )
    evaluator.audit_seeded_workspace(TASK, workspace, prompt_only_test_inputs=True)
    assert evaluator.stage_optional_generic_arc_dsl(workspace, Namespace()) is None
    assert not (workspace / 'dsl.py').exists()

    receipt = evaluator.stage_optional_generic_arc_dsl(
        workspace, Namespace(generic_arc_dsl_source=SOURCE),
    )
    assert receipt['task_specific_solver_files_copied'] is False
    fixture = evaluator.create_host_fixture(workspace)
    assert set(evaluator.GENERIC_ARC_DSL_FILES).issubset(fixture['protected_files'])
    (workspace / 'dsl.py').write_text('# tampered\n')
    assert any(row['file'] == 'dsl.py' for row in evaluator.protected_fixture_mutations(workspace, fixture))


def test_partial_generic_dsl_fixture_is_rejected(tmp_path):
    workspace = tmp_path / 'scratch_demo'
    harness.seed_task_code_workspace(TASK, workspace, base_url='http://127.0.0.1:1', model_id='test')
    (workspace / 'dsl.py').write_text('# partial\n')
    with pytest.raises(RuntimeError, match='partial generic ARC-DSL fixture'):
        evaluator.create_host_fixture(workspace)
