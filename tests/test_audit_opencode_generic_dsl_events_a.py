"""Audit classifications must follow actual native tool destinations."""

from scripts.audit_opencode_generic_dsl_events_a_20260914 import is_solver_write, is_tests_execution


def test_native_writes_and_edits_to_exploration_file_are_not_solver_mutations():
    assert not is_solver_write("write", {"filePath": "/workspace/explore.py", "content": "solver.py"})
    assert not is_solver_write("edit", {"filePath": "/workspace/explore.py", "oldString": "solver.py"})
    assert not is_solver_write("write", {"content": "def transform(grid): pass"})
    assert is_solver_write("write", {"filePath": "/workspace/solver.py", "content": "def transform(grid): pass"})
    assert is_solver_write("edit", {"filePath": "/workspace/solver.py", "oldString": "pass"})


def test_training_verifier_execution_accepts_absolute_and_relative_paths():
    assert is_tests_execution('bash', {'command': 'python3 /workspace/tests.py'})
    assert is_tests_execution('bash', {'command': 'cd /workspace && python3 ./tests.py'})
    assert not is_tests_execution('bash', {'command': 'cat /workspace/tests.py'})
    assert not is_tests_execution('read', {'filePath': '/workspace/tests.py'})
