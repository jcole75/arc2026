"""Protect a paired audit against concurrent request arrival order and drift."""
import importlib.util
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[1] / 'scripts/verify_opencode_c15_tool_visibility_payload_20260914.py'
SPEC = importlib.util.spec_from_file_location('tool_visibility_gate', PATH)
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)


def row(task, payload):
    return {'first_user_sha256': task, 'payload_without_tools_sha256': payload}


def test_concurrent_arrival_order_does_not_change_task_matching():
    left = [row('task-a', 'payload-a'), row('task-b', 'payload-b')]
    right = [row('task-b', 'payload-b'), row('task-a', 'payload-a')]
    pairs = GATE.matched_initial_requests(left, right)
    assert len(pairs) == 2
    assert all(a['first_user_sha256'] == b['first_user_sha256'] for a, b in pairs)


def test_matching_still_rejects_non_tool_payload_drift():
    with pytest.raises(ValueError, match='differs beyond tool visibility'):
        GATE.matched_initial_requests([row('task-a', 'old')], [row('task-a', 'changed')])


def test_missing_matching_task_is_pending_not_success():
    with pytest.raises(ValueError, match='no identical initial task prompts'):
        GATE.matched_initial_requests([row('task-a', 'a')], [row('task-b', 'b')])
