"""A search deadline must not be confused with subsequent rescoring time."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from arcsmith_nvarc_inference_receipts_20260926 import _RECEIPT_HELPERS


@pytest.mark.parametrize('search_finished,batch_finished,status', [
    (100.5, 102.0, 'completed'),
    (100.5, 701.0, 'completed'),
    (101.5, 102.0, 'timed_out'),
])
def test_deadline_uses_search_completion_before_optional_rescoring(
    tmp_path, search_finished, batch_finished, status,
):
    clock = [100.0]
    scope = {
        'os': os, 'time': SimpleNamespace(time=lambda: clock[0]),
        'CFG': SimpleNamespace(INFERENCE_HEALTH_DIR=str(tmp_path)),
    }
    exec(compile(_RECEIPT_HELPERS, 'inline-inference-receipts', 'exec'), scope)
    receipt = scope['_NvarcInferenceBatchReceipt'](0, ['task'], 'task', 0, ['task_0.view0'], {})
    with receipt:
        receipt.mark_inference_started(1.6, deadline=101.0)
        clock[0] = search_finished
        receipt.mark_result([], deadline=101.0)
        # Rescoring is optional and can use the remaining group budget. Its
        # completion time must not retroactively mark decoding as interrupted.
        clock[0] = batch_finished
    saved = json.loads(Path(receipt.path).read_text())
    assert saved['status'] == status
    assert saved['inference_finished_unix'] == search_finished
    assert saved['finished_unix'] == batch_finished
    assert saved['completed_count'] == (1 if status == 'completed' else 0)
