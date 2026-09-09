import json
from types import SimpleNamespace

import pytest

from scripts import smoke_landlock_rlm_native_opencode_l4_20260908 as canary


@pytest.mark.parametrize('content,error,budget_count', [
    ('', None, '0'),
    ('', 'PermissionError: direct endpoint denied', '0'),
    ('ok', None, '0'),
])
def test_helper_smoke_rejects_empty_or_unbudgeted_success(
    tmp_path, monkeypatch, content, error, budget_count
):
    budget = tmp_path / 'budget'
    budget.write_text(budget_count)
    reply = {'stdout': json.dumps({'content': content, 'error': error, 'finish_reason': 'stop'}),
             'error': None}
    monkeypatch.setattr(canary, 'build_landlock_sandbox_command', lambda **kwargs: ['mock'])
    monkeypatch.setattr(canary.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(
        returncode=0, stdout=json.dumps(reply), stderr=''))
    with pytest.raises(RuntimeError):
        canary._run_repl_helper(tmp_path, SimpleNamespace(port=1234), budget, 1235)
