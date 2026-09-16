import json
from pathlib import Path
import sqlite3

import pytest

from scripts.summarize_openai_http_capture import summarize


def workspace(root: Path, task_id: str, session_id: str) -> None:
    db = root / f'scratch_{task_id}/.local/share/opencode/opencode.db'
    db.parent.mkdir(parents=True)
    connection = sqlite3.connect(db)
    connection.execute('CREATE TABLE session (id text PRIMARY KEY)')
    connection.execute('INSERT INTO session VALUES (?)', (session_id,))
    connection.commit()
    connection.close()


def capture(root: Path, sequence: int, session_id: str, usage=None,
            *, complete=True) -> None:
    directory = root / f'{sequence:06d}_post_test'
    directory.mkdir(parents=True)
    (directory / 'request.json').write_text(json.dumps({
        'headers': [['x-session-affinity', session_id],
                    ['X-Session-ID', session_id]],
    }))
    (directory / 'result.json').write_text(json.dumps({'complete': complete}))
    if usage is not None:
        body = {'usage': {'prompt_tokens': usage[0],
                          'completion_tokens': usage[1],
                          'total_tokens': sum(usage)}}
        (directory / 'response.body').write_text(
            'data: ' + json.dumps(body) + '\n\ndata: [DONE]\n')


def test_interleaved_requests_are_attributed_by_session(tmp_path: Path) -> None:
    captures, scratch = tmp_path / 'capture', tmp_path / 'scratch'
    workspace(scratch, 'task_a', 'session-a')
    workspace(scratch, 'task_b', 'session-b')
    capture(captures, 1, 'session-a', (10, 2))
    capture(captures, 2, 'session-b', (20, 3))
    capture(captures, 3, 'session-a', (30, 4))
    capture(captures, 4, 'session-b', complete=False)

    result = summarize(captures, returned_tasks=1, scratch_root=scratch)

    assert result['schema'] == 'openai-http-capture-token-summary-v2'
    assert result['total_tokens'] == 69
    assert result['responses_without_complete_usage'] == 1
    assert result['per_task_attribution_available'] is True
    assert result['per_task_usage_is_lower_bound'] is True
    assert result['per_task_usage']['task_a'] == {
        'session_ids': ['session-a'], 'requests': 2,
        'completed_responses_with_usage': 2,
        'responses_without_complete_usage': 0,
        'input_tokens': 40, 'output_tokens': 6, 'total_tokens': 46,
    }
    assert result['per_task_usage']['task_b']['total_tokens'] == 23
    assert result['per_task_usage']['task_b'][
        'responses_without_complete_usage'] == 1
    assert result['session_mapping']['unassigned_request_ids'] == []


def test_unknown_session_is_reported_unassigned(tmp_path: Path) -> None:
    captures, scratch = tmp_path / 'capture', tmp_path / 'scratch'
    workspace(scratch, 'task_a', 'session-a')
    capture(captures, 1, 'session-other', (10, 2))

    result = summarize(captures, scratch_root=scratch)

    assert result['per_task_attribution_available'] is False
    assert result['unassigned_usage'] == {
        'input_tokens': 10, 'output_tokens': 2, 'total_tokens': 12,
        'responses_without_complete_usage': 0,
    }
    assert result['session_mapping']['unassigned_request_ids'] == [
        '000001_post_test']


def test_conflicting_session_headers_are_rejected(tmp_path: Path) -> None:
    captures, scratch = tmp_path / 'capture', tmp_path / 'scratch'
    workspace(scratch, 'task_a', 'session-a')
    directory = captures / '000001_post_test'
    directory.mkdir(parents=True)
    (directory / 'request.json').write_text(json.dumps({
        'headers': [['x-session-affinity', 'session-a'],
                    ['x-session-id', 'session-b']],
    }))

    with pytest.raises(ValueError, match='conflicting session headers'):
        summarize(captures, scratch_root=scratch)
