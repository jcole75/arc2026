import json
import sqlite3

from audit_rlm_context_cost import build_report


def test_context_cost_deduplicates_queries_and_scopes_sessions(tmp_path):
    workspace = tmp_path / 'scratch_t'
    database = workspace / '.local/share/opencode/opencode.db'
    database.parent.mkdir(parents=True)
    with sqlite3.connect(database) as connection:
        for table in ('message', 'part'):
            connection.execute(f'CREATE TABLE {table} (id TEXT, session_id TEXT, time_created INTEGER, data TEXT)')
        values = [
            ('one', 'wanted', {'role': 'assistant', 'agent': 'build', 'tokens': {'input': 10, 'output': 5},
                               'time': {'created': 1000, 'completed': 3000}, 'finish': 'tool-calls'}),
            ('two', 'wanted', {'role': 'assistant', 'agent': 'compaction', 'tokens': {'input': 20, 'output': 2},
                               'time': {'created': 3000, 'completed': 4000}, 'finish': 'stop'}),
            ('three', 'wanted', {'role': 'assistant', 'agent': 'build'}),
            ('unrelated', 'other', {'role': 'assistant', 'agent': 'compaction', 'tokens': {'input': 999}}),
        ]
        for identifier, session, value in values:
            connection.execute('INSERT INTO message VALUES (?,?,?,?)', (identifier, session, 0, json.dumps(value)))
        connection.execute('INSERT INTO part VALUES (?,?,?,?)', ('p', 'wanted', 0, json.dumps({'type': 'compaction'})))
    row = {'task_id': 't', 'workspace': str(workspace), 'seconds': 4, 'training_ok_final': True,
           'stages': [{'session_id': 'wanted'}]}
    path = tmp_path / 'records.json'
    path.write_text(json.dumps({'records': [{**row, 'test_index': 0}, {**row, 'test_index': 1}]}))
    report = build_report(path)
    assert report['task_count'] == 1
    assert report['query_records'] == 2
    assert report['totals']['compaction_events'] == 1
    assert report['totals']['compaction']['input_tokens'] == 20
    assert report['totals']['solver']['input_tokens'] == 10
    assert report['totals']['solver']['missing_token_messages'] == 1
    assert report['totals']['solver']['message_wall_seconds_sum'] == 2
