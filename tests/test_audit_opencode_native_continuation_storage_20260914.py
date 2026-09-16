import json
import sqlite3

from scripts.arc_opencode_compaction_continue import DEFAULT_CONTINUE
from scripts.audit_opencode_native_continuation_storage_20260914 import audit


def fixture(tmp_path, *, text=DEFAULT_CONTINUE, repeat_hook=False):
    run = tmp_path / 'run'
    scratch = run / 'text/pilot/scratch/scratch_task'
    database = scratch / '.local/share/opencode/opencode.db'
    database.parent.mkdir(parents=True)
    connection = sqlite3.connect(database)
    connection.execute('CREATE TABLE part (id TEXT, message_id TEXT, session_id TEXT, data TEXT)')
    connection.execute('INSERT INTO part VALUES (?, ?, ?, ?)', (
        'prt_1', 'msg_1', 'ses_1', json.dumps({
            'type': 'text', 'synthetic': True,
            'metadata': {'compaction_continue': True}, 'text': text,
        }),
    ))
    connection.commit()
    connection.close()
    event = json.dumps({
        'part_id': 'prt_1', 'message_id': 'msg_1', 'time': 1000,
        'action': 'replace_marked_default_continuation',
    })
    (scratch / 'compaction-continuation.jsonl').write_text(
        event + '\n' + (event + '\n' if repeat_hook else ''))
    (run / 'TERMINAL').touch()
    (run / 'BUDGET_RESULT.json').write_text(json.dumps({'terminal_marker_observed': True}))
    wire = tmp_path / 'wire.json'
    wire.write_text(json.dumps({
        'schema': 'opencode-native-continuation-wire-audit-v1',
        'first_exact_exposures': [{
            'continuation': 'arc_replacement', 'exact_text_part': True,
            'completed_upstream_200': True, 'session_id': 'ses_1',
            'request_sequence': 1, 'sequence': 1,
            'request_started_unix': 2.0, 'forwarded_body_sha256': 'digest',
        }],
    }))
    return run, wire


def test_persisted_marked_part_links_to_exact_forwarded_replacement(tmp_path):
    run, wire = fixture(tmp_path)
    result = audit(run, wire)
    assert result['journal_entries_with_persisted_parts'] == 1
    assert result['errors'] == []
    assert result['unambiguous_link_count'] == 1
    assert result['replacement_links'][0]['part_ids'] == ['prt_1']


def test_changed_persisted_part_rejects_link(tmp_path):
    run, wire = fixture(tmp_path, text='unmarked text')
    result = audit(run, wire)
    assert result['errors'][0]['issue'] == 'journal_part_not_exact_marked_default'
    assert result['unambiguous_link_count'] == 0


def test_repeated_hook_event_for_same_part_is_one_link(tmp_path):
    run, wire = fixture(tmp_path, repeat_hook=True)
    result = audit(run, wire)
    assert result['journal_entries_with_persisted_parts'] == 2
    assert result['replacement_links'][0]['eligible_marked_journal_events_before_request'] == 2
    assert result['replacement_links'][0]['eligible_distinct_marked_parts_before_request'] == 1
    assert result['unambiguous_link_count'] == 1
