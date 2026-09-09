import json
import sqlite3
from src.modules.opencode_arc_runner import recover_opencode_reasoning


def test_reasoning_capture_reads_wal_and_isolates_current_session(tmp_path):
    root=tmp_path/'.local/share/opencode';root.mkdir(parents=True)
    connection=sqlite3.connect(root/'opencode.db')
    connection.execute('PRAGMA journal_mode=WAL')
    connection.execute('CREATE TABLE part (id TEXT,session_id TEXT,time_created INTEGER,data TEXT)')
    for row in [('a','old',1,{'type':'reasoning','text':'DO NOT REUSE'}),
                ('b','current',2,{'type':'reasoning','text':'current analysis'}),
                ('c','current',3,{'type':'text','text':'ordinary response'})]:
        connection.execute('INSERT INTO part VALUES (?,?,?,?)',(*row[:3],json.dumps(row[3])))
    connection.commit()
    result=recover_opencode_reasoning(tmp_path,{'current'})
    assert result['text']=='current analysis'
    assert result['token_count'] is None
    assert result['characters']==16
    assert recover_opencode_reasoning(tmp_path,set())['status']=='unavailable'
    connection.close()
