import hashlib
import json
from pathlib import Path
import sqlite3
import time

import pytest

from src.modules.opencode_reasoning_candidates import (
    CompletedCandidateObserver, complete_transforms, completed_candidates, disposable_database,
)


SOURCE = "def transform(grid):\n    return [row[:] for row in grid]\n"


def database(path):
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE message (id TEXT,session_id TEXT,time_created INTEGER,data TEXT)")
    connection.execute("CREATE TABLE part (id TEXT,message_id TEXT,session_id TEXT,time_created INTEGER,time_updated INTEGER,data TEXT)")
    return connection


def insert(connection, *, message="m1", session="s1", complete=3000, end=2900,
           updated=2950, role="assistant", text=None):
    connection.execute("INSERT INTO message VALUES (?,?,?,?)", (
        message, session, 1000, json.dumps({"role": role, "finish": "length",
                                          "time": {"created": 1000, "completed": complete}})))
    connection.execute("INSERT INTO part VALUES (?,?,?,?,?,?)", (
        "p-" + message, message, session, 2000, updated,
        json.dumps({"type": "reasoning", "time": {"start": 2000, "end": end},
                    "text": text if text is not None else "```python\n" + SOURCE + "```\n"})))
    connection.commit()


def read(connection, **kw):
    return completed_candidates(connection, session_ids={"s1"},
                                observed_unix=3.1, cutoff_unix=4, **kw)


def test_completed_length_boundary_keeps_original_source_and_hash():
    connection = database(":memory:")
    insert(connection)
    [candidate] = read(connection, message_ids={"m1"})
    assert candidate["source"] == SOURCE
    assert candidate["source_sha256"] == hashlib.sha256(SOURCE.encode()).hexdigest()
    assert candidate["message_completed_unix"] == 3
    assert candidate["finish_reason"] == "length"
    assert candidate["observed_unix"] == 3.1


@pytest.mark.parametrize("override", [
    {"complete": None}, {"end": None}, {"complete": 3200}, {"updated": 3050},
    {"end": 3050}, {"role": "user"}, {"session": "unobserved-helper"},
])
def test_rejects_incomplete_future_mutated_and_other_session_parts(override):
    connection = database(":memory:")
    insert(connection, **override)
    assert read(connection) == []


def test_boundary_and_run_cutoff_are_both_required():
    connection = database(":memory:")
    insert(connection)
    assert read(connection, message_ids={"other-message"}) == []
    assert completed_candidates(connection, session_ids={"s1"}, observed_unix=4.1,
                                cutoff_unix=4) == []


def test_no_assembly_from_partial_fences_or_nested_functions():
    assert complete_transforms("```python\n" + SOURCE) == []
    assert complete_transforms("```python\ndef transform(grid):\n```\n") == []
    assert complete_transforms("```python\ndef outer():\n    def transform(grid): return grid\n```\n") == []
    assert complete_transforms("```python\n" + SOURCE + "```\n", max_source_bytes=8) == []


def test_disposable_wal_read_preserves_every_original_byte(tmp_path):
    path = tmp_path / "opencode.db"
    connection = database(path)
    connection.execute("PRAGMA journal_mode=WAL")
    insert(connection)
    files = [p for p in tmp_path.iterdir() if p.is_file()]
    before = {p.name: p.read_bytes() for p in files}
    assert "opencode.db-wal" in before
    with disposable_database(path) as copied:
        assert len(read(copied)) == 1
    assert {p.name: p.read_bytes() for p in files} == before
    connection.close()


def finish_event():
    return json.dumps({"type":"step_finish","timestamp":3001,"sessionID":"s1",
                       "part":{"messageID":"m1","sessionID":"s1"}}).encode()+b"\n"


def test_live_observer_retries_db_race_and_sink_failure_without_duplicate_delivery(tmp_path):
    path=tmp_path/'live.db'; connection=database(path); insert(connection,complete=None)
    events=tmp_path/'events.jsonl'; raw=finish_event(); events.write_bytes(raw[:30])
    calls=[]
    def sink(source,event):
        calls.append((source,event))
        if len(calls)==1:raise OSError('temporary publication failure')
        return True  # This must not terminate or otherwise control the model.
    observer=CompletedCandidateObserver(path,sink,cutoff_unix=4,clock=lambda:3.5)
    assert observer.poll(events,observed_unix=3.1) is None
    events.write_bytes(raw)
    observer.poll(events,observed_unix=3.2)
    assert calls==[] and observer.pending=={'m1':'s1'}
    connection.execute('UPDATE message SET data=?',
        (json.dumps({'role':'assistant','time':{'completed':3000},'finish':'length'}),))
    connection.commit()
    observer.poll(events,observed_unix=3.3)
    assert observer.pending=={'m1':'s1'}
    observer.poll(events,observed_unix=3.4)
    observer.poll(events,observed_unix=3.5)
    assert len(calls)==2 and observer.pending=={}
    assert [row['enqueue_status'] for row in observer.journal]==['failed','accepted']
    assert calls[-1][0]==SOURCE.encode()
    assert calls[-1][1]['stage_returned_at_observation'] is False
    connection.close()


def test_live_observer_never_delivers_after_run_cutoff(tmp_path):
    path=tmp_path/'live.db'; connection=database(path); insert(connection)
    events=tmp_path/'events.jsonl'; events.write_bytes(finish_event())
    calls=[]
    observer=CompletedCandidateObserver(path,lambda *args:calls.append(args),cutoff_unix=3,clock=lambda:3.1)
    observer.poll(events,observed_unix=3.1)
    assert calls==[]
    connection.close()


def test_db_or_publication_delay_cannot_claim_in_budget_delivery(tmp_path):
    path=tmp_path/'live.db'; connection=database(path); insert(connection)
    events=tmp_path/'events.jsonl'; events.write_bytes(finish_event()); calls=[]
    observer=CompletedCandidateObserver(path,lambda *args:calls.append(args),cutoff_unix=4,clock=lambda:4.1)
    observer.poll(events,observed_unix=3.1)
    assert calls==[] and observer.journal[0]['enqueue_status']=='skipped_run_cutoff'
    times=iter([3.9,4.1])
    observer=CompletedCandidateObserver(path,lambda *args:calls.append(args),cutoff_unix=4,clock=lambda:next(times))
    observer.poll(events,observed_unix=3.1)
    assert observer.journal[0]['enqueue_status']=='published_after_cutoff_ineligible'
    connection.close()


def test_real_runner_captures_before_exit_without_stopping_or_writing_solver(tmp_path):
    from src.modules import opencode_arc_runner as runner
    db=tmp_path/'.local/share/opencode/opencode.db'; db.parent.mkdir(parents=True)
    connection=database(db); insert(connection); connection.close()
    binary=tmp_path/'fake-opencode'
    binary.write_text('#!/usr/bin/env python3\nimport json,time\nfrom pathlib import Path\n'
        + 'print('+repr(finish_event().decode().strip())+',flush=True)\n'
        + 'time.sleep(1.1)\nPath("finished").write_text("normal exit")\n')
    binary.chmod(0o755)
    solver=tmp_path/'solver.py'; solver.write_text('original unwritten stub')
    calls=[]
    def sink(source,event):
        assert not (tmp_path/'finished').exists()
        calls.append((source,event))
        return True
    result,_,_=runner.run_opencode_agent(tmp_path,base_url='http://localhost:1',
        model='llama.cpp/test',timeout_s=5,opencode_bin=str(binary),sandbox=False,
        bwrap_bin='bwrap',prompt='unchanged task',completed_candidate_sink=sink,
        completed_candidate_cutoff_unix=time.time()+5)
    assert result['returncode']==0 and result['stop_reason'] is None
    assert (tmp_path/'finished').read_text()=='normal exit'
    assert len(calls)==1 and calls[0][0]==SOURCE.encode()
    assert solver.read_text()=='original unwritten stub'
    assert result['completed_candidate_capture']['errors']==[]
    assert result['completed_candidate_capture']['journal'][0]['stage_returned_at_observation'] is False
