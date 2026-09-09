import json,os,signal,subprocess,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from arc_training_repl import _configured_cell_seconds, namespace, state_snapshot
SCRIPT=Path(__file__).resolve().parents[1]/'scripts/arc_training_repl.py'


def test_repl_helper_cell_allowance_tracks_wall_policy_and_task_deadline():
    assert _configured_cell_seconds({'helper_enabled': True}, now=100) == 100
    assert _configured_cell_seconds({'helper_enabled': True, 'helper_wall_seconds': 180}, now=100) == 190
    assert _configured_cell_seconds(
        {'helper_enabled': True, 'helper_wall_seconds': None, 'deadline_unix': 250}, now=100
    ) == 155
    assert _configured_cell_seconds(
        {'helper_enabled': True, 'helper_wall_seconds': None, 'deadline_unix': None}, now=100
    ) is None
    assert _configured_cell_seconds({}, now=100) == 10

def test_repl_retains_arrays_and_recovers_after_cell_error(tmp_path):
    (tmp_path/'arc_data.json').write_text(json.dumps({'train':[{'input':[[1,2]],'output':[[2,1]]}],'test':[]}))
    def cell(code):
        r=subprocess.run([sys.executable,str(SCRIPT)],cwd=tmp_path,input=code,text=True,capture_output=True,check=True,timeout=20)
        return json.loads(r.stdout)
    try:
        assert cell("x = train[0]['input']; x[0][0]")['stdout']=='1\n'
        assert cell('sum(x[0])')['stdout']=='3\n'
        assert 'ZeroDivisionError' in cell('1/0')['error']
        assert cell('len(x)')['stdout']=='1\n'
        assert len(cell("print('a'*30000)")['stdout'])==24000
        assert len((tmp_path/'training_repl_journal.jsonl').read_text().splitlines())==5
        assert not (tmp_path/'REPL_STATE.json').exists()
    finally:
        pid=tmp_path/'.training-repl.pid'
        if pid.exists():os.kill(int(pid.read_text()),signal.SIGTERM)

def test_repl_rejects_query_inputs_in_environment(tmp_path):
    (tmp_path/'arc_data.json').write_text(json.dumps({'train':[],'test':[{'input':[[9]]}]}))
    with pytest.raises(ValueError,match='training-only'):namespace(tmp_path)


def test_state_inventory_does_not_evaluate_objects_or_dump_values(tmp_path):
    (tmp_path/'arc_data.json').write_text(json.dumps({'train':[]}))
    class Opaque:
        def __repr__(self):
            pytest.fail('repr must not run')
        def __len__(self):
            pytest.fail('custom len must not run')
    state = {'opaque': Opaque(), 'large': ['private-value'] * 10000,
             **{f'x{i}': i for i in range(100)}}
    snapshot = state_snapshot(tmp_path, state, 'session', 1, None,
                              {'sha256': 'a' * 64, 'pair_count': 0})
    assert len(snapshot['variables']) == 64
    assert snapshot['omitted_variables'] == 38
    assert 'private-value' not in json.dumps(snapshot)
    assert {'name': 'opaque', 'type': 'Opaque'} in snapshot['variables']
    assert snapshot['solver']['verification_status'] == 'unknown'


def test_live_inventory_preserves_state_and_marks_restart(tmp_path):
    import hashlib
    (tmp_path/'arc_data.json').write_text(json.dumps({'train':[{'input':[[3]],'output':[[4]]}]}))
    (tmp_path/'rlm_config.json').write_text(json.dumps({
        'base_url':'http://127.0.0.1:1', 'model_id':'unused',
        'deadline_unix':None, 'repl_state_ledger':True}))

    def call(code='', inventory=False):
        proc = subprocess.run([sys.executable,str(SCRIPT), *(['--state'] if inventory else [])],
                              cwd=tmp_path,input=code,text=True,capture_output=True,check=True,timeout=20)
        return json.loads(proc.stdout)

    def stop():
        pid = tmp_path/'.training-repl.pid'
        if pid.exists():
            try: os.kill(int(pid.read_text()),signal.SIGTERM)
            except ProcessLookupError: pass

    try:
        answer = call('saved = [8, 9]; saved[0]')
        assert answer['stdout'] == '8\n'
        assert answer['state_ledger_path'] == 'REPL_STATE.json'
        assert 'ZeroDivisionError' in call('1 / 0')['error']
        source = 'def transform(grid):\n    return grid\n'
        (tmp_path/'solver.py').write_text(source)
        first = call(inventory=True)['state']
        assert first['completed_cells'] == 2
        assert {'name':'saved','type':'list','length':2} in first['variables']
        assert first['last_cell']['error_type'] == 'ZeroDivisionError'
        assert first['solver']['sha256'] == hashlib.sha256(source.encode()).hexdigest()
        assert first['solver']['verification_status'] == 'unknown'
        # Inventory requests do not execute a cell or add journal/model work.
        assert len((tmp_path/'training_repl_journal.jsonl').read_text().splitlines()) == 2
        assert not (tmp_path/'rlm_calls.jsonl').exists()
        assert json.loads((tmp_path/'REPL_STATE.json').read_text()) == first
        # Mutable on-disk input is not the source of the running namespace.
        original_data = (tmp_path/'arc_data.json').read_bytes()
        (tmp_path/'arc_data.json').write_text('{')
        unchanged = call(inventory=True)['state']
        assert unchanged['training_source_sha256'] == first['training_source_sha256']
        assert unchanged['training_pair_count'] == unchanged['live_train_length'] == 1
        call('train.append(train[0])')
        changed = call(inventory=True)['state']
        assert changed['training_pair_count'] == 1
        assert changed['live_train_length'] == 2
        (tmp_path/'arc_data.json').write_bytes(original_data)
        # A broken output destination must not reset the live REPL namespace.
        ledger_path = tmp_path/'REPL_STATE.json'
        ledger_path.unlink()
        ledger_path.mkdir()
        failed_publish = call('saved[0]')
        assert failed_publish['stdout'] == '8\n'
        assert failed_publish['state_ledger_error']
        assert call(inventory=True)['state']['session_id'] == first['session_id']
        ledger_path.rmdir()
        assert call('saved[-1]')['stdout'] == '9\n'
        stop()
        # Remove the dead socket after process termination rather than relying
        # on asynchronous signal handling before the next client probe.
        import time
        time.sleep(.1)
        second = call(inventory=True)['state']
        assert second['session_id'] != first['session_id']
        assert second['completed_cells'] == 0
        assert not any(v['name'] == 'saved' for v in second['variables'])
    finally:
        stop()
