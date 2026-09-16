#!/usr/bin/env python3
"""Task-local persistent Python inspection of training pairs inside the agent sandbox.

Usage: python3 arc_training_repl.py <<'PYTHON' ... PYTHON
The server inherits its agent process group; it also exits after 20 idle minutes.
"""
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
import uuid

MAX_OUTPUT=24000
STATE_LEDGER_NAME = 'REPL_STATE.json'
MAX_STATE_VARIABLES = 64


def state_snapshot(workspace, state, session_id, cell_count, last_cell, training_source):
    """Describe live state without repr, user methods, or training/query values.

    This is agent-workspace metadata, never host verification evidence. A new
    server gets a new session ID so a previous process's variables are not
    mistaken for a restored namespace.
    """
    workspace = Path(workspace)
    names = sorted(name for name in state if isinstance(name, str)
                   and not name.startswith('__') and name != 'llm_query')
    variables = []
    for name in names[:MAX_STATE_VARIABLES]:
        value = state[name]
        item = {'name': name, 'type': type(value).__name__}
        if type(value) in (list, dict, tuple, set, frozenset, str, bytes):
            item['length'] = len(value)
        variables.append(item)
    solver = workspace / 'solver.py'
    solver_state = {'path': 'solver.py', 'sha256': None,
                    'verification_status': 'unknown'}
    try:
        if solver.is_file() and not solver.is_symlink():
            solver_state['bytes'] = solver.stat().st_size
            if solver_state['bytes'] <= 1024 * 1024:
                solver_state['sha256'] = hashlib.sha256(solver.read_bytes()).hexdigest()
    except OSError as exc:
        solver_state['observation_error'] = type(exc).__name__
    return {'schema': 'arc-repl-state-v1', 'session_id': session_id,
            'observed_unix': time.time(), 'completed_cells': cell_count,
            'scope': 'agent_workspace_metadata_not_host_verification',
            'training_source_sha256': training_source['sha256'],
            'training_pair_count': training_source['pair_count'],
            'training_source_basis': 'immutable_bytes_loaded_at_repl_start',
            'live_train_length': len(state['train']) if type(state.get('train')) is list else None,
            'training_schema': 'train: list[dict]; pair["input"], pair["output"]: integer grids',
            'variables': variables, 'omitted_variables': max(0, len(names) - MAX_STATE_VARIABLES),
            'solver': solver_state, 'last_cell': last_cell}


def publish_state(workspace, snapshot):
    path = workspace / STATE_LEDGER_NAME
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(snapshot, indent=2) + '\n')
    temporary.replace(path)


def refresh_state(workspace, state, session_id, cell_count, last_cell, training_source):
    """Keep optional observation failures from destroying useful REPL state."""
    try:
        snapshot = state_snapshot(workspace, state, session_id, cell_count, last_cell, training_source)
    except Exception as exc:
        return {'state_ledger_error': type(exc).__name__}
    result = {'state': snapshot}
    try:
        publish_state(workspace, snapshot)
        result['state_ledger_path'] = STATE_LEDGER_NAME
    except Exception as exc:
        result['state_ledger_error'] = type(exc).__name__
    return result


class BoundedOutput(io.StringIO):
    def write(self,value):
        available=max(0,MAX_OUTPUT-self.tell())
        super().write(value[:available])
        return len(value)

def namespace(workspace, source=None):
    data=json.loads(source if source is not None else (workspace/'arc_data.json').read_bytes())
    if any(data.get(key) for key in ('test', 'test_input', 'test_inputs')):
        raise ValueError('REPL requires a training-only workspace')
    state = {'__name__':'__arc_repl__','train':copy.deepcopy(data['train'])}
    def show_grid(grid):
        """Display training-derived integer grids without Python-list overhead."""
        for row in grid:
            print(''.join(str(int(value)) for value in row))
    def show_pair(index):
        pair = state['train'][index]
        for name in ('input', 'output'):
            grid = pair[name]
            print(f'{index} {name} {len(grid)}x{len(grid[0])}')
            show_grid(grid)
    state.update(show_grid=show_grid, show_pair=show_pair)
    if (workspace/'rlm_config.json').exists():
        from arc_rlm_support import make_helper
        state['llm_query'] = make_helper(workspace)
    return state

def execute_cell(source,state,timeout_seconds=10):
    output=BoundedOutput();error=None
    def expired(*_):raise TimeoutError(f'Python cell exceeded {timeout_seconds} seconds')
    old=None
    if timeout_seconds is not None:
        old=signal.signal(signal.SIGALRM,expired)
        signal.alarm(max(1, int(timeout_seconds)))
    try:
        tree=ast.parse(source,'<training-repl>','exec')
        last=tree.body.pop() if tree.body and isinstance(tree.body[-1],ast.Expr) else None
        with contextlib.redirect_stdout(output),contextlib.redirect_stderr(output):
            exec(compile(tree,'<training-repl>','exec'),state)
            if last:
                value=eval(compile(ast.Expression(last.value),'<training-repl>','eval'),state)
                if value is not None:print(repr(value))
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}'
    finally:
        if timeout_seconds is not None:
            signal.alarm(0);signal.signal(signal.SIGALRM,old)
    return {'stdout':output.getvalue(),'error':error,'output_limit':MAX_OUTPUT}


def _configured_cell_seconds(config, *, now=None):
    """Return the REPL execution/socket allowance for the current workspace.

    RLM workspaces use one cell/socket allowance for every cell, including
    cells that do not call ``llm_query``.  The default is 100 seconds, a finite
    helper wall setting scales that allowance, and a null helper budget remains
    bounded by a finite task deadline when one exists and otherwise has no
    fixed cell alarm.  Non-RLM workspaces retain the historical 10-second
    allowance.
    """
    if not config.get('helper_enabled', False):
        return 10
    now = time.time() if now is None else float(now)
    helper_wall = config.get('helper_wall_seconds', 90.0)
    if helper_wall is None:
        task_deadline = config.get('deadline_unix')
        if task_deadline is None:
            return None
        try:
            remaining = max(1.0, float(task_deadline) - now + 5.0)
        except (TypeError, ValueError):
            return 100
        return max(100, int(remaining + 0.999))
    try:
        helper_wall = float(helper_wall)
    except (TypeError, ValueError):
        return 100
    return max(100, int(helper_wall + 10.999))

def serve(workspace,path):
    initial_source = (workspace/'arc_data.json').read_bytes()
    state=namespace(workspace, initial_source)
    training_source = {'sha256': hashlib.sha256(initial_source).hexdigest(),
                       'pair_count': len(state['train'])}
    config_path = workspace/'rlm_config.json'
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    unlimited_task = config_path.exists() and config.get('deadline_unix') is None
    ledger_enabled = config.get('repl_state_ledger', False) is True
    session_id, cell_count, last_cell = uuid.uuid4().hex, 0, None
    if unlimited_task:
        server_idle_timeout = None
    else:
        try:
            server_idle_timeout = max(1200, int(float(config.get('deadline_unix')) - time.time() + 10))
        except (TypeError, ValueError):
            server_idle_timeout = 1200
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as server:
        server.bind(str(path));os.chmod(path,0o600);server.listen(1);server.settimeout(server_idle_timeout)
        try:
            while True:
                try:client,_=server.accept()
                except socket.timeout:return
                with client:
                    cell_seconds = _configured_cell_seconds(
                        {**config, 'helper_enabled': 'llm_query' in state},
                    )
                    client.settimeout(None if cell_seconds is None else cell_seconds + 10)
                    line=client.makefile('rb').readline(500001)
                    if not line:continue
                    request=json.loads(line)
                    if request.get('operation') == 'state':
                        if not ledger_enabled:
                            result = {'error': 'REPL state ledger is not enabled'}
                        else:
                            result = refresh_state(workspace, state, session_id, cell_count,
                                                   last_cell, training_source)
                        client.sendall(json.dumps(result).encode())
                        continue
                    source=request['code'];result=execute_cell(source,state,cell_seconds)
                    with (workspace/'training_repl_journal.jsonl').open('a') as log:
                        log.write(json.dumps({'time':time.time(),'code':source,**result})+'\n')
                    if ledger_enabled:
                        cell_count += 1
                        last_cell = {'code_sha256': hashlib.sha256(source.encode()).hexdigest(),
                                     'error_type': result['error'].split(':', 1)[0] if result['error'] else None,
                                     'stdout_characters': len(result['stdout'])}
                        observed = refresh_state(workspace, state, session_id, cell_count,
                                                 last_cell, training_source)
                        result.update({key: value for key, value in observed.items() if key != 'state'})
                    client.sendall(json.dumps(result).encode())
        finally:path.unlink(missing_ok=True)

def client(workspace,source,operation='cell'):
    import fcntl
    if workspace.resolve()!=Path.cwd().resolve():raise ValueError('Run REPL client from its workspace')
    path=Path('.training-repl.sock')
    with (workspace/'.training-repl.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        probe=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        try:probe.connect(str(path));probe.close();alive=True
        except OSError:probe.close();alive=False
        # Empty probe connections are ignored by the server.
        if alive:
            pass
        else:
            path.unlink(missing_ok=True)
            with (workspace/'training_repl_server.log').open('a') as log:
                proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--server'],cwd=workspace,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
            (workspace/'.training-repl.pid').write_text(str(proc.pid))
            for _ in range(100):
                if path.exists():break
                if proc.poll() is not None:raise RuntimeError('REPL server failed; inspect training_repl_server.log')
                time.sleep(.02)
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as connection:
        config_path = workspace/'rlm_config.json'
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        cell_seconds = _configured_cell_seconds(
            {**config, 'helper_enabled': config_path.exists()},
        )
        connection.settimeout(None if cell_seconds is None else cell_seconds + 10)
        connection.connect(str(path));connection.sendall(json.dumps({'code':source, 'operation':operation}).encode()+b'\n')
        chunks=[]
        while data:=connection.recv(65536):chunks.append(data)
    return json.loads(b''.join(chunks))

if __name__=='__main__':
    workspace=Path.cwd()
    if sys.argv[1:] == ['--server']:serve(workspace,Path('.training-repl.sock'))
    elif sys.argv[1:] == ['--state']:print(json.dumps(client(workspace,'',operation='state'),ensure_ascii=False))
    elif sys.argv[1:]:
        sys.exit("Pass Python code on stdin using a heredoc, or use --state. Positional code is not accepted.")
    else:
        source = sys.stdin.read()
        if not source.strip():
            sys.exit("Empty REPL cell. Pass Python code on stdin using a heredoc, or use --state.")
        print(json.dumps(client(workspace,source),ensure_ascii=False))
