#!/usr/bin/env python3
"""Task-local persistent Python inspection of training pairs inside the agent sandbox.

Usage: python3 arc_training_repl.py <<'PYTHON' ... PYTHON
The server is detached from an individual OpenCode stage and is cleaned up by
the owning task (with a bounded idle fallback).  Requests carry an idempotency
key so a lost response never causes an ambiguous cell to execute twice.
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
import uuid

MAX_OUTPUT=24000
STATE_LEDGER_NAME = 'REPL_STATE.json'
MAX_STATE_VARIABLES = 64
SOCKET_NAME = '.training-repl.sock'
PID_NAME = '.training-repl.pid'
LOCK_NAME = '.training-repl.lock'
SERVER_STARTUP_SECONDS = 5.0
SERVER_IDLE_SECONDS = 1200
JOURNAL_NAME = 'training_repl_journal.jsonl'
REQUEST_JOURNAL_NAME = '.training-repl-requests.jsonl'



def _workspace_tag(workspace):
    """Stable endpoint identity for one ordinary (non-PRoot) workspace."""
    return hashlib.sha256(str(Path(workspace).resolve()).encode('utf-8')).hexdigest()[:24]


def _same_workspace_path(candidate, workspace, pid=None):
    """Compare paths despite PRoot's virtual ``/proc/<pid>/cwd`` view."""
    workspace = Path(workspace).resolve()
    try:
        if Path(candidate).resolve() == workspace or os.path.samefile(candidate, workspace):
            return True
    except OSError:
        pass
    # Do not compare ``/proc/<pid>/root/<workspace>`` here: on a normal host
    # that path resolves to the candidate for every PID because proc roots are
    # ``/``.  The caller separately authenticates the exact script argv when
    # PRoot presents a guest cwd that cannot be resolved from the host.
    return False


def _owned_server_pid(workspace):
    """Return the live server PID only when it belongs to this workspace."""
    workspace = Path(workspace).resolve()
    pid_path = workspace / PID_NAME
    try:
        pid = int(pid_path.read_text().strip())
    except (OSError, ValueError):
        return None
    if pid <= 0 or pid == os.getpid():
        return None
    try:
        cwd = Path(os.readlink(f'/proc/{pid}/cwd')).resolve()
        command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode(
            'utf-8', 'replace'
        )
    except OSError:
        return None
    script_path = str((workspace / 'arc_training_repl.py').resolve())
    if (
        not _same_workspace_path(cwd, workspace, pid)
        and script_path not in command
    ) or 'arc_training_repl.py' not in command or '--server' not in command:
        return None
    return pid


def _write_pid(workspace, pid):
    path = Path(workspace) / PID_NAME
    temporary = path.with_suffix('.tmp')
    temporary.write_text(str(int(pid)) + '\n')
    temporary.replace(path)


def _remove_owned_pid(workspace, pid):
    path = Path(workspace) / PID_NAME
    try:
        if path.read_text().strip() == str(int(pid)):
            path.unlink(missing_ok=True)
    except OSError:
        pass


def _terminate_server(workspace, *, wait_seconds=1.0):
    """Stop only the server recorded by this exact workspace."""
    pid = _owned_server_pid(workspace)
    if pid is None:
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        _remove_owned_pid(workspace, pid)
        return
    deadline = time.monotonic() + max(0.05, float(wait_seconds))
    while time.monotonic() < deadline:
        if _owned_server_pid(workspace) is None:
            _remove_owned_pid(workspace, pid)
            return
        time.sleep(0.02)
    # Re-check ownership before escalating; a reused PID must never be killed.
    if _owned_server_pid(workspace) == pid:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    _remove_owned_pid(workspace, pid)


def _recv_json(connection):
    chunks = []
    while True:
        data = connection.recv(65536)
        if not data:
            break
        chunks.append(data)
    raw = b''.join(chunks)
    if not raw:
        raise ConnectionError('training REPL server closed the socket without a response')
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConnectionError('training REPL server returned invalid JSON') from exc
    if not isinstance(value, dict):
        raise ConnectionError('training REPL server returned a non-object response')
    return value


def _request(path, payload, timeout):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(path))
        connection.sendall(json.dumps(payload).encode() + b'\n')
        return _recv_json(connection)


def _send_json(connection, value):
    """Do not tear down the persistent server when a caller disconnects."""
    try:
        connection.sendall(json.dumps(value).encode())
    except (BrokenPipeError, ConnectionResetError, OSError):
        # The request has already been journaled before its response is sent;
        # the client will reconnect with the same request ID and receive the
        # committed receipt from the journal.
        return False
    return True


def _server_health(path, timeout=1.0):
    return _request(path, {'operation': 'health'}, timeout)


def _journal_result(record):
    """Extract a completed response from current or legacy journal rows."""
    if record.get('event') == 'completed' and isinstance(record.get('result'), dict):
        return record['result']
    # v10 wrote one flat result row.  Keep those rows replayable when a
    # repaired client is pointed at a workspace left by that version.
    if record.get('request_id') and 'stdout' in record and 'error' in record:
        return {
            key: record[key]
            for key in ('stdout', 'error', 'output_limit')
            if key in record
        }
    return None


def _load_journal(workspace):
    """Load completed and in-flight request IDs before binding the socket."""
    completed = {}
    in_flight = set()
    lines = []
    for name in (JOURNAL_NAME, REQUEST_JOURNAL_NAME):
        try:
            lines.extend((Path(workspace) / name).read_text(encoding='utf-8').splitlines())
        except OSError:
            continue
    for line in lines:
        try:
            record = json.loads(line)
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(record, dict) or not record.get('request_id'):
            continue
        request_id = str(record['request_id'])
        if record.get('event') == 'started':
            in_flight.add(request_id)
            continue
        result = _journal_result(record)
        if result is not None:
            completed[request_id] = result
            in_flight.discard(request_id)
    return completed, in_flight


def _append_journal(workspace, record):
    """Keep request recovery separate from the one-row-per-cell audit journal."""
    records = []
    if record.get('event') in ('started', 'completed'):
        records.append((REQUEST_JOURNAL_NAME, record))
    if record.get('event') != 'started':
        flat = {key: value for key, value in record.items() if key not in ('event', 'result')}
        records.append((JOURNAL_NAME, flat))
    for name, payload in records:
        with (Path(workspace) / name).open('a', encoding='utf-8') as log:
            log.write(json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + '\n')
            log.flush()
            os.fsync(log.fileno())


def _ambiguous_result(request_id):
    return {
        'stdout': '',
        'error': (
            'AmbiguousExecution: the previous REPL server may have executed '
            f'request {request_id} before its response was lost; refusing to replay it'
        ),
        'output_limit': MAX_OUTPUT,
        'request_id': request_id,
    }


def _ensure_server(workspace, path):
    """Return a live endpoint, replacing stale sockets/processes safely."""
    try:
        health = _server_health(path)
        if (
            health.get('status') == 'ready'
            and health.get('workspace_tag') == _workspace_tag(workspace)
        ):
            return health
    except (OSError, ConnectionError, TimeoutError):
        pass
    # A connectable Unix socket is not proof of a live server: a stage-level
    # process-group kill can leave the pathname behind for a short interval.
    _terminate_server(workspace)
    path.unlink(missing_ok=True)
    server_log = (Path(workspace) / 'training_repl_server.log').open('a')
    try:
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), '--server'],
            cwd=workspace,
            stdin=subprocess.DEVNULL,
            stdout=server_log,
            stderr=server_log,
            start_new_session=True,
        )
    finally:
        server_log.close()
    _write_pid(workspace, proc.pid)
    deadline = time.monotonic() + SERVER_STARTUP_SECONDS
    last_error = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError('REPL server failed; inspect training_repl_server.log')
        if path.exists():
            try:
                health = _server_health(path)
                if (
                    health.get('status') == 'ready'
                    and health.get('workspace_tag') == _workspace_tag(workspace)
                ):
                    return health
            except (OSError, ConnectionError, TimeoutError) as exc:
                last_error = exc
        time.sleep(.02)
    _terminate_server(workspace)
    raise RuntimeError(f'REPL server did not become ready: {last_error or "missing socket"}')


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
    task_deadline = None
    if unlimited_task:
        # Detached from the stage, but never immortal: the owning task should
        # call cleanup_server(), while this fallback bounds a crashed task's
        # leaked process and socket.
        server_idle_timeout = SERVER_IDLE_SECONDS
    else:
        try:
            task_deadline = float(config.get('deadline_unix')) + 10.0
            server_idle_timeout = SERVER_IDLE_SECONDS
        except (TypeError, ValueError):
            server_idle_timeout = 1200
    # Entries loaded from disk represent a prior server session and therefore
    # cannot promise that the Python namespace still exists.  Entries added
    # during this process are safe to replay without a namespace warning.
    journal_cache, in_flight = _load_journal(workspace)
    replay_cache = dict(journal_cache)
    restart_notice_pending = bool(replay_cache or in_flight)
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as server:
        server.bind(str(path));os.chmod(path,0o600);server.listen(1);server.settimeout(server_idle_timeout)
        # Keep the endpoint identity so a retiring server cannot unlink a
        # replacement endpoint that was bound after a stale-stage recovery.
        bound_inode = path.stat().st_ino
        _write_pid(workspace, os.getpid())
        try:
            while True:
                if task_deadline is not None:
                    remaining = task_deadline - time.time()
                    if remaining <= 0:
                        return
                    # Do not turn a 480-second stage deadline into a 20-minute
                    # detached-server lifetime after every accepted cell.
                    server.settimeout(min(SERVER_IDLE_SECONDS, max(0.1, remaining)))
                try:client,_=server.accept()
                except socket.timeout:return
                with client:
                    cell_seconds = _configured_cell_seconds(
                        {**config, 'helper_enabled': 'llm_query' in state},
                    )
                    client.settimeout(None if cell_seconds is None else cell_seconds + 10)
                    try:
                        line=client.makefile('rb').readline(500001)
                    except OSError:
                        # A probe or a PRoot teardown can reset a connection
                        # while the server is reading it; keep serving later
                        # cells instead of converting that into a dead daemon.
                        continue
                    if not line:continue
                    try:
                        request=json.loads(line)
                    except (TypeError, json.JSONDecodeError):
                        continue
                    if not isinstance(request, dict):
                        continue
                    if request.get('operation') == 'health':
                        _send_json(client, {
                            'status': 'ready',
                            'session_id': session_id,
                            'pid': os.getpid(),
                            'workspace_tag': _workspace_tag(workspace),
                            'completed_cells': cell_count,
                        })
                        continue
                    request_id = str(request.get('request_id', '')).strip() or None
                    if request_id and request_id in replay_cache:
                        # A response can be lost after the cell commits.  A
                        # retry with the same id returns the exact receipt and
                        # cannot execute the cell a second time.
                        replayed = dict(replay_cache[request_id])
                        if request_id in journal_cache:
                            replayed['replayed_from_journal'] = True
                            replayed['namespace_restored'] = False
                            replayed['namespace_warning'] = (
                                'This receipt was recovered after a REPL restart; '
                                'the previous Python namespace was not restored'
                            )
                        else:
                            replayed['replayed_from_journal'] = False
                            replayed['namespace_restored'] = True
                        _send_json(client, replayed)
                        continue
                    if request_id and request_id in in_flight:
                        # An interrupted server may have executed an unknown
                        # amount of user code.  Refuse an automatic duplicate;
                        # the caller must decide how to recover.
                        _send_json(client, _ambiguous_result(request_id))
                        continue
                    if request.get('operation') == 'state':
                        if not ledger_enabled:
                            result = {'error': 'REPL state ledger is not enabled'}
                        else:
                            result = refresh_state(workspace, state, session_id, cell_count,
                                                   last_cell, training_source)
                        _send_json(client, result)
                        continue
                    source=request['code']
                    if request_id:
                        _append_journal(workspace, {
                            'event': 'started',
                            'time': time.time(),
                            'request_id': request_id,
                            'code_sha256': hashlib.sha256(source.encode()).hexdigest(),
                        })
                        in_flight.add(request_id)
                    result=execute_cell(source,state,cell_seconds)
                    if restart_notice_pending:
                        result.update({
                            'session_id': session_id,
                            'namespace_restored': False,
                            'namespace_warning': (
                                'The training REPL restarted; previous Python variables are unavailable. '
                                'This cell ran in a fresh namespace.'
                            ),
                        })
                        restart_notice_pending = False
                    if ledger_enabled:
                        cell_count += 1
                        last_cell = {'code_sha256': hashlib.sha256(source.encode()).hexdigest(),
                                     'error_type': result['error'].split(':', 1)[0] if result['error'] else None,
                                     'stdout_characters': len(result['stdout'])}
                        observed = refresh_state(workspace, state, session_id, cell_count,
                                                 last_cell, training_source)
                        result.update({key: value for key, value in observed.items() if key != 'state'})
                    if request_id:
                        _append_journal(workspace, {
                            'event': 'completed',
                            'time': time.time(),
                            'request_id': request_id,
                            'code_sha256': hashlib.sha256(source.encode()).hexdigest(),
                            # Keep flat fields for v10 audit readers as well
                            # as the structured result used for replay.
                            'code': source,
                            **result,
                            'result': result,
                        })
                        replay_cache[request_id] = result
                        in_flight.discard(request_id)
                    else:
                        # Preserve compatibility for direct legacy socket
                        # clients that do not send an idempotency key.
                        _append_journal(workspace, {'time': time.time(), 'code': source, **result})
                    _send_json(client, result)
        finally:
            try:
                if path.is_socket() and path.stat().st_ino == bound_inode:
                    path.unlink(missing_ok=True)
            except OSError:
                pass
            _remove_owned_pid(workspace, os.getpid())

def client(workspace,source,operation='cell'):
    import fcntl
    if workspace.resolve()!=Path.cwd().resolve():raise ValueError('Run REPL client from its workspace')
    path=Path(SOCKET_NAME)
    payload = {
        'code': source,
        'operation': operation,
        # Reuse this exact ID for a transport retry.  The server journal then
        # either returns the committed receipt or reports ambiguous execution;
        # it never runs a possibly committed cell twice.
        'request_id': uuid.uuid4().hex,
    }
    with (workspace / LOCK_NAME).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        _ensure_server(workspace, path)
        config_path = workspace/'rlm_config.json'
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        cell_seconds = _configured_cell_seconds(
            {**config, 'helper_enabled': config_path.exists()},
        )
        timeout = None if cell_seconds is None else cell_seconds + 10
        try:
            return _request(path, payload, timeout)
        except (OSError, ConnectionError, TimeoutError) as first_error:
            # First distinguish a lost response from a dead endpoint.  If the
            # server is healthy, reconnect with the same ID so a completed
            # cell is replayed and an in-flight cell is not duplicated.
            try:
                health = _server_health(path)
                if (
                    health.get('status') == 'ready'
                    and health.get('workspace_tag') == _workspace_tag(workspace)
                ):
                    return _request(path, payload, timeout)
            except (OSError, ConnectionError, TimeoutError):
                pass
            # The stage owner may have been terminated between the health
            # probe and this request.  Recreate an owned endpoint once while
            # still holding the per-workspace lock; never return JSONDecodeError
            # for an empty socket and never race a second client into startup.
            _terminate_server(workspace)
            path.unlink(missing_ok=True)
            _ensure_server(workspace, path)
            try:
                return _request(path, payload, timeout)
            except (OSError, ConnectionError, TimeoutError) as second_error:
                raise RuntimeError(
                    f'training REPL request failed after restart: {second_error}'
                ) from first_error


def cleanup_server(workspace):
    """Release a task-local detached server at the end of the owning task."""
    import fcntl
    workspace = Path(workspace).resolve()
    if not workspace.is_dir():
        return
    try:
        with (workspace / LOCK_NAME).open('a') as lock:
            # Do not disrupt another live client or wait beyond the task clock.
            # The idle timeout remains a fallback for an interrupted client.
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = workspace / SOCKET_NAME
            inode = path.stat().st_ino if path.is_socket() else None
            _terminate_server(workspace)
            if inode is not None and path.is_socket() and path.stat().st_ino == inode:
                path.unlink(missing_ok=True)
    except OSError:
        pass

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
