#!/usr/bin/env python3
"""Task-local persistent Python inspection of training pairs inside the agent sandbox.

Usage: python3 arc_training_repl.py <<'PYTHON' ... PYTHON
The server inherits its agent process group; it also exits after 20 idle minutes.
"""
import ast
import contextlib
import copy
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

MAX_OUTPUT=24000
class BoundedOutput(io.StringIO):
    def write(self,value):
        available=max(0,MAX_OUTPUT-self.tell())
        super().write(value[:available])
        return len(value)

def namespace(workspace):
    data=json.loads((workspace/'arc_data.json').read_text())
    if any(data.get(key) for key in ('test', 'test_input', 'test_inputs')):
        raise ValueError('REPL requires a training-only workspace')
    state = {'__name__':'__arc_repl__','train':copy.deepcopy(data['train'])}
    if (workspace/'rlm_config.json').exists():
        from arc_rlm_support import make_helper
        state['llm_query'] = make_helper(workspace)
    return state

def execute_cell(source,state,timeout_seconds=10):
    output=BoundedOutput();error=None
    def expired(*_):raise TimeoutError(f'Python cell exceeded {timeout_seconds} seconds')
    old=signal.signal(signal.SIGALRM,expired);signal.alarm(timeout_seconds)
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
        signal.alarm(0);signal.signal(signal.SIGALRM,old)
    return {'stdout':output.getvalue(),'error':error,'output_limit':MAX_OUTPUT}

def serve(workspace,path):
    state=namespace(workspace)
    config_path = workspace/'rlm_config.json'
    unlimited_task = config_path.exists() and json.loads(config_path.read_text()).get('deadline_unix') is None
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as server:
        server.bind(str(path));os.chmod(path,0o600);server.listen(1);server.settimeout(None if unlimited_task else 1200)
        try:
            while True:
                try:client,_=server.accept()
                except socket.timeout:return
                with client:
                    cell_seconds = 100 if 'llm_query' in state else 10
                    client.settimeout(cell_seconds+5)
                    line=client.makefile('rb').readline(500001)
                    if not line:continue
                    request=json.loads(line)
                    source=request['code'];result=execute_cell(source,state,cell_seconds)
                    with (workspace/'training_repl_journal.jsonl').open('a') as log:
                        log.write(json.dumps({'time':time.time(),'code':source,**result})+'\n')
                    client.sendall(json.dumps(result).encode())
        finally:path.unlink(missing_ok=True)

def client(workspace,source):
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
        connection.settimeout(110 if (workspace/'rlm_config.json').exists() else 15);connection.connect(str(path));connection.sendall(json.dumps({'code':source}).encode()+b'\n')
        chunks=[]
        while data:=connection.recv(65536):chunks.append(data)
    return json.loads(b''.join(chunks))

if __name__=='__main__':
    workspace=Path.cwd()
    if '--server' in sys.argv:serve(workspace,Path('.training-repl.sock'))
    else:print(json.dumps(client(workspace,sys.stdin.read()),ensure_ascii=False))
