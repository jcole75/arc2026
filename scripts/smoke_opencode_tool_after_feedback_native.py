#!/usr/bin/env python3
"""CPU-only probe: can an OpenCode write result carry host feedback inline?"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import urllib.parse

import smoke_arc_opencode_autonomous_contract_native as native


MARKER = 'HOST_TRAIN_VERIFY source_sha256=synthetic status=unavailable'
RECEIPT_PATH = Path(__file__).resolve().parents[1] / 'docs/experiments/opencode_tool_after_feedback_native_smoke_20260914.json'


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_message(self, _format, *_args):
        return

    def do_GET(self):
        if self.path.rstrip('/').endswith('/models'):
            body={'object':'list','data':[{'id':native.DEFAULT_MODEL,'object':'model'}]}
        else:
            body={'ok':True}
        raw=json.dumps(body).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        size=int(self.headers.get('Content-Length','0'))
        body=json.loads(self.rfile.read(size) or b'{}')
        if not self.path.rstrip('/').endswith('/chat/completions'):
            raw=b'{}'
            self.send_response(200)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        messages=body.get('messages') or []
        self.server.requests.append(body)
        tool_seen=any(x.get('role')=='tool' for x in messages)
        if tool_seen:
            delta={'role':'assistant','content':'Synthetic task complete.'}
            reason='stop'
        else:
            delta={'role':'assistant','tool_calls':[{
                'index':0,'id':'call_synthetic_write','type':'function',
                'function':{'name':'write','arguments':json.dumps({
                    'filePath':str(self.server.project/'solver.py'),
                    'content':'def transform(grid):\n    return grid\n',
                })},
            }]}
            reason='tool_calls'
        chunks=[
            {'id':'synthetic-after-hook','object':'chat.completion.chunk','created':int(time.time()),
             'model':native.DEFAULT_MODEL,'choices':[{'index':0,'delta':delta,'finish_reason':None}]},
            {'id':'synthetic-after-hook','object':'chat.completion.chunk','created':int(time.time()),
             'model':native.DEFAULT_MODEL,'choices':[{'index':0,'delta':{},'finish_reason':reason}],
             'usage':{'prompt_tokens':12,'completion_tokens':4,'total_tokens':16}},
        ]
        raw=(''.join('data: '+json.dumps(x)+'\n\n' for x in chunks)+'data: [DONE]\n\n').encode()
        self.send_response(200)
        self.send_header('Content-Type','text/event-stream')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class Server(ThreadingHTTPServer):
    daemon_threads=True
    allow_reuse_address=True

    def __init__(self, project: Path):
        super().__init__(('127.0.0.1',0),Handler)
        self.project=project
        self.requests=[]
        self.thread=threading.Thread(target=self.serve_forever,daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self,*_args):
        self.shutdown()
        self.server_close()
        self.thread.join(timeout=5)


def main():
    with tempfile.TemporaryDirectory(prefix='opencode-after-hook-') as t:
        root=Path(t); project=root/'project'; project.mkdir()
        plugin_dir=project/'.opencode/plugins'; plugin_dir.mkdir(parents=True)
        (plugin_dir/'host-feedback.js').write_text('''import { appendFile } from "node:fs/promises";
import { join } from "node:path";
export default async function HostFeedback({directory}) {
  return {
    "tool.execute.after": async (input, output) => {
      if (input.tool !== "write") return;
      output.output += "\\n'''+MARKER+'''";
      await appendFile(join(directory, "host-feedback-hook.jsonl"),
        JSON.stringify({tool: input.tool, callID: input.callID, appended: true}) + "\\n");
    }
  };
}
''')
        with Server(project) as provider:
            config=native._config(provider.server_port,'instructions',project)
            config['provider']['fake']['models'][native.DEFAULT_MODEL]['tool_call']=True
            (project/'opencode.json').write_text(json.dumps(config))
            env=os.environ.copy()
            for key,name in [('XDG_CONFIG_HOME','config'),('XDG_DATA_HOME','data'),
                             ('XDG_CACHE_HOME','cache'),('XDG_STATE_HOME','state')]:
                p=root/name; p.mkdir(); env[key]=str(p)
            env.update(OPENCODE_DISABLE_MODELS_FETCH='1',NO_COLOR='1')
            port=native._reserve_port()
            log=(root/'opencode.log').open('w')
            process=subprocess.Popen([str(native.DEFAULT_OPENCODE),'serve',
                '--port',str(port),'--hostname','127.0.0.1','--log-level','WARN'],
                cwd=project,env=env,stdout=log,stderr=subprocess.STDOUT,
                start_new_session=True)
            try:
                base=f'http://127.0.0.1:{port}'
                query='?directory='+urllib.parse.quote(str(project),safe='')
                for _ in range(100):
                    try:
                        native._http_json(base,'/config'+query,timeout=1)
                        break
                    except (OSError,TimeoutError):
                        time.sleep(.2)
                else:raise RuntimeError('OpenCode serve unavailable')
                _,session=native._http_json(base,'/session'+query,'POST',{'title':'Synthetic tool hook'})
                native._http_json(base,f"/session/{session['id']}/message"+query,'POST',
                    {'agent':'build','parts':[{'type':'text','text':'Write the synthetic transform in solver.py, then finish.'}]},
                    timeout=30)
                journal=project/'host-feedback-hook.jsonl'
                tool_messages=[m for req in provider.requests for m in req.get('messages',[])
                               if m.get('role')=='tool']
                marker_seen=any(MARKER in str(m.get('content')) for m in tool_messages)
                receipt={'schema':'opencode-tool-after-feedback-smoke-v1',
                         'synthetic_only':True,'gpu_calls':False,
                         'observed_unix':time.time(),
                         'provider_requests':len(provider.requests),
                         'write_exists':(project/'solver.py').is_file(),
                         'hook_journal_exists':journal.is_file(),
                         'tool_result_with_marker':marker_seen,
                         'passed':marker_seen and journal.is_file() and (project/'solver.py').is_file(),
                         'opencode_version':subprocess.check_output([str(native.DEFAULT_OPENCODE),'--version'],text=True).strip(),
                         'opencode_sha256':native._sha256(native.DEFAULT_OPENCODE)}
                RECEIPT_PATH.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
                print(json.dumps(receipt,indent=2))
                if not receipt['passed']:
                    print('opencode_log_tail', (root/'opencode.log').read_text()[-1500:])
                    raise SystemExit(1)
            finally:
                native._terminate(process)
                log.close()


if __name__=='__main__':
    main()
