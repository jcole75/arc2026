#!/usr/bin/env python3
"""CPU-only OpenCode write -> host training verifier -> model tool-result smoke."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.parse

try:
    from . import smoke_arc_opencode_autonomous_contract_native as native
    from .smoke_opencode_tool_after_feedback_native import Server
    from .opencode_inline_training_verifier import verify_training_source
except ImportError:
    import smoke_arc_opencode_autonomous_contract_native as native
    from smoke_opencode_tool_after_feedback_native import Server
    from opencode_inline_training_verifier import verify_training_source

from src.modules.opencode_arc_runner import LocalModelRelay


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / 'docs/experiments/opencode_inline_feedback_native_smoke_20260914.json'
SOURCE = b'def transform(grid):\n    return grid\n'
TASK = {'train': [{'input': [[1]], 'output': [[1]]}], 'test': [{'input': [[2]]}]}


def main():
    with tempfile.TemporaryDirectory(prefix='opencode-inline-feedback-') as t:
        root = Path(t)
        project = root / 'project'
        project.mkdir()
        plugin_dir = project / '.opencode/plugins'
        plugin_dir.mkdir(parents=True)
        shutil.copy2(ROOT / 'src/modules/opencode_inline_training_feedback_plugin.js',
                     plugin_dir / 'host-feedback.js')
        (project / 'solver.py').write_text('# initial stub\n')
        def verify(source):
            return verify_training_source(source, source_sha256=hashlib.sha256(source).hexdigest(),
                                          task=TASK, scratch_parent=root, timeout_seconds=5)
        with LocalModelRelay('http://127.0.0.1:1', inline_feedback_handler=verify) as relay, Server(project) as provider:
            config = native._config(provider.server_port, 'instructions', project)
            config['provider']['fake']['models'][native.DEFAULT_MODEL]['tool_call'] = True
            (project / 'opencode.json').write_text(json.dumps(config))
            env = os.environ.copy()
            for key, name in [('XDG_CONFIG_HOME', 'config'), ('XDG_DATA_HOME', 'data'),
                              ('XDG_CACHE_HOME', 'cache'), ('XDG_STATE_HOME', 'state')]:
                path = root / name
                path.mkdir()
                env[key] = str(path)
            env.update(OPENCODE_DISABLE_MODELS_FETCH='1', NO_COLOR='1',
                       ARC_TRAIN_FEEDBACK_SOCKET=str(relay.feedback_socket_path))
            port = native._reserve_port()
            log = (root / 'opencode.log').open('w')
            process = subprocess.Popen([str(native.DEFAULT_OPENCODE), 'serve', '--port', str(port),
                                        '--hostname', '127.0.0.1', '--log-level', 'WARN'],
                                       cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                base = f'http://127.0.0.1:{port}'
                query = '?directory=' + urllib.parse.quote(str(project), safe='')
                for _ in range(100):
                    try:
                        native._http_json(base, '/config'+query, timeout=1)
                        break
                    except (OSError, TimeoutError):
                        time.sleep(.2)
                else:
                    raise RuntimeError('OpenCode serve unavailable')
                _, session = native._http_json(base, '/session'+query, 'POST',
                                               {'title':'Synthetic inline training feedback'})
                native._http_json(base, f"/session/{session['id']}/message"+query, 'POST',
                                  {'agent':'build','parts':[{'type':'text',
                                    'text':'Write the synthetic transform in solver.py, then finish.'}]},
                                  timeout=35)
                tool_messages = [m for req in provider.requests for m in req.get('messages',[])
                                 if m.get('role') == 'tool']
                observed = '\n'.join(str(m.get('content')) for m in tool_messages)
                source_hash = hashlib.sha256(SOURCE).hexdigest()
                passed = ('HOST_TRAIN_VERIFY source_sha256='+source_hash+' status=pass' in observed
                          and 'ALL 1 training pairs: PASSED' in observed
                          and (project/'solver.py').read_bytes() == SOURCE)
                receipt = {'schema':'opencode-inline-feedback-native-smoke-v1',
                           'synthetic_only':True, 'gpu_calls':False,
                           'observed_unix':time.time(), 'provider_requests':len(provider.requests),
                           'source_sha256':source_hash, 'tool_result_host_pass':passed,
                           'query_labels_in_task':False,
                           'plugin_sha256':native._sha256(ROOT/'src/modules/opencode_inline_training_feedback_plugin.js'),
                           'opencode_sha256':native._sha256(native.DEFAULT_OPENCODE),
                           'passed':passed}
                RECEIPT.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
                print(json.dumps(receipt, indent=2))
                if not passed:
                    print('tool_result_tail',observed[-1600:])
                    print('opencode_log_tail',(root/'opencode.log').read_text()[-1600:])
                    raise SystemExit(1)
            finally:
                native._terminate(process)
                log.close()


if __name__ == '__main__':
    main()
