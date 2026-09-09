#!/usr/bin/env python3
"""Loopback fake-provider check of the opt-in native compaction plugin."""
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.parse

import smoke_arc_opencode_autonomous_contract_native as native
from arc_opencode_compaction_continue import ARC_CONTINUE, DEFAULT_CONTINUE, seed_compaction_continue_plugin

ROOT = Path('/media/jcole75/8T/arc2026-runs/opencode_compaction_continue_native_20260909')


def main():
    ROOT.mkdir(exist_ok=False)
    project = ROOT / 'project'
    project.mkdir()
    plugin = seed_compaction_continue_plugin(project)
    original_flags = native._message_flags

    def flags(messages):
        result = original_flags(messages)
        texts = [native._content_text(m.get('content', '')) for m in messages]
        result.update(replacement_seen=any(ARC_CONTINUE in t for t in texts),
                      original_continue_seen=any(DEFAULT_CONTINUE in t for t in texts))
        return result

    native._message_flags = flags
    receipt = dict(status='running', plugin=plugin, synthetic_only=True, gpu_calls=False)
    process = None
    try:
        with native._FakeServer() as provider:
            config = native._config(provider.server_port, 'instructions', project)
            (project / 'opencode.json').write_text(json.dumps(config))
            env = os.environ.copy()
            for k, v in [('XDG_CONFIG_HOME', 'config'), ('XDG_DATA_HOME', 'data'),
                         ('XDG_CACHE_HOME', 'cache'), ('XDG_STATE_HOME', 'state')]:
                path = ROOT / v
                path.mkdir()
                env[k] = str(path)
            env.update(OPENCODE_DISABLE_MODELS_FETCH='1', NO_COLOR='1')
            port = native._reserve_port()
            log = (ROOT / 'native.log').open('w')
            process = subprocess.Popen([str(native.DEFAULT_OPENCODE), 'serve', '--port', str(port),
                '--hostname', '127.0.0.1', '--log-level', 'WARN'], cwd=project, env=env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            base = f'http://127.0.0.1:{port}'
            query = '?directory=' + urllib.parse.quote(str(project), safe='')
            for _ in range(100):
                try:
                    _, cfg = native._http_json(base, '/config' + query, timeout=1)
                    break
                except (OSError, TimeoutError):
                    time.sleep(.2)
            else:
                raise RuntimeError('Native server unavailable')
            receipt['effective_plugins'] = cfg.get('plugin')
            _, session = native._http_json(base, '/session' + query, 'POST', {'title': 'Synthetic continuation smoke'})
            sid = session['id']
            native._http_json(base, f'/session/{sid}/message' + query, 'POST',
                {'agent': 'build', 'parts': [{'type': 'text', 'text': 'Synthetic autonomous task; reply briefly.'}]})
            native._http_json(base, f'/session/{sid}/summarize' + query, 'POST',
                {'providerID': 'fake', 'modelID': native.DEFAULT_MODEL, 'auto': True})
            # The native summarize endpoint invokes the continuation loop.
            # Capture a follow-up too, to verify transformed persisted markers.
            native._http_json(base, f'/session/{sid}/message' + query, 'POST',
                {'agent': 'build', 'parts': [{'type': 'text', 'text': 'Synthetic follow-up.'}]})
            receipt['provider_requests'] = provider.requests
            journal = project / 'compaction-continuation.jsonl'
            receipt['hook_journal'] = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
            receipt['native_version'] = subprocess.check_output([str(native.DEFAULT_OPENCODE), '--version'], text=True).strip()
            receipt['native_sha256'] = native._sha256(native.DEFAULT_OPENCODE)
            receipt['passed'] = bool(receipt['hook_journal']) and any(
                req['messages']['replacement_seen'] and not req['messages']['original_continue_seen']
                for req in provider.requests if req['model'] == native.DEFAULT_MODEL)
            receipt['status'] = 'passed' if receipt['passed'] else 'failed'
            receipt['native_hook_execution_verified'] = receipt['passed']
    except Exception as exc:
        receipt.update(status='failed', error=str(exc))
        raise
    finally:
        if process:
            native._terminate(process)
        (ROOT / 'RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
