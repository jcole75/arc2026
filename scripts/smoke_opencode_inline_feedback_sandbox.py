#!/usr/bin/env python3
"""CPU-only actual isolated OpenCode sandbox and feedback-socket smoke."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

try:
    from . import smoke_arc_opencode_autonomous_contract_native as native
    from .smoke_opencode_tool_after_feedback_native import Server
    from .opencode_inline_training_verifier import verify_training_source
except ImportError:
    import smoke_arc_opencode_autonomous_contract_native as native
    from smoke_opencode_tool_after_feedback_native import Server
    from opencode_inline_training_verifier import verify_training_source

from src.modules import opencode_arc_runner as harness


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / 'docs/experiments/opencode_inline_feedback_sandbox_smoke_20260914.json'
SOURCE = b'def transform(grid):\n    return grid\n'
TASK = {'train': [{'input': [[1]], 'output': [[1]]}], 'test': [{'input': [[2]]}]}


def main():
    with tempfile.TemporaryDirectory(prefix='opencode-inline-sandbox-') as t:
        root = Path(t)
        project = root / 'project'
        project.mkdir()
        plugin_dir = project / '.opencode/plugins'
        plugin_dir.mkdir(parents=True)
        plugin_source = ROOT / 'src/modules/opencode_inline_training_feedback_plugin.js'
        shutil.copy2(plugin_source, plugin_dir / 'arc-inline-training-feedback.js')
        # OpenCode without --pure loads the plugin package. Bind the already
        # installed local runtime read-only; never fetch it inside the sandbox.
        local_runtime = Path.home()/'.opencode/node_modules'
        (project/'.opencode/node_modules').mkdir()
        config_runtime = project/'.config/opencode'
        config_runtime.mkdir(parents=True)
        (config_runtime/'node_modules').symlink_to('../../.opencode/node_modules')
        for target in (project/'.opencode/package.json', config_runtime/'package.json'):
            shutil.copy2(Path.home()/'.opencode/package.json', target)
        (project / 'solver.py').write_text('# initial stub\n')
        with Server(Path('/workspace')) as provider:
            config = native._config(provider.server_port, 'instructions', project)
            config['provider']['fake']['models'][native.DEFAULT_MODEL]['tool_call'] = True
            (project / 'opencode.json').write_text(json.dumps(config))
            def verify(source):
                return verify_training_source(source, source_sha256=hashlib.sha256(source).hexdigest(),
                                              task=TASK, scratch_parent=root, timeout_seconds=5)
            original_build = harness.build_opencode_sandbox_command
            def build_with_logs(*args, **kwargs):
                command = original_build(*args, **kwargs)
                mount = command.index('--clearenv')
                command[mount:mount] = ['--ro-bind', str(local_runtime.resolve()),
                                        '/workspace/.opencode/node_modules']
                index = command.index('run')
                command[index+1:index+1] = ['--print-logs', '--log-level', 'DEBUG']
                return command
            harness.build_opencode_sandbox_command = build_with_logs
            try:
                result, raw, events = harness.run_opencode_agent(
                project, base_url=f'http://127.0.0.1:{provider.server_port}',
                model='fake/'+native.DEFAULT_MODEL, timeout_s=45,
                opencode_bin=str(native.DEFAULT_OPENCODE), sandbox=True,
                sandbox_network_mode='isolated', bwrap_bin='/usr/bin/bwrap',
                prompt='Write the synthetic transform in solver.py, then finish.',
                inline_feedback_handler=verify,
                inline_feedback_plugin_sha256=native._sha256(plugin_source),
                )
            finally:
                harness.build_opencode_sandbox_command = original_build
            tool_messages = [m for req in provider.requests for m in req.get('messages',[])
                             if m.get('role') == 'tool']
            observed = '\n'.join(str(m.get('content')) for m in tool_messages)
            source_hash = hashlib.sha256(SOURCE).hexdigest()
            passed = ('HOST_TRAIN_VERIFY source_sha256='+source_hash+' status=pass' in observed
                      and 'ALL 1 training pairs: PASSED' in observed
                      and (project/'solver.py').read_bytes() == SOURCE)
            receipt = {'schema':'opencode-inline-feedback-sandbox-smoke-v1',
                       'synthetic_only':True, 'gpu_calls':False,
                       'observed_unix':time.time(), 'provider_requests':len(provider.requests),
                       'source_sha256':source_hash, 'tool_result_host_pass':passed,
                       'opencode_result_status':result.get('status'),
                       'event_count':len(events), 'raw_bytes':len(raw),
                       'plugin_sha256':native._sha256(ROOT/'src/modules/opencode_inline_training_feedback_plugin.js'),
                       'opencode_sha256':native._sha256(native.DEFAULT_OPENCODE),
                       'passed':passed}
            RECEIPT.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
            print(json.dumps(receipt, indent=2))
            if not passed:
                print('tool_result_tail',observed[-1600:])
                print('raw_tail',raw[-1600:])
                stderr = project/'.sandbox/opencode.raw.stderr'
                if stderr.exists():
                    print('stderr_tail',stderr.read_text(errors='replace')[-2400:])
                raise SystemExit(1)


if __name__ == '__main__':
    main()
