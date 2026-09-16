#!/usr/bin/env python3
"""CPU-only isolated --pure OpenCode write -> relay training feedback smoke."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import time

from src.modules.opencode_arc_runner import run_opencode_agent

try:
    from . import smoke_arc_opencode_autonomous_contract_native as native
    from .smoke_opencode_tool_after_feedback_native import Server
    from .opencode_inline_training_verifier import verify_training_source
except ImportError:
    import smoke_arc_opencode_autonomous_contract_native as native
    from smoke_opencode_tool_after_feedback_native import Server
    from opencode_inline_training_verifier import verify_training_source

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / 'docs/experiments/opencode_inline_feedback_pure_sandbox_smoke_20260914.json'
SOURCE = b'def transform(grid):\n    return grid\n'
TASK = {'train': [{'input': [[1]], 'output': [[1]]}], 'test': [{'input': [[2]]}]}


def main():
    with tempfile.TemporaryDirectory(prefix='opencode-inline-pure-') as t:
        root = Path(t)
        project = root / 'project'
        project.mkdir()
        solver = project / 'solver.py'
        solver.write_text('# initial stub\n')
        with Server(Path('/workspace')) as provider:
            config = native._config(provider.server_port, 'instructions', project)
            config['provider']['fake']['models'][native.DEFAULT_MODEL]['tool_call'] = True
            (project / 'opencode.json').write_text(json.dumps(config))
            verifier_reports = []
            def verify(source):
                report = verify_training_source(source, source_sha256=hashlib.sha256(source).hexdigest(),
                                                task=TASK, scratch_parent=root, timeout_seconds=5)
                verifier_reports.append(report)
                return report
            result, raw, events = run_opencode_agent(
                project, base_url=f'http://127.0.0.1:{provider.server_port}',
                model='fake/'+native.DEFAULT_MODEL, timeout_s=40,
                opencode_bin=str(native.DEFAULT_OPENCODE), sandbox=True,
                sandbox_network_mode='isolated', bwrap_bin='/usr/bin/bwrap',
                prompt='Write the synthetic transform in solver.py, then finish.',
                inline_feedback_handler=verify, inline_feedback_source_path=solver,
            )
            tool_messages = [m for req in provider.requests for m in req.get('messages',[])
                             if m.get('role') == 'tool']
            observed = '\n'.join(str(m.get('content')) for m in tool_messages)
            source_hash = hashlib.sha256(SOURCE).hexdigest()
            passed = ('HOST_TRAIN_VERIFY source_sha256='+source_hash+' status=pass' in observed
                      and 'ALL 1 training pairs: PASSED' in observed
                      and solver.read_bytes() == SOURCE
                      and len(verifier_reports) == 1
                      and verifier_reports[0]['query_inputs_executed'] is False
                      and len(result.get('inline_feedback_events') or []) == 1)
            receipt = {'schema':'opencode-inline-feedback-pure-sandbox-smoke-v1',
                       'synthetic_only':True, 'gpu_calls':False,
                       'runner_source':run_opencode_agent.__code__.co_filename,
                       'runner_sha256':native._sha256(Path(run_opencode_agent.__code__.co_filename)),
                       'observed_unix':time.time(), 'provider_requests':len(provider.requests),
                       'source_sha256':source_hash, 'tool_result_host_pass':passed,
                       'verifier_calls':len(verifier_reports),
                       'verifier_statuses':[report['status'] for report in verifier_reports],
                       'query_inputs_executed':any(report['query_inputs_executed'] for report in verifier_reports),
                       'verifier_seconds':[report['seconds'] for report in verifier_reports],
                       'inline_feedback_events':result.get('inline_feedback_events'),
                       'opencode_result_status':result.get('status'),
                       'event_count':len(events), 'raw_bytes':len(raw),
                       'opencode_sha256':native._sha256(native.DEFAULT_OPENCODE),
                       'passed':passed}
            RECEIPT.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
            print(json.dumps(receipt, indent=2))
            if not passed:
                print('tool_result_tail',observed[-1600:])
                print('raw_tail',raw[-1600:])
                stderr = project/'.sandbox/opencode.raw.stderr'
                if stderr.exists():
                    print('stderr_tail',stderr.read_text(errors='replace')[-1600:])
                raise SystemExit(1)


if __name__ == '__main__':
    main()
