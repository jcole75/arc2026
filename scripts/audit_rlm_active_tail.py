#!/usr/bin/env python3
"""Read bounded native event metadata for explicitly named active ARC tasks.

No task grids, predictions, labels, reasoning text or tool-output text is emitted.
This is an observation; it never invokes a solver or alters its workspace.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time


def audit(root, task, stub_hash):
    if not re.fullmatch(r'[0-9a-f]{8}', task):
        raise ValueError('Expected exact ARC task identifier')
    folder = root / 'pilot/scratch' / ('scratch_' + task)
    trace = folder / '.sandbox/opencode.raw.stdout'
    if trace.is_symlink() or trace.stat().st_size > 64 * 1024**2:
        raise ValueError('Unexpected trace file or size')
    # Read one bounded snapshot. An incomplete final line is counted explicitly.
    raw = trace.read_bytes()
    events, malformed = [], 0
    for line in raw.splitlines():
        try:
            events.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            malformed += 1
    tools, steps = {}, {}
    for event in events:
        part = event.get('part') or {}
        if event.get('type') == 'tool_use' and part.get('callID'):
            tools[(event.get('sessionID'), part['callID'])] = event
        if event.get('type') == 'step_finish' and part.get('id'):
            steps[(event.get('sessionID'), part['id'])] = part
    reads, counts, statuses = Counter(), Counter(), Counter()
    repl_times, writes = [], []
    for event in tools.values():
        part = event['part']; name = part.get('tool'); state = part.get('state') or {}
        args = state.get('input') or {}; output = state.get('output')
        counts[str(name)] += 1; statuses[str(state.get('status'))] += 1
        path = args.get('filePath') or args.get('path')
        if name == 'read' and state.get('status') == 'completed' and isinstance(output, str) and output:
            reads[(str(path), hashlib.sha256(output.encode()).hexdigest())] += 1
        if name in ('write', 'edit') and isinstance(path, str) and path.endswith('.py'):
            writes.append({'filename': Path(path).name, 'timestamp_ms': event.get('timestamp'),
                           'status': state.get('status')})
        command = args.get('command')
        if name == 'bash' and isinstance(command, str) and 'arc_training_repl.py' in command:
            repl_times.append(event.get('timestamp'))
    token_fields = Counter()
    for part in steps.values():
        for key, value in (part.get('tokens') or {}).items():
            if isinstance(value, (int, float)):
                token_fields[key] += value
    files = [p for p in folder.glob('*.py') if p.is_file() and not p.is_symlink()]
    solver = folder / 'solver.py'
    if solver.is_symlink() or solver.stat().st_size > 1024**2:
        raise ValueError('Unexpected solver path or size')
    source = solver.read_bytes(); times = [e['timestamp'] for e in events if isinstance(e.get('timestamp'), (int, float))]
    digest = hashlib.sha256(source).hexdigest()
    return {'task_id': task, 'observed_unix': time.time(),
        'trace_file': trace.name, 'trace_sha256': hashlib.sha256(raw).hexdigest(), 'trace_bytes': len(raw),
        'malformed_lines': malformed, 'events': len(events), 'unique_tool_calls': len(tools),
        'tool_counts': dict(counts), 'tool_status_counts': dict(statuses),
        'first_event_unix': min(times) / 1000 if times else None,
        'last_event_unix': max(times) / 1000 if times else None,
        'observed_event_span_seconds': (max(times) - min(times)) / 1000 if times else None,
        'repl_command_mentions': len(repl_times),
        'last_repl_command_unix': max(repl_times) / 1000 if repl_times else None,
        'completed_step_count': len(steps), 'raw_native_token_fields': dict(token_fields),
        'completed_nonempty_reads': sum(reads.values()),
        'identical_read_repeats': sum(n - 1 for n in reads.values()),
        'explicit_python_write_edit_events': writes,
        'current_python_files': len(files), 'solver_bytes': len(source),
        'solver_sha256': digest, 'solver_matches_initial_stub': digest == stub_hash,
        'solver_mtime_unix': solver.stat().st_mtime,
        'latest_python_file_mtime_unix': max((p.stat().st_mtime for p in files), default=None)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--stub-sha256', required=True)
    parser.add_argument('--tasks', nargs='+', required=True)
    args = parser.parse_args()
    print(json.dumps({'schema': 'opencode-rlm-active-tail-metadata-v1',
        'observed_unix': time.time(), 'run_root': str(args.run_root),
        'query_labels_read': False, 'solver_invocations': 0,
        'tasks': [audit(args.run_root, task, args.stub_sha256) for task in args.tasks]}, indent=2))
