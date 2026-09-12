#!/usr/bin/env python3
"""Summarize repeated native bash calls in OpenCode task workspaces.

Reads only solver files and local OpenCode SQLite traces. It never reads ARC
query labels or writes into a solver workspace.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import time


def audit_workspace(workspace: Path, stub_sha256: str | None, now: float) -> dict | None:
    db = workspace / '.local/share/opencode/opencode.db'
    if not db.is_file():
        return None
    source = (workspace / 'solver.py').read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    connection = sqlite3.connect(f'file:{db}?mode=ro', uri=True, timeout=2)
    commands: list[str] = []
    outputs: list[str] = []
    steps = 0
    rescue_prompt_unix = None
    steps_after_rescue_prompt: list[float] = []
    last_event = 0.0
    try:
        for stamp, raw in connection.execute('SELECT time_created, data FROM part ORDER BY time_created'):
            stamp = stamp / 1000 if stamp > 1e12 else stamp
            last_event = max(last_event, stamp)
            part = json.loads(raw)
            if part.get('type') == 'step-start':
                steps += 1
                if rescue_prompt_unix is not None:
                    steps_after_rescue_prompt.append(stamp)
            elif (part.get('type') == 'text' and rescue_prompt_unix is None and
                  'The initial exploration budget ended before solver.py was changed.'
                  in part.get('text', '')):
                rescue_prompt_unix = stamp
            elif part.get('type') == 'tool' and part.get('tool') == 'bash':
                state = part.get('state') or {}
                if state.get('status') != 'completed':
                    continue
                commands.append(str((state.get('input') or {}).get('command', '')))
                outputs.append(str(state.get('output', '')))
    finally:
        connection.close()
    frequencies = Counter(commands)
    recent = commands[-20:]
    return {
        'task_id': workspace.name.removeprefix('scratch_'),
        'solver_bytes': len(source),
        'solver_sha256': digest,
        'solver_unchanged_stub': digest == stub_sha256 if stub_sha256 else None,
        'model_steps': steps,
        'rescue_prompt_unix': rescue_prompt_unix,
        'steps_after_rescue_prompt': len(steps_after_rescue_prompt),
        'rescue_50th_step_unix': (
            steps_after_rescue_prompt[49] if len(steps_after_rescue_prompt) >= 50 else None
        ),
        'completed_bash_calls': len(commands),
        'distinct_bash_commands': len(frequencies),
        'duplicate_bash_calls': sum(count - 1 for count in frequencies.values()),
        'most_repeated_identical_bash': max(frequencies.values(), default=0),
        'last20_distinct_bash_commands': len(set(recent)),
        'last20_distinct_bash_outputs': len(set(outputs[-20:])),
        'last_event_age_seconds': round(now - last_event, 1) if last_event else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scratch-root', required=True, type=Path)
    parser.add_argument('--stub-sha256')
    args = parser.parse_args()
    if not args.scratch_root.is_dir():
        parser.error('scratch root does not exist')
    now = time.time()
    rows = [row for path in sorted(args.scratch_root.glob('scratch_*'))
            if (row := audit_workspace(path, args.stub_sha256, now)) is not None]
    print(json.dumps({
        'schema': 'opencode-native-repetition-audit-v1',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'scratch_root': str(args.scratch_root),
        'query_labels_read': False,
        'workspaces_with_native_trace': len(rows),
        'rows': rows,
    }, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
