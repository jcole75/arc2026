#!/usr/bin/env python3
"""Summarize completed OpenAI-compatible responses after a timed run has ended."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile


def usage_from_response(path: Path) -> dict[str, int] | None:
    try:
        text = path.read_text(errors='replace')
    except OSError:
        return None
    candidates = []
    stripped = text.lstrip()
    if stripped.startswith('{'):
        try:
            candidates.append(json.loads(text))
        except json.JSONDecodeError:
            pass
    else:
        for line in text.splitlines():
            if not line.startswith('data: '):
                continue
            payload = line[6:].strip()
            if payload == '[DONE]':
                continue
            try:
                candidates.append(json.loads(payload))
            except json.JSONDecodeError:
                continue
    for item in reversed(candidates):
        usage = item.get('usage') if isinstance(item, dict) else None
        if isinstance(usage, dict):
            prompt = int(usage.get('prompt_tokens') or usage.get('input_tokens') or 0)
            completion = int(usage.get('completion_tokens') or usage.get('output_tokens') or 0)
            total = int(usage.get('total_tokens') or prompt + completion)
            return {'input_tokens': prompt, 'output_tokens': completion, 'total_tokens': total}
    return None


def request_session_id(path: Path) -> str | None:
    """Return the stable OpenCode session ID recorded by the HTTP relay."""
    try:
        request = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    headers = {}
    for pair in request.get('headers') or []:
        if isinstance(pair, list) and len(pair) == 2:
            headers[str(pair[0]).lower()] = str(pair[1])
    session_id = headers.get('x-session-id')
    affinity = headers.get('x-session-affinity')
    if session_id and affinity and session_id != affinity:
        raise ValueError(f'conflicting session headers in {path}')
    return session_id or affinity


def session_task_map_from_scratch(scratch_root: Path) -> dict[str, str]:
    """Read sealed OpenCode databases through disposable local copies.

    The task identity is the harness workspace name (``scratch_<task_id>``),
    while the session identity is OpenCode's primary key.  This avoids the
    invalid shortcut of assigning requests by arrival order under concurrency.
    """
    mapping: dict[str, str] = {}
    workspaces = sorted(scratch_root.glob('scratch_*'))
    if not workspaces:
        raise ValueError(f'no task workspaces under {scratch_root}')
    with tempfile.TemporaryDirectory(prefix='opencode-session-map-') as temp:
        temp_root = Path(temp)
        for index, workspace in enumerate(workspaces):
            source = workspace / '.local/share/opencode/opencode.db'
            if not source.is_file():
                raise ValueError(f'missing OpenCode database: {source}')
            copied = temp_root / f'{index}.db'
            shutil.copy2(source, copied)
            for suffix in ('-wal', '-shm'):
                sidecar = Path(str(source) + suffix)
                if sidecar.is_file():
                    shutil.copy2(sidecar, Path(str(copied) + suffix))
            task_id = workspace.name.removeprefix('scratch_')
            connection = sqlite3.connect(f'file:{copied}?mode=ro', uri=True)
            try:
                rows = connection.execute('SELECT id FROM session').fetchall()
            finally:
                connection.close()
            if not rows:
                raise ValueError(f'no OpenCode session in {source}')
            for (session_id,) in rows:
                previous = mapping.setdefault(str(session_id), task_id)
                if previous != task_id:
                    raise ValueError(f'session {session_id} maps to multiple tasks')
    return mapping


def summarize(capture_root: Path, *, returned_tasks: int | None = None,
              scratch_root: Path | None = None) -> dict:
    session_tasks = (session_task_map_from_scratch(scratch_root)
                     if scratch_root is not None else {})
    complete, missing = [], []
    per_task: dict[str, dict[str, object]] = {}
    unassigned: list[str] = []
    observed_sessions: set[str] = set()
    for directory in sorted(capture_root.glob('*')):
        if not directory.is_dir():
            continue
        session_id = request_session_id(directory / 'request.json')
        if session_id:
            observed_sessions.add(session_id)
        task_id = session_tasks.get(session_id or '')
        if task_id is None and scratch_root is not None:
            unassigned.append(directory.name)
        row = None
        if task_id is not None:
            row = per_task.setdefault(task_id, {
                'session_ids': [], 'requests': 0,
                'completed_responses_with_usage': 0,
                'responses_without_complete_usage': 0,
                'input_tokens': 0, 'output_tokens': 0, 'total_tokens': 0,
            })
            row['requests'] = int(row['requests']) + 1
            if session_id not in row['session_ids']:
                row['session_ids'].append(session_id)
        result_path = directory / 'result.json'
        response_path = directory / 'response.body'
        try:
            result = json.loads(result_path.read_text())
        except (OSError, ValueError):
            missing.append(directory.name)
            if row is not None:
                row['responses_without_complete_usage'] = int(
                    row['responses_without_complete_usage']) + 1
            continue
        usage = (usage_from_response(response_path)
                 if result.get('complete') is True else None)
        if usage is None:
            missing.append(directory.name)
            if row is not None:
                row['responses_without_complete_usage'] = int(
                    row['responses_without_complete_usage']) + 1
        else:
            complete.append({'request': directory.name, **usage})
            if row is not None:
                row['completed_responses_with_usage'] = int(
                    row['completed_responses_with_usage']) + 1
                for key in ('input_tokens', 'output_tokens', 'total_tokens'):
                    row[key] = int(row[key]) + usage[key]
    totals = {
        key: sum(row[key] for row in complete)
        for key in ('input_tokens', 'output_tokens', 'total_tokens')
    }
    summary = {
        'schema': 'openai-http-capture-token-summary-v2',
        'capture_root': str(capture_root),
        'completed_responses_with_usage': len(complete),
        'responses_without_complete_usage': len(missing),
        **totals,
        'token_usage_incomplete': bool(missing),
        'missing_request_ids': missing,
    }
    if returned_tasks:
        summary['aggregate_total_tokens_per_returned_task'] = (
            totals['total_tokens'] / returned_tasks)
        summary['returned_tasks_denominator'] = returned_tasks
    if scratch_root is not None:
        unassigned_set = set(unassigned)
        summary['unassigned_usage'] = {
            key: sum(row[key] for row in complete if row['request'] in unassigned_set)
            for key in ('input_tokens', 'output_tokens', 'total_tokens')
        }
        summary['unassigned_usage']['responses_without_complete_usage'] = len(
            unassigned_set.intersection(missing))
        for key in ('input_tokens', 'output_tokens', 'total_tokens'):
            if (sum(int(row[key]) for row in per_task.values())
                    + summary['unassigned_usage'][key] != totals[key]):
                raise ValueError(f'task attribution does not reconcile: {key}')
        summary['per_task_attribution_available'] = not unassigned
        summary['per_task_usage_is_lower_bound'] = bool(missing)
        summary['per_task_usage'] = dict(sorted(per_task.items()))
        summary['session_mapping'] = {
            'method': 'x-session-id header to copied sealed OpenCode SQLite session table',
            'scratch_root': str(scratch_root),
            'mapped_sessions': len(observed_sessions & session_tasks.keys()),
            'observed_sessions': len(observed_sessions),
            'workspace_sessions': len(session_tasks),
            'unassigned_request_ids': unassigned,
        }
    elif returned_tasks:
        summary['per_task_attribution_available'] = False
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--returned-tasks', type=int)
    parser.add_argument('--scratch-root', type=Path,
                        help='sealed task scratch root used to map sessions to task IDs')
    args = parser.parse_args()
    summary = summarize(args.capture_root, returned_tasks=args.returned_tasks,
                        scratch_root=args.scratch_root)
    output = json.dumps(summary, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
