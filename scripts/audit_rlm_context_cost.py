#!/usr/bin/env python3
"""Read native OpenCode execution metadata without inspecting query solutions.

This is an offline diagnosis tool, never solver feedback. It counts each task
and observed session once, despite duplicated records for multi-query tasks.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3


def summarize_database(database: Path, session_ids: set[str]) -> dict:
    if not session_ids:
        raise ValueError('No observed session IDs; refusing an unscoped database read')
    placeholders = ','.join('?' for _ in session_ids)
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as connection:
        connection.execute('PRAGMA query_only=ON')
        messages = [json.loads(row[0]) for row in connection.execute(
            f'SELECT data FROM message WHERE session_id IN ({placeholders}) ORDER BY time_created,id',
            sorted(session_ids))]
        parts = [json.loads(row[0]) for row in connection.execute(
            f'SELECT data FROM part WHERE session_id IN ({placeholders}) ORDER BY time_created,id',
            sorted(session_ids))]
    groups = {}
    for message in messages:
        if message.get('role') != 'assistant':
            continue
        group = 'compaction' if message.get('agent') == 'compaction' else 'solver'
        stats = groups.setdefault(group, {'messages': 0, 'measured_token_messages': 0,
            'input_tokens': 0, 'output_tokens': 0, 'reasoning_tokens_field': 0,
            'message_wall_seconds_sum': 0.0, 'timed_messages': 0,
            'missing_token_messages': 0, 'finish_reasons': Counter()})
        stats['messages'] += 1
        stats['finish_reasons'][str(message.get('finish') or 'missing')] += 1
        tokens = message.get('tokens')
        if isinstance(tokens, dict) and any(tokens.get(k) for k in ('input', 'output', 'total')):
            stats['measured_token_messages'] += 1
            for source, target in (('input', 'input_tokens'), ('output', 'output_tokens'),
                                   ('reasoning', 'reasoning_tokens_field')):
                stats[target] += int(tokens.get(source) or 0)
        else:
            stats['missing_token_messages'] += 1
        timing = message.get('time') or {}
        start, end = timing.get('created'), timing.get('completed')
        if isinstance(start, (int, float)) and isinstance(end, (int, float)) and end >= start:
            stats['message_wall_seconds_sum'] += (end - start) / 1000
            stats['timed_messages'] += 1
    for stats in groups.values():
        stats['finish_reasons'] = dict(stats['finish_reasons'])
        stats['message_wall_seconds_sum'] = round(stats['message_wall_seconds_sum'], 3)
    tools = Counter()
    reads = Counter()
    for part in parts:
        if part.get('type') == 'tool':
            name = part.get('tool', 'unknown')
            tools[name] += 1
            if name == 'read':
                filename = (part.get('state') or {}).get('input', {}).get('filePath')
                if filename:
                    reads[str(filename)] += 1
    return {'database': str(database), 'session_ids': sorted(session_ids), 'groups': groups,
            'compaction_events': sum(part.get('type') == 'compaction' for part in parts),
            'reasoning_characters': sum(len(part.get('text') or '') for part in parts
                                        if part.get('type') == 'reasoning'),
            'tool_counts': dict(tools), 'read_file_counts': dict(reads)}


def build_report(records_path: Path, scratch_root: Path | None = None) -> dict:
    raw = records_path.read_bytes()
    records = json.loads(raw)
    tasks = {}
    for row in records['records']:
        task = tasks.setdefault(row['task_id'], {'sessions': set(), 'row': row})
        task['sessions'].update(stage['session_id'] for stage in row.get('stages', [])
                                if stage.get('session_id'))
    result = []
    for task_id, task in sorted(tasks.items()):
        row = task['row']
        workspace = (scratch_root / ('scratch_' + task_id) if scratch_root else Path(row['workspace']))
        database = workspace / '.local/share/opencode/opencode.db'
        summary = summarize_database(database, task['sessions'])
        result.append({'task_id': task_id, 'task_seconds': row.get('seconds'),
                       'training_verified': row.get('training_ok_final'), **summary})
    totals = {key: sum(task.get(key, 0) for task in result)
              for key in ('compaction_events', 'reasoning_characters')}
    for group in ('solver', 'compaction'):
        totals[group] = {key: sum(task['groups'].get(group, {}).get(key, 0) for task in result)
                        for key in ('messages', 'input_tokens', 'output_tokens',
                                    'reasoning_tokens_field', 'message_wall_seconds_sum',
                                    'missing_token_messages')}
    return {'schema': 'arc-rlm-context-cost-v1',
            'generated_utc': datetime.now(timezone.utc).isoformat(),
            'records_path': str(records_path), 'records_sha256': hashlib.sha256(raw).hexdigest(),
            'task_count': len(result), 'query_records': len(records['records']),
            'query_labels_read': False, 'query_predictions_used': False,
            'limits': ['Native OpenCode token fields may omit interrupted messages; lower-bound accounting.',
                       'Message wall times include serving wait and execution overlap across tasks.',
                       'Compaction cost is diagnostic, not a measured speedup from removing compaction.',
                       'Read-file counts exclude data accessed indirectly through bash or the REPL.'],
            'totals': totals, 'tasks': result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--scratch-root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.records, args.scratch_root)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'task_count': report['task_count'], 'totals': report['totals']}))


if __name__ == '__main__':
    main()
