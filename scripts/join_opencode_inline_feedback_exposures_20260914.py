#!/usr/bin/env python3
"""Join sealed wire exposures to persisted task/stage tool calls.

This is a provenance join, not a causal-use or query-correctness test. Run it
only on a post-seal wire audit and sealed task records.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def join(wire: dict, records: dict) -> dict:
    if wire.get('schema') != 'opencode-inline-feedback-wire-audit-v1':
        raise ValueError('wrong wire audit schema')
    if not isinstance(records.get('records'), list):
        raise ValueError('missing records list')
    # Several query rows can refer to the same task-group trajectory. Exact
    # (session, call ID) deduplication prevents those rows inflating exposure.
    calls: dict[tuple[str, str], dict] = {}
    conflicting_calls = []
    task_ids = set()
    for record in records['records']:
        task = record.get('task_id')
        if not isinstance(task, str):
            continue
        task_ids.add(task)
        for stage in record.get('stages') or []:
            session = stage.get('session_id')
            trace = stage.get('tool_trace') or []
            if not isinstance(session, str) or not isinstance(trace, list):
                continue
            for ordinal, call in enumerate(trace):
                call_id = call.get('call_id') if isinstance(call, dict) else None
                if not isinstance(call_id, str) or not call_id:
                    continue
                key = (session, call_id)
                row = {
                    'task_id': task,
                    'stage': stage.get('name'),
                    'tool_name': call.get('name'),
                    'tool_status': call.get('status'),
                    'tool_ordinal': ordinal,
                    'later_tool_events_in_stage': len(trace) - ordinal - 1,
                }
                old = calls.setdefault(key, row)
                identity = ('task_id', 'stage', 'tool_name', 'tool_status', 'tool_ordinal')
                if any(old[field] != row[field] for field in identity):
                    if key not in conflicting_calls:
                        conflicting_calls.append(key)
                else:
                    # Two query rows can have a shorter/longer persisted view
                    # of the same trace. That does not change call identity.
                    old['later_tool_events_in_stage'] = max(
                        old['later_tool_events_in_stage'], row['later_tool_events_in_stage'])
    linked = []
    for exposure in wire.get('first_exposures') or []:
        if not exposure.get('completed_upstream_200'):
            raise ValueError('first exposure did not complete upstream HTTP 200')
        key = (exposure.get('session_id'), exposure.get('tool_call_id'))
        call = calls.get(key)
        linked.append({
            'sequence': exposure.get('sequence'),
            'session_id': exposure.get('session_id'),
            'tool_call_id': exposure.get('tool_call_id'),
            'source_sha256': exposure.get('source_sha256'),
            'diagnostic_status': exposure.get('status'),
            'request_started_unix': exposure.get('request_started_unix'),
            'task_id': call['task_id'] if call else None,
            'stage': call['stage'] if call else None,
            'tool_name': call['tool_name'] if call else exposure.get('tool_name'),
            'tool_status': call['tool_status'] if call else None,
            'tool_ordinal': call['tool_ordinal'] if call else None,
            'later_tool_events_in_stage': call['later_tool_events_in_stage'] if call else None,
            'tool_linked_to_record': call is not None and key not in conflicting_calls,
            'wire_tool_name_matches_record': bool(call and call['tool_name'] == exposure.get('tool_name')),
            'wire_target_is_solver_py': exposure.get('tool_targets_solver_py'),
        })
    counts = Counter(row['diagnostic_status'] for row in linked)
    return {
        'schema': 'opencode-inline-feedback-exposure-join-v1',
        'record_rows': len(records['records']),
        'record_task_groups': len(task_ids),
        'distinct_persisted_tool_calls': len(calls),
        'conflicting_persisted_call_ids': len(conflicting_calls),
        'wire_first_exposures': len(linked),
        'linked_first_exposures': sum(row['tool_linked_to_record'] for row in linked),
        'unlinked_first_exposures': sum(not row['tool_linked_to_record'] for row in linked),
        'linked_tool_name_mismatches': sum(
            row['tool_linked_to_record'] and not row['wire_tool_name_matches_record']
            for row in linked),
        'first_exposure_statuses': dict(counts),
        'exposures': linked,
        'limitations': (
            'A linked forwarded request shows model exposure, not use of its '
            'diagnostic. Later tool events can belong to an already-issued '
            'assistant message. Unreturned task groups may lack persisted '
            'records; raw session evidence is needed for their chronology.'
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wire_audit', type=Path)
    parser.add_argument('records', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = join(json.loads(args.wire_audit.read_text()),
                  json.loads(args.records.read_text()))
    output = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
