#!/usr/bin/env python3
"""Link sealed native hook journals, persisted SQLite parts and wire requests.

Only run after the budget wrapper and OpenCode task processes have stopped.
SQLite is backed up to a disposable local copy before querying. No solver
source, query input, prediction or score is read by this auditor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

from scripts.arc_opencode_compaction_continue import DEFAULT_CONTINUE


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_parts(database: Path, part_ids: list[str]) -> dict[str, tuple[str, str, dict]]:
    with tempfile.TemporaryDirectory(prefix='arc-native-part-audit-') as tmp:
        copy = Path(tmp) / 'opencode.db'
        source = sqlite3.connect(f'file:{database}?mode=ro', uri=True)
        target = sqlite3.connect(copy)
        try:
            source.backup(target)
            rows = {}
            for part_id in part_ids:
                row = target.execute(
                    'SELECT message_id, session_id, data FROM part WHERE id=?', (part_id,)
                ).fetchone()
                if row:
                    rows[part_id] = (row[0], row[1], json.loads(row[2]))
        finally:
            target.close()
            source.close()
    return rows


def audit(run_root: Path, wire_path: Path) -> dict:
    if not (run_root / 'TERMINAL').is_file():
        raise ValueError('run lacks TERMINAL marker')
    budget = json.loads((run_root / 'BUDGET_RESULT.json').read_text())
    if not budget.get('terminal_marker_observed'):
        raise ValueError('budget wrapper did not observe terminal marker')
    scratch_root = run_root / 'text/pilot/scratch'
    if not scratch_root.is_dir():
        raise ValueError('scratch root missing')
    wire_raw = wire_path.read_bytes()
    wire = json.loads(wire_raw)
    if wire.get('schema') != 'opencode-native-continuation-wire-audit-v1':
        raise ValueError('wire audit schema mismatch')
    journals = []
    errors = []
    scratch_dirs = sorted(p for p in scratch_root.iterdir()
                          if p.is_dir() and p.name.startswith('scratch_'))
    for scratch in scratch_dirs:
        journal = scratch / 'compaction-continuation.jsonl'
        if not journal.is_file():
            continue
        raw = journal.read_bytes()
        database = scratch / '.local/share/opencode/opencode.db'
        if not database.is_file():
            errors.append({'scratch': scratch.name, 'issue': 'journal_without_database'})
            continue
        entries = [json.loads(line) for line in raw.splitlines()]
        part_ids = [entry['part_id'] for entry in entries
                    if isinstance(entry.get('part_id'), str)]
        stored_parts = read_parts(database, part_ids)
        for line_number, entry in enumerate(entries, start=1):
            part_id, message_id = entry.get('part_id'), entry.get('message_id')
            if not isinstance(part_id, str) or not isinstance(message_id, str):
                errors.append({'scratch': scratch.name, 'line': line_number,
                               'issue': 'journal_missing_part_or_message_id'})
                continue
            stored = stored_parts.get(part_id)
            if stored is None:
                errors.append({'scratch': scratch.name, 'line': line_number,
                               'issue': 'journal_part_absent_from_sqlite', 'part_id': part_id})
                continue
            stored_message_id, session_id, data = stored
            marked_default = (
                stored_message_id == message_id and data.get('type') == 'text'
                and data.get('synthetic') is True
                and (data.get('metadata') or {}).get('compaction_continue') is True
                and data.get('text') == DEFAULT_CONTINUE
                and entry.get('action') == 'replace_marked_default_continuation'
            )
            if not marked_default:
                errors.append({'scratch': scratch.name, 'line': line_number,
                               'issue': 'journal_part_not_exact_marked_default', 'part_id': part_id})
            journals.append({
                'scratch': scratch.name, 'journal_sha256': sha(raw),
                'journal_line': line_number, 'part_id': part_id,
                'message_id': message_id, 'session_id': session_id,
                'hook_unix_ms': entry.get('time'), 'marked_default_in_sqlite': marked_default,
            })
    replacements = [row for row in wire.get('first_exact_exposures') or []
                    if row.get('continuation') == 'arc_replacement'
                    and row.get('exact_text_part') is True
                    and row.get('completed_upstream_200') is True]
    links = []
    for row in replacements:
        request_ms = float(row['request_started_unix']) * 1000
        candidates = [entry for entry in journals
                      if entry['marked_default_in_sqlite']
                      and entry['session_id'] == row.get('session_id')
                      and isinstance(entry['hook_unix_ms'], (int, float))
                      and entry['hook_unix_ms'] <= request_ms]
        candidate_part_ids = sorted({entry['part_id'] for entry in candidates})
        links.append({
            'session_id': row.get('session_id'), 'request_sequence': row.get('sequence'),
            'request_started_unix': row.get('request_started_unix'),
            'forwarded_body_sha256': row.get('forwarded_body_sha256'),
            'eligible_marked_journal_events_before_request': len(candidates),
            'eligible_distinct_marked_parts_before_request': len(candidate_part_ids),
            'part_ids': candidate_part_ids,
            'unambiguous_persisted_part_link': len(candidate_part_ids) == 1,
        })
    return {
        'schema': 'opencode-native-continuation-storage-wire-link-v1',
        'run_root': str(run_root), 'wire_audit_sha256': sha(wire_raw),
        'scratch_dirs_inspected': len(scratch_dirs),
        'journal_entries_with_persisted_parts': len(journals),
        'journal_entries': journals, 'errors': errors,
        'exact_completed_replacements': len(replacements),
        'replacement_links': links,
        'unambiguous_link_count': sum(row['unambiguous_persisted_part_link'] for row in links),
        'limitations': (
            'The SQLite part is a persisted pre-hook value and the journal records its mutation, '
            'but the provider request has no native part ID. A unique same-session prior part '
            'supports linkage; it does not prove a byte-for-byte whole-request diff or a useful '
            'model action. Request timestamps and journal timestamps use the same remote clock.'
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_root', type=Path)
    parser.add_argument('wire_audit', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = json.dumps(audit(args.run_root, args.wire_audit), indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
