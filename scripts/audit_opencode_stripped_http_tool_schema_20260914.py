#!/usr/bin/env python3
"""Inventory forwarded HTTP tool schemas in the sealed stripped-prompt archive.

This is a structural capture audit, not full semantic trace review or a token
estimate. Query labels are never read.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1'
ARCHIVE = (Path('/media/jcole75/8T/arc2026-runs') /
           f'{RUN_ID}_capture_archive/http_capture')
OUTPUT = ROOT / 'docs/experiments/opencode_stripped_http_tool_schema_20260914.json'


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    if not (ROOT / 'eval_out' / RUN_ID / 'TERMINAL').is_file():
        raise RuntimeError('source run is not terminal')
    counts: Counter[str] = Counter()
    schema_bytes: Counter[str] = Counter()
    schema_hashes: dict[str, set[str]] = defaultdict(set)
    system_hashes: Counter[str] = Counter()
    missing = []
    source_counts: Counter[str] = Counter()
    total_forwarded_bytes = 0
    largest = (0, None)
    directories = sorted(p for p in ARCHIVE.iterdir() if p.is_dir() and p.name[:1].isdigit())
    for directory in directories:
        path = directory / 'forwarded_request.body'
        if not path.is_file():
            # The capture writes a separate body only when the proxy changed
            # it. For a byte-identical forward, request.body is authoritative.
            candidate = directory / 'request.body'
            meta = json.loads((directory / 'request.json').read_text())
            if (not candidate.is_file() or
                    digest(candidate.read_bytes()) != meta.get('forwarded_body_sha256')):
                missing.append(directory.name)
                continue
            path = candidate
        source_counts[path.name] += 1
        raw = path.read_bytes()
        total_forwarded_bytes += len(raw)
        if len(raw) > largest[0]:
            largest = len(raw), directory.name
        request = json.loads(raw)
        for tool in request.get('tools') or []:
            function = tool.get('function') or {}
            name = function.get('name') or '<unnamed>'
            encoded = json.dumps(tool, sort_keys=True, separators=(',', ':')).encode()
            counts[name] += 1
            schema_bytes[name] += len(encoded)
            schema_hashes[name].add(digest(encoded))
        for message in request.get('messages') or []:
            if message.get('role') == 'system':
                content = message.get('content')
                encoded = json.dumps(content, sort_keys=True).encode()
                system_hashes[digest(encoded)] += 1
    completed_calls: Counter[str] = Counter()
    seen_call_ids = set()
    event_files = []
    task_trees = set()
    for cohort in ('scratch_first15', 'scratch_last15'):
        for path in sorted((ARCHIVE.parent / cohort).glob('scratch_*/.sandbox/*.events.jsonl')):
            task_id = path.parent.parent.name.removeprefix('scratch_')
            task_trees.add(task_id)
            event_files.append({'path': str(path.relative_to(ARCHIVE.parent)),
                                'bytes': path.stat().st_size, 'sha256': digest(path.read_bytes())})
            for line_number, line in enumerate(path.read_text().splitlines(), 1):
                try:
                    event = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f'{path}:{line_number}: invalid event JSON') from exc
                part = event.get('part', event) if isinstance(event, dict) else {}
                state = part.get('state') or {}
                if part.get('type') != 'tool' or state.get('status') not in ('completed', 'error'):
                    continue
                call_id = part.get('callID') or part.get('id') or (path.name, line_number)
                if (task_id, call_id) in seen_call_ids:
                    continue
                seen_call_ids.add((task_id, call_id))
                completed_calls[part.get('tool') or '<unnamed>'] += 1
    result = {
        'schema': 'opencode-stripped-http-tool-schema-v1',
        'run_id': RUN_ID,
        'scope': 'All available forwarded HTTP request bodies in the sealed capture archive; structural only.',
        'request_directories': len(directories),
        'forwarded_requests': len(directories) - len(missing),
        'missing_forwarded_requests': missing,
        'forwarded_body_source_counts': dict(source_counts),
        'total_forwarded_request_bytes': total_forwarded_bytes,
        'largest_forwarded_request': {'bytes': largest[0], 'directory': largest[1]},
        'tool_occurrences': dict(sorted(counts.items())),
        'tool_schema_bytes_repeated': dict(sorted(schema_bytes.items())),
        'tool_schema_hashes': {k: sorted(v) for k, v in sorted(schema_hashes.items())},
        'system_message_hash_occurrences': dict(sorted(system_hashes.items())),
        'archived_task_scratch_trees': len(task_trees),
        'event_files': event_files,
        'completed_tool_calls_deduplicated_by_task_call_id': dict(sorted(completed_calls.items())),
        'caveat': ('Serialized bytes are not token counts or billable context. Repeated tools may be '
                   'prompt-cached. Saved event calls cover only archived task scratch; two panel tasks '
                   'have no copied scratch tree. Full unique-content '
                   'root/helper audit and incomplete response tails remain open.'),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUTPUT)


if __name__ == '__main__':
    main()
