#!/usr/bin/env python3
"""Hash and map the stripped-prompt task 135a2760 root/helper HTTP chain.

This is a coverage and timing receipt; it never reads query labels. Semantic
findings belong in the accompanying report after sequential content review.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1'
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / f'{RUN_ID}_capture_archive'
TASK = '135a2760'
OUT = ROOT / 'docs/experiments/opencode_stripped_task135_http_20260914.json'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sessions() -> tuple[str, set[str], list[dict]]:
    sandbox = ARCHIVE / 'scratch_first15' / f'scratch_{TASK}' / '.sandbox'
    files = [sandbox / 'solver.events.jsonl', sandbox / 'no_write_rescue.events.jsonl']
    seen: set[str] = set()
    helper: set[str] = set()
    inventory = []
    for path in files:
        inventory.append({'path': str(path.relative_to(ARCHIVE)),
                          'bytes': path.stat().st_size, 'sha256': sha(path)})
        for number, line in enumerate(path.read_text().splitlines(), 1):
            event = json.loads(line)
            if event.get('sessionID'):
                seen.add(event['sessionID'])
            part = event.get('part') or {}
            state = part.get('state') or {}
            if part.get('type') == 'tool' and part.get('tool') == 'task':
                for match in re.finditer(r'<task id="([^"]+)"', str(state.get('output', ''))):
                    helper.add(match.group(1))
    if len(seen) != 1 or len(helper) != 1:
        raise ValueError(f'expected one root and one helper session: {seen}, {helper}')
    return next(iter(seen)), helper, inventory


def task_tool_prompts(response: Path) -> list[str]:
    calls: dict[int, dict[str, str]] = defaultdict(lambda: {'name': '', 'arguments': ''})
    if not response.is_file():
        return []
    for line in response.open(errors='replace'):
        if not line.startswith('data: '):
            continue
        try:
            event = json.loads(line[6:])
        except ValueError:
            continue
        for choice in event.get('choices') or []:
            for piece in (choice.get('delta') or {}).get('tool_calls') or []:
                call = calls[piece.get('index', 0)]
                function = piece.get('function') or {}
                call['name'] += function.get('name') or ''
                call['arguments'] += function.get('arguments') or ''
    prompts = []
    for call in calls.values():
        if call['name'] == 'task':
            try:
                prompts.append(json.loads(call['arguments'])['prompt'])
            except (ValueError, KeyError) as exc:
                raise ValueError(f'incomplete task-tool argument in {response}') from exc
    return prompts


def response_counts(path: Path) -> tuple[dict[str, int], str | None, int]:
    counts: Counter[str] = Counter()
    finish = None
    events = 0
    for line in path.open(errors='replace'):
        if not line.startswith('data: '):
            continue
        try:
            event = json.loads(line[6:])
        except ValueError:
            continue
        events += 1
        for choice in event.get('choices') or []:
            finish = choice.get('finish_reason') or finish
            for key, value in (choice.get('delta') or {}).items():
                if isinstance(value, str):
                    counts[key] += len(value)
                elif key == 'tool_calls':
                    counts['tool_call_delta_events'] += len(value)
    return dict(counts), finish, events


def main() -> None:
    if not (ROOT / 'eval_out' / RUN_ID / 'TERMINAL').is_file():
        raise RuntimeError('source run is not terminal')
    root_session, helper_sessions, events = sessions()
    directories = sorted(directory for directory in (ARCHIVE / 'http_capture').iterdir()
                         if directory.is_dir() and directory.name[:1].isdigit())
    first_requests: dict[str, Path] = {}
    root_task_prompts = []
    for directory in directories:
        meta = json.loads((directory / 'request.json').read_text())
        headers = {name.lower(): value for name, value in meta.get('headers', [])}
        session = headers.get('x-session-id')
        if session:
            first_requests.setdefault(session, directory)
        if session == root_session:
            response = directory / 'response.body'
            if not response.is_file():
                response = directory / 'response.body.partial'
            for prompt in task_tool_prompts(response):
                root_task_prompts.append({'source_sequence': meta['sequence'], 'prompt': prompt})
    prompt_matches = []
    for session, directory in first_requests.items():
        forward = directory / 'forwarded_request.body'
        if not forward.is_file():
            forward = directory / 'request.body'
        request = json.loads(forward.read_text())
        first_user = next((message.get('content') for message in request.get('messages') or []
                           if message.get('role') == 'user'), None)
        for item in root_task_prompts:
            if first_user == item['prompt']:
                helper_sessions.add(session)
                prompt_matches.append({'root_sequence': item['source_sequence'],
                                       'helper_first_sequence': int(directory.name[:6]),
                                       'helper_session_id': session,
                                       'prompt_sha256': hashlib.sha256(item['prompt'].encode()).hexdigest(),
                                       'prompt_characters': len(item['prompt'])})
    if len(helper_sessions) != 2 or len(prompt_matches) != 2:
        raise ValueError(f'expected two helper sessions with exact prompt matches: {helper_sessions}, {prompt_matches}')
    rows = []
    for directory in directories:
        meta = json.loads((directory / 'request.json').read_text())
        headers = {name.lower(): value for name, value in meta.get('headers', [])}
        session = headers.get('x-session-id')
        if session not in {root_session, *helper_sessions}:
            continue
        forward = directory / 'forwarded_request.body'
        if not forward.is_file():
            forward = directory / 'request.body'
        if sha(forward) != meta.get('forwarded_body_sha256'):
            raise ValueError(f'forwarded request hash mismatch: {directory}')
        result_path = directory / 'result.json'
        result = json.loads(result_path.read_text()) if result_path.is_file() else None
        response = directory / 'response.body'
        if not response.is_file():
            response = directory / 'response.body.partial'
        if response.is_file() and result is not None:
            expected = result.get('response_body_sha256')
            if expected and sha(response) != expected:
                raise ValueError(f'response hash mismatch: {directory}')
        counts, finish, sse_events = response_counts(response) if response.is_file() else ({}, None, 0)
        rows.append({
            'sequence': meta['sequence'], 'directory': directory.name,
            'session_role': 'root' if session == root_session else 'helper',
            'started_unix': meta['started_unix'],
            'duration_seconds': result.get('duration_seconds') if result else None,
            'request_path': str(forward.relative_to(ARCHIVE)),
            'request_bytes': forward.stat().st_size, 'request_sha256': sha(forward),
            'response_path': str(response.relative_to(ARCHIVE)) if response.is_file() else None,
            'response_bytes': response.stat().st_size if response.is_file() else None,
            'response_sha256': sha(response) if response.is_file() else None,
            'response_complete': bool(result and result.get('complete')),
            'finish_reason': finish, 'sse_events': sse_events,
            'delta_characters': counts,
        })
    rows.sort(key=lambda row: row['sequence'])
    if len(rows) != 33 or sum(row['session_role'] == 'root' for row in rows) != 10:
        raise ValueError('task chain coverage differs from archived 10 root + 23 helper requests')
    if sum(row['response_path'] and row['response_path'].endswith('.partial') for row in rows) != 2:
        raise ValueError('expected two partial response bodies')
    receipt = {
        'schema': 'opencode-stripped-task135-http-coverage-v1',
        'run_id': RUN_ID, 'task_id': TASK,
        'scope': ('One task root session and two task-tool helpers, matched by event session ID/result '
                  'and exact root-task-prompt to helper-first-request content; no query labels read.'),
        'root_session_id': root_session, 'helper_session_ids': sorted(helper_sessions),
        'helper_prompt_matches': prompt_matches,
        'stage_event_files': events, 'request_rows': rows,
        'root_request_count': 10, 'helper_request_count': 23,
        'partial_response_count': 2,
        'caveat': ('This inventory covers the mapped task/tool-helper HTTP chain, not all 1,612 '
                   'archived requests. One root and one helper response have only saved partial prefixes; the '
                   'second helper call is absent from the saved stage events after an unclosed tail. '
                   'A separate report records which unique payload content has been read.'),
    }
    OUT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(OUT)


if __name__ == '__main__':
    main()
