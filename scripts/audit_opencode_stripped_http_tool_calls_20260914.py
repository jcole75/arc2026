#!/usr/bin/env python3
"""Count tool calls at the HTTP boundary for the sealed stripped-prompt run.

Stage event files may stop before the corresponding HTTP stream. This script
does not read test labels, and a streamed tool call is not assumed executed
unless a helper's first forwarded request confirms its launch.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1'
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs') / f'{RUN_ID}_capture_archive'
OUT = ROOT / 'docs/experiments/opencode_stripped_http_tool_calls_20260914.json'


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def root_sessions() -> dict[str, str]:
    mapping = {}
    for path in sorted(ARCHIVE.glob('scratch_*/scratch_*/.sandbox/*.events.jsonl')):
        task_id = path.parent.parent.name.removeprefix('scratch_')
        for line in path.open():
            session = json.loads(line).get('sessionID')
            if session:
                old = mapping.setdefault(session, task_id)
                if old != task_id:
                    raise ValueError(f'event session shared by tasks: {session}')
    return mapping


def streamed_calls(path: Path) -> tuple[list[dict], str | None, dict[str, int]]:
    calls: dict[int, dict[str, str]] = defaultdict(lambda: {'name': '', 'arguments': ''})
    characters: Counter[str] = Counter()
    finish = None
    if not path.is_file():
        return [], None, {}
    for line in path.open(errors='replace'):
        if not line.startswith('data: '):
            continue
        try:
            event = json.loads(line[6:])
        except ValueError:
            continue
        for choice in event.get('choices') or []:
            finish = choice.get('finish_reason') or finish
            delta = choice.get('delta') or {}
            for key in ('reasoning', 'reasoning_content', 'content'):
                if isinstance(delta.get(key), str):
                    characters[key] += len(delta[key])
            for piece in delta.get('tool_calls') or []:
                call = calls[piece.get('index', 0)]
                function = piece.get('function') or {}
                call['name'] += function.get('name') or ''
                call['arguments'] += function.get('arguments') or ''
    return [calls[i] for i in sorted(calls)], finish, dict(characters)


def main() -> None:
    if not (ROOT / 'eval_out' / RUN_ID / 'TERMINAL').is_file():
        raise RuntimeError('source run is not terminal')
    root_by_session = root_sessions()
    directories = sorted(path for path in (ARCHIVE / 'http_capture').iterdir()
                         if path.is_dir() and path.name[:1].isdigit())
    first_by_session = {}
    task_calls = []
    tool_counts: Counter[str] = Counter()
    response_status: Counter[str] = Counter()
    result_status: Counter[str] = Counter()
    request_sessions: Counter[str | None] = Counter()
    response_metrics = []
    for directory in directories:
        meta = json.loads((directory / 'request.json').read_text())
        headers = {name.lower(): value for name, value in meta.get('headers', [])}
        session = headers.get('x-session-id')
        request_sessions[session] += 1
        if session:
            first_by_session.setdefault(session, directory)
        response = directory / 'response.body'
        result_path = directory / 'result.json'
        if result_path.is_file():
            result = json.loads(result_path.read_text())
            result_status['complete' if result.get('complete') else 'partial'] += 1
        else:
            result_status['missing'] += 1
        if response.is_file():
            response_status['complete_body_saved'] += 1
        else:
            response = directory / 'response.body.partial'
            response_status['partial_body_saved' if response.is_file() else 'no_body_saved'] += 1
        calls, finish, characters = streamed_calls(response)
        response_metrics.append({
            'sequence': meta['sequence'], 'session_id': session,
            'started_unix': meta['started_unix'],
            'duration_seconds': result.get('duration_seconds') if result_path.is_file() else None,
            'result_complete': bool(result_path.is_file() and result.get('complete')),
            'finish_reason': finish,
            'response_bytes': response.stat().st_size if response.is_file() else 0,
            'reasoning_characters': characters.get('reasoning', 0) + characters.get('reasoning_content', 0),
            'content_characters': characters.get('content', 0),
            'streamed_call_count': len(calls),
        })
        for call in calls:
            name = call['name'] or '<missing-name>'
            tool_counts[name] += 1
            if name != 'task':
                continue
            try:
                arguments = json.loads(call['arguments'])
                prompt = arguments['prompt']
            except (ValueError, KeyError) as exc:
                task_calls.append({'source_sequence': meta['sequence'],
                                   'source_session_id': session, 'parse_error': str(exc),
                                   'finish_reason': finish})
                continue
            task_calls.append({
                'source_sequence': meta['sequence'],
                'source_session_id': session,
                'source_task_id': root_by_session.get(session),
                'finish_reason': finish,
                'prompt_characters': len(prompt),
                'prompt_sha256': digest(prompt.encode()),
            })
    helper_first = {}
    for session, directory in first_by_session.items():
        forward = directory / 'forwarded_request.body'
        if not forward.is_file():
            forward = directory / 'request.body'
        meta = json.loads((directory / 'request.json').read_text())
        if digest(forward.read_bytes()) != meta.get('forwarded_body_sha256'):
            raise ValueError(f'forwarded body hash mismatch: {directory}')
        request = json.loads(forward.read_text())
        first_user = next((message.get('content') for message in request.get('messages') or []
                           if message.get('role') == 'user'), None)
        if isinstance(first_user, str):
            helper_first.setdefault(digest(first_user.encode()), []).append({
                'session_id': session, 'first_sequence': meta['sequence'],
                'prompt_characters': len(first_user),
            })
    for call in task_calls:
        if call.get('prompt_sha256'):
            call['matching_helper_first_requests'] = [row for row in
                helper_first.get(call['prompt_sha256'], [])
                if row['prompt_characters'] == call['prompt_characters']
                and row['first_sequence'] > call['source_sequence']]
    helper_by_session = {}
    for call in task_calls:
        for match in call.get('matching_helper_first_requests', []):
            session = match['session_id']
            task_id = call.get('source_task_id')
            if session in helper_by_session and helper_by_session[session] != task_id:
                raise ValueError(f'helper attributed to multiple tasks: {session}')
            helper_by_session[session] = task_id
    task_requests: dict[str, dict[str, int]] = defaultdict(lambda: {'root': 0, 'helper': 0})
    for session, count in request_sessions.items():
        if session in root_by_session:
            task_requests[root_by_session[session]]['root'] += count
        elif session in helper_by_session and helper_by_session[session]:
            task_requests[helper_by_session[session]]['helper'] += count
    unassigned = sum(count for session, count in request_sessions.items()
                     if session not in root_by_session and session not in helper_by_session)
    if sum(sum(counts.values()) for counts in task_requests.values()) + unassigned != len(directories):
        raise ValueError('request attribution does not cover the archive')
    if len(task_calls) != 2 or len(helper_by_session) != 2:
        raise ValueError('task-tool/helper count differs from the sealed capture')
    for row in response_metrics:
        session = row.pop('session_id')
        row['task_id'] = root_by_session.get(session) or helper_by_session.get(session)
        row['session_role'] = ('root' if session in root_by_session else
                               'helper' if session in helper_by_session else 'unassigned')
    result = {
        'schema': 'opencode-stripped-http-tool-calls-v1',
        'run_id': RUN_ID,
        'scope': 'All saved HTTP response streams in the sealed archive; streamed call observations, not proof of tool execution.',
        'source_integrity_sha256': digest((ARCHIVE / 'CAPTURE_INTEGRITY.json').read_bytes()),
        'request_directories': len(directories),
        'response_status': dict(response_status),
        'result_status': dict(result_status),
        'event_mapped_root_sessions': len(root_by_session),
        'http_sessions_with_id': len(first_by_session),
        'task_request_counts': dict(sorted(task_requests.items())),
        'helper_sessions_confirmed_by_exact_prompt': len(helper_by_session),
        'unassigned_request_count': unassigned,
        'streamed_tool_call_counts': dict(sorted(tool_counts.items())),
        'task_calls': task_calls,
        'response_metrics': response_metrics,
        'caveat': ('Only complete tool-call argument JSON is linkable. A response with a partial '
                   'body or missing terminal result can contain a streamed but unexecuted call. '
                   'Exact helper-first-prompt matches confirm helper launch, not its return or '
                   'solver usefulness. Two panel tasks lack copied event trees.'),
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(OUT)


if __name__ == '__main__':
    main()
