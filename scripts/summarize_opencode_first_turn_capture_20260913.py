#!/usr/bin/env python3
"""Summarize initial OpenCode tool calls without reading query labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_root', type=Path)
    parser.add_argument('--limit', type=int, default=16)
    args = parser.parse_args()
    rows = []
    for capture in sorted(args.capture_root.glob('*_post_*'))[:args.limit]:
        request_path = capture / 'forwarded_request.body'
        if not request_path.is_file():
            request_path = capture / 'request.body'
        response_path = capture / 'response.body'
        if not request_path.is_file() or not response_path.is_file():
            continue
        request = json.loads(request_path.read_text())
        messages = request.get('messages') or []
        if [m.get('role') for m in messages] != ['system', 'user']:
            continue
        user = messages[1].get('content')
        system = messages[0].get('content')
        if not isinstance(user, str) or not isinstance(system, str):
            continue
        calls = {}
        usage = None
        for line in response_path.read_text().splitlines():
            if not line.startswith('data: {'):
                continue
            chunk = json.loads(line[6:])
            if isinstance(chunk.get('usage'), dict):
                usage = chunk['usage']
            choices = chunk.get('choices') or []
            if not choices:
                continue
            for tool in choices[0].get('delta', {}).get('tool_calls') or []:
                value = calls.setdefault(tool['index'], {'name': '', 'arguments': ''})
                function = tool.get('function') or {}
                value['name'] += function.get('name', '')
                value['arguments'] += function.get('arguments', '')
        parsed_calls = []
        for tool in calls.values():
            try:
                arguments = json.loads(tool['arguments'])
            except ValueError:
                arguments = {'unparsed': tool['arguments']}
            parsed_calls.append({'tool': tool['name'], 'arguments': arguments})
        rows.append({'capture': capture.name, 'user_sha256': digest(user),
                     'system_sha256': digest(system), 'system_characters': len(system),
                     'seed': request.get('seed'), 'tool_definition_count': len(request.get('tools') or []),
                     'tool_calls': parsed_calls, 'usage': usage})
    print(json.dumps({'capture_root': str(args.capture_root), 'limit': args.limit,
                      'first_turn_rows': rows}, sort_keys=True))


if __name__ == '__main__':
    main()
