#!/usr/bin/env python3
"""Inventory source-bound inline feedback actually forwarded to the model.

Run only after a captured evaluation has sealed: scanning live HTTP archives
can contend with inference. The output contains no prompts or query labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


MARKER = re.compile(r'HOST_TRAIN_VERIFY source_sha256=([0-9a-f]{64}) status=(pass|fail|timeout|unavailable)')
ELIGIBLE_TOOLS = {'write', 'edit', 'patch', 'apply_patch'}


def extract_tool_calls(messages: list[dict]) -> dict[str, dict]:
    result = {}
    for message in messages:
        if message.get('role') != 'assistant':
            continue
        for call in message.get('tool_calls') or []:
            if isinstance(call, dict) and call.get('id'):
                function = call.get('function') or {}
                arguments = function.get('arguments')
                try:
                    parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
                except json.JSONDecodeError:
                    parsed = None
                target = (parsed.get('filePath') or parsed.get('path') or parsed.get('file_path')) \
                    if isinstance(parsed, dict) else None
                result[str(call['id'])] = {
                    'name': str(function.get('name') or ''),
                    'target_path': target if isinstance(target, str) else None,
                }
    return result


def audit(capture_dir: Path) -> dict:
    if not capture_dir.is_dir():
        raise ValueError(f'capture directory missing: {capture_dir}')
    exposures = []
    request_count = 0
    incomplete_capture_folders = 0
    observed_request_ids = set()
    for folder in sorted(capture_dir.iterdir()):
        if not folder.is_dir():
            continue
        if not (folder / 'request.body').is_file() or not (folder / 'request.json').is_file():
            incomplete_capture_folders += 1
            continue
        metadata = json.loads((folder / 'request.json').read_text())
        received_body = (folder / 'request.body').read_bytes()
        if hashlib.sha256(received_body).hexdigest() != metadata.get('body_sha256'):
            raise ValueError(f'captured request hash mismatch: {folder}')
        forwarded_path = folder / 'forwarded_request.body'
        rewritten = forwarded_path.is_file()
        body = forwarded_path.read_bytes() if rewritten else received_body
        forwarded_sha = hashlib.sha256(body).hexdigest()
        recorded_forwarded_sha = metadata.get('forwarded_body_sha256')
        if (rewritten and forwarded_sha != recorded_forwarded_sha) or (
                not rewritten and recorded_forwarded_sha not in (None, forwarded_sha)):
            raise ValueError(f'forwarded request hash mismatch: {folder}')
        if metadata.get('path') != '/v1/chat/completions':
            continue
        request_count += 1
        request_id = metadata.get('sequence')
        if request_id in observed_request_ids:
            raise ValueError(f'duplicate request sequence: {request_id}')
        observed_request_ids.add(request_id)
        result_path = folder / 'result.json'
        result = json.loads(result_path.read_text()) if result_path.is_file() else {}
        if result and result.get('request_body_sha256') != metadata['body_sha256']:
            raise ValueError(f'request/result hash mismatch: {folder}')
        if result and ((rewritten and result.get('forwarded_body_sha256') != forwarded_sha)
                       or (not rewritten and result.get('forwarded_body_sha256')
                           not in (None, forwarded_sha))):
            raise ValueError(f'forwarded request/result hash mismatch: {folder}')
        completed_upstream_200 = (result.get('complete') is True
                                  and result.get('upstream_status') == 200)
        payload = json.loads(body)
        messages = payload.get('messages') or []
        tool_calls = extract_tool_calls(messages)
        session_id = next((value for key, value in metadata.get('headers') or []
                           if key.lower() == 'x-session-id'), None)
        for index, message in enumerate(messages):
            if message.get('role') != 'tool':
                continue
            content = message.get('content')
            if not isinstance(content, str):
                continue
            for match in MARKER.finditer(content):
                tool_id = str(message.get('tool_call_id') or '')
                tool_call = tool_calls.get(tool_id) or {}
                tool_name = tool_call.get('name')
                target_path = tool_call.get('target_path')
                exposures.append({
                    'sequence': request_id,
                    'request_started_unix': metadata.get('started_unix'),
                    'session_id': session_id,
                    'tool_call_id': tool_id,
                    'tool_name': tool_name,
                    'eligible_tool_name': tool_name in ELIGIBLE_TOOLS,
                    'tool_target_path': target_path,
                    'tool_targets_solver_py': bool(target_path and target_path.rstrip('/').endswith('/solver.py')),
                    'original_tool_output_chars': match.start(),
                    'message_index': index,
                    'source_sha256': match.group(1),
                    'status': match.group(2),
                    'request_body_sha256': metadata['body_sha256'],
                    'forwarded_body_sha256': forwarded_sha,
                    'completed_upstream_200': completed_upstream_200,
                })
    # One diagnostic may recur in later context. Count first model exposure
    # separately from replayed copies retained in conversation history.
    first = {}
    for row in exposures:
        if not row['completed_upstream_200']:
            continue
        key = (row['session_id'], row['source_sha256'], row['tool_call_id'])
        first.setdefault(key, row)
    statuses = Counter(row['status'] for row in first.values())
    return {
        'schema': 'opencode-inline-feedback-wire-audit-v1',
        'source': str(capture_dir),
        'request_count': request_count,
        'incomplete_capture_folders': incomplete_capture_folders,
        'diagnostic_occurrences_in_forwarded_requests': len(exposures),
        'diagnostic_occurrences_with_completed_upstream_200': sum(
            row['completed_upstream_200'] for row in exposures),
        'diagnostic_occurrences_without_completed_upstream_200': sum(
            not row['completed_upstream_200'] for row in exposures),
        'distinct_first_exposures_with_completed_upstream_200': len(first),
        'first_exposure_statuses': dict(statuses),
        'invalid_tool_linkage_count': sum(not row['eligible_tool_name'] for row in first.values()),
        'first_exposure_non_solver_target_count': sum(
            not row['tool_targets_solver_py'] for row in first.values()),
        'first_exposures': sorted(first.values(), key=lambda row: row['sequence']),
        'limitations': (
            'Forwarded-request presence proves exposure to the model endpoint, '
            'not that the model used the diagnostic. Source relevance after '
            'request forwarding, subsequent action, verifier cost, and final '
            'artifact eligibility require joining stage and host receipts. '
            'A non-solver or unknown tool target is a provenance warning, not '
            'proof that the checked source bytes were unrelated to the call.'
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_dir', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.capture_dir), indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end='')


if __name__ == '__main__':
    main()
