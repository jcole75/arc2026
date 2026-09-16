#!/usr/bin/env python3
"""Inventory real forwarded native-continuation text after a run seals.

This reads the HTTP capture archive only after inference and the budget wrapper
have stopped. Repeated history copies are reported separately from first
session/message-position exposures; neither is a count of unique compactions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from scripts.arc_opencode_compaction_continue import ARC_CONTINUE, DEFAULT_CONTINUE


def message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(str(part.get('text') or '') for part in content
                         if isinstance(part, dict))
    return ''


def exact_text_part(content: object, marker: str) -> bool:
    """Require the synthetic continuation as a whole text part, not a quote."""
    if isinstance(content, str):
        return content == marker
    if isinstance(content, list):
        return any(isinstance(part, dict) and part.get('type') == 'text'
                   and part.get('text') == marker for part in content)
    return False


def audit(capture_dir: Path) -> dict:
    if not capture_dir.is_dir():
        raise ValueError(f'capture directory missing: {capture_dir}')
    requests = 0
    incomplete_folders = 0
    occurrences = []
    sequences = set()
    for folder in sorted(capture_dir.iterdir()):
        if not folder.is_dir():
            continue
        metadata_path = folder / 'request.json'
        body_path = folder / 'request.body'
        if not metadata_path.is_file() or not body_path.is_file():
            incomplete_folders += 1
            continue
        metadata = json.loads(metadata_path.read_text())
        received = body_path.read_bytes()
        if hashlib.sha256(received).hexdigest() != metadata.get('body_sha256'):
            raise ValueError(f'captured body hash mismatch: {folder}')
        forwarded_path = folder / 'forwarded_request.body'
        rewritten = forwarded_path.is_file()
        forwarded = forwarded_path.read_bytes() if rewritten else received
        forwarded_sha = hashlib.sha256(forwarded).hexdigest()
        recorded = metadata.get('forwarded_body_sha256')
        if (rewritten and recorded != forwarded_sha) or (
                not rewritten and recorded not in (None, forwarded_sha)):
            raise ValueError(f'forwarded body hash mismatch: {folder}')
        if metadata.get('path') != '/v1/chat/completions':
            continue
        sequence = metadata.get('sequence')
        if sequence in sequences:
            raise ValueError(f'duplicate request sequence: {sequence}')
        sequences.add(sequence)
        requests += 1
        result_path = folder / 'result.json'
        result = json.loads(result_path.read_text()) if result_path.is_file() else {}
        if result and result.get('request_body_sha256') != metadata['body_sha256']:
            raise ValueError(f'request/result body hash mismatch: {folder}')
        if result and ((rewritten and result.get('forwarded_body_sha256') != forwarded_sha)
                       or (not rewritten and result.get('forwarded_body_sha256')
                           not in (None, forwarded_sha))):
            raise ValueError(f'request/result forwarded hash mismatch: {folder}')
        completed_200 = result.get('complete') is True and result.get('upstream_status') == 200
        session = next((value for key, value in metadata.get('headers') or []
                        if key.lower() == 'x-session-id'), None)
        payload = json.loads(forwarded)
        for index, message in enumerate(payload.get('messages') or []):
            if message.get('role') != 'user':
                continue
            content = message_text(message.get('content'))
            for name, marker in (('default', DEFAULT_CONTINUE), ('arc_replacement', ARC_CONTINUE)):
                if marker not in content:
                    continue
                occurrences.append({
                    'sequence': sequence,
                    'session_id': session,
                    'request_started_unix': metadata.get('started_unix'),
                    'message_index': index,
                    'continuation': name,
                    'exact_text_part': exact_text_part(message.get('content'), marker),
                    'forwarded_body_sha256': forwarded_sha,
                    'completed_upstream_200': completed_200,
                })
    completed = [row for row in occurrences if row['completed_upstream_200']]
    exact = [row for row in completed if row['exact_text_part']]
    # One historic continuation can appear in multiple later requests.
    first = {}
    for row in completed:
        first.setdefault((row['session_id'], row['message_index'], row['continuation']), row)
    first_exact = {}
    for row in exact:
        first_exact.setdefault((row['session_id'], row['message_index'], row['continuation']), row)
    return {
        'schema': 'opencode-native-continuation-wire-audit-v1',
        'source': str(capture_dir),
        'request_count': requests,
        'incomplete_capture_folders': incomplete_folders,
        'completed_200_occurrences': len(completed),
        'completed_200_by_text': dict(Counter(row['continuation'] for row in completed)),
        'completed_200_exact_by_text': dict(Counter(row['continuation'] for row in exact)),
        'first_session_position_exposures': len(first),
        'first_exposures_by_text': dict(Counter(row['continuation'] for row in first.values())),
        'first_exact_exposures_by_text': dict(Counter(row['continuation'] for row in first_exact.values())),
        'first_exposures': sorted(first.values(), key=lambda row: row['sequence']),
        'first_exact_exposures': sorted(first_exact.values(), key=lambda row: row['sequence']),
        'limitations': (
            'Session/message-position deduplication can merge distinct compactions or split '
            'one retained message after history compaction. It is not a count of unique '
            'hook firings. The post-hook HTTP wire alone cannot show the pre-hook body; '
            'pair it with the exact plugin journal, source hash and synthetic smoke. '
            'A forwarded replacement proves endpoint exposure, not useful action.'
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
