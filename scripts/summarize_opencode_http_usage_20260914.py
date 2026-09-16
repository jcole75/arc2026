#!/usr/bin/env python3
"""Summarize model-reported token usage from a sealed OpenCode HTTP archive.

This reads response usage only, never task answers. Missing or partial response
tails remain explicit coverage gaps, so the sum is a recorded lower bound.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def response_usage(path: Path) -> list[dict]:
    found = []
    with path.open(errors='replace') as stream:
        for line in stream:
            if not line.startswith('data: {'):
                continue
            try:
                payload = json.loads(line[6:])
            except ValueError:
                continue
            value = payload.get('usage')
            if isinstance(value, dict):
                found.append(value)
    return found


def summarize(archive: Path) -> dict:
    manifest_path = archive / 'HTTP_CAPTURE_SHA256_MANIFEST.json'
    integrity_path = archive / 'CAPTURE_INTEGRITY.json'
    manifest = json.loads(manifest_path.read_text())
    integrity = json.loads(integrity_path.read_text())
    if integrity.get('issues') not in (0, []):
        raise ValueError('capture archive has integrity issues')
    capture = archive / 'http_capture'
    requests = sorted(capture.glob('*/request.body'))
    if not requests:
        raise ValueError('archive contains no requests')
    totals = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
    counts = {'requests': len(requests), 'complete_with_usage': 0,
              'complete_without_usage': 0, 'partial_response': 0,
              'missing_result_receipt': 0}
    for request in requests:
        directory = request.parent
        result_path = directory / 'result.json'
        if not result_path.is_file():
            counts['missing_result_receipt'] += 1
            continue
        result = json.loads(result_path.read_text())
        if not result.get('complete'):
            counts['partial_response'] += 1
            continue
        body = directory / 'response.body'
        uses = response_usage(body) if body.is_file() else []
        if len(uses) != 1:
            counts['complete_without_usage'] += 1
            continue
        usage = uses[0]
        prompt = int(usage.get('prompt_tokens') or 0)
        completion = int(usage.get('completion_tokens') or 0)
        total = int(usage.get('total_tokens') or 0)
        if prompt < 0 or completion < 0 or total != prompt + completion:
            raise ValueError(f'inconsistent usage at {directory.name}')
        counts['complete_with_usage'] += 1
        totals['prompt_tokens'] += prompt
        totals['completion_tokens'] += completion
        totals['total_tokens'] += total
    if sum(v for k, v in counts.items() if k != 'requests') != len(requests):
        raise ValueError('request coverage does not partition archive')
    return {'schema': 'opencode-http-usage-summary-v1',
            'run_id': manifest['source_run'], 'capture_archive': str(archive),
            'capture_manifest_sha256': sha(manifest_path),
            'integrity_receipt_sha256': sha(integrity_path),
            'coverage': counts, 'model_reported_usage': totals,
            'interpretation': ('Recorded usage for complete HTTP responses only; '
                               'partial or missing tails have unknown usage. Prompt tokens '
                               'include repeated conversation context and are not unique '
                               'text; this sum is not a billing receipt or per-task allocation.')}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = summarize(args.archive)
    encoded = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end='')


if __name__ == '__main__':
    main()
