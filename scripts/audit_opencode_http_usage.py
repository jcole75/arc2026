#!/usr/bin/env python3
"""Sum final SSE usage from one archived OpenCode HTTP capture, without text."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


def final_usage(path: Path) -> dict | None:
    if not path.is_file():
        return None
    last = None
    with path.open('rb') as handle:
        for line in handle:
            if b'"prompt_tokens"' not in line or not line.startswith(b'data: {'):
                continue
            try:
                payload = json.loads(line[6:])
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            usage = payload.get('usage')
            if (isinstance(usage, dict) and
                    isinstance(usage.get('prompt_tokens'), (int, float)) and
                    isinstance(usage.get('completion_tokens'), (int, float))):
                last = usage
    return last


def audit(root: Path, task_count: int | None = None) -> dict:
    if not root.is_dir():
        raise FileNotFoundError(root)
    result_files = sorted(root.glob('*/result.json'))
    if not result_files:
        raise ValueError(f'no result.json captures in {root}')
    complete = incomplete = rows = prompt = completion = 0
    for result_file in result_files:
        result = json.loads(result_file.read_text())
        complete += result.get('complete') is True
        incomplete += result.get('complete') is not True
        usage = final_usage(result_file.with_name('response.body'))
        if usage is None:
            continue
        rows += 1
        prompt += int(usage['prompt_tokens'])
        completion += int(usage['completion_tokens'])
    output = {
        'schema': 'opencode-http-final-sse-usage-audit-v1',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'capture_root': str(root.resolve()),
        'usage_basis': 'last valid final SSE usage object per captured request',
        'scope': 'all captured requests, including preflight and in-flight work; not just completed tasks',
        'total_is_lower_bound': rows < len(result_files),
        'requests': len(result_files),
        'complete_responses': complete,
        'incomplete_responses': incomplete,
        'requests_with_usage': rows,
        'requests_missing_usage': len(result_files) - rows,
        'prompt_tokens_lower_bound': prompt,
        'completion_tokens_lower_bound': completion,
        'total_tokens_lower_bound': prompt + completion,
    }
    if task_count is not None:
        output['panel_task_count'] = task_count
        output['tokens_per_panel_task_lower_bound'] = (prompt + completion) / task_count
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture-root', type=Path, required=True)
    parser.add_argument('--task-count', type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.task_count is not None and args.task_count <= 0:
        parser.error('task count must be positive')
    result = audit(args.capture_root, args.task_count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        old = json.loads(args.output.read_text())
        old.pop('generated_utc', None)
        check = dict(result)
        check.pop('generated_utc', None)
        if old != check:
            raise RuntimeError(f'refusing to replace changed audit: {args.output}')
    else:
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
