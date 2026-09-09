#!/usr/bin/env python3
"""Audit helper delivery from saved records without using query correctness."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def summarize(records):
    calls = {}
    tasks = set()
    for row in records['records']:
        task = row['task_id']
        tasks.add(task)
        for stage in row.get('stages', []):
            if not str(stage.get('name', '')).startswith('rlm_helper_'):
                continue
            key = (task, stage['name'], stage.get('started_unix'))
            event = {'task_id': task, 'name': stage['name'],
                     'started_unix': stage.get('started_unix'),
                     'seconds': stage.get('seconds'),
                     'finish_reason': stage.get('finish_reason'),
                     'error': stage.get('error'),
                     'content_characters': len(stage.get('content') or ''),
                     'reasoning_characters': len(stage.get('reasoning') or ''),
                     'content_sha256': hashlib.sha256((stage.get('content') or '').encode()).hexdigest(),
                     'reasoning_sha256': hashlib.sha256((stage.get('reasoning') or '').encode()).hexdigest(),
                     'usage': stage.get('usage') or {},
                     'usage_incomplete': stage.get('usage_incomplete', True)}
            if key in calls and calls[key] != event:
                raise ValueError('Conflicting duplicate helper evidence')
            calls[key] = event
    values = list(calls.values())
    return {'task_count': len(tasks), 'helper_calls': len(values),
            'tasks_using_helpers': len({v['task_id'] for v in values}),
            'calls_with_final_content': sum(v['content_characters'] > 0 for v in values),
            'calls_with_reasoning': sum(v['reasoning_characters'] > 0 for v in values),
            'finish_reasons': dict(Counter(v['finish_reason'] or 'missing' for v in values)),
            'errors': sum(bool(v['error']) for v in values),
            'recorded_completion_tokens': sum(v['usage'].get('completion_tokens', 0) for v in values),
            'incomplete_usage_calls': sum(v['usage_incomplete'] for v in values),
            'calls': values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = args.records.read_bytes()
    result = {'schema': 'rlm-helper-delivery-v1',
              'generated_utc': datetime.now(timezone.utc).isoformat(),
              'source_records': str(args.records),
              'source_records_sha256': hashlib.sha256(raw).hexdigest(),
              'query_correctness_used': False, **summarize(json.loads(raw))}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'calls'}))


if __name__ == '__main__':
    main()
