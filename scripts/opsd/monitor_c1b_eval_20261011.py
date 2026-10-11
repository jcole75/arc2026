#!/usr/bin/env python3
"""CPU-only eval monitor: record usage/coverage, never read scoring solutions."""
import json
import re
import subprocess
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path('/home/ubuntu/runs/opsd_c1b_teacher147_20261011')
STAGE = ROOT / 'gate4_restart'


def records(path):
    if not path.exists():
        return []
    # The writer flushes complete newline-terminated JSON records under a lock.
    return [json.loads(s) for s in path.read_text().splitlines(keepends=True)
            if s.endswith('\n') and s.strip()]


def main():
    rs = records(STAGE / 'run/direct/records.jsonl')
    baseline = records(ROOT / 'reference_arm_e/records.jsonl')
    base_errors = {(r['task'], r['test_index']) for r in baseline if r.get('error')}
    errors = [[r['task'], r['test_index'], r['error']] for r in rs if r.get('error')]
    valid = [r for r in rs if not r.get('error') and not r.get('skipped')
             and type((r.get('usage') or {}).get('completion_tokens')) is int]
    usage = [(r['usage']['completion_tokens']) for r in valid]
    keys = [(r['task'], r['test_index'], r['attempt']) for r in rs]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate eval records')
    status = {
        'ct': datetime.now(ZoneInfo('America/Chicago')).isoformat(timespec='seconds'),
        'phase': 'gate4', 'expected_outputs': 172, 'records': len(rs),
        'known_usage_outputs': len(valid), 'parsed_outputs': sum(r.get('parsed') is True for r in valid),
        'raw_completed_tokens': sum(usage), 'capped_completed_tokens': sum(min(n, 102400) for n in usage),
        'over_102400': sum(n > 102400 for n in usage),
        'length_finishes': sum(r.get('finish') == 'length' for r in valid),
        'errors': errors,
        'unexpected_errors': [r for r in errors if tuple(r[:2]) not in base_errors],
        'client_started': (STAGE / 'run/client_command.json').exists(),
        'gpu': subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                                       '--format=csv,noheader'], text=True, timeout=15).strip(),
    }
    if (STAGE / 'guard.json').exists():
        guard = json.loads((STAGE / 'guard.json').read_text())
        status['guard'] = {k: guard[k] for k in ('created_ct', 'reason', 'returncode', 'elapsed_seconds')}
    try:
        with urllib.request.urlopen('http://127.0.0.1:18083/metrics', timeout=5) as response:
            metrics = response.read().decode()
        selected = {}
        for line in metrics.splitlines():
            match = re.match(r'(vllm:(?:num_requests_running|num_requests_waiting|generation_tokens_total|'
                             r'prompt_tokens_total|kv_cache_usage_perc))(?:\{[^}]*\})?\s+(\S+)', line)
            if match:
                selected[match[1]] = selected.get(match[1], 0.0) + float(match[2])
        status['server_metrics'] = selected
    except OSError:
        status['server_metrics'] = None
    with (ROOT / 'continuation_eval_samples.jsonl').open('a') as stream:
        stream.write(json.dumps(status) + '\n')
    print(json.dumps(status))


if __name__ == '__main__':
    main()
