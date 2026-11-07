#!/usr/bin/env python3
"""Summarize a Task 2 run directory (box download or Kaggle output): throughput over time, searches, restarts,
and the local score (evaluation solutions are read here, on this machine only).

  analyze.py <run dir containing records/ and submission.json> [--json out.json]
"""
import argparse
import collections
import datetime
import glob
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def server_stats(log):
    pat = re.compile(r'^\[(\S+ \S+) TP0 EP0\] (Prefill|Decode) batch, (.*)$')
    rows = []
    for line in open(log, errors='replace'):
        m = pat.match(line)
        if not m:
            continue
        kv = {}
        for part in m[3].split(', '):
            if ': ' in part:
                k, v = part.rsplit(': ', 1)
                kv[k.strip()] = v.strip()
        t = datetime.datetime.strptime(m[1], '%Y-%m-%d %H:%M:%S').timestamp()
        rows.append((t, m[2], kv))
    if not rows:
        return {}
    pre = [r for r in rows if r[1] == 'Prefill']
    dec = [r for r in rows if r[1] == 'Decode']
    prefill_seconds = sum(float(r[2]['#new-token']) / float(r[2]['input throughput (token/s)'])
                          for r in pre if float(r[2].get('input throughput (token/s)', 0)) > 50)
    by_running = collections.defaultdict(list)
    for r in dec:
        by_running[int(r[2]['#running-req'])].append(float(r[2]['gen throughput (token/s)']))
    med = {k: sorted(v)[len(v) // 2] for k, v in sorted(by_running.items()) if len(v) >= 5}
    usage = [float(r[2].get('full token usage', 0)) for r in dec]
    retract = sum(1 for line in open(log, errors='replace') if 'Retract requests' in line and 'TP0' in line)
    return {'span_hours': round((rows[-1][0] - rows[0][0]) / 3600, 3),
            'prefill_new_tokens': int(sum(float(r[2].get('#new-token', 0)) for r in pre)),
            'prefill_cached_tokens': int(sum(float(r[2].get('#cached-token', 0)) for r in pre)),
            'prefill_seconds_estimate': round(prefill_seconds),
            'prefill_tokens_per_second_median': sorted(float(r[2]['input throughput (token/s)']) for r in pre)[len(pre) // 2] if pre else None,
            'decode_tok_s_median_by_running': med,
            'mean_running': round(sum(int(r[2]['#running-req']) for r in dec) / max(1, len(dec)), 2),
            'max_full_token_usage': max(usage) if usage else None,
            'accept_len_median': sorted(float(r[2].get('accept len', 0)) for r in dec)[len(dec) // 2] if dec else None,
            'retractions': retract}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--json')
    ap.add_argument('--holdout', action='store_true', help='restrict scoring to the 28-task holdout')
    a = ap.parse_args()
    run = Path(a.run)
    recs = [json.loads(Path(p).read_text()) for p in glob.glob(str(run / 'records/*.json'))]
    sol = json.loads((ROOT / 'data/arc-agi-2_evaluation_solutions.json').read_text())
    sub = json.loads((run / 'submission.json').read_text())
    ids = sorted({r['task_id'] for r in recs} | set(sub))
    if a.holdout:
        ids = json.loads((ROOT / 'results-20261105/holdout28_task_ids.json').read_text())
    ids = [t for t in ids if t in sub and t in sol]
    total = sum(len(sol[t]) for t in ids)
    correct = sum(1 for t in ids for j, g in enumerate(sol[t]) if g in (sub[t][j].get('attempt_1'), sub[t][j].get('attempt_2')))
    status = json.loads((run / 'runtime-status.json').read_text()) if (run / 'runtime-status.json').exists() else {}
    start = status.get('start_epoch') or min((r.get('completed_epoch', 0) - r.get('seconds', 0)) for r in recs)
    setup = status.get('setup_seconds')
    # Tokens completed per hour of serving, from finished search records.
    hours = collections.Counter()
    for r in recs:
        if r.get('completed_epoch') and setup:
            hours[int((r['completed_epoch'] - start - setup) // 3600)] += r.get('tokens', 0)
    # Any-candidate correctness per attempt (did this search ever produce a correct test grid?).
    def correct_record(r):
        t = r['task_id']
        if t not in sol:
            return None
        for c in r.get('candidates', []):
            tests = c.get('test') or []
            if any(j < len(sol[t]) and tests[j] == sol[t][j] for j in range(len(tests))):
                return True
        return False
    by_attempt = collections.defaultdict(lambda: [0, 0, 0])
    for r in recs:
        k = by_attempt[r.get('attempt', 0)]
        k[0] += 1
        k[1] += r.get('status') == 'verified'
        k[2] += bool(correct_record(r))
    out = {'run': str(run), 'score': f'{correct}/{total}', 'correct_outputs': correct, 'total_outputs': total,
           'tasks_scored': len(ids), 'searches': len(recs),
           'status_counts': dict(collections.Counter(r['status'] for r in recs)),
           'verified_tasks': len({r['task_id'] for r in recs if r['status'] == 'verified'}),
           'generated_tokens': sum(r.get('tokens', 0) for r in recs),
           'setup_seconds': setup, 'server_restarts': status.get('server_restarts'),
           'solve_seconds': (status.get('summary') or {}).get('seconds'),
           'aggregate_tok_s': (status.get('summary') or {}).get('aggregate_tokens_per_second'),
           'tokens_finished_by_serving_hour': dict(sorted(hours.items())),
           'by_attempt': {k: {'searches': v[0], 'verified': v[1], 'any_correct_candidate': v[2]} for k, v in sorted(by_attempt.items())}}
    for name in ('server-0.log',):
        if (run / name).exists():
            out['server'] = server_stats(run / name)
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
