"""Score a dots3 panel_v60 records.jsonl against the FN keep256 controls on the same outputs: four-way outcome per
output (correct / incorrect / no grid / capped), mean completion tokens, correct per M tokens, and the dots3:FN ratio of
correct-per-token (the gate from the 10-26 14:50 dive: >= 2.5x justifies the L4 decode patches).
Usage: dots3_panel_vs_fn.py RECORDS [RECORDS ...]  [--controls DIR ...]"""
import argparse
import collections
import json
import statistics

SOL = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))
SCRATCH = '/tmp/claude-1000/-home-jcole75-arc2026/4580f443-d735-47b2-a5e8-f63091c0bef7/scratchpad/dl_hv'
CONTROLS = {'FN r1a': f'{SCRATCH}/hv-r1a/acc/int8dense_fp8kv/direct/v_A0_control/records.jsonl',
            'FN r1c': f'{SCRATCH}/hv-r1c/acc/int8dense_fp8kv/direct/v_A0_control/records.jsonl',
            'FN r2b': f'{SCRATCH}/hv-r2b/acc/int8dense_fp8kv/direct/v_B0_control/records.jsonl'}


def outcome(r):
    if r.get('finish') == 'length':
        return 'capped'
    if r.get('grid') is None:
        return 'nogrid'
    return 'correct' if r['grid'] == SOL[r['task']][r['test_index']] else 'incorrect'


def load(path):
    d = {}
    for line in open(path):
        r = json.loads(line)
        if isinstance(r['test_index'], list) or r.get('attempt', 1) != 1 or r.get('tail'):
            continue
        d[(r['task'], r['test_index'])] = r  # last first-pass record per output (a resumed one overwrites)
    return d


def summarise(name, d, keys):
    rows = [d[k] for k in keys if k in d]
    c = collections.Counter(outcome(r) for r in rows)
    tok = statistics.mean((r.get('usage') or {}).get('completion_tokens', 0) for r in rows) if rows else 0
    cpm = c['correct'] / (len(rows) * tok) * 1e6 if rows and tok else 0
    print(f"  {name:10s} n {len(rows):3d} correct {c['correct']:2d} incorrect {c['incorrect']:2d} nogrid {c['nogrid']:2d} "
          f"capped {c['capped']:2d} | tokens {tok / 1e3:5.1f}k | correct/M {cpm:5.2f}")
    return cpm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('records', nargs='+')
    ap.add_argument('--controls', nargs='*', default=[])
    a = ap.parse_args()
    controls = dict(CONTROLS)
    for i, p in enumerate(a.controls):
        controls[f'ctl{i}'] = p
    ctl = {n: load(p) for n, p in controls.items()}
    for path in a.records:
        d = load(path)
        keys = sorted(d)
        print(f'== {path} ({len(keys)} outputs)')
        cpm = summarise('dots3', d, keys)
        ratios = []
        for n, c in ctl.items():
            r = summarise(n, c, keys)
            if r:
                ratios.append(cpm / r)
        if ratios:
            print(f"  dots3 / FN correct-per-token: {statistics.mean(ratios):.2f}x (gate >= 2.5x)")


if __name__ == '__main__':
    main()
