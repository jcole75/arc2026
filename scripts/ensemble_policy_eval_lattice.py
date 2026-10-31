#!/usr/bin/env python3
"""Lattice's half of the 10-30 ensemble/attempt-policy eval (Codex does the same independently; codex_task_ensemble_policy_20261030).

Pools every independent MAIN answer per eval output from the runs that match the entry's sampling (keep256_reap + skip-4,
temperature 0.6, top_p 1.0): h2h arms A, B, C (RTX, 7 h) and farm_s1c arm T06P1. A main answer = chain_step 0, not a
second-guess / tail follow-up; a resumed record (the continuation of a capped first pass) is merged into its parent: tokens
add, the grid is the resume's. Second-guess follow-ups (16k cap, same conversation) are kept attached to their main.
Policies are replayed by Monte Carlo: each output's mains are drawn in random order without replacement, under a global
token budget B x outputs, scheduled in rounds (every output's k-th attempt before any (k+1)-th, finish-first within a round).
usage: python3 scripts/ensemble_policy_eval_lattice.py [--sims 400]"""
import argparse, collections, glob, json, random, statistics

R = '/media/jcole75/8T/arc2026-runs'
SOL = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))
SRC = [f'{R}/h2h_tp1/a/acc/int8dense_fp8kv/direct/v_A/records.jsonl', f'{R}/h2h_tp1/b/acc/int8dense_fp8kv/direct/v_B/records.jsonl',
       f'{R}/h2h_tp1/c/acc/int8dense_fp8kv/direct/v_C/records.jsonl'] + glob.glob(f'{R}/farm_s1c_20261029/b*/acc/*/direct/v_T06P1/records.jsonl')


def gkey(g):
    return json.dumps(g) if g not in (None, [[0]]) else None


def pool():
    mains = collections.defaultdict(list)   # (task, ti) -> [dict(tok, grid, ok, sg_grid, sg_ok, sg_tok, capped)]
    for f in SRC:
        recs = [json.loads(l) for l in open(f) if l.strip()]
        last = {}   # (task, ti) -> last main dict in this file (for resume merge and follow-up attach)
        for r in recs:
            k = (r['task'], r['test_index'])
            if k[0] not in SOL:
                continue
            tok = (r.get('usage') or {}).get('completion_tokens') or 0
            if r.get('finish') is None and not tok:
                continue   # never ran (vote-skipped / window end)
            truth = json.dumps(SOL[k[0]][k[1]])
            g = gkey(r.get('grid')) if r.get('parsed') or r.get('grid') else None
            is_follow = bool(r.get('second_guess')) or bool(r.get('tail_followup'))  # chain_step indexes chained test inputs (Codex 10-30), not follow-ups
            if r.get('resumed') and k in last:
                m = last[k]; m['tok'] += tok; m['grid'] = g; m['ok'] = g == truth; m['capped'] = r.get('finish') == 'length'
                continue
            if is_follow:
                if k in last and last[k]['sg_grid'] is None and not last[k]['sg_tok']:
                    last[k].update(sg_grid=g, sg_ok=g == truth, sg_tok=tok)
                continue
            m = dict(tok=tok, grid=g, ok=g == truth, sg_grid=None, sg_ok=False, sg_tok=0, capped=r.get('finish') == 'length')
            mains[k].append(m); last[k] = m
    return mains


CH = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_challenges.json'))


def task_cells(k):
    t = CH[k[0]]
    s = sum(len(p['input']) * len(p['input'][0]) + len(p['output']) * len(p['output'][0]) for p in t['train'])
    q = t['test'][k[1]]['input']
    return s + len(q) * len(q[0])


def capped_copy(m, cap):
    """An answer that needed more than `cap` tokens: with no resume past the cap, it costs `cap` and gives no grid
    (approximation: ignores answers the model would have forced earlier); the follow-up never happens."""
    if not cap or m['tok'] <= cap:
        return m
    return dict(m, tok=cap, grid=None, ok=False, sg_grid=None, sg_ok=False, sg_tok=0, capped=True)


def simulate(mains, budget_per_output, policy, rng):
    keys = list(mains)
    cap = policy.get('cap')
    order = {k: [capped_copy(m, cap) for m in rng.sample(mains[k], len(mains[k]))] for k in keys}
    G = budget_per_output * len(keys)
    used = 0
    drawn = {k: [] for k in keys}
    sg = {k: [] for k in keys}
    maxk = policy['max_attempts']
    for rnd in range(maxk):
        elig = []
        for k in keys:
            if len(order[k]) <= rnd:
                continue
            got = drawn[k]
            grids = [m['grid'] for m in got if m['grid']]
            if rnd >= 1 and policy.get('stop_on_agree') and any(grids.count(g) >= 2 for g in grids):
                continue
            if rnd >= policy.get('full_passes', maxk) and grids and len(set(grids)) == 1 and len(grids) >= 2:
                continue
            if rnd >= 1 and policy.get('only_if_no_grid') and grids:
                continue
            elig.append(k)
        if policy.get('shortest_first') and rnd >= 1:
            elig.sort(key=lambda k: sum(m['tok'] for m in drawn[k]))
        else:
            rng.shuffle(elig)
        if policy.get('small_first') and rnd == 0:
            elig.sort(key=task_cells)
        for k in elig:
            m = order[k][rnd]
            cost = m['tok'] + (m['sg_tok'] if policy.get('followup') and m['grid'] else 0)
            if used + m['tok'] > G:
                continue
            used += m['tok']; drawn[k].append(m)
            if policy.get('followup') and m['grid'] and used + m['sg_tok'] <= G:
                used += m['sg_tok']; sg[k].append(m)
    score = 0
    per = {}
    for k in keys:
        truth_ok = [m for m in drawn[k]]
        grids = [m['grid'] for m in drawn[k] if m['grid']]
        if policy.get('vote'):
            cnt = collections.Counter(grids)
            ranked = sorted(cnt, key=lambda g: (-cnt[g], grids.index(g)))
        else:
            ranked = list(dict.fromkeys(grids))
        slots = ranked[:2]
        if policy.get('followup') and len(slots) < 2 and sg[k]:
            for m in sg[k]:
                if m['sg_grid'] and m['sg_grid'] not in slots:
                    slots.append(m['sg_grid']); break
        hit = json.dumps(SOL[k[0]][k[1]]) in slots
        score += hit; per[k] = hit
    tasks = collections.defaultdict(list)
    for k, h in per.items():
        tasks[k[0]].append(h)
    macro = 100 * statistics.mean(sum(v) / len(v) for v in tasks.values())   # ARC Prize: per task, fraction of its outputs
    return score, used / len(keys), macro


POLICIES = {
    '1 attempt': dict(max_attempts=1),
    '1 attempt + follow-up': dict(max_attempts=1, followup=True),
    '2 attempts (first two distinct)': dict(max_attempts=2),
    '3 attempts, first two distinct': dict(max_attempts=3),
    '3 attempts, vote': dict(max_attempts=3, vote=True),
    '3 attempts, vote, stop on agree': dict(max_attempts=3, vote=True, stop_on_agree=True),
    'A-like: 3 attempts + follow-ups, vote, shortest first': dict(max_attempts=3, followup=True, vote=True, shortest_first=True),
    '4 attempts, vote, stop on agree, shortest first': dict(max_attempts=4, vote=True, stop_on_agree=True, shortest_first=True),
    '6 attempts, vote, stop on agree, shortest first': dict(max_attempts=6, vote=True, stop_on_agree=True, shortest_first=True),
    'retry only if no grid (max 3)': dict(max_attempts=3, only_if_no_grid=True),
    '4 att vote agree-stop sf + small tasks first': dict(max_attempts=4, vote=True, stop_on_agree=True, shortest_first=True, small_first=True),
    '4 att vote agree-stop sf + cap 64k no resume': dict(max_attempts=4, vote=True, stop_on_agree=True, shortest_first=True, cap=65536),
    '4 att vote agree-stop sf + cap 56k no resume': dict(max_attempts=4, vote=True, stop_on_agree=True, shortest_first=True, cap=57344),
    '4 att vote agree-stop sf + cap 48k no resume': dict(max_attempts=4, vote=True, stop_on_agree=True, shortest_first=True, cap=49152),
    '4 att vote agree-stop sf + small first + cap 64k': dict(max_attempts=4, vote=True, stop_on_agree=True, shortest_first=True, small_first=True, cap=65536),
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sims', type=int, default=300); a = ap.parse_args()
    mains = pool()
    n = collections.Counter(len(v) for v in mains.values())
    print('outputs', len(mains), 'mains', sum(len(v) for v in mains.values()), 'mains per output', dict(sorted(n.items())))
    print('oracle (any main correct):', sum(any(m['ok'] for m in v) for v in mains.values()))
    budgets = [30, 45, 60, 85, 120, 170]
    print('policy'.ljust(56) + ''.join(f'{b}k'.rjust(14) for b in budgets))
    out = {}
    for name, pol in POLICIES.items():
        row = []
        for b in budgets:
            rng = random.Random(1030 + b)
            res = [simulate(mains, b * 1000, pol, rng) for _ in range(a.sims)]
            sc = sorted(r[0] for r in res); mean = statistics.mean(sc)
            lo, hi = sc[int(0.05 * len(sc))], sc[int(0.95 * len(sc)) - 1]
            row.append((mean, lo, hi, statistics.mean(r[1] for r in res)))
        out[name] = row
        print(name.ljust(56) + ''.join(f'{m:6.1f} [{lo}-{hi}]'.rjust(14) for m, lo, hi, _ in row))
    json.dump({k: [dict(zip(('mean', 'lo', 'hi', 'tok_per_output'), r)) for r in v] for k, v in out.items()},
              open('/tmp/ensemble_policy_eval_lattice.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
