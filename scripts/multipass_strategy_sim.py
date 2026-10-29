#!/usr/bin/env python3
"""Model multi-pass strategies for the Flash-Next entry from independent passes already run (Lattice, 10-29).

Data: K independent passes over the same outputs, each with its main answer's completion tokens and grid (and, for the farm
runs, the same-conversation follow-up). Every strategy is replayed over all orderings of the K passes; its cost is the
completion tokens it would spend and its score the outputs whose truth is among the two submitted grids.

Strategies:
  1p          one pass, attempt_1 only
  1p+fu       one pass + follow-up second answer (farm data only)
  2p          two passes: attempt_1 = pass-1 grid, attempt_2 = pass-2 grid (or the vote order)
  2p+fu       two passes; when the two agree, attempt_2 = pass-1 follow-up (farm only)
  retry       pass 2 only where pass 1 produced no grid
  Np vote     N passes, grids ranked by vote count (ties: earlier pass first)
  adapt       2 passes, then passes 3..K only where the first two have no agreed grid
  capC        any of the above with the main-answer cap lowered to C tokens (an answer that needed more than C becomes no grid
              and costs C); approximation: ignores answers the model would have forced earlier
usage: multipass_strategy_sim.py [--source holdout|farm]
"""
import argparse, collections, glob, itertools, json, statistics, sys

R = '/media/jcole75/8T/arc2026-runs'


def g(x):
    return json.dumps(x) if x not in (None, [[0]]) else None


def load_holdout():
    sol = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))
    passes = []
    for v in ('H1', 'H2', 'H3', 'H4'):
        d = {}
        for l in open(f'{R}/h28_k256_t06/acc/int8dense_fp8kv/direct/v_{v}/records.jsonl'):
            r = json.loads(l)
            k = (r['task'], r['test_index'])
            d[k] = dict(tok=(r.get('usage') or {}).get('completion_tokens') or 0,
                        grid=g(r.get('grid')) if r.get('parsed') else None, fu=None, fu_tok=0)
        passes.append(d)
    keys = sorted(set.intersection(*[set(p) for p in passes]))
    truth = {k: json.dumps(sol[k[0]][k[1]]) for k in keys}
    return passes, keys, truth


def load_farm():
    sol = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))
    F = '/home/jcole75/arc2026/flashnext_vllm/jobs/fnx_acc/farm'
    keys = []
    for b in (1, 2, 3, 4):
        keys += [(t, j) for t, j in json.load(open(f'{F}/h_farmc1_b{b}_targets.json'))]
    runs = [('farm_c1_20261028', '030'), ('farm_c2_20261029', 'T06'), ('farm_s1c_20261029', 'T06'), ('farm_s1c_20261029', 'T06P1')]
    passes = []
    for run, arm in runs:
        d = collections.defaultdict(lambda: dict(tok=0, grid=None, fu=None, fu_tok=0))
        for f in glob.glob(f'{R}/{run}/b*/**/direct/v_{arm}/records.jsonl', recursive=True):
            for l in open(f):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                k = (r['task'], r['test_index'])
                c = (r.get('usage') or {}).get('completion_tokens') or 0
                gr = g(r.get('grid')) if r.get('parsed') else None
                if r.get('attempt') == 1:
                    d[k]['tok'] += c
                    if gr:
                        d[k]['grid'] = gr
                elif r.get('second_guess'):
                    d[k]['fu_tok'] += c
                    if gr:
                        d[k]['fu'] = gr
        passes.append(d)
    truth = {k: json.dumps(sol[k[0]][k[1]]) for k in keys}
    return passes, keys, truth


def capped(p, cap):
    if cap is None:
        return p
    out = {}
    for k, v in p.items():
        if v['tok'] > cap:
            out[k] = dict(v, tok=cap, grid=None)
        else:
            out[k] = v
    return out


def vote(cands):
    """cands: list of (grid, weight) in priority order -> top-2 grids."""
    order, cnt = [], collections.Counter()
    for gr, w in cands:
        if gr is None:
            continue
        cnt[gr] += w
        if gr not in order:
            order.append(gr)
    return sorted(order, key=lambda x: (-cnt[x], order.index(x)))[:2], (max(cnt.values()) if cnt else 0)


def run(strategy, ps, keys, truth, K):
    score = cost = 0
    for k in keys:
        P = [p[k] for p in ps]
        if strategy == '1p':
            sub, c = [P[0]['grid']], P[0]['tok']
        elif strategy == '1p+fu':
            sub, c = [P[0]['grid'], P[0]['fu']], P[0]['tok'] + P[0]['fu_tok']
        elif strategy == '2p':
            sub, c = [P[0]['grid'], P[1]['grid']], P[0]['tok'] + P[1]['tok']
        elif strategy == '2p+fu':
            c = P[0]['tok'] + P[1]['tok']
            sub = [P[0]['grid'], P[1]['grid']]
            if P[0]['grid'] and P[0]['grid'] == P[1]['grid']:
                sub, c = [P[0]['grid'], P[0]['fu']], c + P[0]['fu_tok']
        elif strategy == 'retry':
            c = P[0]['tok']
            sub = [P[0]['grid']]
            if not P[0]['grid']:
                sub, c = [P[1]['grid']], c + P[1]['tok']
        elif strategy.endswith('p vote'):
            n = int(strategy[0])
            sub, _ = vote([(P[i]['grid'], 1.0) for i in range(n)])
            c = sum(P[i]['tok'] for i in range(n))
        elif strategy == 'adapt':
            sub, top = vote([(P[i]['grid'], 1.0) for i in range(2)])
            c = P[0]['tok'] + P[1]['tok']
            if top < 2:
                sub, _ = vote([(P[i]['grid'], 1.0) for i in range(K)])
                c += sum(P[i]['tok'] for i in range(2, K))
        elif strategy == 'adapt3':
            sub, top = vote([(P[i]['grid'], 1.0) for i in range(2)])
            c = P[0]['tok'] + P[1]['tok']
            if top < 2:
                sub, _ = vote([(P[i]['grid'], 1.0) for i in range(3)])
                c += P[2]['tok']
        score += truth[k] in [x for x in sub if x]
        cost += c
    return score, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='holdout', choices=['holdout', 'farm'])
    a = ap.parse_args()
    passes, keys, truth = load_holdout() if a.source == 'holdout' else load_farm()
    K = len(passes)
    strategies = ['1p', '2p', 'retry', '3p vote', '4p vote', 'adapt3', 'adapt'] + (['1p+fu', '2p+fu'] if a.source == 'farm' else [])
    print(f'source {a.source}: {len(keys)} outputs, {K} independent passes; mean over all {K}! pass orders')
    print(f'{"strategy":10s} {"cap":>6s} {"correct":>8s} {"%":>6s} {"k tok/output":>13s} {"correct per M tok":>18s}')
    rows = []
    for cap in (None, 49152, 32768):
        for s in strategies:
            sc, co = [], []
            for perm in itertools.permutations(range(K)):
                ps = [capped(passes[i], cap) for i in perm]
                x, y = run(s, ps, keys, truth, K)
                sc.append(x); co.append(y)
            m, c = statistics.mean(sc), statistics.mean(co) / len(keys)
            rows.append((s, cap, m, c))
            print(f'{s:10s} {str(cap or "64k"):>6s} {m:8.1f} {100*m/len(keys):6.1f} {c/1e3:13.1f} {m/(statistics.mean(co)/1e6):18.2f}')
    return rows


if __name__ == '__main__':
    main()
