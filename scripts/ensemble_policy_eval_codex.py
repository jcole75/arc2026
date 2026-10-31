#!/usr/bin/env python3
"""Read-only token-budget replay for the 2026-10-30 Flash-Next policy decision.

Run: python3 scripts/ensemble_policy_eval_codex.py
Only the requested PNG is written; the report is maintained separately. Raw
records, hashes, coverage, estimates, paired intervals and sensitivity checks
are printed to stdout. Requires numpy and matplotlib; no model/network calls.

Interpretation: a finite-support, conditional replay, not a fitted accuracy
model or a causal estimate from randomized policy assignment. Main requests
retain their observed context; fresh tail episodes are permuted WITHOUT
replacement, with their own follow-up attached. No missing attempts are
invented. Truth is accessed only to score the two label-free selected grids.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
import hashlib
import heapq
import itertools
import json
import logging
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = Path('/media/jcole75/8T/arc2026-runs')
PNG = REPO / 'docs/experiments/ensemble_policy_eval_codex_20261030.png'
BUDGETS = np.arange(25_000, 170_001, 5_000)
CHECKS = [45_000, 60_000, 85_000, 120_000]
CHECK_I = [list(BUDGETS).index(b) for b in CHECKS]


def frozen(grid):
    if grid is None or grid == [[0]]:
        return None
    # Canonical strings cache their hash; large tuple grids do not. This matters
    # for repeated voting on thousands of bootstrap panels.
    return json.dumps(grid, separators=(',', ':'))


def tokens(r):
    return int((r.get('usage') or {}).get('completion_tokens') or 0)


def read_records(path):
    # Fail on corrupt rows instead of silently dropping their token costs.
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@dataclass(frozen=True)
class Request:
    cost: int
    grid: str | None
    think: int

    @classmethod
    def from_row(cls, r):
        cost = tokens(r)
        think = ((r.get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens')
        # All length/error/no_room requests earn NOTHING, even if grid parsed.
        grid = frozen(r.get('grid')) if r.get('finish') == 'stop' and r.get('parsed') else None
        return cls(cost, grid, int(think or cost))

    def capped(self, cap):
        return Request(min(self.cost, cap), self.grid if self.cost <= cap else None,
                       min(self.think, cap))


@dataclass(frozen=True)
class Episode:
    main: Request
    follow: Request | None = None


@dataclass(frozen=True)
class Output:
    key: tuple
    truth: str
    initial: Episode
    tails: tuple[Episode, ...]
    resume: Episode | None = None


def load_panel(paths, solutions):
    """One uninterrupted source run per output; never identify an episode by attempt.

    attempt=1/2 is the submission slot. tail_attempt identifies the independent
    episode, resumed=True continues episode 1, and second_guess marks its FU.
    chain_step is the test-input position, NOT a second-guess discriminator.
    """
    grouped = defaultdict(list)
    for path in paths:
        for r in read_records(path):
            if isinstance(r.get('test_index'), int) and r['task'] in solutions:
                grouped[(r['task'], r['test_index'])].append(r)
    panel = []
    for key, rows in sorted(grouped.items()):
        main = [r for r in rows if not r.get('tail') and not r.get('second_guess')]
        assert len(main) == 1, (key, 'duplicate initial requests', len(main))
        initial_follow = [r for r in rows if r.get('second_guess') and not r.get('tail')
                          and not r.get('followup_skipped')]
        assert len(initial_follow) <= 1
        tails, resume = {}, None
        for r in rows:
            if not r.get('tail') or r.get('second_guess'):
                continue
            e = Episode(Request.from_row(r))
            if r.get('resumed'):
                assert resume is None
                resume = e
            else:
                assert r['tail_attempt'] not in tails
                tails[r['tail_attempt']] = e
        for r in rows:
            if not r.get('tail_followup'):
                continue
            fu = Request.from_row(r)
            a = r['tail_attempt']
            if a == 1:
                assert resume is not None
                resume = replace(resume, follow=fu)
            else:
                assert a in tails
                tails[a] = replace(tails[a], follow=fu)
        initial = Episode(Request.from_row(main[0]),
                          Request.from_row(initial_follow[0]) if initial_follow else None)
        panel.append(Output(key, frozen(solutions[key[0]][key[1]]), initial,
                            tuple(e for _, e in sorted(tails.items())), resume))
    return panel


def slots(firsts, follows, vote=False):
    if vote:
        counts = Counter()
        for g in firsts:
            if g is not None:
                counts[g] += 2
        for g in follows:
            if g is not None:
                counts[g] += 1
        # Counter insertion order supplies the client's earlier-first tie rule.
        return tuple(g for g, _ in counts.most_common(2))
    seq = firsts[:2] + follows[:2]
    for i in range(2, len(firsts)):
        seq += [firsts[i], follows[i]]
    distinct = []
    for g in seq:
        if g is not None and g not in distinct:
            distinct.append(g)
            if len(distinct) == 2:
                break
    return tuple(distinct)


def endpoint(panel, vote):
    total = 0
    for out in panel:
        episodes = [out.initial] + list(out.tails)
        fs = [e.main.grid for e in episodes]
        fu = [e.follow.grid if e.follow else None for e in episodes]
        if out.resume and fs[0] is None:
            fs[0] = out.resume.main.grid
            fu[0] = out.resume.follow.grid if out.resume.follow else fu[0]
        total += out.truth in slots(fs, fu, vote)
    return total


@dataclass(frozen=True)
class Policy:
    name: str
    follow: str = 'inline'  # inline, useful, defer, none, agree
    cap: int = 98_304
    vote: bool = False
    full: int = 2
    extra: bool = False
    max_tail: int = 3
    fu_cap: int = 16_384


POLICIES = [
    Policy('A: current finish'),
    Policy('A + skip unused follow-ups', follow='useful'),
    Policy('First coverage + useful follow-ups', follow='defer'),
    Policy('No follow-ups; finish', follow='none'),
    Policy('Weighted vote; all follow-ups', vote=True),
    Policy('B: vote/disagree/agree-FU', follow='agree', vote=True, extra=True, max_tail=8),
    Policy('Three full passes; main-only vote', follow='none', vote=True, full=3, max_tail=3),
    Policy('Coverage/useful FU; hard 64k', follow='defer', cap=65_536),
    Policy('Coverage/useful FU; hard 48k', follow='defer', cap=49_152),
    Policy('Coverage/useful FU; hard 32k', follow='defer', cap=32_768),
    Policy('Coverage/useful FU; 8k follow-up', follow='defer', fu_cap=8192),
    Policy('C: vote/disagree; no follow-ups', follow='none', vote=True, extra=True, max_tail=8),
]


class State:
    __slots__ = ('out', 'firsts', 'follows', 'next_tail', 'tries', 'resume_done',
                 'busy', 'main_done', 'deferred', 'initial_think', 'epoch')

    def __init__(self, out, cap):
        self.out = out
        self.firsts, self.follows = [None], [None]
        self.next_tail = self.tries = self.epoch = 0
        self.resume_done = self.busy = self.main_done = self.deferred = False
        self.initial_think = min(out.initial.main.think, cap)

    def agree(self):
        nonblank = [g for g in self.firsts if g is not None]
        return len(nonblank) != len(set(nonblank))


def replay(panel, policy, lanes=32, budgets=BUDGETS):
    """Work-conserving equal-token-rate lanes, charging all unfinished requests.

    32 lanes / 172 outputs corresponds to 64 / 344. The ordered panel is the
    randomized initial queue. Follow-ups are inline for A; defer puts initial
    follow-ups behind the WHOLE initial dispatch queue. No future request cost
    or correctness enters scheduling. Token service time is a device-neutral
    abstraction, not measured L4 wall time. Task-chain dependencies and changing
    KV throughput are not simulated; recorded conditional outcomes are retained.
    """
    n = len(panel)
    states = [State(o, policy.cap) for o in panel]
    main_queue = deque(range(n))
    deferred = deque()
    tails = []
    events = []
    serial = itertools.count()
    now = spent = 0.0
    score = 0
    correct = [False] * n
    values = np.empty(len(budgets), dtype=float)
    bi = 0

    def tail_key(i):
        s = states[i]
        if s.busy or not s.main_done or s.deferred or s.tries >= policy.max_tail:
            return None
        sl = slots(s.firsts, s.follows, policy.vote)
        resume_available = (policy.cap == 98_304 and s.out.resume is not None and not s.resume_done)
        if s.next_tail >= len(s.out.tails) and not (not sl and resume_available):
            return None
        if not sl:
            return (0, i, 0, 0)
        eligible = s.next_tail < policy.full - 1
        eligible |= not s.agree() if policy.extra else len(sl) < 2
        if eligible:
            return (1, s.next_tail, s.initial_think, i)
        # Client falls back to filling slot 2 after all disagreements settle.
        if policy.extra and len(sl) < 2:
            return (2, s.next_tail, s.initial_think, i)
        return None

    def offer(i):
        s = states[i]
        s.epoch += 1
        key = tail_key(i)
        if key is not None:
            heapq.heappush(tails, (*key, s.epoch, i))

    def follow_allowed(i, epi):
        s = states[i]
        if policy.follow == 'none' or s.firsts[epi] is None:
            return False
        if policy.follow == 'agree':
            return s.agree()
        if policy.follow in ('useful', 'defer'):
            # With finish_slots, a follow-up cannot displace two distinct mains.
            # For initial FU there is only one main, so this is always eligible.
            return len(slots(s.firsts, s.follows, policy.vote)) < 2
        return True

    def schedule(i, kind, epi, episode, req):
        states[i].busy = True
        heapq.heappush(events, (now + req.cost, next(serial), i, kind, epi, episode, req))

    def fill_lane():
        if main_queue:
            i = main_queue.popleft()
            e = states[i].out.initial
            schedule(i, 'main', 0, e, e.main.capped(policy.cap))
            return True
        while deferred:
            i, epi, e = deferred.popleft()
            s = states[i]
            s.deferred = False
            if follow_allowed(i, epi) and e.follow is not None:
                schedule(i, 'follow', epi, e, e.follow.capped(policy.fu_cap))
                return True
            offer(i)
        while tails:
            *_, version, i = heapq.heappop(tails)
            s = states[i]
            if version != s.epoch or tail_key(i) is None:
                continue
            sl = slots(s.firsts, s.follows, policy.vote)
            s.tries += 1
            if (not sl and not s.resume_done and s.out.resume is not None and policy.cap == 98_304):
                s.resume_done = True
                e = s.out.resume
                schedule(i, 'resume', 0, e, e.main)
            else:
                e = s.out.tails[s.next_tail]
                s.next_tail += 1
                epi = len(s.firsts)
                s.firsts.append(None)
                s.follows.append(None)
                schedule(i, 'tail', epi, e, e.main.capped(min(policy.cap, 65_536)))
            return True
        return False

    for _ in range(min(lanes, n)):
        fill_lane()
    while events:
        end = events[0][0]
        new_spent = spent + (end - now) * len(events)
        # At the cutoff, every still-running request has spent its prefix, but
        # NONE of its future grid is credited. Never skip an unaffordable job.
        while bi < len(budgets) and budgets[bi] * n < new_spent - 1e-7:
            values[bi] = score * 172 / n
            bi += 1
        if bi == len(budgets):
            return values, float(budgets[-1])
        spent, now = new_spent, end
        _, _, i, kind, epi, e, req = heapq.heappop(events)
        s = states[i]
        s.busy = False
        if kind == 'follow':
            s.follows[epi] = req.grid
        else:
            if kind != 'resume' or req.grid is not None:
                s.firsts[epi] = req.grid
            s.main_done = True
        was = correct[i]
        correct[i] = s.out.truth in slots(s.firsts, s.follows, policy.vote)
        score += int(correct[i]) - int(was)
        if kind != 'follow' and e.follow is not None and follow_allowed(i, epi):
            if kind == 'main' and policy.follow == 'defer' and main_queue:
                s.deferred = True
                deferred.append((i, epi, e))
            else:
                schedule(i, 'follow', epi, e, e.follow.capped(policy.fu_cap))
        if not s.busy:
            offer(i)
            fill_lane()
        # Refill lanes that became idle while remaining outputs were in flight.
        while len(events) < min(lanes, n) and fill_lane():
            pass
    values[bi:] = score * 172 / n
    return values, spent / n


def draw_panel(panel, rng, bootstrap=False, task_bootstrap=False, shuffle_tails=True):
    if task_bootstrap:
        tasks = sorted({o.key[0] for o in panel})
        by_task = {t: [i for i, o in enumerate(panel) if o.key[0] == t] for t in tasks}
        ids = [i for t in rng.choice(tasks, len(tasks), replace=True) for i in by_task[t]]
    else:
        ids = (rng.integers(len(panel), size=len(panel)) if bootstrap else np.arange(len(panel)))
    ids = rng.permutation(ids)
    return [replace(panel[i], tails=tuple(panel[i].tails[j] for j in rng.permutation(len(panel[i].tails))))
            if shuffle_tails else panel[i] for i in ids]


def experiment(panel, policies, seed, repeats, bootstrap=False, lanes=32, task_bootstrap=False,
               shuffle_tails=True, sources=None, order_key=None):
    rng = np.random.default_rng(seed)
    curves = np.empty((repeats, len(policies), len(BUDGETS)))
    spend = np.empty((repeats, len(policies)))
    for r in range(repeats):
        draw = draw_panel(panel, rng, bootstrap, task_bootstrap, shuffle_tails)
        if order_key is not None:
            draw.sort(key=order_key)
        alternatives = {}
        if sources:
            for name, (bank, shuffle) in sources.items():
                alternatives[name] = [replace(bank[o.key], tails=tuple(
                    bank[o.key].tails[j] for j in rng.permutation(len(bank[o.key].tails))))
                    if shuffle else bank[o.key] for o in draw]
        actual_lanes = max(1, round(lanes * len(draw) / len(panel)))
        for p, pol in enumerate(policies):
            source = ('B' if pol.name.startswith('B:') else 'C' if pol.name.startswith('C:')
                      else 'pooled' if pol.name in ('No follow-ups; finish',
                                                   'Three full passes; main-only vote') else None)
            use = alternatives.get(source, draw)
            curves[r, p], spend[r, p] = replay(use, pol, actual_lanes)
        if repeats >= 300 and (r + 1) % 200 == 0:
            print(f'replay {r + 1}/{repeats}; bootstrap={bootstrap}; cluster={task_bootstrap}', flush=True)
    return curves, spend


def inventory(solutions):
    roots = ['h2h_tp1', 'h28_k256_t06', 'h28_base_k256',
             'runs_20261030/box_x3h28-k256', 'farm_v1_20261028', 'farm_c1_20261028',
             'farm_v2e_20261028', 'farm_c2_20261029', 'farm_fixab_20261029', 'farm_s1c_20261029']
    groups = defaultdict(list)
    total_missing = total_rows = 0
    for root in roots:
        # Fixed shallow patterns; no traversal into unrelated or RL runs.
        base = ROOT / root
        paths = sorted(set(base.glob('acc/*/direct/v_*/records.jsonl')) |
                       set(base.glob('*/acc/*/direct/v_*/records.jsonl')))
        for path in paths:
            raw = path.read_bytes()
            rows = read_records(path)
            total_rows += len(rows)
            total_missing += sum(not r.get('usage') for r in rows)
            groups[(root, path.parent.name[2:])].extend(rows)
            print('INPUT', str(path.relative_to(ROOT)), hashlib.sha256(raw).hexdigest(), len(rows))
    print('COVERAGE: root arm rows missing_usage reached_eval stop_or_length_eval parsed_eval tokens')
    for (root, arm), rr in groups.items():
        def keys(rows):
            return {(r['task'], r['test_index']) for r in rows
                    if r.get('task') in solutions and isinstance(r.get('test_index'), int)}
        print(root, arm, len(rr), sum(not r.get('usage') for r in rr), len(keys(rr)),
              len(keys(r for r in rr if r.get('finish') in ('stop', 'length'))),
              len(keys(r for r in rr if r.get('parsed') and r.get('finish') == 'stop')),
              sum(map(tokens, rr)))
    print('ALL_INVENTORIED', total_rows, 'MISSING_USAGE', total_missing)


def holdout_check(solutions):
    """Exact 24 pass-order average, each four-seed configuration kept separate."""
    for source in ['h28_k256_t06', 'h28_base_k256']:
        panels = [load_panel([p], solutions) for p in sorted((ROOT / source).glob('acc/*/direct/v_H*/records.jsonl'))]
        assert len(panels) == 4 and all(len(p) == 47 for p in panels)
        assert all([o.key for o in p] == [o.key for o in panels[0]] for p in panels)
        print('HOLDOUT', source)
        for cap in [32_768, 49_152, 65_536]:
            counts, costs = [], []
            for order in itertools.permutations(range(4)):
                fs = [[] for _ in range(47)]
                cost = score = 0
                sc, tc = [], []
                for pi in order:
                    for i, o in enumerate(panels[pi]):
                        r = o.initial.main.capped(cap)
                        cost += r.cost
                        fs[i].append(r.grid)
                    score = sum(o.truth in slots(fs[i], [None] * len(fs[i]), True)
                                for i, o in enumerate(panels[pi]))
                    sc.append(score * 172 / 47)
                    tc.append(cost / 47)
                counts.append(sc)
                costs.append(tc)
            print(cap, 'correct_per172', np.mean(counts, axis=0).round(2).tolist(),
                  'tokens_per_output', np.mean(costs, axis=0).round().tolist())


def audit_panels(solutions):
    panels = {}
    for label, pattern, vote, expected in [
        ('A', 'h2h_tp1/a/acc/*/direct/v_A/records.jsonl', False, 113),
        ('B', 'h2h_tp1/b/acc/*/direct/v_B/records.jsonl', True, 104),
        ('C', 'h2h_tp1/c/acc/*/direct/v_C/records.jsonl', True, 107),
        ('x3', 'runs_20261030/box_x3h28-k256/acc/*/direct/v_A/records.jsonl', False, 26),
    ]:
        paths = sorted(ROOT.glob(pattern))
        assert paths, pattern
        panel = load_panel(paths, solutions)
        panels[label] = panel
        score = endpoint(panel, vote)
        rows = [r for p in paths for r in read_records(p)]
        # Validate against independently stored submissions, not just doc claims.
        sub_score = 0
        for p in paths:
            sub = json.loads(p.with_name('submission.json').read_text())
            for t, truth in solutions.items():
                for j, g in enumerate(truth):
                    if t in sub and j < len(sub[t]):
                        sub_score += any(sub[t][j].get(a) == g for a in ['attempt_1', 'attempt_2'])
        assert score == sub_score == expected, (label, score, sub_score, expected)
        print('ENDPOINT', label, len(panel), score, 'tokens', sum(map(tokens, rows)),
              'missing_usage', sum(not r.get('usage') for r in rows),
              'fresh_tail_counts', dict(Counter(len(o.tails) for o in panel)))
        if label == 'A':
            print('A_MAIN_CAP_AUDIT')
            for cap in [16_384, 24_576, 32_768, 49_152, 65_536, 98_304]:
                reqs = [o.initial.main.capped(cap) for o in panel]
                print(cap, sum(r.grid == o.truth for r, o in zip(reqs, panel)),
                      round(sum(r.cost for r in reqs) / len(reqs), 2))
            full, _ = replay(panel, POLICIES[0], budgets=np.array([1_000_000]))
            assert full[0] == expected, ('A simulator endpoint', full[0])
            follow = [e.follow for o in panel for e in [o.initial, *o.tails] if e.follow]
            print('A_FOLLOWUPS', len(follow), sum(f.cost for f in follow),
                  'correct_requests', sum(e.follow.grid == o.truth for o in panel
                   for e in [o.initial, *o.tails] if e.follow),
                  'main_above65536', sum(o.initial.main.cost > 65_536 for o in panel))
    return panels


def self_checks():
    a, b, c = ((1,),), ((2,),), ((3,),)
    assert slots([a, b], [c, c]) == (a, b)
    assert slots([a, a], [b, c]) == (a, b)
    assert slots([a, b, b], [c, c, c], True) == (b, c)
    assert Request(20, a, 19).capped(10) == Request(10, None, 10)
    assert Request.from_row({'finish': 'length', 'parsed': True, 'grid': [[1]],
                             'usage': {'completion_tokens': 10}}).grid is None
    # Two concurrent requests consume 10 tokens EACH at a 10-token/output
    # budget. Neither is allowed its future 20-token answer.
    panel = [Output(('t', i), a, Episode(Request(20, a, 20)), ()) for i in range(2)]
    got, _ = replay(panel, Policy('check', follow='none'), 2, np.array([10, 20]))
    assert got.tolist() == [0, 172], got


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repeats', type=int, default=400)
    ap.add_argument('--bootstraps', type=int, default=1600)
    ap.add_argument('--seed', type=int, default=20261030)
    ap.add_argument('--no-chart', action='store_true')
    ap.add_argument('--skip-sensitivity', action='store_true')
    args = ap.parse_args()
    self_checks()
    solutions = json.loads((REPO / 'data/arc-agi-2_evaluation_solutions.json').read_text())
    assert sum(map(len, solutions.values())) == 172
    inventory(solutions)
    panels = audit_panels(solutions)
    holdout_check(solutions)
    banks = {k: {o.key: o for o in panel} for k, panel in panels.items()}
    pooled = {o.key: replace(o, tails=tuple(e for label in ['A', 'B', 'C']
                                          for e in banks[label][o.key].tails)) for o in panels['A']}
    assert min(len(o.tails) for o in pooled.values()) >= 3
    sources = {'B': (banks['B'], False), 'C': (banks['C'], True), 'pooled': (pooled, True)}
    print('MATCHED_POOL fresh tails', sum(len(o.tails) for o in pooled.values()),
          'min_per_output', min(len(o.tails) for o in pooled.values()))
    points, spends = experiment(panels['A'], POLICIES, args.seed, args.repeats, sources=sources)
    boots, _ = experiment(panels['A'], POLICIES, args.seed + 1, args.bootstraps,
                          bootstrap=True, sources=sources)
    means = points.mean(axis=0)
    low, high = np.quantile(boots, [0.05, 0.95], axis=0)
    print('\nPRIMARY TABLE: expected correct /172 [90% output-bootstrap interval]')
    for p, policy in enumerate(POLICIES):
        cells = [f'{means[p,i]:.1f} [{low[p,i]:.1f},{high[p,i]:.1f}]' for i in CHECK_I]
        print(policy.name, '|', ' | '.join(cells), '| replay spend ceiling', round(spends[:, p].mean()))
        delta = boots[:, p] - boots[:, 0]
        dl, dh = np.quantile(delta, [0.05, 0.95], axis=0)
        print('  PAIRED DELTA VS A', [(round(means[p,i]-means[0,i], 2), round(dl[i],2), round(dh[i],2))
                                     for i in CHECK_I])
    print('WINNERS', [(b, POLICIES[int(np.argmax(means[:, i]))].name) for b, i in zip(CHECKS, CHECK_I)])
    if not args.skip_sensitivity:
        shortlist = [POLICIES[i] for i in [0, 1, 2, 3, 7, 10]]
        count = max(120, args.repeats // 2)
        for lanes in [1, 16, 64]:
            curves, _ = experiment(panels['A'], shortlist, args.seed + 11, count,
                                   lanes=lanes, sources=sources)
            print('LANES_SENSITIVITY', lanes, curves.mean(axis=0)[:, CHECK_I].round(2).tolist())
        challenges = json.loads((REPO / 'data/arc-agi-2_evaluation_challenges.json').read_text())
        sizes = {t: len(json.dumps(ch)) for t, ch in challenges.items()}
        curves, _ = experiment(panels['A'], shortlist, args.seed + 15, count, sources=sources,
                               order_key=lambda o: (sizes[o.key[0]], o.key))
        print('TASK_SIZE_ORDER_SENSITIVITY', curves.mean(axis=0)[:, CHECK_I].round(2).tolist())
        curves, _ = experiment(panels['x3'], shortlist, args.seed + 12, count,
                               lanes=max(1, round(32 * 47 / 172)))
        print('X3_SEPARATE_SENSITIVITY', curves.mean(axis=0)[:, CHECK_I].round(2).tolist())
        taskboot, _ = experiment(panels['A'], shortlist, args.seed + 13,
                                 max(400, args.bootstraps // 2), task_bootstrap=True, sources=sources)
        for j, pol in enumerate(shortlist[1:], 1):
            print('TASK_CLUSTER_DELTA', pol.name,
                  np.quantile(taskboot[:, j] - taskboot[:, 0], [0.05, 0.95], axis=0)[:, CHECK_I].round(2).tolist())
    if not args.no_chart:
        # Matplotlib otherwise creates a temp config/font cache. Keep this
        # analysis within the three-file write contract, even on a cold host.
        os.environ['MPLCONFIGDIR'] = str(PNG.parent)  # already exists; no rc write
        import matplotlib
        matplotlib.get_cachedir = lambda: '/dev/null'  # optional cache cannot write
        logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(13, 8), layout='constrained')
        colors = list(plt.get_cmap('tab10').colors) + ['#222222', '#777777']
        for p, pol in enumerate(POLICIES):
            ax.plot(BUDGETS / 1000, means[p], label=pol.name, color=colors[p],
                    linewidth=2.7 if p in (0, 2) else 1.6,
                    linestyle='--' if p in (7, 8, 9) else '-')
        ax.fill_between(BUDGETS/1000, low[0], high[0], color=colors[0], alpha=0.07)
        ax.fill_between(BUDGETS/1000, low[2], high[2], color=colors[2], alpha=0.09)
        ax.axvspan(45, 86, color='#888888', alpha=0.09, label='Estimated Kaggle budget')
        for x in [45, 60, 85, 120]:
            ax.axvline(x, color='#bbbbbb', linewidth=0.7, zorder=0)
        ax.set(xlabel='Completion tokens per output (thousands; pooled budget)',
               ylabel='Expected correct outputs per 172', xlim=(25, 170),
               title='Flash-Next attempt policies at equal token budgets\n'
                     'A-based changes; B/C separate runs; matched A/B/C fresh pool; 32 equivalent lanes')
        ax.grid(axis='y', alpha=0.2)
        ax.legend(fontsize=9, loc='lower right', framealpha=0.95)
        fig.text(0.01, -0.025, 'Bands: 90% output bootstrap for A and deferred/useful follow-ups. '
                 'Finite recorded attempts only; hard-cap curves truncate and never force an unseen answer.', fontsize=9)
        fig.savefig(PNG, dpi=160, bbox_inches='tight', metadata={'Software': 'ensemble_policy_eval_codex.py'})
        plt.close(fig)
        print('WROTE', PNG)


if __name__ == '__main__':
    main()
