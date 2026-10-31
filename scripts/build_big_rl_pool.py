#!/usr/bin/env python3
"""Build a large RL task pool for the 8-GPU data-parallel lease (Lattice 31-Oct, Jack: "we're going to need a lot more data").

At 8 ranks x 40 tasks per step a step draws 320 tasks, and the 10-30 pool has about 470 drawable outputs. This adds, from the
train partition of the Concept Forge corpus only (never quarantine_eval_derived), more instances of the families the 10-30 screen
(keep192 RL step 39) put in or near the learnable band:
  - families with 1 of 2 correct in stage 1, or 1-3 of 4 in stage 2: up to --per-band new instances each, prior p 0.5;
  - families with 0 of 2 correct and no cap in stage 1 (hard but finishing): up to --per-hard new instances, prior p 0.25;
plus the NVARC v2 rebuilt tasks not in the 245-task screen (27B-solved, so likely easier for Flash-Next), prior p 0.8.
Codex exclusions (task ids, family substrings) are applied. Priors only weight the first draw. fn_rl's correctness cooldown
(--cooldown-on correct) drops an output after one all-right or all-wrong group, so no pre-screen is needed.
Same structural filters as select_rl_screen_tasks.py (2-5 train pairs, 500-3000 cells). Writes synth_pool_big_{challenges,
solutions}.json, base_rates_big_add.json and a manifest to OUT; build_pool.py merges them into the staged pool.

  python3 scripts/build_big_rl_pool.py SCREEN_DIR OUT [--per-band 8] [--per-hard 3]
"""
import argparse
import collections
import json
import re
from pathlib import Path

C = Path('/media/jcole75/8T/arc2026-data/arc-concept-forge')
NV = Path('/media/jcole75/8T/arc2026-data/nvarc_v2_rft_pool_v1_20261012')
NV245 = Path('/home/jcole75/arc2026/flashnext_vllm/jobs/fnx_acc/_job_screen/nvarc245_challenges.json')


def cells(task, ti=0):
    s = sum(len(p['input']) * len(p['input'][0]) + len(p['output']) * len(p['output'][0]) for p in task['train'])
    q = task['test'][ti]['input']
    return s + len(q) * len(q[0])


def ok_shape(task):
    return 2 <= len(task['train']) <= 5 and 500 <= cells(task) <= 3000


def fam_of(tid):
    m = re.match(r'^syn_(.+)_[0-9a-f]{8,}$', tid)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('screen', type=Path, help='dir with stage1_records.jsonl, stage2_records.jsonl, exclusions.json')
    ap.add_argument('out', type=Path)
    ap.add_argument('--per-band', type=int, default=8)
    ap.add_argument('--per-hard', type=int, default=3)
    a = ap.parse_args()
    ex = json.load(open(a.screen / 'exclusions.json'))
    ex_ids, ex_fam = set(ex.get('task_ids', [])), ex.get('family_prefix_exclude', [])
    st = collections.defaultdict(lambda: [0, 0, 0])   # family -> [n, correct, capped]
    for f in ('stage1_records.jsonl', 'stage2_records.jsonl'):
        p = a.screen / f
        if not p.exists():
            continue
        for line in open(p):
            r = json.loads(line)
            fam = fam_of(r['task'])
            if not fam:
                continue
            s = st[fam]
            s[0] += 1
            s[1] += bool(r.get('correct'))
            s[2] += r.get('finish') == 'length'
    band = {f for f, (n, c, _) in st.items() if 0 < c < n}
    hard = {f for f, (n, c, cap) in st.items() if c == 0 and cap == 0}
    band = {f for f in band if not any(x in f for x in ex_fam)}
    hard = {f for f in hard if not any(x in f for x in ex_fam)}
    seen = set()
    for line in open(a.screen / 'stage1_records.jsonl'):
        seen.add(json.loads(line)['task'])
    assign = json.load(open(C / 'splits.json'))['task_assignments']
    want = {f: a.per_band for f in band} | {f: a.per_hard for f in hard}
    got = collections.Counter()
    ch, sol, rates = {}, {}, {}
    with open(C / 'train_safe/tasks.jsonl') as fh:
        for line in fh:
            r = json.loads(line)
            tid = r['task_id']
            fam = fam_of(tid)
            if fam not in want or got[fam] >= want[fam] or tid in seen or tid in ex_ids or assign.get(tid) != 'train':
                continue
            t = r['task']
            if not ok_shape(t):
                continue
            got[fam] += 1
            ch[tid] = {'train': t['train'], 'test': [{'input': q['input']} for q in t['test']]}
            sol[tid] = [q['output'] for q in t['test']]
            p0 = 0.5 if fam in band else 0.25
            for i in range(len(t['test'])):
                rates[f'{tid}:{i}'] = {'n': 2, 'p': p0, 'cap': 0.0, 'mean_len': 0, 'level': 'output', 'prior': 'family'}
    nch, nsol = json.load(open(NV / 'challenges.json')), json.load(open(NV / 'solutions.json'))
    screened = set(json.load(open(NV245)))
    n_nv = 0
    for t, v in nch.items():
        if t in screened or t in ex_ids:
            continue
        ch[t], sol[t] = v, nsol[t]
        n_nv += 1
        for i in range(len(v['test'])):
            rates[f'{t}:{i}'] = {'n': 2, 'p': 0.8, 'cap': 0.0, 'mean_len': 0, 'level': 'output', 'prior': 'nvarc_27b_solved'}
    a.out.mkdir(parents=True, exist_ok=True)
    json.dump(ch, open(a.out / 'synth_pool_big_challenges.json', 'w'))
    json.dump(sol, open(a.out / 'synth_pool_big_solutions.json', 'w'))
    json.dump(rates, open(a.out / 'base_rates_big_add.json', 'w'))
    man = {'band_families': len(band), 'hard_families': len(hard), 'forge_tasks': sum(got.values()), 'nvarc_tasks': n_nv,
           'outputs': len(rates), 'per_band': a.per_band, 'per_hard': a.per_hard,
           'filters': 'Forge train partition, 2-5 train pairs, 500-3000 cells, not already screened, Codex exclusions'}
    json.dump(man, open(a.out / 'manifest.json', 'w'), indent=1)
    print(json.dumps(man))


if __name__ == '__main__':
    main()
