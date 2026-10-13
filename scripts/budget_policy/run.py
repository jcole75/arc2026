#!/usr/bin/env python3
"""Task C11: empirical token-budget replay, task cross-fitting, and nested selection.

Run as python3 -m scripts.budget_policy.run --out /media/.../task_c11_20261012.
Reads existing artifacts only; does not invoke a model, CUDA, or a network API.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from .data import (FEATURE_NAMES, crossfit, digest, features, fold_tasks, frozen_grid,
                   load_arm, predict)
from .sim import CAPS, Policy, score, simulate

LOCAL = Path('/media/jcole75/8T/arc2026-runs')
TOKENIZER = Path('/media/jcole75/8T/arc2026-models/qwen38/Qwen3.8-27B-unsloth-bnb-4bit-8aa5f05d/tokenizer.json')
METRICS = ['task_equivalent_solves', 'solved_outputs', 'fully_solved_tasks', 'outputs_reached',
           'outputs_answered', 'tokens', 'retries', 'cap_hits', 'skipped', 'chain_uncertain_outputs']


def summarize(values):
    return {'mean': float(np.mean(values)), 'lo': float(np.quantile(values, .025)),
            'hi': float(np.quantile(values, .975))}


def policy_registry():
    policies = [Policy(order, cap, retry) for order in
                ('smallest', 'prompt', 'predicted_cost', 'tokens_to_solve')
                for cap in CAPS for retry in ('none', 'inline_sg', 'deferred_sg')]
    policies += [Policy(order, cap, 'none') for order in ('predicted_cost', 'tokens_to_solve')
                 for cap in ('adaptive_cost', 'adaptive_utility')]
    policies += [Policy('tokens_to_solve', cap, 'none', threshold)
                 for cap in CAPS for threshold in (.2, .4, .6)]
    policies += [Policy(order, cap, retry) for order in ('smallest', 'tokens_to_solve')
                 for cap in (65536, 102400) for retry in ('full_all', 'full_unparsed', 'full_unsure')]
    return policies


def draw_tasks(task_ids, replicates, count=240, seed=20261012):
    """Bootstrap source tasks, then replicate each twice for the 2x proxy.

    A 240-iid-donor predictive spread would treat the empirical 120-task
    distribution as known. Doubling a 120-donor cluster bootstrap instead
    estimates uncertainty in the public-proxy projection from source tasks.
    """
    if count % 2:
        raise ValueError('the 2x source-task bootstrap needs an even count')
    rng = np.random.default_rng(seed)
    return [rng.choice(sorted(task_ids), count // 2, replace=True).tolist() * 2 for _ in range(replicates)]


def replay(tasks, ch, sol, arm, preds, raw, policy, budget, followups, second, fresh, **kwargs):
    return score(tasks, ch, sol, simulate(tasks, ch, arm, preds, raw, policy, budget,
                                        followups=followups, second=second, fresh_fallback=fresh, **kwargs))


def evaluate(draws, ch, sol, arm, preds, raw, policies, budgets, followups, second, fresh, **kwargs):
    results, raw_values = [], {}
    # Score-only cache; never passed to the scheduler or predictors as a feature.
    frozen_sol = {task: [frozen_grid(grid) for grid in grids] for task, grids in sol.items()}
    for budget in budgets:
        for policy in policies:
            values = [replay(tasks, ch, frozen_sol, arm, preds, raw, policy, budget,
                             followups[index % len(followups)] if followups else None,
                             second[index % len(second)] if isinstance(second, list) else second,
                             fresh, **kwargs) for index, tasks in enumerate(draws)]
            row = {'budget': budget, 'policy': policy.name, 'settings': asdict(policy),
                   **{key: summarize([value[key] for value in values]) for key in METRICS}}
            results.append(row)
            raw_values[budget, policy.name] = values
    return results, raw_values


def inventory(remote, ch, sol):
    rows = []
    for folder in sorted(remote.iterdir()):
        path = folder / 'records.jsonl'
        if not path.exists():
            continue
        records = [json.loads(line) for line in path.read_text().splitlines()]
        tasks = {r['task'] for r in records if r.get('task') in ch}
        attempts = sorted({r.get('attempt', 1) for r in records})
        row = {'arm': folder.name, 'public_tasks': len(tasks), 'rows': len(records),
               'sha256': digest(path), 'template_sha256': digest(folder / 'TEMPLATE_USED.txt')
               if (folder / 'TEMPLATE_USED.txt').exists() else None, 'attempts': attempts,
               'usage_rows': sum(bool(r.get('usage')) for r in records),
               'completion_tokens': sum((r.get('usage') or {}).get('completion_tokens', 0) or 0 for r in records)}
        if tasks and not folder.name.startswith('second_guess'):
            try:
                arm = load_arm(folder)
                common = [key for key in arm if key[0] in ch]
                row['first_outputs'] = len(common)
                row['first_correct'] = sum(arm[key].grid == frozen_grid(sol[key[0]][key[1]]) for key in common)
                row['chain_rows'] = sum(r.get('chain_step', 0) > 0 for r in records)
            except (ValueError, IndexError) as exc:
                row['excluded'] = str(exc)
        rows.append(row)
    return rows


def full_pass(arm, ch, sol, cap):
    keys = [(task, j) for task in ch for j in range(len(ch[task]['test']))]
    costs, correct, macro, missing = 0, 0, 0., 0
    for task in ch:
        count, wins = len(ch[task]['test']), 0
        for j in range(count):
            response = arm.get((task, j))
            natural = response.tokens if response and response.tokens is not None else 102400
            missing += not response or response.tokens is None
            costs += min(natural, cap)
            win = bool(response and natural <= cap and response.grid == frozen_grid(sol[task][j]))
            wins += win
            correct += win
        macro += wins / count
    return {'cap': cap, 'tokens': costs, 'correct_outputs': correct,
            'task_equivalent_solves': macro, 'missing_usage': missing}


def nested_selection(keys, x, ch, sol, arm, raw, policies, groups, budgets, followups, second,
                     fresh, replicates=250, inner_replicates=24):
    """Inner task cross-fitting selects policy; outer tasks never choose their policy.

    Each 20-task validation fold becomes a 40-task proxy with 4 lanes and B/6.
    Summing six independent fold bootstraps preserves the 240-task/24-lane ratio.
    This estimates the policy-selection procedure, not an oracle fixed winner.
    """
    selectors, aggregate, baseline, selection_counts = [], {}, {}, {}
    all_tasks = set(ch)
    for fold, heldout in enumerate(groups):
        training = all_tasks - set(heldout)
        train_pred, _ = crossfit(keys, x, arm, sol, training, CAPS, folds=5, seed=20261013 + fold)
        test_pred = predict(keys, x, arm, sol, training, heldout, CAPS)
        inner = draw_tasks(training, inner_replicates, seed=20262000 + fold)
        inner_rows, _ = evaluate(inner, ch, sol, arm, train_pred, raw, policies, budgets,
                                 followups, second, fresh)
        selections = {}
        for budget in budgets:
            choices = [row for row in inner_rows if row['budget'] == budget]
            best = max(choices, key=lambda row: row['task_equivalent_solves']['mean'])
            selections[budget] = Policy(**best['settings'])
            selection_counts.setdefault(str(budget), []).append(best['policy'])
        test_draws = draw_tasks(heldout, replicates, count=40, seed=20263000 + fold)
        for budget in budgets:
            winner = selections[budget]
            for index, tasks in enumerate(test_draws):
                common = dict(streams=4)
                sg = followups[index % len(followups)] if followups else None
                sd = second[index % len(second)] if isinstance(second, list) else second
                selected = replay(tasks, ch, sol, arm, test_pred, raw, winner, budget / 6, sg, sd, fresh, **common)
                control = replay(tasks, ch, sol, arm, test_pred, raw, Policy(), budget / 6, sg, sd, fresh, **common)
                aggregate.setdefault(budget, [dict.fromkeys(METRICS, 0.) for _ in range(replicates)])
                baseline.setdefault(budget, [dict.fromkeys(METRICS, 0.) for _ in range(replicates)])
                for metric in METRICS:
                    aggregate[budget][index][metric] += selected[metric]
                    baseline[budget][index][metric] += control[metric]
        selectors.append({'fold': fold, 'training_tasks': sorted(training), 'heldout_tasks': heldout,
                          'selected': {str(b): p.name for b, p in selections.items()}})
        print(f'nested fold {fold + 1}/{len(groups)} complete', flush=True)
    results = []
    for budget in budgets:
        result = {'budget': budget, 'selected': {}, 'baseline': {}, 'paired_delta': {}}
        for metric in METRICS:
            a, b = [r[metric] for r in aggregate[budget]], [r[metric] for r in baseline[budget]]
            result['selected'][metric] = summarize(a)
            result['baseline'][metric] = summarize(b)
            result['paired_delta'][metric] = summarize(np.array(a) - np.array(b))
        results.append(result)
    return {'folds': selectors, 'results': results, 'selection_counts': selection_counts}


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')


def write_tables(out, analysis):
    fmt = lambda r, k='task_equivalent_solves': f"{r[k]['mean']:.2f} ({r[k]['lo']:.2f}–{r[k]['hi']:.2f})"
    lines = ['## Machine-generated C11 replay tables', '',
             'Intervals are source-task cluster-bootstrap 2.5th–97.5th percentiles, conditional on saved generations and fits; they are not hidden-score confidence intervals.', '',
             '| Primary arm | Cap | 120-task tokens | Correct outputs | Task-equivalent solves | Missing usage |',
             '|---|---:|---:|---:|---:|---:|']
    for arm, rows in analysis['full_passes'].items():
        for row in rows:
            lines.append(f"| {arm} | {row['cap']} | {row['tokens']:,} | {row['correct_outputs']} | {row['task_equivalent_solves']:.3f} | {row['missing_usage']} |")
    lines += ['', '| B (M) | Policy | Task solves (95% interval) | Output solves | Primary returns | Parsed outputs | Tokens (M) |',
              '|---:|---|---:|---:|---:|---:|---:|']
    for budget in analysis['central_budgets']:
        for row in sorted([r for r in analysis['finalists'] if r['budget'] == budget],
                          key=lambda r: -r['task_equivalent_solves']['mean']):
            lines.append(f"| {budget / 1e6:g} | {row['policy']} | {fmt(row)} | {row['solved_outputs']['mean']:.2f} | {row['outputs_reached']['mean']:.2f} | {row['outputs_answered']['mean']:.2f} | {row['tokens']['mean'] / 1e6:.3f} |")
    lines += ['', '| B (M) | Nested selection task solves | Nested baseline | Paired task-solve gain |', '|---:|---:|---:|---:|']
    for row in analysis['nested']['results']:
        lines.append(f"| {row['budget']/1e6:g} | {fmt(row['selected'])} | {fmt(row['baseline'])} | {fmt(row['paired_delta'])} |")
    lines += ['', '| B (M) | Sensitivity | Policy | Task solves | Primary returns | Tokens (M) |', '|---:|---|---|---:|---:|---:|']
    for row in analysis['sensitivity']:
        lines.append(f"| {row['budget']/1e6:g} | {row['scenario']} | {row['policy']} | {fmt(row)} | {row['outputs_reached']['mean']:.2f} | {row['tokens']['mean']/1e6:.3f} |")
    (out / 'tables.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--replicates', type=int, default=400)
    parser.add_argument('--screen-replicates', type=int, default=60)
    parser.add_argument('--inner-replicates', type=int, default=24)
    parser.add_argument('--seed', type=int, default=20261012)
    parser.add_argument('--tokenizer', type=Path, default=TOKENIZER)
    parser.add_argument('--skip-nested', action='store_true', help='exploration only; final analysis must include nested validation')
    args = parser.parse_args()
    started = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    remote = args.out / 'remote'
    ch_path, sol_path = Path('data/arc-agi-2_evaluation_challenges.json'), Path('data/arc-agi-2_evaluation_solutions.json')
    ch, sol = json.loads(ch_path.read_text()), json.loads(sol_path.read_text())
    reference_path = LOCAL / 'opsd_c1f_h100_20261012/h100_run/reference_arm_e'
    default_path = remote / 'direct_xhigh_a1_eval120_vllm030_default_full_gh200_20261008'
    if digest(reference_path / 'records.jsonl') != digest(default_path / 'records.jsonl'):
        raise ValueError('reference/default-full records differ; review pairing')
    template = (default_path / 'TEMPLATE_USED.txt').read_text()
    keys, x, raw = features(ch, template, Tokenizer.from_file(str(args.tokenizer)))
    arm = load_arm(remote / 'direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008')
    reference = load_arm(default_path)
    temp = load_arm(remote / 'direct_xhigh_uncapped_a1_chain3_temp06_eval120_gh200_20261010')
    followups = [load_arm(remote / name, followup=True) for name in
                 ('second_guess_alt16k_chain3_eval120_vllm030_gh200_20261008',
                  'second_guess_alt16k_seed2000_chain3_eval120_vllm030_gh200_20261009')]
    second = []
    for ninety, thirty in [
        ('direct_xhigh_uncapped_a2_eval90_modelsampling_gh200_20261007', 'direct_xhigh_uncapped_a2_modelsampling_gh200_20261006'),
        ('direct_xhigh_uncapped_a2_eval90_traces_gh200_20261006', 'direct_xhigh_uncapped_a2_seed5_logprobs_gh200_20261005')]:
        a, b = load_arm(remote / ninety, 2), load_arm(remote / thirty, 2)
        if set(a) & set(b):
            raise ValueError('eval90/holdout30 second-seed overlap')
        merged = {**a, **b}
        if set(merged) != set(keys):
            raise ValueError('incomplete eval120 second-seed composition')
        second.append(merged)
    arm_inventory = inventory(remote, ch, sol)
    predictions, groups = crossfit(keys, x, arm, sol, ch, CAPS, seed=args.seed)
    budgets = [15_000_000, 18_000_000, 22_000_000]
    policies = policy_registry()
    screen_draws = draw_tasks(ch, args.screen_replicates, seed=args.seed)
    screen, screen_raw = evaluate(screen_draws, ch, sol, arm, predictions, raw, policies,
                                  budgets, followups, second, reference)
    write_json(args.out / 'screen.json', screen)
    print(f'screened {len(policies)} policies at three budgets in {time.time()-started:.1f}s', flush=True)
    chosen = {Policy().name: Policy()}
    winners = {}
    for budget in budgets:
        ranked = sorted((row for row in screen if row['budget'] == budget),
                        key=lambda row: -row['task_equivalent_solves']['mean'])
        winners[str(budget)] = ranked[0]['policy']
        for row in ranked[:5]:
            chosen[row['policy']] = Policy(**row['settings'])
    # Retain representative controls even if not finalists.
    for policy in (Policy('smallest', 65536, 'none'), Policy('smallest', 81920, 'none'),
                   Policy('smallest', 102400, 'none'), Policy('prompt', 102400, 'none'),
                   Policy('tokens_to_solve', 102400, 'none'),
                   Policy('smallest', 102400, 'deferred_sg'), Policy('smallest', 102400, 'full_all')):
        chosen[policy.name] = policy
    draws = draw_tasks(ch, args.replicates, seed=args.seed)
    finalists, finalist_raw = evaluate(draws, ch, sol, arm, predictions, raw, list(chosen.values()),
                                      budgets, followups, second, reference)
    winners = {str(b): max((r for r in finalists if r['budget'] == b),
                           key=lambda r: r['task_equivalent_solves']['mean'])['policy'] for b in budgets}
    scan_policies = {Policy().name: Policy(), **{name: chosen[name] for name in winners.values()}}
    for cap in CAPS:
        policy = Policy('smallest', cap, 'none')
        scan_policies[policy.name] = policy
    scan, _ = evaluate(screen_draws, ch, sol, arm, predictions, raw, list(scan_policies.values()),
                       [int(b * 1e6) for b in range(12, 25)], followups, second, reference)
    print(f'finalists and 12M–24M scan complete in {time.time()-started:.1f}s', flush=True)
    nested = nested_selection(keys, x, ch, sol, arm, raw, policies, groups, budgets,
                              followups, second, reference, args.replicates, args.inner_replicates) \
        if not args.skip_nested else {'results': [], 'folds': [], 'selection_counts': {}}
    robust_policies = {Policy().name: Policy(), **{name: chosen[name] for name in winners.values()}}
    sensitivity = []
    scenarios = [('tokens_x0.7', {'token_scale': .7}), ('tokens_x1.3', {'token_scale': 1.3}),
                 ('chain_fresh_after_cap', {'chain_mode': 'fresh'}), ('chain_drop_after_cap', {'chain_mode': 'drop'}),
                 ('missing_usage_zero_cost_no_answer', {'missing_cost': 0}),
                 ('no_launch_reserve_min1', {'launch_reserve': 0., 'min_useful_tokens': 1}),
                 ('16_streams', {'streams': 16})]
    for scenario, options in scenarios:
        rows, _ = evaluate(draws, ch, sol, arm, predictions, raw, list(robust_policies.values()),
                           budgets, followups, second, reference, **options)
        sensitivity.extend({**row, 'scenario': scenario} for row in rows)
    for name, alternate in [('reference_fresh', reference), ('chain_temp06', temp)]:
        alternate_preds, _ = crossfit(keys, x, alternate, sol, ch, CAPS, seed=args.seed)
        # Paired SG data belongs only to original chain3; do not transfer it.
        controls = list({Policy(p.order, p.cap, 'none', p.skip).name:
                         Policy(p.order, p.cap, 'none', p.skip) for p in robust_policies.values()}.values())
        rows, _ = evaluate(draws, ch, sol, alternate, alternate_preds, raw, controls,
                           budgets, [], second, reference)
        sensitivity.extend({**row, 'scenario': name + '_no_sg'} for row in rows)
    delta = []
    for budget in budgets:
        baseline = finalist_raw[budget, Policy().name]
        for name in chosen:
            values = finalist_raw[budget, name]
            delta.append({'budget': budget, 'policy': name,
                          'paired_task_solve_gain': summarize([a['task_equivalent_solves'] - b['task_equivalent_solves']
                                                             for a, b in zip(values, baseline)])})
    analysis = {'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'central_budgets': budgets, 'task_count': len(ch), 'output_count': len(keys),
                'proxy_tasks': 240, 'proxy_expected_outputs': len(keys) * 2,
                'bootstrap_scheme': '120 source-task donors with replacement, each copied twice; nested folds use 20 donors copied twice',
                'feature_names': FEATURE_NAMES, 'outer_folds': groups, 'policies': [asdict(p) for p in policies],
                'screen': screen, 'finalists': finalists, 'paired_deltas': delta, 'scan': scan,
                'winners': winners, 'nested': nested, 'sensitivity': sensitivity,
                'full_passes': {name: [full_pass(a, ch, sol, cap) for cap in CAPS]
                                for name, a in [('reference', reference), ('chain3', arm), ('chain_temp06', temp)]},
                'arm_inventory': arm_inventory, 'runtime_seconds': time.time() - started}
    write_json(args.out / 'analysis.json', analysis)
    write_json(args.out / 'oof_predictions.json', [{'task': t, 'test_index': j, 'features': raw[t, j],
                                                   'prediction': predictions[t, j]} for t, j in keys])
    sources = [ch_path, sol_path, args.tokenizer, reference_path / 'records.jsonl', reference_path / 'submission.json']
    sources += [p for p in remote.glob('*/*') if p.name in ('records.jsonl', 'submission.json', 'TEMPLATE_USED.txt')]
    sources += sorted(Path('scripts/budget_policy').glob('*.py'))
    write_json(args.out / 'manifest.json', {'inputs_and_code': {str(p): digest(p) for p in sources},
                                          'outputs': {p.name: digest(p) for p in args.out.iterdir()
                                                      if p.is_file() and p.suffix == '.json' and p.name != 'manifest.json'}})
    write_tables(args.out, analysis)
    print(json.dumps({'winners': winners, 'runtime_seconds': analysis['runtime_seconds'],
                      'out': str(args.out)}, indent=2), flush=True)


if __name__ == '__main__':
    main()
