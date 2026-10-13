"""Compare all caps under token shifts and audit paired second-candidate evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from .data import frozen_grid, load_arm
from .run import draw_tasks, evaluate, policy_registry, write_json
from .sim import CAPS, Policy


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--replicates', type=int, default=400)
    ap.add_argument('--screen-replicates', type=int, default=60)
    args = ap.parse_args()
    started = time.time()
    remote = args.out / 'remote'
    ch = json.loads(Path('data/arc-agi-2_evaluation_challenges.json').read_text())
    sol = json.loads(Path('data/arc-agi-2_evaluation_solutions.json').read_text())
    records = json.loads((args.out / 'oof_predictions.json').read_text())
    raw, predictions = {}, {}
    for row in records:
        key = row['task'], row['test_index']
        raw[key] = row['features']
        predictions[key] = row['prediction']
        for field in ('p', 'c'):
            predictions[key][field] = {int(k): v for k, v in predictions[key][field].items()}
    arm = load_arm(remote / 'direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008')
    fresh = load_arm(remote / 'direct_xhigh_a1_eval120_vllm030_default_full_gh200_20261008')
    followups = [load_arm(remote / name, followup=True) for name in (
        'second_guess_alt16k_chain3_eval120_vllm030_gh200_20261008',
        'second_guess_alt16k_seed2000_chain3_eval120_vllm030_gh200_20261009')]
    second = []
    for ninety, thirty in [
        ('direct_xhigh_uncapped_a2_eval90_modelsampling_gh200_20261007', 'direct_xhigh_uncapped_a2_modelsampling_gh200_20261006'),
        ('direct_xhigh_uncapped_a2_eval90_traces_gh200_20261006', 'direct_xhigh_uncapped_a2_seed5_logprobs_gh200_20261005')]:
        second.append({**load_arm(remote / ninety, 2), **load_arm(remote / thirty, 2)})
    budgets = [15_000_000, 18_000_000, 22_000_000]
    screen, rows, winners = [], [], {}
    for scale in (.7, 1., 1.3):
        projected, _ = evaluate(draw_tasks(ch, args.screen_replicates), ch, sol, arm, predictions,
                                raw, policy_registry(), budgets, followups, second, fresh, token_scale=scale)
        screen.extend({**row, 'token_scale': scale} for row in projected)
        policies = {Policy().name: Policy(), Policy('prompt').name: Policy('prompt')}
        for budget in budgets:
            best = max((row for row in projected if row['budget'] == budget),
                       key=lambda row: row['task_equivalent_solves']['mean'])
            winners[f'{scale}/{budget}'] = best['policy']
            policies[best['policy']] = Policy(**best['settings'])
        for cap in CAPS:
            policy = Policy('prompt', cap)
            policies[policy.name] = policy
        for policy in policy_registry():
            if policy.retry.startswith('full_'):
                policies[policy.name] = policy
        final, _ = evaluate(draw_tasks(ch, args.replicates), ch, sol, arm, predictions, raw,
                            list(policies.values()), budgets, followups, second, fresh, token_scale=scale)
        rows.extend({**row, 'token_scale': scale} for row in final)
    # Keep two candidate slots; measure incremental rescue, not an oracle trial choice.
    paired = []
    for kind, candidates in [('sg16k', followups), ('fresh_full', second)]:
        for replicate, candidate in enumerate(candidates):
            for cap in CAPS:
                eligible = {key for key, response in arm.items()
                            if response.tokens is not None and response.tokens <= cap
                            and response.finish == 'stop' and response.grid is not None}
                keys = eligible if kind == 'sg16k' else set(arm)
                spent, wins, wrong, answers, missing = 0, 0, 0, 0, 0
                for key in keys:
                    truth = frozen_grid(sol[key[0]][key[1]])
                    first = arm[key]
                    first_correct = first.tokens is not None and first.tokens <= cap and first.grid == truth
                    wrong += not first_correct
                    response = candidate.get(key)
                    if response is None or response.tokens is None:
                        missing += 1
                        continue
                    retry_cap = 16384 if kind == 'sg16k' else 102400
                    spent += min(response.tokens, retry_cap)
                    returned = response.tokens <= retry_cap and response.grid is not None
                    answers += returned
                    wins += returned and response.grid == truth and not first_correct
                paired.append({'kind': kind, 'replicate': replicate, 'first_cap': cap,
                               'eligible_outputs': len(keys), 'wrong_first_outputs': wrong,
                               'returned_grids': answers, 'missing_retry_usage': missing,
                               'completion_tokens': spent, 'new_correct_outputs': wins,
                               'tokens_per_rescued_output': spent / wins if wins else None})
    payload = {'arguments': {'replicates': args.replicates, 'screen_replicates': args.screen_replicates},
               'screen_winners': winners, 'screen': screen, 'rows': rows, 'paired_candidates': paired,
               'runtime_seconds': time.time() - started}
    write_json(args.out / 'supplement.json', payload)
    print(json.dumps({'screen_winners': winners, 'runtime_seconds': payload['runtime_seconds']}, indent=2))


if __name__ == '__main__':
    main()
