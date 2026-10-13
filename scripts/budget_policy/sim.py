"""Label-blind schedules with host-side scoring and explicit chain counterfactuals."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import heapq
import math

from .data import Response, frozen_grid

CAPS = (49152, 65536, 81920, 102400)


@dataclass(frozen=True)
class Policy:
    order: str = 'smallest'
    cap: int | str = 102400
    retry: str = 'inline_sg'
    skip: float = 0.0  # predicted correct outputs per 100k tokens

    @property
    def name(self):
        return f'{self.order}/cap{self.cap}/{self.retry}/skip{self.skip:g}'


def output_cap(policy, prediction, shadow_price=0.):
    if isinstance(policy.cap, int):
        return policy.cap
    if policy.cap == 'adaptive_cost':
        return next((cap for cap in CAPS if cap >= prediction['cost'] * 1.2), CAPS[-1])
    if policy.cap == 'adaptive_utility':
        return max(CAPS, key=lambda cap: prediction['p'][cap] - shadow_price * prediction['c'][cap])
    raise ValueError(f'unknown cap: {policy.cap}')


def scheduling_key(policy, task, sizes, raw, predictions, indices, shadow_price=0.):
    caps = [output_cap(policy, predictions[task, j], shadow_price) for j in indices]
    costs = [predictions[task, j]['c'][cap] for j, cap in zip(indices, caps)]
    probabilities = [predictions[task, j]['p'][cap] for j, cap in zip(indices, caps)]
    if policy.order == 'smallest':
        return sizes[task]
    if policy.order == 'prompt':
        return sum(raw[task, j]['prompt_tokens'] for j in indices)
    if policy.order == 'predicted_cost':
        return sum(predictions[task, j]['cost'] for j in indices)
    if policy.order == 'tokens_to_solve':
        # Task-macro utility: multi-test tasks do not get extra weight.
        return sum(costs) / max(.01, sum(probabilities) / len(indices))
    raise ValueError(f'unknown ordering: {policy.order}')


def simulate(task_ids, challenges, arm, predictions, raw, policy, budget,
             followups=None, second=None, fresh_fallback=None, chain_mode='frozen',
             streams=24, seconds=40320., launch_reserve=1500., min_useful_tokens=49152,
             missing_cost=102400, token_scale=1., objective_only=False):
    """Budget is aggregate token capacity in 11.2 h, including idle/final-drain loss.

    Completion events run at budget/(seconds*streams) tokens/s per lane. All
    first task lanes precede a second pass. Deferred retries start after the
    first-pass barrier; the idle drain before this barrier consumes capacity.
    No schedule/admission/retry code reads solutions or oracle correctness.
    'fresh' switches to an observed independent fresh request after divergence;
    'drop' withholds downstream answers while retaining their frozen cost.
    These are sensitivity scenarios, not identical-seed counterfactual receipts.
    """
    if budget <= 0 or streams < 1 or seconds <= 0 or token_scale <= 0:
        raise ValueError('positive budget, streams, seconds, and token scale required')
    if chain_mode not in ('frozen', 'fresh', 'drop'):
        raise ValueError('invalid chain mode')
    sizes = {task: raw[task, 0].get('task_chars', raw[task, 0]['prompt_tokens']) for task in set(task_ids)}
    speed = budget / seconds / streams
    end_time = seconds - 60.
    start_end = seconds - launch_reserve
    # Estimate the opportunity price from training-task probabilities only.
    expected_cost = sum(predictions[task, j]['c'][102400]
                        for task in task_ids for j in range(len(challenges[task]['test'])))
    shadow = max(0., expected_cost * token_scale / budget - 1.) * 3e-6
    ordered = sorted(range(len(task_ids)), key=lambda job: (
        scheduling_key(policy, task_ids[job], sizes, raw, predictions,
                       range(len(challenges[task_ids[job]]['test'])), shadow), task_ids[job], job))
    queue, active, bank, first, divergent = [], {}, {}, {}, set()
    retry_queue, cursor, serial, retry_cursor = [], 0, 0, 0
    used, started, returned, capped, retries, skipped, uncertain = 0., set(), set(), 0, 0, 0, 0

    def get_response(job, index):
        nonlocal uncertain
        key = task_ids[job], index
        response = arm.get(key, Response(None, None, 'missing'))
        if job in divergent and response.chain_step:
            uncertain += 1
            if chain_mode == 'fresh' and fresh_fallback and key in fresh_fallback:
                response = fresh_fallback[key]
            elif chain_mode == 'drop':
                response = Response(response.tokens, None, response.finish, response.chain_step)
        return response

    def launch(job, index, kind, now):
        nonlocal serial, retries, skipped
        key = task_ids[job], index
        prediction = predictions[key]
        if now > start_end or now >= end_time:
            return False
        if kind == 'first':
            cap = output_cap(policy, prediction, shadow)
            if prediction['p'][cap] * 100000 / prediction['c'][cap] < policy.skip:
                skipped += 1
                divergent.add(job)
                return False
            response = get_response(job, index)
        else:
            cap = 16384 if kind == 'sg' else (policy.cap if isinstance(policy.cap, int) else 102400)
            response = (followups if kind == 'sg' else second or {}).get(key)
            if response is None or response.tokens is None:
                return False  # never impute a successful missing retry
        cap = min(cap, int(max(0., end_time - now) * .95 * 30.))
        if cap < (2048 if kind == 'sg' else min_useful_tokens):
            return False
        natural = (response.tokens if response.tokens is not None else missing_cost) * token_scale
        cost = min(cap, natural)
        grid = response.grid if natural <= cap else None
        is_cap = natural > cap or response.finish == 'length'
        # A parsed prefix at native length can still be banked if saved by the client.
        eligible = natural <= cap and response.finish == 'stop' and grid is not None
        if kind == 'first' and chain_mode != 'frozen' and job in divergent and response.chain_step:
            eligible = False  # original SG replay is not paired with a changed fresh history
        serial += 1
        active[serial] = (now, cost)
        heapq.heappush(queue, (now + cost / speed, serial, job, index, kind, cost, grid, eligible, is_cap,
                              natural > cap))
        if kind == 'first':
            started.add((job, index))
        else:
            retries += 1
        return True

    def advance(job, index, now):
        # Skips do not strand later test inputs or prevent advancing the task queue.
        while index < len(challenges[task_ids[job]]['test']):
            if launch(job, index, 'first', now):
                return True
            index += 1
        return False

    def retry_candidates(now):
        nonlocal retry_queue
        if retry_queue or policy.retry in ('none', 'inline_sg'):
            return
        values = []
        for (job, index), (eligible, grid, tokens) in first.items():
            key = task_ids[job], index
            if policy.retry == 'deferred_sg' and not eligible:
                continue
            if policy.retry == 'full_unparsed' and grid is not None:
                continue
            # 'unsure' is observable: no parsed answer, or a long first request.
            if policy.retry == 'full_unsure' and grid is not None and tokens < 65536:
                continue
            prediction = predictions[key]
            values.append((prediction['cost'], task_ids[job], job, index))
        retry_queue = sorted(values)

    def next_job(now):
        nonlocal cursor, retry_cursor
        while cursor < len(ordered):
            job = ordered[cursor]
            cursor += 1
            if advance(job, 0, now):
                return True
        # Defer until first-pass completion so all observable retry candidates exist.
        if any(event[4] == 'first' for event in queue):
            return False
        retry_candidates(now)
        while retry_cursor < len(retry_queue):
            _, _, job, index = retry_queue[retry_cursor]
            retry_cursor += 1
            kind = 'sg' if policy.retry == 'deferred_sg' else 'full'
            if launch(job, index, kind, now):
                return True
        return False

    for _ in range(min(streams, len(task_ids))):
        next_job(0.)
    while queue:
        end, ident, job, index, kind, cost, grid, eligible, is_cap, changed = heapq.heappop(queue)
        if end > end_time:
            # Restore the event so unfinished work consumes capacity in the final ledger.
            heapq.heappush(queue, (end, ident, job, index, kind, cost, grid, eligible, is_cap, changed))
            break
        active.pop(ident)
        used += cost
        capped += is_cap
        key = job, index
        if grid is not None and grid not in bank.get(key, []):
            bank.setdefault(key, []).append(grid)
        if kind == 'first':
            returned.add(key)
            first[key] = eligible, grid, cost
            if changed:
                divergent.add(job)
            if eligible and policy.retry == 'inline_sg' and followups and launch(job, index, 'sg', end):
                continue
            if advance(job, index + 1, end):
                continue
        elif kind == 'sg' and policy.retry == 'inline_sg' and advance(job, index + 1, end):
            continue
        next_job(end)
        # A first-pass barrier can leave idle lanes. Refill every free lane on release.
        if cursor == len(ordered) and not any(event[4] == 'first' for event in queue):
            while len(active) < streams and next_job(end):
                pass
    used += sum(min(cost, max(0., end_time - when) * speed) for when, cost in active.values())
    result = {'bank': bank, 'tokens': used, 'outputs_started': len(started), 'outputs_reached': len(returned),
              'outputs_answered': len(bank), 'cap_hits': capped, 'retries': retries, 'skipped': skipped,
              'chain_uncertain_outputs': uncertain, 'task_count': len(task_ids),
              'output_count': sum(len(challenges[task]['test']) for task in task_ids)}
    return result


def score(task_ids, challenges, solutions, result):
    """Only this post-schedule function reads evaluation solutions."""
    macro, output, complete = 0., 0, 0
    for job, task in enumerate(task_ids):
        count = len(challenges[task]['test'])
        solved = sum((solutions[task][j] if isinstance(solutions[task][j], tuple)
                      else frozen_grid(solutions[task][j])) in result['bank'].get((job, j), [])[:2]
                     for j in range(count))
        macro += solved / count
        output += solved
        complete += solved == count
    return {**{key: value for key, value in result.items() if key != 'bank'},
            'task_equivalent_solves': macro, 'solved_outputs': output, 'fully_solved_tasks': complete}
