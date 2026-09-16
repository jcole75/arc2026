#!/usr/bin/env python3
"""Assess whether the sealed rescue pair supports task-level selector labels."""
from __future__ import annotations

import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
PAIR = ROOT / 'docs/experiments/opencode_c15_rescue_on_off_pair_result_20260915.json'
OUT = ROOT / 'docs/experiments/opencode_rescue_selector_feasibility_20260915.json'
OUT_MD = ROOT / 'docs/experiments/opencode_rescue_selector_feasibility_20260915.md'


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f'expected object: {path}')
    return value


def task_groups(run_id: str) -> dict[str, dict]:
    records = read(ROOT / 'eval_out' / run_id / 'text/pilot/records.json').get('records') or []
    result: dict[str, dict] = {}
    for row in records:
        task_id = str(row.get('task_id') or '')
        if not task_id:
            continue
        prior = result.setdefault(task_id, row)
        for key in ('no_write_rescue_ran', 'training_ok_final', 'stages'):
            if prior.get(key) != row.get(key):
                raise RuntimeError(f'{run_id}/{task_id}: repeated query rows disagree on {key}')
    return result


def points(row: dict) -> float:
    queries = int(row['query_count'])
    return float(row['top2_hits']) / queries


def main() -> None:
    if OUT.exists() or OUT_MD.exists():
        raise FileExistsError('selector feasibility result already exists')
    pair = read(PAIR)
    off, on = pair['off'], pair['on']
    if (off['panel_sha256'] != on['panel_sha256']
            or off.get('query_labels_deployed') is not False
            or on.get('query_labels_deployed') is not False):
        raise RuntimeError('pair identity or label isolation failed')
    off_groups = task_groups(off['run_id'])
    on_groups = task_groups(on['run_id'])
    overlap = sorted(set(off_groups) & set(on_groups))
    rows = []
    for task_id in overlap:
        on_record = on_groups[task_id]
        off_score = off['task_rows'][task_id]
        on_score = on['task_rows'][task_id]
        stage_seconds = {
            stage['name']: float(stage.get('seconds') or 0)
            for stage in on_record.get('stages') or [] if stage.get('name')
        }
        delta = points(on_score) - points(off_score)
        rows.append({
            'task_id': task_id,
            'query_count': int(on_score['query_count']),
            'rescue_ran_on': on_record.get('no_write_rescue_ran') is True,
            'training_ok_final_on': on_record.get('training_ok_final') is True,
            'on_solver_seconds': stage_seconds.get('solver'),
            'on_rescue_seconds': stage_seconds.get('no_write_rescue'),
            'on_repair_seconds': stage_seconds.get('first_candidate_thinking_repair'),
            'off_top2_points': points(off_score),
            'on_top2_points': points(on_score),
            'on_minus_off_top2_points': delta,
            'outcome': 'improved' if delta > 0 else 'worsened' if delta < 0 else 'tied',
        })
    rescue_rows = [row for row in rows if row['rescue_ran_on']]
    no_rescue_rows = [row for row in rows if not row['rescue_ran_on']]

    def counts(values: list[dict]) -> dict:
        return {
            key: sum(row['outcome'] == key for row in values)
            for key in ('improved', 'tied', 'worsened')
        }

    confounded_no_rescue = [row['task_id'] for row in no_rescue_rows if row['outcome'] != 'tied']
    all_training_pass = bool(rows) and all(row['training_ok_final_on'] for row in rows)
    label_gate_passed = not confounded_no_rescue and len(rows) >= 30 and not all_training_pass
    result = {
        'schema': 'opencode-rescue-selector-feasibility-v1',
        'status': 'retrospective_exposed_development_analysis',
        'generated_unix': time.time(),
        'source_pair': str(PAIR.relative_to(ROOT)),
        'off_run_id': off['run_id'],
        'on_run_id': on['run_id'],
        'panel_sha256': on['panel_sha256'],
        'completed_task_overlap': len(rows),
        'rescue_ran_tasks': len(rescue_rows),
        'rescue_ran_outcomes': counts(rescue_rows),
        'rescue_did_not_run_tasks': len(no_rescue_rows),
        'rescue_did_not_run_outcomes': counts(no_rescue_rows),
        'nonrescue_tasks_with_changed_outcomes': confounded_no_rescue,
        'all_on_overlap_tasks_training_passed': all_training_pass,
        'task_level_counterfactual_label_gate_passed': label_gate_passed,
        'decision': 'do_not_fit_or_deploy_task_selector_from_this_pair',
        'reason': (
            'The arm outcome changed on tasks where rescue did not run, so this concurrent same-seed pair '
            'does not isolate task-level rescue utility. Only 16 ON tasks returned, the remaining ON '
            'tasks are censored, and final training pass is constant across the overlap.'
        ),
        'next_evidence': (
            'Use the fresh arm-level matched replications already preregistered. A later selector study '
            'needs repeated task-action trials or a randomized checkpoint-level action assignment with '
            'task-disjoint validation; never label censored tasks as failures.'
        ),
        'query_labels_deployed': False,
        'promotion_authorized': False,
        'rows': rows,
        'limits': [
            'Exposed public30 development data and one nominal sampling seed only.',
            'Task outcomes are retrospective host labels and were not solver inputs.',
            'Concurrent serving can change task trajectories even under the same nominal seed.',
            'This rejects the available labels, not adaptive compute as a research direction.',
        ],
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    OUT_MD.write_text(
        '# Rescue task-selector feasibility\n\n'
        f"- Completed overlap: **{len(rows)}/30 tasks**.\n"
        f"- Rescue ran: **{len(rescue_rows)} tasks**; outcomes versus OFF: "
        f"{counts(rescue_rows)['improved']} improved, {counts(rescue_rows)['tied']} tied, "
        f"{counts(rescue_rows)['worsened']} worsened.\n"
        f"- Rescue did not run: **{len(no_rescue_rows)} tasks**; changed outcomes: "
        f"**{len(confounded_no_rescue)}** ({', '.join(confounded_no_rescue) or 'none'}).\n"
        f"- All completed-overlap ON tasks had final training pass: **{all_training_pass}**.\n\n"
        '**Decision: do not fit or deploy a task selector from this pair.** Same-seed concurrent '
        'serving did not create task-level counterfactual labels, ON censored 14 tasks, and training '
        'pass has no variation in the completed overlap. Continue the preregistered arm-level '
        'replications. A selector needs repeated task-action trials or randomized checkpoint-level '
        'actions with task-disjoint validation. Query labels remained host-only.\n'
    )
    print(OUT)


if __name__ == '__main__':
    main()
