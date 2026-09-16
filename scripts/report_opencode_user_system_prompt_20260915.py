#!/usr/bin/env python3
"""Compare the user system-prompt treatment with its exact seed-18 control."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

from report_opencode_rescue_pair_20260915 import summarize


ROOT = Path(__file__).resolve().parents[1]
CONTROL = 'opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260918_pair_20260915_v1'
TREATMENT = 'opencode_rlm27_ctx65k_n30_c15_user_system_prompt_seed20260918_20260915_v1'
OUT = ROOT / 'docs/experiments/opencode_user_system_prompt_result_20260915.json'
OUT_MD = ROOT / 'docs/experiments/opencode_user_system_prompt_result_20260915.md'
PREPARED = Path('/media/jcole75/8T/arc2026-runs')


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f'expected object: {path}')
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(run_id: str) -> tuple[Path, dict]:
    path = PREPARED / f'{run_id}_prepared/bundle/PLAN.json'
    return path, read(path)


def wire_prompt(run_id: str) -> dict:
    path = ROOT / 'eval_out' / run_id / 'SYSTEM_PROMPT.json'
    value = read(path)
    text = value.get('text')
    return {
        'path': str(path.relative_to(ROOT)),
        'sha256': value.get('sha256') or (hashlib.sha256(text.encode()).hexdigest()
                                         if isinstance(text, str) else None),
        'characters': len(text) if isinstance(text, str) else None,
        'source': value.get('source'),
    }


def curve(run_id: str) -> dict:
    path = ROOT / 'eval_out' / run_id / 'score_curve.jsonl'
    rows = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append({key: row.get(key) for key in (
                'elapsed_seconds_approx', 'complete_tasks', 'top1_hits', 'top2_hits',
                'official_top1_points', 'official_top2_points', 'checkpoint_unix')})
    changes, previous = [], None
    for row in rows:
        state = (row['complete_tasks'], row['top1_hits'], row['top2_hits'])
        if state != previous:
            changes.append(row)
            previous = state
    first_hit = next((row for row in changes if (row.get('top2_hits') or 0) > 0), None)
    return {'path': str(path.relative_to(ROOT)), 'observations': len(rows),
            'state_changes': changes, 'first_top2_hit': first_hit}


def atomic_write(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text)
    os.replace(temporary, path)


def main() -> None:
    control_path, control_plan = plan(CONTROL)
    treatment_path, treatment_plan = plan(TREATMENT)
    invariant_keys = (
        'challenge_sha256', 'task_order_manifest_sha256', 'seed', 'concurrency',
        'task_count', 'query_count', 'external_budget_seconds', 'root_context_limit',
        'job_order', 'query_labels_deployed', 'no_write_rescue', 'thinking_repair',
    )
    mismatches = {key: [control_plan.get(key), treatment_plan.get(key)]
                  for key in invariant_keys
                  if control_plan.get(key) != treatment_plan.get(key)}
    if mismatches:
        raise RuntimeError(f'comparison invariants changed: {mismatches}')
    control = summarize(CONTROL, expected_query_count=49)
    treatment = summarize(TREATMENT, expected_query_count=49)
    if control['panel_sha256'] != treatment['panel_sha256']:
        raise RuntimeError('panel mismatch')
    contributions = {}
    for task_id in sorted(control['task_rows']):
        left, right = treatment['task_rows'][task_id], control['task_rows'][task_id]
        count = int(left['query_count'])
        if count != int(right['query_count']):
            raise RuntimeError(f'query count mismatch: {task_id}')
        contributions[task_id] = {
            'query_count': count,
            'treatment_minus_control_top2_outputs': int(left.get('top2_hits') or 0) - int(right.get('top2_hits') or 0),
            'treatment_minus_control_official_points': (
                int(left.get('top2_hits') or 0) - int(right.get('top2_hits') or 0)
            ) / count,
        }
    largest = max(contributions, key=lambda key: abs(
        contributions[key]['treatment_minus_control_official_points']))
    delta_points = treatment['official_top2_points'] - control['official_top2_points']
    delta_outputs = treatment['top2_correct_outputs'] - control['top2_correct_outputs']
    treatment_rate = treatment['top2_correct_outputs_per_charged_hour']
    control_rate = control['top2_correct_outputs_per_charged_hour']
    result = {
        'schema': 'opencode-user-system-prompt-matched-result-v1',
        'status': 'terminal_host_scored_single_seed_development_result',
        'generated_unix': time.time(),
        'comparison': 'user-supplied system prompt minus seed-18 rescue-ON control',
        'control': control,
        'treatment': treatment,
        'delta': {
            'top1_correct_outputs': treatment['top1_correct_outputs'] - control['top1_correct_outputs'],
            'top2_correct_outputs': delta_outputs,
            'official_top1_points': treatment['official_top1_points'] - control['official_top1_points'],
            'official_top2_points': delta_points,
            'complete_tasks': treatment['complete_tasks'] - control['complete_tasks'],
            'charged_seconds': treatment['charged_seconds'] - control['charged_seconds'],
            'top2_outputs_per_charged_hour': treatment_rate - control_rate,
            'total_captured_tokens': (
                treatment['total_tokens'] - control['total_tokens']
                if type(treatment.get('total_tokens')) is int and type(control.get('total_tokens')) is int
                else None),
        },
        'score_curves': {'control': curve(CONTROL), 'treatment': curve(TREATMENT)},
        'task_contributions': contributions,
        'largest_contributor': {'task_id': largest, **contributions[largest]},
        'official_point_delta_without_largest_contributor': (
            delta_points - contributions[largest]['treatment_minus_control_official_points']),
        'wire_prompts': {'control': wire_prompt(CONTROL), 'treatment': wire_prompt(TREATMENT)},
        'plan_evidence': {
            'control_path': str(control_path), 'control_sha256': sha(control_path),
            'treatment_path': str(treatment_path), 'treatment_sha256': sha(treatment_path),
            'matched_invariants': list(invariant_keys),
        },
        'decision': ('promising_requires_cleaned_replication' if delta_outputs > 0 and treatment_rate > control_rate
                     else 'reject_current_user_prompt_treatment'),
        'decision_limit': ('Single historically exposed seed. A favorable observation is not a '
                           'replicated expected gain and cannot authorize promotion.'),
        'query_labels_deployed': False,
    }
    markdown = f"""# User system-prompt treatment result

- Treatment: **{treatment['top2_correct_outputs']}/49** top-2 outputs, **{treatment['official_top2_points']:.2f}/30** official-equivalent points, **{treatment['complete_tasks']}/30** returned tasks, **{treatment_rate:.2f} outputs/hour**.
- Exact seed-18 rescue-ON control: **{control['top2_correct_outputs']}/49**, **{control['official_top2_points']:.2f}/30**, **{control['complete_tasks']}/30**, **{control_rate:.2f} outputs/hour**.
- Delta: **{delta_outputs:+d} outputs**, **{delta_points:+.2f} points**, **{treatment_rate-control_rate:+.2f} outputs/hour**.
- Largest task contribution: `{largest}`; point delta without it: **{result['official_point_delta_without_largest_contributor']:+.2f}**.
- Decision: **{result['decision']}**. This is one exposed seed and does not establish an expected gain.
"""
    atomic_write(OUT, json.dumps(result, indent=2, sort_keys=True) + '\n')
    atomic_write(OUT_MD, markdown)


if __name__ == '__main__':
    main()
