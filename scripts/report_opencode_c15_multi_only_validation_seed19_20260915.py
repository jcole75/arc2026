#!/usr/bin/env python3
"""Seal the same-seed all-multi versus ordinary mixed-panel validation pair."""
from __future__ import annotations
import hashlib, json, os, time
from pathlib import Path

from opencode_matched_time_observations import summarize_curve
from report_opencode_rescue_pair_20260915 import summarize

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
TREATMENT = 'opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260919_20260915_v1'
CONTROL = 'opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260919_20260915_v1'
PREREG = ROOT / 'docs/experiments/opencode_c15_multi_only_validation_seed19_preregistration_20260915.json'
OUT = ROOT / 'docs/experiments/opencode_c15_multi_only_validation_seed19_result_20260915.json'
OUT_MD = ROOT / 'docs/experiments/opencode_c15_multi_only_validation_seed19_result_20260915.md'

def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict): raise RuntimeError(f'expected object: {path}')
    return value

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp'); tmp.write_text(text); os.replace(tmp, path)

def plan(run_id: str) -> tuple[Path, dict]:
    path = RUNS / f'{run_id}_prepared/bundle/PLAN.json'
    return path, read(path)

def coverage(run: dict) -> dict:
    rows = run['task_rows'].values()
    returned_outputs = sum(int(row['query_count']) for row in rows if row['complete'])
    return {'complete_tasks': run['complete_tasks'], 'censored_tasks': run['censored_tasks'],
            'returned_outputs': returned_outputs,
            'censored_outputs': run['query_count'] - returned_outputs,
            'top1_correct_outputs': run['top1_correct_outputs'],
            'top2_correct_outputs': run['top2_correct_outputs'],
            'top2_fully_solved_tasks': run['top2_fully_solved_tasks'],
            'top2_correct_among_returned_outputs': (
                run['top2_correct_outputs'] / returned_outputs if returned_outputs else None)}

def main() -> None:
    if OUT.exists() or OUT_MD.exists(): raise FileExistsError('validation result already exists')
    prereg = read(PREREG)
    if prereg.get('treatment_run_id') != TREATMENT or prereg.get('control_run_id') != CONTROL:
        raise RuntimeError('preregistered identities changed')
    if prereg.get('status') != 'frozen_before_either_seed19_arm_started':
        raise RuntimeError('invalid preregistration status')
    for row in prereg.get('evidence', {}).values():
        path = ROOT / row['path']
        if sha(path) != row['sha256']: raise RuntimeError(f'evidence changed: {path}')

    treatment_plan_path, tp = plan(TREATMENT)
    control_plan_path, cp = plan(CONTROL)
    invariants = ('seed','concurrency','task_count','external_budget_seconds','root_context_size',
                  'root_output_limit','model','model_id','compaction_policy',
                  'repeated_observation_guard','repeated_observation_guard_policy',
                  'no_write_rescue_timeout','no_write_rescue_variant','no_write_rescue_max_steps',
                  'no_write_rescue_disable_thinking','solver_tool_first','max_unmodified_solver_steps',
                  'query_labels_deployed','query_outputs_on_remote')
    mismatches = {k:[tp.get(k),cp.get(k)] for k in invariants if tp.get(k) != cp.get(k)}
    if mismatches: raise RuntimeError(f'pair invariants changed: {mismatches}')
    if tp.get('seed') != 20260919 or tp.get('query_count') != 63 or cp.get('query_count') != 43:
        raise RuntimeError('unexpected seed or denominators')
    treatment = summarize(TREATMENT, expected_query_count=63)
    control = summarize(CONTROL, expected_query_count=43)
    delta = treatment['top2_correct_outputs'] - control['top2_correct_outputs']
    rate_delta = (treatment['top2_correct_outputs_per_charged_hour']
                  - control['top2_correct_outputs_per_charged_hour'])
    rate_ratio = (treatment['top2_correct_outputs_per_charged_hour']
                  / control['top2_correct_outputs_per_charged_hour']
                  if control['top2_correct_outputs_per_charged_hour'] > 0 else None)
    union_tasks = sorted(set(treatment['task_rows']) | set(control['task_rows']))
    task_contributions = []
    for task_id in union_tasks:
        treatment_hits = int(treatment['task_rows'].get(task_id, {}).get('top2_hits') or 0)
        control_hits = int(control['task_rows'].get(task_id, {}).get('top2_hits') or 0)
        task_contributions.append({
            'task_id': task_id,
            'treatment_top2_correct_outputs': treatment_hits,
            'control_top2_correct_outputs': control_hits,
            'net_delta_contribution': treatment_hits - control_hits,
            'present_in_treatment': task_id in treatment['task_rows'],
            'present_in_control': task_id in control['task_rows'],
        })
    task_contributions.sort(
        key=lambda row: (row['net_delta_contribution'], row['task_id']), reverse=True
    )
    largest = task_contributions[0]
    delta_without_largest = delta - largest['net_delta_contribution']
    common = sorted(set(treatment['task_rows']) & set(control['task_rows']))
    overlap = {
        'task_count': len(common),
        'query_count': sum(int(treatment['task_rows'][tid]['query_count']) for tid in common),
        'treatment_top2_correct_outputs': sum(int(treatment['task_rows'][tid].get('top2_hits') or 0) for tid in common),
        'control_top2_correct_outputs': sum(int(control['task_rows'][tid].get('top2_hits') or 0) for tid in common),
        'treatment_complete_tasks': sum(bool(treatment['task_rows'][tid]['complete']) for tid in common),
        'control_complete_tasks': sum(bool(control['task_rows'][tid]['complete']) for tid in common),
    }
    if rate_ratio is not None and delta >= 2 and rate_ratio >= 1.10 and delta_without_largest > 0:
        decision = ('goal_scale_single_pair_requires_another_paired_seed' if rate_ratio >= 1.25
                    else 'promising_requires_another_paired_seed')
    elif rate_delta <= 0 or delta <= 0:
        decision = 'reject_multi_test_priority_on_this_same_seed_pair'
    else:
        decision = 'inconclusive_same_seed_pair_do_not_promote'
    result = {
        'schema':'opencode-c15-multi-only-validation-seed19-result-v1',
        'status':'terminal_host_scored_same_seed_exposed_development_pair',
        'generated_unix':time.time(),
        'comparison':'all-multi-test admission treatment minus ordinary mixed-panel control',
        'treatment':treatment,'control':control,
        'delta':{'top1_correct_outputs':treatment['top1_correct_outputs']-control['top1_correct_outputs'],
                 'top2_correct_outputs':delta,'complete_tasks':treatment['complete_tasks']-control['complete_tasks'],
                 'charged_seconds':treatment['charged_seconds']-control['charged_seconds'],
                 'top2_correct_outputs_per_charged_hour':rate_delta,
                 'captured_total_tokens':(treatment['total_tokens']-control['total_tokens']
                    if type(treatment.get('total_tokens')) is int and type(control.get('total_tokens')) is int else None)},
        'top2_output_rate_ratio':rate_ratio,
        'coverage':{'treatment':coverage(treatment),'control':coverage(control)},
        'common_task_diagnostic':overlap,
        'task_delta_contributions':task_contributions,
        'largest_net_delta_contributor':largest,
        'top2_output_delta_without_largest_net_contributor':delta_without_largest,
        'score_time_curves':{'treatment':summarize_curve(ROOT,TREATMENT),
                             'control':summarize_curve(ROOT,CONTROL)},
        'decision':decision,'promotion_authorized':False,'query_labels_deployed':False,
        'historically_exposed':True,'independent_confirmation':False,'target_runtime_validated':False,
        'evidence':{'preregistration_sha256':sha(PREREG),
                    'treatment_plan_path':str(treatment_plan_path),'treatment_plan_sha256':sha(treatment_plan_path),
                    'control_plan_path':str(control_plan_path),'control_plan_sha256':sha(control_plan_path),
                    'matched_invariants':list(invariants)},
        'limits':['Panels differ by the admission policy under test, so common-task results are only a transfer diagnostic.',
                  'One exposed paired seed does not establish expected performance.',
                  'Unreturned outputs remain zero in each full panel denominator.']}
    ratio_text = 'undefined' if rate_ratio is None else f'{rate_ratio:.3f}x'
    md = f'''# Multi-test admission validation, seed 20260919\n\n- All-multi: **{treatment['top2_correct_outputs']}/63**, **{treatment['top2_correct_outputs_per_charged_hour']:.2f} correct outputs/hour**, {treatment['complete_tasks']}/30 tasks returned.\n- Mixed control: **{control['top2_correct_outputs']}/43**, **{control['top2_correct_outputs_per_charged_hour']:.2f} correct outputs/hour**, {control['complete_tasks']}/30 tasks returned.\n- Difference: **{delta:+d} outputs**, **{rate_delta:+.2f} outputs/hour**; ratio **{ratio_text}**.\n- Without largest net-delta contributor `{largest['task_id']}` ({largest['net_delta_contribution']:+d} net outputs): **{delta_without_largest:+d} outputs**.\n- Decision: **{decision}**.\n'''
    atomic(OUT,json.dumps(result,indent=2,sort_keys=True)+'\n'); atomic(OUT_MD,md); print(OUT)

if __name__ == '__main__': main()
