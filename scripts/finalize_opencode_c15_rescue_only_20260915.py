#!/usr/bin/env python3
"""Seal the rescue-only isolation and select the preregistered replication branch."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

try:
    from report_opencode_rescue_pair_20260915 import summarize
except ModuleNotFoundError:  # Imported as scripts.* during local rule checks.
    from scripts.report_opencode_rescue_pair_20260915 import summarize


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_only_seed20260910_20260915_v1'
REFERENCE_RESULT = ROOT / 'docs/experiments/opencode_c15_rescue_on_off_pair_result_20260915.json'
WIRE_AUDIT = ROOT / 'docs/experiments/opencode_c15_rescue_only_live_wire_audit_20260915.json'
PREREG = ROOT / 'docs/experiments/opencode_c15_rescue_replication_preregistration_20260915.json'
OUT = ROOT / 'docs/experiments/opencode_c15_rescue_only_result_20260915.json'
OUT_MD = ROOT / 'docs/experiments/opencode_c15_rescue_only_result_20260915.md'
REQUIRED_WIRE_CHECKS = (
    'argv_equal_after_normalizing_run_identity_and_removing_repair_disable',
    'model_equal',
    'roles_equal',
    'sampling_equal',
    'seed_equal',
    'system_prompt_equal',
    'tool_names_equal',
    'tools_equal',
    'reference_flag_absent',
    'rescue_only_flag_present',
)


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f'expected JSON object: {path}')
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique_task_records(rows: list[dict]) -> dict[str, dict]:
    grouped: dict[str, dict] = {}
    for row in rows:
        task_id = str(row.get('task_id') or '')
        if not task_id:
            continue
        prior = grouped.get(task_id)
        if prior is None:
            grouped[task_id] = row
            continue
        # Per-query rows for one task must agree on stage/control metadata.
        for key in ('first_candidate_thinking_repair_disabled',
                    'first_candidate_thinking_repair_eligible', 'stages'):
            if prior.get(key) != row.get(key):
                raise RuntimeError(f'{task_id}: inconsistent repeated task metadata for {key}')
    return grouped


def choose_branch(points: float, charged: float, reference_points: float,
                  reference_charged: float, mechanically_valid: bool) -> tuple[str, str]:
    if not mechanically_valid:
        return 'hold_for_review', 'mechanical isolation did not validate'
    if points > reference_points + 1e-12:
        return 'rescue_only_vs_on', 'repair removal improved the frozen full-panel point endpoint'
    if abs(points - reference_points) <= 1e-12 and charged < reference_charged - 1e-9:
        return 'rescue_only_vs_on', 'same score in less charged time; replicate the efficiency hypothesis'
    if points < reference_points - 1e-12:
        return 'on_vs_off', 'repair removal lost full-panel points; retain full ON as the package candidate'
    return 'hold_for_review', 'score tied without a charged-time improvement under the preregistered rule'


def live_wire_valid(wire: dict) -> bool:
    comparison = wire.get('comparison') or {}
    return bool(
        wire.get('status') == 'live_wire_match_with_expected_run_identity_paths'
        and all(comparison.get(key) is True for key in REQUIRED_WIRE_CHECKS)
    )


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    run_root = ROOT / 'eval_out' / RUN_ID
    current = summarize(RUN_ID)
    reference = read(REFERENCE_RESULT)['on']
    records = read(run_root / 'text/pilot/records.json').get('records') or []
    groups = unique_task_records(records)
    repair_stage_tasks = sorted(
        task_id for task_id, row in groups.items()
        if any(stage.get('name') == 'first_candidate_thinking_repair'
               for stage in (row.get('stages') or []))
    )
    disabled_false_or_missing = sorted(
        task_id for task_id, row in groups.items()
        if row.get('first_candidate_thinking_repair_disabled') is not True
    )
    eligible = sorted(
        task_id for task_id, row in groups.items()
        if row.get('first_candidate_thinking_repair_eligible') is True
    )
    wire = read(WIRE_AUDIT)
    prereg = read(PREREG)
    mechanically_valid = bool(
        live_wire_valid(wire)
        and not repair_stage_tasks
        and not disabled_false_or_missing
        and current.get('query_labels_deployed') is False
        and prereg.get('same_seed_terminal_score_read_by_this_script') is False
    )
    branch, reason = choose_branch(
        float(current['official_top2_points']), float(current['charged_seconds']),
        float(reference['official_top2_points']), float(reference['charged_seconds']),
        mechanically_valid,
    )
    result = {
        'schema': 'opencode-c15-rescue-only-isolation-result-v1',
        'status': 'terminal_host_scored_development_result',
        'generated_unix': time.time(),
        'run': current,
        'reference_full_on': {
            key: reference[key] for key in (
                'run_id', 'charged_seconds', 'complete_tasks', 'censored_tasks',
                'top1_correct_outputs', 'top2_correct_outputs',
                'official_top1_points', 'official_top2_points',
                'top2_correct_outputs_per_charged_hour',
                'official_top2_points_per_charged_hour',
            )
        },
        'delta_rescue_only_minus_full_on': {
            'charged_seconds': current['charged_seconds'] - reference['charged_seconds'],
            'complete_tasks': current['complete_tasks'] - reference['complete_tasks'],
            'top2_correct_outputs': current['top2_correct_outputs'] - reference['top2_correct_outputs'],
            'official_top2_points': current['official_top2_points'] - reference['official_top2_points'],
            'top2_correct_outputs_per_charged_hour': (
                current['top2_correct_outputs_per_charged_hour']
                - reference['top2_correct_outputs_per_charged_hour']
            ),
            'official_top2_points_per_charged_hour': (
                current['official_top2_points_per_charged_hour']
                - reference['official_top2_points_per_charged_hour']
            ),
        },
        'mechanical_isolation': {
            'valid': mechanically_valid,
            'returned_task_groups': len(groups),
            'repair_disabled_true_groups': len(groups) - len(disabled_false_or_missing),
            'repair_eligible_groups': len(eligible),
            'repair_stage_groups': len(repair_stage_tasks),
            'repair_stage_task_ids': repair_stage_tasks,
            'disabled_false_or_missing_task_ids': disabled_false_or_missing,
            'live_wire_audit_path': str(WIRE_AUDIT.relative_to(ROOT)),
            'live_wire_audit_sha256': sha(WIRE_AUDIT),
            'required_live_wire_checks': list(REQUIRED_WIRE_CHECKS),
        },
        'replication_decision': {
            'branch': branch,
            'reason': reason,
            'preregistration_path': str(PREREG.relative_to(ROOT)),
            'preregistration_sha256': sha(PREREG),
            'dispatch_authorized_by_frozen_rule': branch in {'rescue_only_vs_on', 'on_vs_off'},
        },
        'query_labels_deployed': False,
        'promotion_authorized': False,
        'limits': [
            'Single matched sampling seed on an exposed public30 development panel.',
            'The result selects a previously prepared replication branch; it does not promote a policy.',
            'Fresh paired seeds and an unexposed confirmation panel remain required.',
        ],
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    delta = result['delta_rescue_only_minus_full_on']
    OUT_MD.write_text(
        '# Rescue-only versus full rescue package: terminal public30 isolation\n\n'
        f"- Rescue-only: **{current['top2_correct_outputs']}/43 top-2 outputs**, "
        f"{current['official_top2_points']:.2f}/30 official-equivalent points, "
        f"{current['complete_tasks']}/30 tasks complete in {current['charged_seconds']:.1f}s.\n"
        f"- Full ON reference: **{reference['top2_correct_outputs']}/43 top-2 outputs**, "
        f"{reference['official_top2_points']:.2f}/30 points, "
        f"{reference['complete_tasks']}/30 tasks complete in {reference['charged_seconds']:.1f}s.\n"
        f"- Rescue-only minus full ON: **{delta['top2_correct_outputs']:+d} outputs**, "
        f"{delta['official_top2_points']:+.2f} points, "
        f"{delta['complete_tasks']:+d} completed tasks.\n"
        f"- Mechanical isolation: **{'valid' if mechanically_valid else 'invalid'}**; "
        f"selected replication branch: **{branch}**.\n\n"
        'This is exposed single-seed development evidence. Query labels stayed in the host scorer; '
        'replication and unexposed confirmation remain outstanding.\n'
    )
    print(OUT)


if __name__ == '__main__':
    main()
