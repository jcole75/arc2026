#!/usr/bin/env python3
"""Prepare the separately bounded R71/R72 -> cumulative-32 RL continuation.

R70, R71, and R72 remain frozen.  This entry point delegates the complete
R70->R71 acceptance audit to the frozen R72 evaluator, then admits the
hash-bound R72 completed pair and starts the shared pilot at R71's inherited
group 016.  The shared pilot retains the four-group, full-action-gradient,
optimizer-continuity, live-effect, native-canary, and subsequent-group gates.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time

import run_arc2_fresh_rl_eight_update_evaluation_20260924 as evaluation
import run_arc2_fresh_rl_pilot_20260924 as pilot
from rlvr_core import DATA, SETUP, digest, read_json, write_json
from rlvr_fresh_policy import DATA_SHA, verify_manifest

PARENT = SETUP.parent/'arc2_fresh_rl_r71_20260924'
PARENT_SHA = 'f185ab6b691ac041182af8bd40bdbd78fc17defff592fd3b5efc521c1b0f4acd'
PARENT_SERVICE = 'arc2-fresh-rl-r71-20260924.service'
R72 = SETUP.parent/'arc2_fresh_rl_eval_r72_20260924'
R72_BUNDLE = R72/'bundle'
R72_BUNDLE_SHA = '9f23ade828d071cb403cf3405c11a1117966189ce814a1be22aecf70189d1fcf'
R72_SERVICE = 'arc2-fresh-rl-eval-r72-20260924.service'
R72_REVIEW = R72/'POSTRUN_PAIR_REVIEW_20260924T214415Z.json'
R72_REVIEW_SHA = 'ff2266e5bf9eeb98266fc3c2d5927e37bbae433abc1012e0ba82a6006dbd7bdc'
R72_RESULT = R72/'work/compare/RESULT.json'
R72_PLAN = R72/'work/compare/PLAN.json'
R72_DISPATCH = R72/'work/compare/DISPATCH_RECEIPT.json'
R72_TERMINAL = R72/'work/compare/TERMINAL.json'
R72_RESULT_SHA = 'c842290d6471e76bbfbe700f333b70511acf263ea4d1b2e085d71b06f31cb30c'
R72_PLAN_SHA = 'c695b92175d28507dd7139aff5fb14031d03dc745ec3875e805e1c0432e8f4de'
R72_DISPATCH_SHA = '2108edd2b39a7e3382175ad7485c15267cb12910f8797e725f3bd02ea7b2a5bb'
R72_TERMINAL_SHA = '7067512454f9d6750cc0eb31e26f366c7540e884a20b1fbe36ffc5e348b43381'
ADAPTER8_SHA = '16fcb66d42d8987e698181438b547f12b19484e40630bf892e09a396d341d17b'
OPTIMIZER8_SHA = 'ad74840f89add6f7d72b05c6c7a98ad405db41db0676142506a611ff846ab1ad'
GROUP16_SHA = '67f6ac7656a21a4182f8fd25de8aa67ed06c6d651a15e8e560d870daf31f72f3'
SEGMENT_RUNTIME_CAP_SECONDS = 345600

EVALUATION_CADENCE = {
    'next_full_comparison_after_cumulative_updates': 32,
    'minimum_per_item_opportunity_required': True,
    'minimum_per_item_opportunity_description':
        'The next assessment must report per-item time/token opportunities and early-solve curves; '
        'the starved c15 one-hour endpoint is insufficient as a capability verdict.',
    'no_new_evaluation_every_two_updates': True,
}

# This is deliberately a new contract.  The R72 review's historical
# next_optimizer_update_permitted=false is retained as evidence and is
# explicitly superseded for this separate, user-authorized segment.
EXTENDED_CONTRACT = {
    'name': 'fresh_rl_extended_continuation_v1',
    'initial_cumulative_updates': 8,
    'target_cumulative_updates': 32,
    'overall_authorized_ceiling': 64,
    'max_groups_per_update': 4,
    'seconds_per_group': 600,
    'gradient_window': 65536,
    'kernel_profile': 'torch_segmented',
    'update_watchdog_seconds': 7200,
    'no_intermediate_matched_holdout': True,
    'next_full_comparison_after_cumulative_updates': 32,
    'segment_runtime_cap_seconds': SEGMENT_RUNTIME_CAP_SECONDS,
    'user_authorization_date': '2026-09-24',
    'user_authorization_text': 'User explicitly authorized substantially longer legitimate RL training after review of R72.',
    'evaluation_cadence': EVALUATION_CADENCE,
    'supersedes_historical_r72_optimizer_stop': True,
}


def _require_hash(path: Path, expected: str, label: str):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f'{label} hash changed: {actual}')
    return path


def validate_evaluation_review(review, result, plan, dispatch, terminal):
    """Validate R72 as a completed historical comparison before new training."""
    required = {
        'status': 'PASS_COMPLETE_MATCHED_PAIR',
        'accepted_candidate_updates': 8,
        'adapter_sha256': ADAPTER8_SHA,
        'optimizer_sha256': OPTIMIZER8_SHA,
        'generation_requests_issued_by_review': 0,
        'optimizer_operations_by_review': 0,
        'next_optimizer_update_permitted': False,
        'zero_additional_optimizer_files': True,
        'selected_policy': 'base',
    }
    if any(review.get(key) != value for key, value in required.items()):
        raise ValueError('R72 completed-pair review is missing or was altered')
    if (result.get('status') != 'complete' or result.get('plan') != plan
            or result.get('arms', {}).get('base', {}).get('score', {}).get('correct_top1') != 12
            or result.get('arms', {}).get('trained', {}).get('score', {}).get('correct_top1') != 8):
        raise ValueError('R72 result is not the completed matched pair admitted for continuation')
    candidate = dispatch.get('candidate_identity', {})
    if (candidate.get('adapter_sha256') != ADAPTER8_SHA or candidate.get('optimizer_sha256') != OPTIMIZER8_SHA
            or terminal.get('finished_unix', 0) <= 0 or plan.get('accepted_update_count') != 8):
        raise ValueError('R72 dispatch, plan, or cleanup receipt is not bound to adapter8')
    if review.get('service', {}).get('ActiveState') != 'inactive' or review.get('service', {}).get('ExecMainStatus') != '0':
        raise ValueError('R72 service cleanup was not completed')


def parent_ready(state, service):
    return evaluation.parent_ready(state, service)


def r72_service_state():
    value = subprocess.check_output([
        'systemctl', '--user', 'show', R72_SERVICE,
        '-p', 'ActiveState', '-p', 'ExecMainStatus', '-p', 'MainPID',
    ], text=True, timeout=10)
    return dict(line.split('=', 1) for line in value.splitlines())


def wait_parent(work, maximum=32400):
    began = time.monotonic()
    while True:
        state = read_json(PARENT/'work/acceptance/STATUS.json')
        service = evaluation.service_state()
        ready = parent_ready(state, service)
        write_json(work/'QUEUE_STATUS.json', {
            'phase': 'parent_complete' if ready else 'waiting_for_r71',
            'parent_status': state, 'service': service, 'observed_unix': time.time(),
            'gpu_job_started': False, 'required_accepted_updates': 8,
            'target_cumulative_updates': 32, 'overall_authorized_ceiling': 64,
            'evaluation_cadence': EVALUATION_CADENCE,
        })
        if ready:
            return
        if time.monotonic() - began > maximum:
            raise TimeoutError('bounded R71 wait expired')
        time.sleep(10)


def admit_parent(tasks):
    """Use R72's complete ancestry admission, then bind the new contract."""
    verify_manifest(PARENT/'bundle', PARENT_SHA)
    identity, policy, template = evaluation.admit_parent(tasks)
    evaluation.candidate_unchanged(identity)
    _require_hash(R72_REVIEW, R72_REVIEW_SHA, 'R72 review')
    verify_manifest(R72_BUNDLE, R72_BUNDLE_SHA)
    _require_hash(R72_RESULT, R72_RESULT_SHA, 'R72 result')
    _require_hash(R72_PLAN, R72_PLAN_SHA, 'R72 plan')
    _require_hash(R72_DISPATCH, R72_DISPATCH_SHA, 'R72 dispatch')
    _require_hash(R72_TERMINAL, R72_TERMINAL_SHA, 'R72 terminal')
    review = read_json(R72_REVIEW)
    result = read_json(R72_RESULT)
    plan = read_json(R72_PLAN)
    dispatch = read_json(R72_DISPATCH)
    terminal = read_json(R72_TERMINAL)
    validate_evaluation_review(review, result, plan, dispatch, terminal)
    service = r72_service_state()
    if (service.get('ActiveState') != 'inactive' or service.get('ExecMainStatus') != '0'
            or service.get('MainPID', '0') not in ('', '0')):
        raise ValueError('R72 service is not inactive with exit 0 and MainPID 0')
    if (plan.get('candidate_identity') != dispatch.get('candidate_identity')
            or plan.get('candidate_identity') != identity):
        raise ValueError('R72 plan candidate identity does not match the fully admitted identity')
    root = PARENT/'work/acceptance'
    curriculum = read_json(root/'CURRICULUM.json')
    r71_plan = read_json(root/'PLAN.json')
    r71_result = read_json(root/'RESULT.json')
    pending = root/'group_016/GROUP.json'
    adapter = Path(identity['adapter'])
    optimizer = Path(identity['optimizer'])
    if (identity.get('completed_updates') != 8 or identity.get('adapter_sha256') != ADAPTER8_SHA
            or identity.get('optimizer_sha256') != OPTIMIZER8_SHA
            or identity.get('next_policy_group_sha256') != GROUP16_SHA
            or digest(pending) != GROUP16_SHA or curriculum['task_order'][16] != read_json(pending)['identity']['task_id']
            or r71_result.get('adapter_sha256') != ADAPTER8_SHA
            or r71_result.get('optimizer_sha256') != OPTIMIZER8_SHA):
        raise ValueError('R71 final adapter, optimizer, curriculum, or inherited group changed')
    if r71_plan.get('evaluation_cadence', {}).get('next_full_comparison_after_cumulative_updates') != 8:
        raise ValueError('R71 historical cadence evidence changed')
    assessed = {
        'status': 'ASSESSED', 'source': str(R72_REVIEW), 'review_sha256': R72_REVIEW_SHA,
        'result_sha256': R72_RESULT_SHA, 'selected_policy': 'base',
        'historical_next_optimizer_update_permitted': False,
        'superseded_by_extended_contract': True,
    }
    return {'adapter': adapter, 'optimizer': optimizer, 'pending': pending, 'index': 16,
        'policy': policy, 'template': template, 'curriculum': curriculum, 'seed': curriculum['seed'],
        'parent_result_sha256': identity['parent_result_sha256'], 'parent_review_sha256': R72_REVIEW_SHA,
        'evaluation_cadence': EVALUATION_CADENCE,
        'assessed_evaluation': assessed, 'extended_contract': EXTENDED_CONTRACT}


def main():
    # The shared pilot is intentionally used only for the new 8 -> 32 entry;
    # all older entries and their frozen bundles remain untouched.
    pilot.main(parent_admitter=admit_parent, initial_updates=8, target_updates=32,
               parent_path=PARENT, parent_sha=PARENT_SHA, parent_waiter=wait_parent,
               extended_contract=EXTENDED_CONTRACT)


if __name__ == '__main__':
    main()
