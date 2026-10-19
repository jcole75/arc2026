#!/usr/bin/env python3
"""Admit a new accepted14-to-32 segment after R74's invalid group33 stop.

R74's saved update14 and accepted ledger are immutable. Group32 and group33
already consumed the first two candidate slots for update15.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import run_arc2_fresh_rl_segment_r75_20260925 as segment
from rlvr_core import SETUP, digest, read_json, validate_data
from rlvr_fresh_policy import DATA_SHA, verify_manifest
from rlvr_harness_reward import has_learning_signal

PARENT = SETUP.parent / 'arc2_fresh_rl_r74_20260925_prepared'
ROOT = PARENT / 'work/acceptance'
PARENT_SHA = 'ecb2abbd060e5d8a8b179efc37b8d7613e9dc9881e85bf8b84dcdd10bd4bb56c'
STATUS_SHA = '76244e74b4ddea136f3d51360388f2471e127d47541e472e7324b58b98edc756'
PLAN_SHA = 'e64a8dfc0b66ba8aa124ee1deb6e3369cfe439a5a4d43298123d668050f832b4'
CURRICULUM_SHA = 'd8471ef9720e75e370f38cfbe2c3ad923692e574d5e2a942b98d9eea3b7e90a7'
TEMPLATE_SHA = 'e6172f1c11683b21e7440d31c410f693ef6d9fb36b01d532ef3711c1af18cc3d'
UPDATES_SHA = '95308913b2e9cb72f054a967b2bbead5ef707eb8aceea1d7d2936d0ac30af8f5'
DIAGNOSTICS_SHA = 'c4aea705601b630266dc48894aea9d19bdc0b426d2687b45e697fe4374711abf'
GROUP31_SHA = '823ef605da6554b4ae9c369813f21de517577fb0759869df8a7d677bc7e8dd88'
GROUP32_SHA = 'b50c66d8f79ffb735da9084258d840b63d43cdcbdba4b1f978eaa1cf1200de26'
GROUP33_SHA = 'aa8a67f8d54a12f601b1031f55b45ef3973f29ace7ac5a1165b7a5c0e8b6b650'
RESULT14_SHA = '2552dbebc0c0faf618115d1c9e2e1303488ca894eeb7a16c65ba00ef11d89b88'
ADAPTER14_SHA = '8d95b2fc2ec39bc958cfd539ba3780e1e6a26b30a58e1674d67986d903469aeb'
OPTIMIZER14_SHA = '41c2e1f874c1f4d01019e755fd6a759fb5305d0974d9102a2130f8c5f327ae32'
CANARY14_SHA = '60f708f63bbe32bf30a12190ea40b1f99efaf75fbcb6dbbfaef191079010c366'

CONTRACT = {
    'name': 'fresh_rl_post_invalid_group_segment_v1',
    'initial_cumulative_updates': 14,
    'target_cumulative_updates': 32,
    'overall_authorized_ceiling': 64,
    'inherited_group_index': 33,
    'consumed_update15_candidate_groups': [32, 33],
    'remaining_update15_candidate_groups': [34, 35],
    'max_groups_per_update': 4,
    'seconds_per_group': 600,
    'gradient_window': 65536,
    'kernel_profile': 'torch_segmented',
    'update_watchdog_seconds': 7200,
    'no_intermediate_matched_holdout': True,
    'next_full_comparison_after_cumulative_updates': 32,
    'segment_runtime_cap_seconds': 345600,
}


def service_state() -> dict[str, str]:
    output = subprocess.check_output([
        'systemctl', '--user', 'show', 'arc2-fresh-rl-r74-20260925.service',
        '-p', 'ActiveState', '-p', 'Result', '-p', 'ExecMainStatus', '-p', 'MainPID',
    ], text=True, timeout=10)
    return dict(line.split('=', 1) for line in output.splitlines())


def admit_parent(tasks: dict) -> dict:
    """CPU-only admission of accepted update14 and consumed groups32..33."""
    verify_manifest(PARENT / 'bundle', PARENT_SHA)
    for rel, expected in (
        ('STATUS.json', STATUS_SHA), ('PLAN.json', PLAN_SHA),
        ('CURRICULUM.json', CURRICULUM_SHA),
        ('PRESENTATION_REFERENCE.json', TEMPLATE_SHA),
        ('UPDATES.json', UPDATES_SHA), ('GROUP_DIAGNOSTICS.json', DIAGNOSTICS_SHA),
        ('group_031/GROUP.json', GROUP31_SHA),
        ('group_032/GROUP.json', GROUP32_SHA),
        ('group_033/GROUP.json', GROUP33_SHA),
        ('update_014/RESULT.json', RESULT14_SHA),
        ('update_014/policy_adapter/adapter_model.safetensors', ADAPTER14_SHA),
        ('update_014/optimizer.pt', OPTIMIZER14_SHA),
        ('updated_canary_014/ACCEPTANCE.json', CANARY14_SHA),
    ):
        if digest(ROOT / rel) != expected:
            raise ValueError(f'R74 parent artifact changed: {rel}')
    if service_state() != {'MainPID':'0', 'Result':'exit-code',
                           'ExecMainStatus':'1', 'ActiveState':'failed'}:
        raise ValueError('R74 service is not in its reviewed stopped state')
    status, plan = read_json(ROOT/'STATUS.json'), read_json(ROOT/'PLAN.json')
    if (status.get('phase') != 'failed' or status.get('completed_updates') != 14
            or 'group policy, curriculum, dataset, or sibling identity mismatch' not in status.get('error','')
            or plan.get('initial_updates') != 13 or plan.get('target_updates') != 32
            or plan.get('dataset_manifest_sha256') != DATA_SHA):
        raise ValueError('R74 stopped status or plan changed')
    if (ROOT/'update_015').exists() or (ROOT/'RESULT.json').exists():
        raise ValueError('R74 unexpectedly saved update15 or completed')
    ledger = read_json(ROOT/'UPDATES.json')
    if (len(ledger) != 1 or ledger[0].get('optimizer_updates') != 14
            or ledger[0].get('result_sha256') != RESULT14_SHA
            or ledger[0].get('adapter_sha256') != ADAPTER14_SHA
            or ledger[0].get('optimizer_sha256') != OPTIMIZER14_SHA
            or ledger[0].get('next_policy_group_sha256') != GROUP32_SHA
            or ledger[0].get('canary_acceptance_sha256') != CANARY14_SHA):
        raise ValueError('R74 update14 is not fully accepted in its original ledger')
    result = read_json(ROOT/'update_014/RESULT.json')
    if (result.get('status') != 'PASS' or result.get('optimizer_updates') != 14
            or result.get('full_gradient_coverage') is not True
            or result.get('adapter_sha256') != ADAPTER14_SHA
            or result.get('optimizer_sha256') != OPTIMIZER14_SHA):
        raise ValueError('R74 optimizer14 is not the accepted update')
    ancestor_optimizer = SETUP.parent/'arc2_fresh_rl_r73_20260924/work/acceptance/update_013/optimizer.pt'
    group31 = read_json(ROOT/'group_031/GROUP.json')
    segment.require_extended_update_files(ROOT/'update_014',ancestor_optimizer,group31,14)
    from run_arc2_fresh_rl_eight_update_evaluation_20260924 import require_export
    serving_receipts = list((ROOT/'updated_serving_014').glob('*.SERVING.json'))
    if len(serving_receipts) != 1 or digest(serving_receipts[0]) != ledger[0]['serving_receipt_sha256']:
        raise ValueError('R74 serving receipt changed')
    require_export(ROOT/'update_014/policy_adapter',serving_receipts[0])
    if read_json(serving_receipts[0])['adapter_effect'].get('activation_demonstrated') is not True:
        raise ValueError('R74 saved adapter lacked positive live serving effect')
    curriculum = read_json(ROOT/'CURRICULUM.json')
    if (len(curriculum['task_order']) != 1089
            or curriculum['task_order'][31:34] != ['3a301edc','7b5033c1','9c56f360']
            or 33 + 4*(32-14) >= len(curriculum['task_order'])):
        raise ValueError('R75 would replay or exhaust the one-pass curriculum')
    if len(tasks) != 1090:
        raise ValueError('eligible actor task set changed')
    policy = plan['selection']
    group32, group33 = (read_json(ROOT/f'group_{i:03d}/GROUP.json') for i in (32,33))
    segment.require_group(group32,adapter_sha=ADAPTER14_SHA,policy=policy,
                          task_id=curriculum['task_order'][32],seed=curriculum['seed']+3200)
    if (has_learning_signal(group32['episodes']) or group33.get('valid_siblings') != 3
            or len(group33.get('episodes',[])) != 4
            or [e.get('valid') for e in group33['episodes']] != [True,False,True,True]
            or group33['identity'].get('policy_sha256') != ADAPTER14_SHA
            or group33['identity'].get('task_id') != curriculum['task_order'][33]
            or has_learning_signal(group33['episodes'])):
        raise ValueError('R74 consumed update15 candidates changed')
    if not (ROOT/'group_033/episode_1/FAILED.json').exists():
        raise ValueError('R74 invalid sibling failure receipt missing')
    return {
        'adapter': ROOT/'update_014/policy_adapter',
        'optimizer': ROOT/'update_014/optimizer.pt',
        'pending': ROOT/'group_033/GROUP.json',
        'index': 33,
        'policy': policy,
        'template': read_json(ROOT/'PRESENTATION_REFERENCE.json'),
        'curriculum': curriculum,
        'seed': curriculum['seed'],
        'parent_result_sha256': RESULT14_SHA,
        'evaluation_cadence': plan['evaluation_cadence'],
        'assessed_evaluation': plan['assessed_evaluation'],
        'extended_contract': CONTRACT,
        'bounded_predecessor_stop': True,
        'inherited_invalid_group_sha256': GROUP33_SHA,
    }


def parent_waiter(_work: Path) -> None:
    if service_state().get('ActiveState') != 'failed':
        raise ValueError('R74 service state changed')


def main() -> None:
    if '--preflight-only' in sys.argv:
        parent = admit_parent(validate_data())
        print(json.dumps({'status':'R75_PARENT_ADMITTED_CPU_ONLY',
            'initial_updates':14,'target_updates':32,'inherited_group':parent['index'],
            'remaining_update15_groups':[34,35],
            'adapter_sha256':ADAPTER14_SHA,'optimizer_sha256':OPTIMIZER14_SHA,
            'generation_requests':0,'optimizer_operations':0}))
    segment.main(parent_admitter=admit_parent, initial_updates=14,
                 target_updates=32, fresh_initial_group=False,
                 parent_path=PARENT, parent_sha=PARENT_SHA,
                 parent_waiter=parent_waiter, extended_contract=CONTRACT)


if __name__ == '__main__':
    main()
