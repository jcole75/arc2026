#!/usr/bin/env python3
"""Admit a new, bounded accepted13-to-32 segment after R73's no-signal stop.

This entry point is preparation only until its own bundle is frozen and a
separate GPU transition is admitted. It never resumes or edits R73.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import run_arc2_fresh_rl_segment_r74_20260925 as segment
from rlvr_core import SETUP, digest, read_json, validate_data
from rlvr_fresh_policy import DATA_SHA, verify_manifest

PARENT = SETUP.parent / 'arc2_fresh_rl_r73_20260924'
ROOT = PARENT / 'work/acceptance'
PARENT_SHA = 'ac4504920842447517d1a5e129812aaebb0dddff639d741c0fe465f00c58b7fe'
STOP_REVIEW = 'R73_BOUNDED_NO_SIGNAL_STOP_REVIEW_20260925T055937Z.json'
STOP_REVIEW_SHA = 'bbb64143ab74ddf2fb592995652c209d75955d66356bed0d57231d2ad13918ab'
ACCEPTED13_REVIEW = 'UPDATE13_FULLY_ACCEPTED_20260925T052934Z.json'
ACCEPTED13_REVIEW_SHA = '00cdb48079f9bfb7bb93594dc6a33aced9ed795d3f01f76760417790d235c340'
SAVED13_REVIEW = 'UPDATE13_SAVED_OPTIMIZER_REVIEW_20260925T051920Z.json'
SAVED13_REVIEW_SHA = 'f164c787baa404b4224f707a02e1c5e55de249f924c9de4f68454acad2818358'
PLAN_SHA = 'e29964c65688702b77ebb848bf0bf4bfe11c59bcadc4fd95b2431df64aa5735c'
CURRICULUM_SHA = 'd8471ef9720e75e370f38cfbe2c3ad923692e574d5e2a942b98d9eea3b7e90a7'
TEMPLATE_SHA = 'e6172f1c11683b21e7440d31c410f693ef6d9fb36b01d532ef3711c1af18cc3d'
STATUS_SHA = '8fb92cc29721398fb115d9d50bb5298dc17e40dbcbd3063cdf8a3c130ae443ea'
TERMINAL_SHA = '5b97bece5507f0b3a0e009173b58bac6ff502db17e33829a598ea0eb5419d030'
DIAGNOSTICS_SHA = '97c4aec7ec9425e421008bb7e76211414f0bdc1413f5594bc85666fe5bafc388'
UPDATES_SHA = 'be30af9d9cd309c19b99f2700efd165a55be263bfbd8dd513c45dd42ea4aed12'
RESULT13_SHA = '4be05e9afd3b94b1758a4d12a268e66c688f22a4a41c8b5e18b0196afcdd20fa'
ADAPTER13_SHA = 'a1309e7a5a7f5953d93bac8f845a1a0fadf4797b6a71725edaa5b2cf60c5c6a1'
OPTIMIZER13_SHA = '15cf1afaebf74925ad7ae6991e0999c92408a53b4c846f40cd253e7c913c315c'
GROUP30_SHA = '9574f25c437bc04b5f15fe2e53f77b6b9b8add80d2b06008f70f03be866d12ee'

CONTRACT = {
    'name': 'fresh_rl_post_bounded_stop_segment_v1',
    'initial_cumulative_updates': 13,
    'target_cumulative_updates': 32,
    'overall_authorized_ceiling': 64,
    'fresh_initial_group_index': 31,
    'max_groups_per_update': 4,
    'seconds_per_group': 600,
    'gradient_window': 65536,
    'kernel_profile': 'torch_segmented',
    'update_watchdog_seconds': 7200,
    'no_intermediate_matched_holdout': True,
    'next_full_comparison_after_cumulative_updates': 32,
    'segment_runtime_cap_seconds': 345600,
    'no_automatic_restart_after_bounded_stop': True,
}


def _hash(path: Path, expected: str) -> None:
    if digest(path) != expected:
        raise ValueError(f'parent evidence changed: {path}')


def service_state() -> dict[str, str]:
    output = subprocess.check_output([
        'systemctl', '--user', 'show', 'arc2-fresh-rl-r73-20260924.service',
        '-p', 'ActiveState', '-p', 'Result', '-p', 'ExecMainStatus', '-p', 'MainPID',
    ], text=True, timeout=10)
    return dict(line.split('=', 1) for line in output.splitlines())


def admit_parent(tasks: dict) -> dict:
    """CPU-only admission of the exact accepted13 state and bounded stop."""
    verify_manifest(PARENT / 'bundle', PARENT_SHA)
    for path, sha in (
        (PARENT / STOP_REVIEW, STOP_REVIEW_SHA),
        (PARENT / ACCEPTED13_REVIEW, ACCEPTED13_REVIEW_SHA),
        (PARENT / SAVED13_REVIEW, SAVED13_REVIEW_SHA),
        (ROOT / 'PLAN.json', PLAN_SHA),
        (ROOT / 'CURRICULUM.json', CURRICULUM_SHA),
        (ROOT / 'PRESENTATION_REFERENCE.json', TEMPLATE_SHA),
        (ROOT / 'STATUS.json', STATUS_SHA),
        (ROOT / 'TERMINAL.json', TERMINAL_SHA),
        (ROOT / 'GROUP_DIAGNOSTICS.json', DIAGNOSTICS_SHA),
        (ROOT / 'UPDATES.json', UPDATES_SHA),
        (ROOT / 'update_013/RESULT.json', RESULT13_SHA),
        (ROOT / 'update_013/policy_adapter/adapter_model.safetensors', ADAPTER13_SHA),
        (ROOT / 'update_013/optimizer.pt', OPTIMIZER13_SHA),
        (ROOT / 'group_030/GROUP.json', GROUP30_SHA),
    ):
        _hash(path, sha)
    service = service_state()
    if service != {'MainPID': '0', 'Result': 'exit-code', 'ExecMainStatus': '1', 'ActiveState': 'failed'}:
        raise ValueError('R73 did not exit in its reviewed bounded-stop state')
    status, plan = read_json(ROOT / 'STATUS.json'), read_json(ROOT / 'PLAN.json')
    if (status.get('phase') != 'failed' or status.get('completed_updates') != 13
            or 'bounded groups produced no quality contrast' not in status.get('error', '')
            or plan.get('target_updates') != 32 or plan.get('initial_updates') != 8
            or plan.get('dataset_manifest_sha256') != DATA_SHA):
        raise ValueError('R73 plan or bounded-stop status changed')
    if (ROOT / 'update_014').exists() or (ROOT / 'RESULT.json').exists():
        raise ValueError('R73 unexpectedly saved update14 or completed')
    ledger = read_json(ROOT / 'UPDATES.json')
    if [row['optimizer_updates'] for row in ledger] != [9, 10, 11, 12, 13]:
        raise ValueError('R73 accepted update ledger is not contiguous')
    result = read_json(ROOT / 'update_013/RESULT.json')
    if (result.get('status') != 'PASS' or result.get('optimizer_updates') != 13
            or result.get('adapter_sha256') != ADAPTER13_SHA
            or result.get('optimizer_sha256') != OPTIMIZER13_SHA):
        raise ValueError('R73 optimizer13 identity changed')
    stop = read_json(PARENT / STOP_REVIEW)
    if (stop.get('status') != 'PASS_R73_BOUNDED_NO_SIGNAL_STOP_VERIFIED'
            or stop.get('accepted_updates') != 13
            or stop.get('all_four_candidate_task_ids') != [
                'b7cb93ac', 'a395ee82', '846bdb03', 'e87109e9']):
        raise ValueError('R73 stop review does not admit a fresh next task')
    if (stop.get('updates_sha256') != UPDATES_SHA
            or stop.get('status_sha256') != STATUS_SHA
            or stop.get('group_diagnostics_sha256') != DIAGNOSTICS_SHA
            or stop.get('group30_sha256') != GROUP30_SHA
            or stop.get('all_four_candidate_group_sha256') != [
                digest(ROOT / f'group_{i:03d}/GROUP.json') for i in (27, 28, 29, 30)]):
        raise ValueError('R73 stop evidence no longer matches original groups')
    saved = read_json(PARENT / SAVED13_REVIEW)
    if (saved.get('status') != 'PASS_UPDATE13_SAVED_OPTIMIZER_CPU_ONLY'
            or saved.get('optimizer_parameter_count') != 992
            or saved.get('saved_optimizer_steps') != 13
            or saved.get('fully_accepted_updates') != 12
            or saved.get('adapter_sha256') != ADAPTER13_SHA
            or saved.get('optimizer_sha256') != OPTIMIZER13_SHA):
        raise ValueError('R73 saved optimizer13 review changed')
    for path, sha in saved['evidence_sha256'].items():
        _hash(Path(path), sha)
    diagnostics = read_json(ROOT / 'GROUP_DIAGNOSTICS.json')
    if any(row.get('disposition') != 'skip_low_dense_reward_contrast'
           or row.get('reward_range') != 0 or row.get('selected_tokens') != 0
           for row in diagnostics[-4:]):
        raise ValueError('R73 exhausted groups were not all zero signal')
    curriculum = read_json(ROOT / 'CURRICULUM.json')
    if (len(curriculum['task_order']) != 1089
            or curriculum['task_order'][30] != 'e87109e9'
            or curriculum['task_order'][31] != '3a301edc'
            or 31 + 4 * (32 - 13) >= len(curriculum['task_order'])):
        raise ValueError('R74 would replay or exhaust the one-pass curriculum')
    if len(tasks) != 1090:
        raise ValueError('eligible actor task set changed')
    policy = plan['selection']
    return {
        'adapter': ROOT / 'update_013/policy_adapter',
        'optimizer': ROOT / 'update_013/optimizer.pt',
        'pending': None,
        'index': 31,
        'policy': policy,
        'template': read_json(ROOT / 'PRESENTATION_REFERENCE.json'),
        'curriculum': curriculum,
        'seed': curriculum['seed'],
        'parent_result_sha256': RESULT13_SHA,
        'evaluation_cadence': plan['evaluation_cadence'],
        'assessed_evaluation': plan['assessed_evaluation'],
        'extended_contract': CONTRACT,
        'bounded_no_signal_stop': True,
    }


def parent_waiter(_work: Path) -> None:
    if service_state().get('ActiveState') != 'failed':
        raise ValueError('R73 bounded-stop service state changed')


def main() -> None:
    if '--preflight-only' in sys.argv:
        admitted = admit_parent(validate_data())
        print(json.dumps({
            'status': 'R74_PARENT_ADMITTED_CPU_ONLY',
            'initial_updates': 13,
            'target_updates': 32,
            'next_group': admitted['index'],
            'adapter_sha256': ADAPTER13_SHA,
            'optimizer_sha256': OPTIMIZER13_SHA,
            'generation_requests': 0,
            'optimizer_operations': 0,
        }))
    segment.main(parent_admitter=admit_parent, initial_updates=13,
                 target_updates=32, fresh_initial_group=True,
                 parent_path=PARENT, parent_sha=PARENT_SHA,
                 parent_waiter=parent_waiter, extended_contract=CONTRACT)


if __name__ == '__main__':
    main()
