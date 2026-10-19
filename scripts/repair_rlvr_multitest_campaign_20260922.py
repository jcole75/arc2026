#!/usr/bin/env python3
"""Checkpoint-safe R26 -> R27 handoff, preserving and recovering rejected data."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/lambda/nfs/east-3/arc2026-drm/runs')
OLD = ROOT / 'arc2_rlvr_harness_dense_r26_20260922'
NEW = ROOT / 'arc2_rlvr_harness_dense_r27_20260922'
UNIT = 'arc-rlvr-harness-dense-r26-20260922.service'
sys.path.insert(0, str(NEW / 'bundle/rlvr'))
from rlvr_core import DATA, PYTHON, controlled_stage_stops, digest, exact_score, load_capture, read_json, validate_data, write_json
from rlvr_harness_reward import task_training_metrics, harness_reward
from run_rlvr_harness_continuation_20260920 import gpu_idle


def recover_group(source: Path, destination: Path):
    """Reparse immutable host receipts and exact captures; never regenerate them."""
    identity = read_json(source / 'IDENTITY.json')
    task_id = identity['task_id']
    tasks = validate_data()
    task = tasks[task_id]
    gold = read_json(DATA / 'grader/train_solutions.json')[task_id]
    episodes = []
    for folder in sorted(source.glob('episode_*')):
        try:
            receipt = read_json(folder / 'FINALIZER_RECEIPT.json')
            if digest(folder / 'submission.json') != receipt['submission_sha256']:
                raise ValueError('submission changed after freeze')
            selected = read_json(folder / 'submission.json')[task_id]
            if selected != receipt['selected']:
                raise ValueError('finalizer selection differs')
            requests = load_capture(folder / 'capture', stops=controlled_stage_stops(folder / 'records.json'))
            if not any(row['tool_count'] for row in requests):
                raise ValueError('not a tool-bearing rollout')
            metrics = task_training_metrics(read_json(folder / 'records.json')['records'], task_id, task, selected)
            tokens = sum(len(row['gen_token_ids']) for row in requests)
            query = exact_score(selected, gold)
            episodes.append(dict(valid=True, episode_id=folder.name, task_id=task_id,
                seed=receipt['seed'], selected=selected, requests=requests, generated_tokens=tokens,
                training_metrics=metrics, query_exact_fraction=query,
                reward=harness_reward(query_exact_fraction=query, generated_tokens=tokens, metrics=metrics),
                finalizer_receipt_sha256=digest(folder / 'FINALIZER_RECEIPT.json')))
        except Exception as error:
            episodes.append(dict(valid=False, episode_id=folder.name, error=repr(error)))
    group = dict(identity=identity, valid_siblings=sum(row['valid'] for row in episodes),
                 episodes=episodes, recovered_from=str(source), recovered_unix=time.time())
    group['valid'] = group['valid_siblings'] >= 2
    destination.mkdir(parents=True)
    write_json(destination / 'GROUP.json', group)
    return group


def main():
    campaign = OLD / 'work/campaign'
    initial = read_json(campaign / 'STATUS.json')
    boundary_group = initial['group']
    write_json(NEW / 'STATUS.json', dict(phase='waiting_for_owned_group_boundary', group=boundary_group))
    # A group is complete once GROUP.json exists; if a gradient update follows,
    # wait for it to verify before stopping the owning service.
    while True:
        state = read_json(campaign / 'STATUS.json')
        if state['phase'] == 'failed':
            raise RuntimeError(f'predecessor failed: {state}')
        if (state.get('group', -1) > boundary_group and state['phase'] == 'collecting') or state['phase'] == 'completed':
            break
        time.sleep(0.5)
    ownership = subprocess.check_output(['systemctl', '--user', 'show', UNIT, '-p', 'ExecStart'], text=True)
    if str(OLD) not in ownership:
        raise RuntimeError('predecessor service ownership changed')
    subprocess.run(['systemctl', '--user', 'stop', UNIT], check=True)
    for _ in range(60):
        if gpu_idle():
            break
        time.sleep(1)
    else:
        raise RuntimeError('GPU occupied after owned service stopped')
    checkpoint = int(state['completed_updates'])
    adapter = Path(state.get('adapter') or state['final_adapter'])
    optimizer = adapter.parent / 'optimizer.pt'
    if read_json(adapter.parent / 'RESULT.json')['status'] != 'PASS':
        raise RuntimeError('predecessor checkpoint unverified')
    handoff = NEW / 'handoff'
    handoff.mkdir()
    write_json(handoff / 'TERMINAL', dict(phase='stopped_at_group_boundary', predecessor=str(OLD),
                                        observed_state=state, stopped_unix=time.time()))
    write_json(OLD / 'AUDIT_HANDOFF.json', dict(successor=str(NEW), completed_updates=checkpoint,
        interrupted_next_group=state.get('group'), stopped_unix=time.time(), reason='fix multi-query admission and rescue reasoning'))
    work = NEW / 'work'
    work.mkdir()
    # Deterministic recovery of the first group rejected by the one-row bug.
    # Earlier policy data are usable only if they still match the current model.
    smoke = work / 'smoke'
    group = recover_group(campaign / 'group_004', smoke / 'group_000')
    rewards = [row['reward'] for row in group['episodes'] if row['valid']]
    can_update = group['valid'] and max(rewards)-min(rewards) >= 0.02
    can_update = can_update and group['identity']['policy_sha256'] == digest(adapter / 'adapter_model.safetensors')
    write_json(NEW / 'RECOVERY.json', dict(valid_siblings=group['valid_siblings'], rewards=rewards,
        used_for_update=can_update, recovered_group=str(smoke / 'group_000/GROUP.json')))
    if can_update:
        started = time.time()
        write_json(smoke / 'STARTED.json', dict(started_unix=started))
        write_json(smoke / 'STATUS.json', dict(phase='updating', completed_updates=checkpoint, group=0))
        target = smoke / f'update_{checkpoint+1:03d}'
        cmd = [str(PYTHON), str(NEW / 'bundle/rlvr/rlvr_harness_adaptation_update.py'),
               '--group', str(smoke / 'group_000/GROUP.json'), '--adapter', str(adapter),
               '--optimizer', str(optimizer), '--output', str(target), '--lr', '2e-6', '--max-sequence-tokens', '20000']
        write_json(smoke / f'update_{checkpoint+1:03d}.command.json', cmd)
        with (smoke / 'update.log').open('w') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = read_json(target / 'RESULT.json')
        if result['status'] != 'PASS' or result['optimizer_updates'] != checkpoint+1:
            raise RuntimeError('recovered update did not verify')
        checkpoint += 1
        adapter, optimizer = target / 'policy_adapter', target / 'optimizer.pt'
        event = dict(phase='update_verified', completed_updates=checkpoint, group=0,
                     result=result, elapsed_seconds=time.time()-started)
        (smoke / 'EVENTS.jsonl').write_text(json.dumps(event)+'\n')
        write_json(smoke / 'STATUS.json', {**event, 'phase':'completed'})
    else:
        write_json(smoke / 'STATUS.json', dict(phase='recovered_for_audit_only', completed_updates=checkpoint))
    prior_plan = read_json(campaign / 'PLAN.json')
    exclusions = [Path(path) for path in prior_plan['excluded_campaigns']] + [campaign]
    consumed = {read_json(path)['identity']['task_id'] for path in campaign.glob('group_*/GROUP.json')}
    curriculum = read_json(OLD / 'CURRICULUM.json')
    curriculum['task_order'] = [key for key in curriculum['task_order'] if key not in consumed]
    curriculum['rows'] = [row for row in curriculum['rows'] if row['task_id'] in curriculum['task_order']]
    curriculum['audit_continuation_of'] = str(OLD / 'CURRICULUM.json')
    curriculum['consumed_before_handoff'] = sorted(consumed)
    write_json(NEW / 'CURRICULUM.json', curriculum)
    count = 74 - checkpoint
    cmd = [str(PYTHON), '-u', str(NEW / 'bundle/rlvr/run_rlvr_harness_continuation_20260920.py'),
           '--source', str(NEW / 'bundle/harness'), '--output', str(work / 'campaign'),
           '--updates', str(count), '--max-groups', str(len(curriculum['task_order'])),
           '--seconds', '600', '--seed', '20261001', '--predecessor', str(handoff),
           '--initial-adapter', str(adapter), '--initial-optimizer', str(optimizer),
           '--initial-update', str(checkpoint), '--curriculum-manifest', str(NEW / 'CURRICULUM.json')]
    for path in exclusions:
        cmd += ['--exclude-campaign', str(path)]
    write_json(NEW / 'COMMAND.json', cmd)
    return subprocess.call(cmd)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        write_json(NEW / 'STATUS.json', dict(phase='failed', error=repr(exc), failed_unix=time.time()))
        raise
