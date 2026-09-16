#!/usr/bin/env python3
"""Fail-closed terminal audit for the shared-server three-arm micro12 screen."""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path('/home/jcole75/arc2026')
RUN_ID = 'opencode_rlm27_public_shared3_micro12_20260914_v1'
ARMS = ('text_reference', 'text_default_compaction', 'vision_reference')
LOCAL = ROOT / 'eval_out' / RUN_ID
BUNDLE = (Path('/media/jcole75/8T/arc2026-runs') /
          f'{RUN_ID}_prepared/bundle')
REMOTE = f'/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}'
HOST = 'ubuntu@192.222.56.189'
KEY = '/home/jcole75/.ssh/tpu_key'
OUTPUT = ROOT / 'docs/experiments/opencode_public_shared3_micro12_terminal_20260914.json'


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                         separators=(',', ':')).encode()).hexdigest()


def official_points(rows, key):
    return sum(row[key] / row['query_count'] for row in rows)


def remote_audit():
    code = r'''
import collections, glob, hashlib, json, pathlib, sys
root=pathlib.Path(sys.argv[1])
arms=sys.argv[2:]

def final_usage(path):
    last=None
    if not path.is_file(): return None
    with path.open('rb') as handle:
        for line in handle:
            if not line.startswith(b'data: {') or b'"prompt_tokens"' not in line: continue
            try: payload=json.loads(line[6:])
            except Exception: continue
            usage=payload.get('usage')
            if isinstance(usage,dict) and isinstance(usage.get('prompt_tokens'),(int,float)) and isinstance(usage.get('completion_tokens'),(int,float)):
                last=usage
    return last

def image_count(value):
    if isinstance(value,dict):
        return (1 if value.get('type') in ('image_url','input_image') else 0)+sum(image_count(v) for v in value.values())
    if isinstance(value,list): return sum(image_count(v) for v in value)
    return 0

result={'arms':{},'slot_events':[]}
for arm in arms:
    cap=root/arm/'http_capture'
    dirs=sorted(p for p in cap.glob('*') if p.is_dir())
    usage_rows=prompt=completion=complete=incomplete=images=0
    system_shas=set(); tool_shas=set()
    for d in dirs:
        result_path=d/'result.json'
        if result_path.is_file():
            try: meta=json.loads(result_path.read_text())
            except Exception: meta={}
            complete += meta.get('complete') is True
            incomplete += meta.get('complete') is not True
        body_path=d/'forwarded_request.body'
        if not body_path.is_file(): body_path=d/'request.body'
        if body_path.is_file():
            try: body=json.loads(body_path.read_text())
            except Exception: body={}
            images += image_count(body.get('messages') or [])
            systems=[m.get('content') for m in body.get('messages',[]) if m.get('role')=='system' and isinstance(m.get('content'),str)]
            system_shas.update(hashlib.sha256(x.encode()).hexdigest() for x in systems)
            if isinstance(body.get('tools'),list): tool_shas.add(hashlib.sha256(json.dumps(body['tools'],sort_keys=True,separators=(',',':')).encode()).hexdigest())
        usage=final_usage(d/'response.body')
        if usage is not None:
            usage_rows += 1
            prompt += int(usage['prompt_tokens']); completion += int(usage['completion_tokens'])
    result['arms'][arm]={'request_directories':len(dirs),'result_receipts':complete+incomplete,
        'complete_responses':complete,'incomplete_responses':incomplete,
        'requests_with_usage':usage_rows,'requests_missing_usage_lower_bound':len(dirs)-usage_rows,
        'prompt_tokens_lower_bound':prompt,'completion_tokens_lower_bound':completion,
        'total_tokens_lower_bound':prompt+completion,'image_parts':images,
        'system_prompt_sha256':sorted(system_shas),'tool_schema_sha256':sorted(tool_shas),
        'command':json.loads((root/arm/'command.json').read_text()),
        'dispatch':json.loads((root/arm/'DISPATCH_RECEIPT.json').read_text())}
for path in sorted((root/'shared_slots/events').glob('*.jsonl')):
    for line in path.read_text().splitlines():
        try: result['slot_events'].append(json.loads(line))
        except Exception: pass
print(json.dumps(result))
'''
    result = subprocess.run(
        ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
         HOST, 'python3', '-', REMOTE, *ARMS], input=code, text=True,
        capture_output=True, timeout=300)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def recompute_arm(arm, challenges, labels):
    directory = LOCAL / arm
    score = read(directory / 'HOST_SCORE.json')
    records = read(directory / 'pilot/records.json')
    submission = read(directory / 'pilot/submission.json')
    digest = canonical_sha(submission)
    if digest != records.get('metadata', {}).get('last_checkpoint_submission_sha256'):
        raise ValueError(f'{arm}: final submission is not bound to records')
    if digest != score.get('submission_sha256'):
        raise ValueError(f'{arm}: host score is not bound to final submission')
    completed = {row.get('task_id') for row in records.get('records', [])}
    rows = []
    for task_id, task in challenges.items():
        targets = labels[task_id]
        attempts = submission.get(task_id) or []
        top1 = sum(i < len(attempts) and attempts[i].get('attempt_1') == target
                   for i, target in enumerate(targets))
        top2 = sum(i < len(attempts) and any(
                   attempts[i].get(f'attempt_{n}') == target for n in (1, 2))
                   for i, target in enumerate(targets))
        rows.append({'task_id': task_id, 'query_count': len(task['test']),
                     'complete': task_id in completed,
                     'top1_hits': top1, 'top2_hits': top2,
                     'official_top1_points': top1 / len(targets),
                     'official_top2_points': top2 / len(targets)})
    expected = {
        'task_count': len(rows), 'query_count': sum(x['query_count'] for x in rows),
        'complete_tasks': sum(x['complete'] for x in rows),
        'top1_hits': sum(x['top1_hits'] for x in rows),
        'top2_hits': sum(x['top2_hits'] for x in rows),
    }
    if any(score.get(key) != value for key, value in expected.items()):
        raise ValueError(f'{arm}: host score does not reproduce: {expected}')
    official_top1 = official_points(rows, 'top1_hits')
    official_top2 = official_points(rows, 'top2_hits')
    if score.get('official_top1_points', official_top1) != official_top1 or score.get(
            'official_top2_points', official_top2) != official_top2:
        raise ValueError(f'{arm}: official task-weighted score does not reproduce')
    return {
        **expected,
        'official_top1_points': official_top1,
        'official_top2_points': official_top2,
        'fully_solved_tasks': sum(x['complete'] and x['top2_hits'] == x['query_count']
                                  for x in rows),
        'task_rows': rows,
        'submission_sha256': digest,
        'records_file_sha256': sha(directory / 'pilot/records.json'),
        'host_score_file_sha256': sha(directory / 'HOST_SCORE.json'),
        'score_curve': [json.loads(line) for line in
                        (directory / 'score_curve.jsonl').read_text().splitlines()
                        if line.strip()],
    }


def oracle_union(scores, challenges, labels):
    submissions = {arm: read(LOCAL / arm / 'pilot/submission.json') for arm in ARMS}
    rows = []
    for task_id, task in challenges.items():
        hits = 0
        for index, target in enumerate(labels[task_id]):
            candidates = []
            for arm in ARMS:
                attempts = submissions[arm].get(task_id) or []
                if index < len(attempts):
                    candidates.extend(attempts[index].get(f'attempt_{n}') for n in (1, 2))
            hits += target in candidates
        rows.append({'task_id': task_id, 'query_count': len(task['test']),
                     'top2_hits': hits, 'official_top2_points': hits / len(task['test']),
                     'contributing_arms': [arm for arm in ARMS if
                         scores[arm]['task_rows'][list(challenges).index(task_id)]['top2_hits']]})
    return {'correct_outputs': sum(x['top2_hits'] for x in rows),
            'official_top2_points': sum(x['official_top2_points'] for x in rows),
            'task_rows': rows,
            'interpretation': 'Oracle diagnostic only; uses host labels and is not a deployable merge.'}


def main():
    if OUTPUT.exists():
        raise SystemExit(f'Refusing to overwrite sealed receipt: {OUTPUT}')
    if not (LOCAL / 'TERMINAL').is_file():
        raise SystemExit('Shared experiment is not terminal locally')
    for forbidden in ('FAILED', 'CLEANUP_ERRORS.json'):
        if (LOCAL / forbidden).exists():
            raise ValueError(f'Run has terminal failure receipt: {forbidden}')
    required = ('SHARED_PAIR_CLOCK.json', 'SHARED_RESOURCE_RELEASE.json',
                'SHARED_SERVER.json', 'BUDGET_CUTOFF.json')
    if any(not (LOCAL / name).is_file() for name in required):
        raise ValueError('Missing shared terminal lifecycle receipt')
    plan = read(BUNDLE / 'PLAN.json')
    challenges = read(BUNDLE / 'challenges.json')
    labels = read(ROOT / 'data/arc-agi-2_evaluation_solutions.json')
    if (plan.get('run_id') != RUN_ID or plan.get('task_count') != 12 or
            plan.get('query_count') != 18 or plan.get('query_labels_deployed') is not False or
            tuple(x['name'] for x in plan.get('arms', [])) != ARMS or
            len(challenges) != 12 or set(challenges) - set(labels) or
            sha(BUNDLE / 'challenges.json') != plan.get('challenge_sha256')):
        raise ValueError('Frozen panel or label-safety contract differs')
    clock = read(LOCAL / 'SHARED_PAIR_CLOCK.json')
    release = read(LOCAL / 'SHARED_RESOURCE_RELEASE.json')
    cutoff = read(LOCAL / 'BUDGET_CUTOFF.json')
    if (clock.get('budget_censored') is not True or
            set(cutoff.get('live_arms', [])) != set(ARMS) or
            release.get('cleanup_errors') != []):
        raise ValueError('Run did not end with the expected simultaneous clean cutoff')
    charged = release['charged_seconds_through_cleanup']
    scores = {arm: recompute_arm(arm, challenges, labels) for arm in ARMS}
    wire = remote_audit()
    events_by_arm = {arm: [] for arm in ARMS}
    for event in wire['slot_events']:
        if event.get('arm') in events_by_arm:
            events_by_arm[event['arm']].append(event)
    fairness = {}
    for arm, events in events_by_arm.items():
        acquired = [x for x in events if x.get('event') == 'acquired']
        released = [x for x in events if x.get('event') == 'released']
        initial = acquired[:5]
        fairness[arm] = {
            'acquired_events': len(acquired), 'released_events': len(released),
            'initial_slots': [x.get('slot_id') for x in initial],
            'initial_queue_wait_seconds': [x.get('queue_wait_seconds') for x in initial],
            'all_slots_released': len(acquired) == len(released),
        }
        if len(initial) != 5 or any(x.get('queue_wait_seconds') != 0 for x in initial):
            raise ValueError(f'{arm}: initial shared admission was not five fair slots')
    for arm in ARMS:
        usage = wire['arms'][arm]
        usage['tokens_per_returned_task_lower_bound'] = (
            usage['total_tokens_lower_bound'] / scores[arm]['complete_tasks']
            if scores[arm]['complete_tasks'] else None)
        usage['correct_outputs_per_batch_charged_hour'] = (
            scores[arm]['top2_hits'] * 3600 / charged)
        usage['official_points_per_batch_charged_hour'] = (
            scores[arm]['official_top2_points'] * 3600 / charged)
    result = {
        'schema': 'opencode-public-shared3-micro12-terminal-v1',
        'run_id': RUN_ID,
        'sealed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status': 'budget_censored',
        'scope': ('One exposed public-evaluation 12-task/18-output shared-server '
                  'screen at c5 per arm; not an isolated c15 throughput estimate.'),
        'charged_seconds_startup_through_cleanup': charged,
        'startup_seconds': clock['ready_unix'] - clock['started_unix'],
        'cutoff_signal_lag_seconds': cutoff['signal_unix'] - cutoff['cutoff_unix'],
        'task_count': 12, 'query_count': 18,
        'panel_sha256': plan['challenge_sha256'],
        'plan_sha256': sha(BUNDLE / 'PLAN.json'),
        'manifest_sha256': sha(BUNDLE / 'SHA256SUMS'),
        'query_labels_deployed': False,
        'scores': scores,
        'wire_and_usage': wire['arms'],
        'shared_slot_fairness': fairness,
        'oracle_union': oracle_union(scores, challenges, labels),
        'plan_metadata_issue': ('budget_note says 30 tasks although frozen task_count is 12; '
                                'machine-validated panel fields and challenge file are authoritative.'),
        'promotion_authorized': False,
        'next_gate': ('A promising arm requires an isolated matched c15 run and paired-seed '
                      'replication before promotion.'),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({
        'output': str(OUTPUT), 'charged_seconds': charged,
        'scores': {arm: {key: scores[arm][key] for key in
                  ('complete_tasks', 'top2_hits', 'official_top2_points')}
                  for arm in ARMS},
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
