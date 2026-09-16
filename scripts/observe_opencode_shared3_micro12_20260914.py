#!/usr/bin/env python3
"""Mirror and host-score three shared GH200 microbatch arms; labels never leave host."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path('/home/jcole75/arc2026')
RUN_ID = 'opencode_rlm27_public_shared3_micro12_20260914_v1'
ARMS = ('text_reference', 'text_default_compaction', 'vision_reference')
REMOTE = f'/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}'
LOCAL = ROOT / 'eval_out' / RUN_ID
BUNDLE = Path('/media/jcole75/8T/arc2026-runs') / (RUN_ID + '_prepared/bundle')
KEY = '/home/jcole75/.ssh/tpu_key'
HOST = 'ubuntu@192.222.56.189'
UNIT = 'arc-shared3-micro12-20260914-v2.service'


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')
    tmp.replace(path)


def official_points(rows, hit_key):
    """ARC official-equivalent points: average query correctness per task."""
    points = 0.0
    for row in rows:
        query_count = row.get('query_count')
        hits = row.get(hit_key)
        if (not isinstance(query_count, int) or isinstance(query_count, bool)
                or query_count <= 0 or not isinstance(hits, int)
                or isinstance(hits, bool) or not 0 <= hits <= query_count):
            raise ValueError('Invalid task row for official score calculation')
        points += hits / query_count
    return points


def mirror():
    LOCAL.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rsync', '-a', '-e', f'ssh -i {KEY} -o BatchMode=yes -o ConnectTimeout=8',
                    '--exclude=/bundle', '--exclude=*/http_capture', '--exclude=*/pilot/scratch',
                    '--exclude=*.log', HOST + ':' + REMOTE + '/', str(LOCAL) + '/'],
                   capture_output=True, check=True, timeout=60)


def score_arm(arm, challenges, labels, started):
    directory = LOCAL / arm
    records = read(directory / 'pilot/records.json')
    submission = read(directory / 'pilot/submission.json')
    if not isinstance(records, dict) or not isinstance(submission, dict):
        return
    digest = hashlib.sha256(json.dumps(submission, sort_keys=True,
                separators=(',', ':')).encode()).hexdigest()
    if digest != records.get('metadata', {}).get('last_checkpoint_submission_sha256'):
        return
    completed = {row.get('task_id') for row in records.get('records', [])}
    rows = []
    for task_id, task in challenges.items():
        targets = labels[task_id]
        attempts = submission.get(task_id) or []
        top1 = sum(i < len(attempts) and attempts[i].get('attempt_1') == target
                   for i, target in enumerate(targets))
        top2 = sum(i < len(attempts) and any(attempts[i].get(f'attempt_{n}') == target
                   for n in (1, 2)) for i, target in enumerate(targets))
        rows.append({'task_id': task_id, 'query_count': len(task['test']),
                     'complete': task_id in completed,
                     'top1_hits': top1, 'top2_hits': top2})
    result = {'run_id': RUN_ID, 'arm': arm, 'checkpoint_unix': time.time(),
              'elapsed_seconds_approx': time.time() - started if started is not None else None,
              'task_count': len(rows), 'query_count': sum(r['query_count'] for r in rows),
              'complete_tasks': sum(r['complete'] for r in rows),
              'top1_hits': sum(r['top1_hits'] for r in rows),
              'top2_hits': sum(r['top2_hits'] for r in rows),
              'official_top1_points': official_points(rows, 'top1_hits'),
              'official_top2_points': official_points(rows, 'top2_hits'),
              'task_rows': rows, 'submission_sha256': digest,
              'labels_used_only_in_local_host_scorer': True}
    previous = read(directory / 'HOST_SCORE.json') or {}
    if (previous.get('submission_sha256'), previous.get('complete_tasks')) != (
            digest, result['complete_tasks']):
        with (directory / 'score_curve.jsonl').open('a') as handle:
            handle.write(json.dumps(result, sort_keys=True) + '\n')
    write(directory / 'HOST_SCORE.json', result)


def capture_system_prompt(arm):
    target = LOCAL / arm / 'SYSTEM_PROMPT.json'
    if target.exists():
        return
    code = '''import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1])
for path in sorted(root.glob("*/request.body")):
 try: body=json.loads(path.read_text())
 except (OSError,ValueError): continue
 prompts=[m.get("content") for m in body.get("messages",[]) if m.get("role")=="system"]
 if not prompts or not isinstance(prompts[0],str): continue
 text=prompts[0]
 print(json.dumps({"text":text,"sha256":hashlib.sha256(text.encode()).hexdigest(),
                   "characters":len(text),"source":"model-facing captured first request"}))
 break
'''
    out = subprocess.check_output(['ssh', '-i', KEY, '-o', 'BatchMode=yes',
                                   '-o', 'ConnectTimeout=8', HOST, 'python3', '-',
                                   REMOTE + '/' + arm + '/http_capture'],
                                  input=code, text=True, timeout=20)
    if out.strip():
        write(target, json.loads(out))


def main():
    plan = read(BUNDLE / 'PLAN.json')
    challenges = read(BUNDLE / 'challenges.json')
    labels = read(ROOT / 'data/arc-agi-2_evaluation_solutions.json')
    if (not isinstance(plan, dict) or not isinstance(challenges, dict)
        or not isinstance(labels, dict) or set(challenges) - set(labels)
        or plan.get('run_id') != RUN_ID or plan.get('query_labels_deployed') is not False):
        raise ValueError('Host-only panel scoring contract invalid')
    if hashlib.sha256((BUNDLE / 'challenges.json').read_bytes()).hexdigest() != plan['challenge_sha256']:
        raise ValueError('Panel hash mismatch')
    while True:
        try:
            mirror()
            try:
                started = float((LOCAL / 'STARTED').read_text())
            except (OSError, ValueError):
                started = None
            for arm in ARMS:
                score_arm(arm, challenges, labels, started)
                capture_system_prompt(arm)
            state = subprocess.check_output(['ssh', '-i', KEY, '-o', 'BatchMode=yes',
                '-o', 'ConnectTimeout=8', HOST, 'systemctl', '--user', 'show', UNIT,
                '-p', 'ActiveState', '--value'], text=True, timeout=20).strip()
            (LOCAL / 'OBSERVER_WARNING.json').unlink(missing_ok=True)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            write(LOCAL / 'OBSERVER_WARNING.json', {'observed_unix': time.time(),
                                                   'error': repr(error)})
            time.sleep(15)
            continue
        if (LOCAL / 'TERMINAL').exists():
            write(LOCAL / 'OBSERVER_TERMINAL.json', {'observed_unix': time.time(),
                                                    'unit_state': state})
            return
        time.sleep(15)


if __name__ == '__main__':
    main()
