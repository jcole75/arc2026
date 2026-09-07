#!/usr/bin/env python3
"""Archive completed GH200 pseudocode studies and score them locally."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

HOST = 'ubuntu@192.222.56.189'
SSH = ['ssh', '-i', '/home/jcole75/.ssh/tpu_key', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8']
REMOTE_BASE = '/lambda/nfs/east-3/arc2026-drm/runs'
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/arc-pseudocode-optimization-20260906')
STATUS = Path('/home/jcole75/arc2026/eval_out/arc_pseudocode_optimization_current.json')
SOLUTIONS = Path('/home/jcole75/arc2026/data/arc-agi-2_training_solutions.json')
EVALUATION_SOLUTIONS = Path('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json')
STUDIES = [
    ('relaxeddev', 'arc-opencode-relaxeddev-20260906.service', 'opencode_relaxeddev_20260906'),
    ('strategydev', 'arc-opencode-strategydev-retry1-20260906.service', 'opencode_strategydev_retry1_20260906'),
    ('arclangdev', 'arc-opencode-arclangdev-retry1-20260906.service', 'opencode_arclangdev_retry1_20260906'),
    ('revalidateddev', 'arc-opencode-arclang-revalidated-20260906.service', 'opencode_arclang_revalidated_20260906'),
    ('compileddev', 'arc-opencode-pseudocode-compiled-20260906.service', 'opencode_pseudocode_compiled_20260906'),
    ('twopassdev', 'arc-opencode-pseudocode-two-pass-20260906.service', 'opencode_pseudocode_two_pass_20260906'),
    ('iterativedev', 'arc-opencode-pseudocode-iterative-20260906.service', 'opencode_pseudocode_iterative_20260906'),
    ('generaldev', 'arc-opencode-pseudocode-generalization-20260906.service', 'opencode_pseudocode_generalization_20260906'),
    ('fullcodedev', 'arc-opencode-original-full-concurrency-20260906.service', 'opencode_original_full_concurrency_20260906'),
    ('hybriddev', 'arc-opencode-pseudocode-to-opencode-20260906.service', 'opencode_pseudocode_to_opencode_20260906'),
    ('guideddev', 'arc-opencode-pseudocode-to-opencode-v2-20260906.service', 'opencode_pseudocode_to_opencode_v2_20260906'),
    ('seededdev', 'arc-opencode-pseudocode-to-opencode-v3-20260906.service', 'opencode_pseudocode_to_opencode_v3_20260906'),
    ('inventorydev', 'arc-opencode-pseudocode-to-opencode-v4-20260906.service', 'opencode_pseudocode_to_opencode_v4_20260906'),
    ('seededconfirm', 'arc-opencode-pseudocode-to-opencode-v3-confirm16-20260906.service', 'opencode_pseudocode_to_opencode_v3_confirm16_20260906'),
    ('seededeval', 'arc-opencode-pseudocode-to-opencode-v3-eval15-20260906.service', 'opencode_pseudocode_to_opencode_v3_eval15_20260906'),
    *[(f'seededeval{i}', f'arc-opencode-pseudocode-to-opencode-v3-eval15-batch{i}-20260906.service',
       f'opencode_pseudocode_to_opencode_v3_eval15_batch{i}_20260906') for i in range(2, 7)],
    ('parserdev', 'arc-opencode-pseudocode-to-opencode-v31-20260906.service', 'opencode_pseudocode_to_opencode_v31_20260906'),
    *[(f'seededholdout{i}', f'arc-opencode-pseudocode-to-opencode-v31-holdout15-batch{i}-20260906.service',
       f'opencode_pseudocode_to_opencode_v31_holdout15_batch{i}_20260906') for i in range(1, 3)],
    ('headroomdev', 'arc-opencode-pseudocode-to-opencode-v32-20260906.service', 'opencode_pseudocode_to_opencode_v32_20260906'),
    ('rewritedev', 'arc-opencode-pseudocode-to-opencode-v34-20260906.service', 'opencode_pseudocode_to_opencode_v34_20260906'),
    ('qwen9bdev', 'arc-opencode-qwen35-9b-comparison-20260906.service', 'opencode_qwen35_9b_comparison_20260906'),
]


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def remote(command):
    return subprocess.run(SSH + [HOST, command], text=True, capture_output=True, timeout=20)


def parse_time(path):
    return datetime.fromisoformat(path.read_text().strip()).timestamp()


def usage(records):
    total = {'input': 0, 'output': 0, 'total': 0, 'tasks': 0}
    seen = set()
    for record in records:
        tid = record['task_id']
        if tid in seen:
            continue
        seen.add(tid); total['tasks'] += 1
        for stage in record.get('stages', []):
            item = stage.get('model_result', {}).get('usage', {})
            if 'input_tokens' in item and 'output_tokens' in item:
                total['input'] += item['input_tokens']
                total['output'] += item['output_tokens']
            elif 'prompt_tokens' in item and 'completion_tokens' in item:
                total['input'] += item['prompt_tokens']
                total['output'] += item['completion_tokens']
    total['total'] = total['input'] + total['output']
    total['per_task'] = total['total'] / total['tasks'] if total['tasks'] else None
    return total


def score_study(path, solutions):
    task_ids = list(json.loads((path / 'STARTED.json').read_text()).get('task_ids', []))
    if not task_ids:
        challenge_path = next((p for p in path.rglob('challenges.json')), None)
        if challenge_path:
            task_ids = list(json.loads(challenge_path.read_text()))
    results = {}
    for arm in sorted(p for p in path.iterdir() if p.is_dir() and (p / 'GENERATION_FROZEN').exists()):
        submission = json.loads((arm / 'pilot/submission.json').read_text())
        if not task_ids:
            task_ids = list(submission)
        points = [0.0, 0.0]
        for tid in task_ids:
            rows = submission.get(tid, [])
            gold = solutions[tid]
            if len(rows) != len(gold):
                continue
            points[0] += sum(row.get('attempt_1') == target for row, target in zip(rows, gold)) / len(gold)
            points[1] += sum(any(row.get(key) == target for key in ('attempt_1', 'attempt_2'))
                             for row, target in zip(rows, gold)) / len(gold)
        records = json.loads((arm / 'pilot/records.json').read_text()).get('records', [])
        health_path = arm / 'DELIVERY_HEALTH.json'
        if health_path.exists():
            delivery_health = json.loads(health_path.read_text())
        else:
            recorded_tasks = {record.get('task_id') for record in records}
            failed_tasks = sorted({record.get('task_id') for record in records if record.get('error')})
            delivery_health = {
                'failed_tasks': failed_tasks,
                'recorded_tasks': len(recorded_tasks),
                'total_tasks': len(task_ids),
                'healthy': len(recorded_tasks) == len(task_ids) and not failed_tasks,
                'derived_from_records': True,
            }
        started = float((arm / 'GLOBAL_STARTED_UNIX').read_text())
        results[arm.name] = {
            'top1_points': points[0], 'top2_points': points[1], 'tasks': len(task_ids),
            'top1': points[0] / len(task_ids), 'top2': points[1] / len(task_ids),
            'startup_inclusive_seconds': parse_time(arm / 'GENERATION_FROZEN') - started,
            'tokens': usage(records),
            'delivery_health': delivery_health,
            'submission_sha256': hashlib.sha256((arm / 'pilot/submission.json').read_bytes()).hexdigest(),
        }
    return results


def main():
    subprocess.run(['mountpoint', '-q', '/media/jcole75/8T'], check=True)
    solutions = json.loads(SOLUTIONS.read_text())
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    completed = {}
    while len(completed) < len(STUDIES):
        for panel, unit, slug in STUDIES:
            destination = ARCHIVE / panel
            summary = destination / 'summary.json'
            if summary.exists():
                completed[panel] = json.loads(summary.read_text())
                continue
            state = remote(f"systemctl show {shlex.quote(unit)} -p ActiveState -p Result --value")
            lines = state.stdout.splitlines()
            root = REMOTE_BASE + '/' + slug
            frozen = remote(f"test -f {shlex.quote(root + '/ALL_ARMS_FROZEN')}")
            cancelled = remote(f"test -f {shlex.quote(root + '/CANCELLED.json')}")
            if frozen.returncode != 0 and cancelled.returncode != 0:
                if lines and lines[0] == 'failed':
                    atomic_json(ARCHIVE / f'{panel}_FAILED.json', {'unit': unit, 'state': lines})
                continue
            # A service restart can leave a complete or partial rsync directory
            # before summary.json is written. Resume the immutable copy instead
            # of failing forever on the existing directory.
            destination.mkdir(exist_ok=True)
            subprocess.run(['rsync', '-a', '--bwlimit=20480', '-e', shlex.join(SSH),
                f'{HOST}:{REMOTE_BASE}/{slug}/', str(destination) + '/'], check=True)
            score_solutions = (
                json.loads(EVALUATION_SOLUTIONS.read_text())
                if panel.startswith(('seededeval', 'seededholdout'))
                else solutions
            )
            value = {'panel': panel, 'unit': unit, 'remote_slug': slug,
                'archived_unix': time.time(), 'labels_used_locally_only': True,
                'cancelled': cancelled.returncode == 0,
                'arms': score_study(destination, score_solutions)}
            atomic_json(summary, value)
            completed[panel] = value
        atomic_json(STATUS, {'observed_unix': time.time(), 'archive': str(ARCHIVE),
            'completed_studies': completed, 'expected_studies': [x[0] for x in STUDIES]})
        if len(completed) < len(STUDIES):
            time.sleep(30)
    atomic_json(ARCHIVE / 'CURRENT_FRONTIER.json', {'completed_unix': time.time(),
        'studies': completed, 'target': {'top1_points': 14, 'seconds': 990},
        'labels_used_locally_only': True})


if __name__ == '__main__':
    main()
