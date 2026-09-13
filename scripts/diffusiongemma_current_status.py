#!/usr/bin/env python3
"""Read-only, live GH200 status for the owned DiffusionGemma training queue."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess


REMOTE = r'''
import datetime
import json
from pathlib import Path
import subprocess

base = Path('/lambda/nfs/east-3/arc2026-drm/runs')
jobs = [
    ('exact2_stop_ablation5', 'In-sample DiffusionGemma adaptive-stop ablation, five training episodes', 'opencode_diffusiongemma_exact2_stop_ablation5_20260913', 'arc-diffusiongemma-exact2-stop-ablation5-20260913', 'output'),
    ('visible_ttt_paired3', 'ARC-1.5 visible-pair TTT, three tasks, paired 256-candidate arms', 'opencode_diffusiongemma_visible_ttt_paired3_20260913', 'arc-diffusiongemma-visible-ttt-paired3-20260913', 'output'),
    ('visible_ttt_batch', 'Visible-pair TTT optimizer microbatch sweep', 'opencode_diffusiongemma_visible_ttt_batch_r3_20260913', 'arc-diffusiongemma-visible-ttt-batch-r3-20260913', 'output'),
    ('direct_train', 'Direct-grid SFT, four epochs', 'opencode_diffusiongemma_direct_allfamilies2_4ep_20260913', 'arc-diffusiongemma-direct-allfamilies2-4ep-20260913', 'train_run'),
    ('direct_eval', 'Direct-grid ARC-2 holdout15 smoke, no TTT', 'opencode_diffusiongemma_direct_allfamilies2_eval_holdout15_20260913', 'arc-diffusiongemma-direct-allfamilies2-eval15-20260913', 'generation'),
    ('code_batch_benchmark', 'Code generator batch-size benchmark, GH200', 'opencode_diffusiongemma_code_batch_benchmark_20260913', 'arc-diffusiongemma-code-batch-benchmark-20260913', 'benchmark'),
    ('code_expanded_train', 'Verified expanded code SFT, 847 fitting rows, four epochs', 'opencode_diffusiongemma_code_verified_expanded_4ep_20260913', 'arc-diffusiongemma-code-verified-expanded-4ep-20260913', 'train_run'),
    ('code_expanded_arc1_eval', 'Expanded code search, 256 samples/task on disjoint ARC-1 eval15', 'opencode_diffusiongemma_code_expanded_arc1eval15_20260913', 'arc-diffusiongemma-code-expanded-arc1eval15-20260913', 'generation'),
    ('direct_arc15_batch', 'Direct-grid ARC-1.5 clean15 batch sweep (median and longest prompt)', 'opencode_diffusiongemma_direct_arc15_batch_20260913', 'arc-diffusiongemma-direct-arc15-batch-20260913', 'benchmark'),
    ('direct_arc15_multisample', 'Direct-grid ARC-1.5 clean15, 256 samples/task after batch selection', 'opencode_diffusiongemma_direct_arc15_multisample256_20260913', 'arc-diffusiongemma-direct-arc15-multisample-20260913', 'generation'),
    ('direct_insample_reconstruction', 'Direct-grid in-sample reconstruction diagnostic, 16 samples/item on 15 training items', 'opencode_diffusiongemma_direct_insample_recon15_20260913', 'arc-diffusiongemma-direct-insample-recon15-20260913', 'generation'),
    ('direct_eos_train_batch', 'EOS-filled direct-grid SFT training microbatch benchmark, short and long prompts', 'opencode_diffusiongemma_direct_eos_batch_20260913', 'arc-diffusiongemma-direct-eos-batch-20260913', 'benchmark'),
    ('direct_eos_batch2_stress', 'EOS-filled direct-grid SFT batch-2 stress, 50 steps on longest prompt', 'opencode_diffusiongemma_direct_eos_batch2_stress_20260913', 'arc-diffusiongemma-direct-eos-batch2-stress-20260913', 'stress'),
    ('direct_eos_exact2_smoke', 'EOS-filled SFT exact-length batch-2 correctness smoke', 'opencode_diffusiongemma_direct_eos_exact2_smoke_20260913', 'arc-diffusiongemma-direct-eos-exact2-smoke-20260913', 'train_run'),
    ('direct_eos_exact2_train', 'EOS-filled direct-grid SFT, exact-length pairs, four epochs', 'opencode_diffusiongemma_direct_eos_exact2_4ep_20260913', 'arc-diffusiongemma-direct-eos-exact2-train-20260913', 'train_run'),
    ('direct_eos_exact2_reconstruction', 'Exact-length SFT in-sample reconstruction gate, 16 samples/item on 15 training items', 'opencode_diffusiongemma_direct_eos_exact2_recon15_20260913', 'arc-diffusiongemma-direct-eos-exact2-recon15-20260913', 'generation'),
    ('code_insample5_256', 'Expanded-code SFT in-sample fit gate, 256 samples/item on five training episodes', 'opencode_diffusiongemma_code_insample5_256_20260913', 'arc-diffusiongemma-code-insample5-256-20260913', 'generation'),
    ('direct_eos_exact2_lossdiag', 'Exact-length direct SFT content-versus-EOS training loss, 15 items', 'opencode_diffusiongemma_direct_eos_exact2_lossdiag15_20260913', 'arc-diffusiongemma-direct-eos-exact2-lossdiag15-20260913', 'output'),
    ('code_verified_train', 'Verified all-width code SFT, four epochs', 'opencode_diffusiongemma_code_verified_allwidths_4ep_20260913', 'arc-diffusiongemma-code-verified-allwidths-4ep-20260913', 'train_run'),
    ('code_clean_arc1_eval', 'Clean code search, 256 samples/task on disjoint ARC-1 eval15', 'opencode_diffusiongemma_code_clean_arc1eval15_20260913', 'arc-diffusiongemma-code-clean-arc1eval15-20260913', 'generation'),
    ('code_train', 'Original code SFT, mixed short-grid encoding', 'opencode_diffusiongemma_code_shortfull_4ep_20260913', 'arc-diffusiongemma-code-shortfull-4ep-20260913', 'train_run'),
    ('code_eval', 'Original code, one-sample ARC-2 smoke', 'opencode_diffusiongemma_code_shortfull_eval_holdout15_20260913', 'arc-diffusiongemma-code-shortfull-eval15-20260913', 'generation'),
    ('code_multisample', 'Code generation, 256 samples/task on ARC-2 holdout15', 'opencode_diffusiongemma_code_multisample256_holdout15_20260913', 'arc-diffusiongemma-code-multisample256-20260913', 'generation'),
    ('code_arc1_multisample', 'Code generation, 256 samples/task on source-disjoint ARC-1 eval15', 'opencode_diffusiongemma_code_multisample256_arc1_eval15_20260913', 'arc-diffusiongemma-code-multisample256-arc1eval15-20260913', 'generation'),
]

def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None

def queue_live(root):
    queue_services = {
        'opencode_diffusiongemma_exact2_stop_ablation5_20260913':
            'arc-diffusiongemma-exact2-stop-ablation5-20260913.service',
        'opencode_diffusiongemma_direct_eos_exact2_recon15_20260913':
            'arc-diffusiongemma-direct-eos-exact2-recon15-queue-20260913.service',
        'opencode_diffusiongemma_code_insample5_256_20260913':
            'arc-diffusiongemma-code-insample5-256-queue-20260913.service',
        'opencode_diffusiongemma_direct_eos_exact2_lossdiag15_20260913':
            'arc-diffusiongemma-direct-eos-exact2-lossdiag15-queue-20260913.service',
    }
    service = queue_services.get(root.name)
    if service:
        state = subprocess.run(['systemctl', '--user', 'is-active', service],
                               text=True, capture_output=True, timeout=5)
        return state.stdout.strip() == 'active'
    try:
        pid = int((root / 'QUEUE_PID').read_text().strip())
        command = (Path('/proc') / str(pid) / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
        cwd = (Path('/proc') / str(pid) / 'cwd').resolve()
        owner = (base / 'opencode_diffusiongemma_direct_arc15_batch_20260913'
                 if root.name == 'opencode_diffusiongemma_direct_arc15_multisample256_20260913'
                 else root)
        return str(owner / 'queue.sh') in command or (
            cwd == owner and 'bash queue.sh' in command)
    except (OSError, ValueError):
        return False

def docker_state(container):
    proc = subprocess.run(['sudo', '-n', 'docker', 'inspect', '--format', '{{json .State}}', container],
                          text=True, capture_output=True, timeout=5)
    if proc.returncode:
        return None
    try:
        return json.loads(proc.stdout)
    except ValueError:
        return None

result = []
for key, title, run_id, container, output_name in jobs:
    root = base / run_id
    out = root / output_name
    docker = docker_state(container)
    live = queue_live(root)
    done = (out / 'COMPLETED').is_file()
    blocked = (root / 'QUEUE_BLOCKED').is_file()
    paused = (root / 'PAUSED').is_file()
    if done and (docker is None or docker.get('Status') == 'exited' and docker.get('ExitCode') == 0):
        status = 'completed'
    elif docker and docker.get('Running'):
        status = 'running'
    elif blocked or docker and docker.get('Status') == 'exited' and docker.get('ExitCode') != 0:
        status = 'failed'
    elif paused:
        status = 'paused'
    elif live:
        status = 'queued'
    elif (root / 'QUEUED').is_file():
        status = 'queued'
    else:
        status = 'prepared' if root.is_dir() else 'missing'
    progress = {}
    if output_name == 'train_run':
        loss_path = out / 'LOSS.jsonl'
        if loss_path.is_file():
            try:
                lines = loss_path.read_text().splitlines()
                progress = json.loads(lines[-1]) if lines else {}
            except (OSError, ValueError):
                pass
        config = read_json(out / 'CONFIG.json') or {}
        progress = {k: progress.get(k) for k in ('epoch', 'step', 'elapsed_seconds', 'peak_gpu_gib') if progress.get(k) is not None}
        if config.get('accepted_rows') and config.get('epochs'):
            pairable = config.get('pairable_rows_each_epoch')
            if pairable is not None:
                progress['total_steps'] = (config['accepted_rows'] - pairable // 2) * config['epochs']
            else:
                progress['total_steps'] = config['accepted_rows'] * config['epochs']
    else:
        if key == 'visible_ttt_batch':
            benchmark = read_json(out / 'BENCHMARK.json') or {}
            progress['batch_sizes_tested'] = len({row.get('size') for row in benchmark.get('trials', [])})
            progress['selected_batch_size'] = benchmark.get('selected_batch_size')
            progress['planned_batch_sizes'] = [1, 2, 4]
        if key == 'visible_ttt_paired3':
            pilot = read_json(out / 'PROGRESS.json') or {}
            progress['completed_arms'] = len(pilot.get('arms', []))
            progress['planned_arms'] = 6
            progress['completed_samples'] = sum(
                sum(1 for _ in path.open()) for path in out.glob('task_*-*.jsonl'))
            progress['planned_samples'] = 1536
            order = [(task_id, arm) for task_id in ('task_93', 'task_72', 'task_14')
                     for arm in ('baseline', 'ttt512')]
            current_index = len(pilot.get('arms', []))
            if current_index < len(order):
                task_id, arm = order[current_index]
                progress['current_task'] = task_id
                progress['current_arm'] = arm
            else:
                task_id = arm = None
            if arm == 'ttt512':
                ttt = read_json(out / f'{task_id}-ttt-progress.json') or {}
                updates = ttt.get('updates', [])
                if updates:
                    progress['ttt_task'] = task_id
                    progress['ttt_updates'] = updates[-1]['update']
                    progress['ttt_planned_updates'] = 512
        if output_name == 'benchmark':
            receipt = read_json(out / 'BENCHMARK.json') or {}
            trials = receipt.get('trials', [])
            sizes = {trial.get('batch_size') for trial in trials
                     if isinstance(trial, dict) and trial.get('batch_size') is not None}
            progress['batch_sizes_tested'] = len(sizes) if sizes else len(trials)
            progress['selected_batch_size'] = receipt.get('selected_batch_size')
        plan = read_json(root / 'PLAN.json') or read_json(root / 'QUEUE_TEMPLATE.json') or {}
        if key == 'direct_eos_exact2_lossdiag':
            diagnostic = read_json(out / 'DIAGNOSTIC.json') or {}
            progress['completed_observations'] = len(diagnostic.get('observations', []))
            progress['planned_observations'] = plan.get('item_count', 0) * len(plan.get('corruption_levels', []))
        if output_name == 'benchmark':
            progress['batch_sizes_planned'] = len(plan.get('batch_sizes', []))
        if output_name == 'stress':
            progress['planned_steps'] = plan.get('steps')
            stress = read_json(out / 'PROGRESS.json') or {}
            progress['completed_steps'] = stress.get('completed_steps', 0)
            progress['peak_reserved_gib'] = stress.get('peak_reserved_gib')
        samples_each = plan.get('samples_per_task', plan.get('samples_per_item'))
        item_count = plan.get('task_count') or plan.get('item_count') or len(plan.get('task_ids', []))
        if samples_each and item_count:
            progress['completed_samples'] = 0
            progress['planned_samples'] = samples_each * item_count
            if key == 'direct_insample_reconstruction':
                progress['panel_tasks'] = item_count
        records = read_json(out / 'records.json')
        if isinstance(records, list):
            progress['completed_queries'] = len(records)
        multi = read_json(out / 'PROGRESS.json')
        if isinstance(multi, dict) and key != 'visible_ttt_paired3':
            progress['completed_samples'] = multi.get('samples_total', multi.get('completed_samples'))
            progress['planned_samples'] = multi.get('planned_samples')
            progress['last_batch_seconds'] = multi.get('last_batch_seconds')
            progress['last_batch_size'] = multi.get('last_batch_size', multi.get('batch_size'))
            if key == 'exact2_stop_ablation5':
                progress['current_item'] = multi.get('item_id')
                progress['current_arm'] = multi.get('arm')
                progress['panel_tasks'] = plan.get('item_count')
        panel = read_json(root / 'data/PANEL.json') or {}
        if isinstance(panel.get('task_ids'), list):
            progress['panel_tasks'] = len(panel['task_ids'])
        challenges = read_json(root / 'data/challenges.json')
        if isinstance(challenges, dict):
            progress['total_queries'] = sum(len(task.get('test', [])) for task in challenges.values())
            if key == 'visible_ttt_paired3':
                ids = plan.get('task_ids', [])
                progress['panel_tasks'] = len(ids)
                progress['total_queries'] = sum(len(challenges[task_id].get('test', []))
                                                for task_id in ids if task_id in challenges)
    result.append({'key': key, 'title': title, 'run_id': run_id, 'status': status,
                   'queue_process_live': live, 'container_status': docker.get('Status') if docker else None,
                   'container_exit_code': docker.get('ExitCode') if docker else None,
                   'progress': progress})
print(json.dumps({'schema': 'diffusiongemma-gh200-current-v1',
                  'observed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  'jobs': result}))
'''

HOST_SCORES = {
    'code_eval': Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-shortfull-eval-holdout15-20260913/HOST_SCORE.json'),
    'direct_eval': Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-allfamilies2-eval-holdout15-20260913/HOST_SCORE.json'),
    'code_arc1_multisample': Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-multisample256-arc1-eval15-20260913/HOST_SCORE.json'),
    'code_clean_arc1_eval': Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-clean-arc1eval15-20260913/HOST_SCORE.json'),
    'code_expanded_arc1_eval': Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-expanded-arc1eval15-20260913/HOST_SCORE.json'),
}

LIVE_SCORES = {
    'code_clean_arc1_eval': Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-clean-arc1eval15-20260913/LIVE_SCORE.json'),
    'code_expanded_arc1_eval': Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-expanded-arc1eval15-20260913/LIVE_SCORE.json'),
    'direct_arc15_multisample': Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-arc15-multisample256-20260913/LIVE_SCORE.json'),
}

HOST_SCORES['direct_arc15_multisample'] = Path(
    '/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-arc15-multisample256-20260913/HOST_FINAL_SCORE.json')
HOST_RECONSTRUCTION_DIAGNOSTIC = Path(
    '/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-insample-recon15-20260913/HOST_DIAGNOSTIC.json')
HOST_EXACT2_RECONSTRUCTION_DIAGNOSTIC = Path(
    '/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-eos-exact2-recon15-20260913/HOST_DIAGNOSTIC.json')
HOST_CODE_INSAMPLE5_DIAGNOSTIC = Path(
    '/media/jcole75/8T/arc2026-runs/diffusiongemma-code-insample5-256-20260913/HOST_DIAGNOSTIC.json')
HOST_VISIBLE_TTT_ROOT = Path(
    '/media/jcole75/8T/arc2026-runs/diffusiongemma-visible-ttt-paired3-20260913')
HOST_STOP_ABLATION_DIAGNOSTIC = Path(
    '/media/jcole75/8T/arc2026-runs/diffusiongemma-exact2-stop-ablation5-20260913/HOST_DIAGNOSTIC.json')


def diffusiongemma_current_snapshot() -> dict:
    try:
        proc = subprocess.run(
            ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
             '-i', '/home/jcole75/.ssh/tpu_key', 'ubuntu@192.222.56.189',
             'python3 -'],
            input=REMOTE, text=True, capture_output=True, timeout=18,
        )
        if proc.returncode:
            raise RuntimeError(f'SSH exit {proc.returncode}: {proc.stderr[-200:]}')
        snapshot = json.loads(proc.stdout)
        if snapshot.get('schema') != 'diffusiongemma-gh200-current-v1':
            raise ValueError('unexpected remote status schema')
        for job in snapshot.get('jobs', []):
            if job.get('key') == 'exact2_stop_ablation5' and HOST_STOP_ABLATION_DIAGNOSTIC.is_file():
                try:
                    diagnostic = json.loads(HOST_STOP_ABLATION_DIAGNOSTIC.read_text())
                    if (diagnostic.get('run_id') == job.get('run_id')
                            and diagnostic.get('not_an_arc_evaluation_score') is True):
                        job['host_stop_ablation'] = {
                            'item_count': diagnostic['previously_trained_item_count'],
                            'identical_paired_raw_outputs': diagnostic['identical_paired_raw_outputs'],
                            'paired_raw_outputs': diagnostic['paired_raw_outputs'],
                            'wall_seconds': diagnostic['wall_seconds'],
                            'arms': {arm: {key: value[key] for key in
                                     ('top1_exact', 'top2_exact', 'oracle_exact_at_16',
                                      'parsed_samples', 'same_shape_samples', 'curve')}
                                     for arm, value in diagnostic['arms'].items()},
                        }
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            if job.get('key') == 'visible_ttt_paired3':
                score_path = (HOST_VISIBLE_TTT_ROOT / 'HOST_FINAL_SCORE.json'
                              if (HOST_VISIBLE_TTT_ROOT / 'HOST_FINAL_SCORE.json').is_file()
                              else HOST_VISIBLE_TTT_ROOT / 'LIVE_SCORE.json')
                if score_path.is_file():
                    try:
                        pilot = json.loads(score_path.read_text())
                        if pilot.get('run_id') == job.get('run_id'):
                            job['host_ttt_pilot'] = {
                                'partial': pilot['partial'],
                                'arms': {arm: {key: value[key] for key in
                                        ('top1_query_hits', 'top2_query_hits',
                                         'oracle_at_256_query_hits', 'query_denominator',
                                         'samples', 'curve')}
                                         for arm, value in pilot['arms'].items()},
                            }
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
            if job.get('key') == 'code_insample5_256' and HOST_CODE_INSAMPLE5_DIAGNOSTIC.is_file():
                try:
                    diagnostic = json.loads(HOST_CODE_INSAMPLE5_DIAGNOSTIC.read_text())
                    if (diagnostic.get('run_id') == job.get('run_id')
                            and diagnostic.get('not_an_arc_evaluation_score') is True):
                        job['host_code_fit_diagnostic'] = {
                            key: diagnostic[key] for key in
                            ('item_count', 'sample_count', 'parseable_samples',
                             'training_verified_samples', 'items_with_verified_program')
                        }
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            reconstruction_path = {
                'direct_insample_reconstruction': HOST_RECONSTRUCTION_DIAGNOSTIC,
                'direct_eos_exact2_reconstruction': HOST_EXACT2_RECONSTRUCTION_DIAGNOSTIC,
            }.get(job.get('key'))
            if reconstruction_path and reconstruction_path.is_file():
                try:
                    diagnostic = json.loads(reconstruction_path.read_text())
                    if (diagnostic.get('run_id') == job.get('run_id')
                            and diagnostic.get('not_an_arc_evaluation_score') is True):
                        job['host_reconstruction_diagnostic'] = {
                            key: diagnostic[key] for key in
                            ('item_count', 'selected_top1_exact', 'selected_top2_exact', 'oracle_exact_at_16')
                        }
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            final_path = HOST_SCORES.get(job.get('key'))
            score_path = final_path if final_path and final_path.is_file() else LIVE_SCORES.get(job.get('key'))
            if score_path and score_path.is_file():
                try:
                    score = json.loads(score_path.read_text())
                    score_queries = score.get('query_count', score.get('query_denominator'))
                    score_tasks = score.get('task_count', len(score.get('task_ids', [])))
                    if (score.get('run_id') == job.get('run_id')
                            and score_tasks == 15
                            and score_queries == job.get('progress', {}).get('total_queries')):
                        job['host_score'] = {
                            'partial': score_path != final_path,
                            'top1_query_hits': score['top1_query_hits'],
                            'top2_query_hits': score['top2_query_hits'],
                            'query_count': score_queries,
                            'verified_samples': score.get('verified_samples', score.get('samples_seen')),
                            'planned_samples': score.get('planned_samples'),
                            'generation_seconds': score.get('generation_seconds'),
                            'curve': [
                                {'elapsed_seconds': point['elapsed_seconds_since_generator_start'],
                                 'top2_query_hits': point['top2_query_hits']}
                                for point in score.get('curve', [])
                                if isinstance(point, dict)
                                and isinstance(point.get('elapsed_seconds_since_generator_start'), (int, float))
                                and isinstance(point.get('top2_query_hits'), (int, float))
                            ],
                        }
                except (OSError, ValueError, KeyError, TypeError):
                    pass
        return snapshot
    except (OSError, subprocess.TimeoutExpired, RuntimeError, ValueError) as exc:
        return {'schema': 'diffusiongemma-gh200-current-v1', 'status': 'unavailable',
                'error': f'{type(exc).__name__}: {exc}', 'jobs': []}


if __name__ == '__main__':
    print(json.dumps(diffusiongemma_current_snapshot(), indent=2))
