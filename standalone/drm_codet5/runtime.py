"""One process per GPU, explicit cohort budgets, and durable partial results."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from ensemble import atomic_json, challenge_only, fingerprint, make_submission


def is_rerun(environ=None):
    env = os.environ if environ is None else environ
    return str(env.get('KAGGLE_IS_COMPETITION_RERUN', '')).lower() in ('1', 'true', 'yes')


def load_challenges(config):
    # The hidden rerun always selects the actual competition challenge file.
    hidden = is_rerun()
    path = config['hidden_challenges'] if hidden else config['visible_challenges']
    challenges = challenge_only(json.loads(Path(path).read_text()))
    limit = 0 if hidden else int(config['visible_task_limit'])
    if limit:
        challenges = dict(list(challenges.items())[:limit])
    return challenges, {'challenge_path': str(path), 'hidden_rerun': hidden,
                        'challenge_sha256': fingerprint(challenges),
                        'query_labels_available': False}


def create_jobs(challenges, config, root, deadline):
    """Interleave model cohorts so one family cannot consume the whole queue."""
    by_model = []
    enabled = [name for name in config['priority'] if config['models'][name]['enabled']]
    for name in enabled:
        settings = {k: v for k, v in config['models'][name].items() if k != 'enabled'}
        size = int(settings['group_size'])
        if size < 1:
            raise ValueError('group_size must be positive')
        tasks = list(challenges)
        jobs = []
        for index, start in enumerate(range(0, len(tasks), size)):
            subset = {key: challenges[key] for key in tasks[start:start + size]}
            job_dir = root / name / f'cohort_{index:04d}'
            job_dir.mkdir(parents=True, exist_ok=True)
            payload = {'model': name, 'settings': settings, 'challenges': subset,
                       'deadline': deadline, 'output_dir': str(job_dir),
                       'query_labels_available': False,
                       'challenge_sha256': fingerprint(subset)}
            atomic_json(job_dir / 'job.json', payload)
            jobs.append(job_dir)
        by_model.append(jobs)
    return [jobs[index] for index in range(max(map(len, by_model), default=0))
            for jobs in by_model if index < len(jobs)]


def read_candidates(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def collect(jobs):
    predictions = {}
    for job_dir in jobs:
        model = job_dir.parent.name
        predictions.setdefault(model, {}).update(read_candidates(job_dir / 'candidates.json'))
    return predictions


def run(config):
    import torch
    root = Path(config['output_dir']).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'manifest.json').exists():
        raise FileExistsError(f'Use a fresh output directory: {root}')
    challenges, manifest = load_challenges(config)
    active = [name for name in config['priority'] if config['models'][name]['enabled']]
    if not active:
        raise ValueError('Enable at least one model')
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required; CPU fallback is disabled')
    device_count = torch.cuda.device_count()
    if device_count < int(config.get('minimum_gpus', 1)):
        raise RuntimeError(f'Expected at least {config["minimum_gpus"]} GPUs, got {device_count}')
    # Respect a caller's visibility mask when constructing child masks.
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    devices = visible.split(',') if visible else list(map(str, range(device_count)))
    devices = devices[:min(device_count, int(config['max_gpus']))]
    started = time.monotonic()
    deadline = started + float(config['runtime_seconds']) - float(config['finalize_seconds'])
    if deadline <= started:
        raise ValueError('Runtime must exceed finalization reserve')
    manifest.update(config=config, started_unix=time.time(), devices=devices,
                    task_count=len(challenges), query_count=sum(len(t['test']) for t in challenges.values()))
    atomic_json(root / 'manifest.json', manifest)
    jobs = create_jobs(challenges, config, root, deadline)
    pending, running, finished = list(jobs), {}, []

    def persist():
        submission, coverage = make_submission(challenges, collect(jobs), active,
                                               config['weights'], config['selection'],
                                               config.get('candidate_limit', 2))
        atomic_json(Path(config['submission_path']), submission)
        atomic_json(root / 'coverage.json', coverage)
        return coverage

    def stop(process):
        # Children own only this cohort; terminate the process group we created.
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()

    persist()
    last_update = 0.0
    try:
        while pending or running:
            now = time.monotonic()
            if now >= deadline:
                for device, (process, job_dir, log) in list(running.items()):
                    stop(process)
                    log.close()
                    finished.append({'job': str(job_dir), 'status': 'deadline', 'returncode': process.returncode})
                    del running[device]
                break
            for device in devices:
                if device in running or not pending:
                    continue
                job_dir = pending.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device,
                           TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2',
                           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
                log = (job_dir / 'worker.log').open('w')
                process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                                            '--job', str(job_dir / 'job.json')],
                                           env=env, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                running[device] = (process, job_dir, log)
                print(f'[start] {job_dir.parent.name}/{job_dir.name} GPU={device}', flush=True)
            for device, (process, job_dir, log) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                status = 'complete' if code == 0 and (job_dir / 'COMPLETE').exists() else 'failed'
                finished.append({'job': str(job_dir), 'status': status, 'returncode': code})
                del running[device]
                print(f'[{status}] {job_dir.parent.name}/{job_dir.name} code={code}', flush=True)
                persist()
            if now - last_update >= 30:
                coverage = persist()
                print(f'[progress] jobs={len(finished)}/{len(jobs)} '
                      f'predicted={coverage["predicted"]}/{coverage["queries"]} '
                      f'deadline_left={max(0, deadline-now):.0f}s', flush=True)
                last_update = now
            time.sleep(1)
    finally:
        for process, _, log in running.values():
            stop(process)
            log.close()
        coverage = persist()
        report = {'jobs': finished, 'unstarted': [str(p) for p in pending],
                  'runtime_seconds': time.monotonic() - started, 'coverage': coverage,
                  'status': 'complete' if len(finished) == len(jobs)
                            and all(j['status'] == 'complete' for j in finished)
                            and coverage['fallback'] == 0 else 'partial'}
        atomic_json(root / 'run_report.json', report)
    if config.get('strict_smoke') and not manifest['hidden_rerun'] and report['status'] != 'complete':
        raise RuntimeError('Smoke incomplete; inspect run_report.json and worker logs')
    return report


def worker(job_file):
    job = json.loads(Path(job_file).read_text())
    root = Path(job['output_dir'])
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Assigned CUDA device unavailable; refusing CPU fallback')
        challenges = challenge_only(job['challenges'])
        if fingerprint(challenges) != job['challenge_sha256']:
            raise ValueError('Challenge hash changed')
        if job['model'].startswith('drm'):
            from drm_engine import run_drm
            candidates = run_drm(challenges, job['settings'], str(root), job['deadline'])
        else:
            from codet5_engine import run_codet5
            candidates = run_codet5(challenges, job['settings'], str(root), job['deadline'])
        atomic_json(root / 'candidates.json', candidates)
        if time.monotonic() >= job['deadline']:
            raise TimeoutError('Worker deadline reached')
        expected = sum(len(t['test']) for t in challenges.values())
        _, coverage = make_submission(challenges, {job['model']: candidates},
                                     [job['model']], {}, 'one_each')
        if coverage['predicted'] != expected:
            raise RuntimeError(f'Worker emitted only {coverage["predicted"]}/{expected} predictions')
        (root / 'COMPLETE').write_text('All queries have model predictions.\n')
    except Exception as exc:
        atomic_json(root / 'failure.json', {'type': type(exc).__name__, 'message': str(exc),
                                          'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    worker(parser.parse_args().job)
