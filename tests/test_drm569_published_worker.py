"""CPU-only concurrency checks of the archived worker, not GPU equivalence."""
import ast
import copy
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


RUNTIME = Path('/media/jcole75/8T/arc2026-runs/drm569_local_reproduction_20260904/runtime/kaggle_drm_runner.py')


@pytest.mark.parametrize('failed_group', [None, 'group_2'])
def test_four_workers_preserve_completed_rows(failed_group):
    tree = ast.parse(RUNTIME.read_text())
    worker = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == 'gpu_worker')
    jobs = queue.Queue()
    cohorts = [SimpleNamespace(label=f'group_{i}', task_ids=[f'task_{i}'])
               for i in range(12)]
    for cohort in cohorts:
        jobs.put(cohort)
    report = {'cohorts': {c.label: {'status': 'pending'} for c in cohorts}}
    merged = {c.task_ids[0]: 'fallback' for c in cohorts}
    writes = []
    barrier = threading.Barrier(4)
    counts = {}
    lock = threading.Lock()

    def run(cohort, **kwargs):
        with lock:
            counts[cohort.label] = counts.get(cohort.label, 0) + 1
        if int(cohort.label.split('_')[1]) < 4:
            barrier.wait(timeout=5)
        time.sleep(0.001 * (int(cohort.label.split('_')[1]) % 3))
        if cohort.label == failed_group:
            raise RuntimeError('injected failure')
        return {cohort.task_ids[0]: cohort.label}, {'status': 'complete', 'task_count': 1}

    class DeadlineReached(Exception):
        pass

    env = dict(queue=queue, work_queue=jobs, deadline=0, cohorts=cohorts,
               args=SimpleNamespace(minimum_group_seconds=0, deadline_buffer_seconds=0, root=None),
               _remaining_seconds=lambda _: 100, DeadlineReached=DeadlineReached,
               state_lock=threading.Lock(), data_build_lock=threading.Lock(),
               run_report=report, report_path='report', submission_path='submission',
               _atomic_write_json=lambda path, obj: writes.append((path, copy.deepcopy(obj))),
               _prepare_cohort_data=lambda *a, **k: {}, challenges_path=None,
               source_sha256=None, cohort_run_specs={c.label: {} for c in cohorts},
               cohort_max_steps={c.label: 1 for c in cohorts}, run_cohort=run,
               checkpoint=None, challenges=merged, all_challenges=merged,
               merged_submission=merged, validate_submission=lambda *a: None,
               time=time, started=time.monotonic(), _format_duration=str)
    exec(compile(ast.Module(body=[worker], type_ignores=[]), str(RUNTIME), 'exec'), env)
    threads = [threading.Thread(target=env['gpu_worker'], args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert jobs.unfinished_tasks == 0
    assert counts == {c.label: 1 for c in cohorts}
    for cohort in cohorts:
        failed = cohort.label == failed_group
        assert merged[cohort.task_ids[0]] == ('fallback' if failed else cohort.label)
        assert report['cohorts'][cohort.label]['status'] == ('failed' if failed else 'complete')
    previous = set()
    for path, snapshot in writes:
        if path == 'submission':
            complete = {k for k, v in snapshot.items() if v != 'fallback'}
            assert previous <= complete
            previous = complete
