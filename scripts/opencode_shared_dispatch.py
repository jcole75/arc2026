"""Backfill a bounded, cross-process pool without changing solver budgets.

An admission remains leased until its caller durably publishes the result.
The pool sees only owner identifiers; it never receives predictions or scores.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import time
from opencode_shared_slots import SlotOwner


def dispatch_shared_jobs(*, jobs, endpoints, pool, owner, evaluate, publish,
                         stop_at=float('inf'), abort=lambda: None):
    """Run whole tasks and release their slots only after ``publish`` returns.

``publish(job, records, endpoint, timing, error)`` must persist a canonical
checkpoint. Acquisition is nonblocking: pending work in another process can
fill any free slot while this process waits for its own slow tasks. A failed
publication aborts owned solvers before releasing their remaining leases.
The deadline controls new admissions, never the lifetime of an admitted task.
"""
    if not endpoints:
        raise ValueError('shared dispatch requires at least one endpoint')
    pending = list(jobs)
    queued_unix = time.time()
    available = list(endpoints)
    active = {}
    executor = ThreadPoolExecutor(max_workers=len(endpoints))
    failed = True
    try:
        while active or (pending and time.time() < stop_at):
            while pending and available and time.time() < stop_at:
                job = pending[0]
                lease = pool.try_acquire(SlotOwner(**{**owner, 'task_id': str(job['task_id'])}))
                if lease is None:
                    break
                endpoint = available.pop(0)
                timing = {'queued_unix': queued_unix, 'admitted_unix': time.time()}
                try:
                    future = executor.submit(evaluate, job, endpoint)
                except BaseException:
                    lease.release()
                    raise
                pending.pop(0)
                active[future] = (job, endpoint, lease, timing)
            if not active:
                if pending and time.time() < stop_at:
                    time.sleep(0.05)
                continue
            completed, _ = wait(active, timeout=0.05, return_when=FIRST_COMPLETED)
            for future in completed:
                job, endpoint, lease, timing = active[future]
                timing['finished_unix'] = time.time()
                timing['queue_wait_seconds'] = timing['admitted_unix'] - queued_unix
                timing['active_seconds'] = timing['finished_unix'] - timing['admitted_unix']
                records, error = None, None
                try:
                    records = future.result()
                except Exception as exc:
                    error = exc
                # Keep the lease in active until publication succeeds, so the
                # failure cleanup also handles exceptions in this callback.
                publish(job, records, endpoint, timing, error)
                lease.release()
                del active[future]
                available.append(endpoint)
        failed = False
        return {'unadmitted_task_ids': [str(job['task_id']) for job in pending],
                'queue_initialized_unix': queued_unix,
                'queue_wait_basis': 'all_jobs_enqueued_at_dispatch_start'}
    finally:
        try:
            if failed:
                abort()
        finally:
            # Do not free slots while a native child might still be running.
            # The caller's abort first terminates its owned process groups.
            executor.shutdown(wait=True, cancel_futures=True)
            for _, _, lease, _ in active.values():
                lease.release()
