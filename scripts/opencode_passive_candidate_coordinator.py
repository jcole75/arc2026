"""Single-writer coordination for completed-boundary host verification.

Model-stage callbacks enqueue immutable source bytes only.  CPU verifier workers
never write the submission, inspect query labels, or feed results to the model.
The outer scheduler owns ``drain`` and publishes its accepted bank atomically.
This is an opt-in building block; frozen runs do not instantiate it.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import math
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Lock
import time
from typing import Any, Callable

from scripts.opencode_passive_candidate_verification import verify_candidate_frozen


class PassiveCandidateCoordinator:
    def __init__(self, *, challenges: dict[str, dict[str, Any]], scratch_parent: Path,
                 cutoff_unix: float, max_workers: int, max_events: int,
                 timeout_seconds: float,
                 verifier: Callable[..., dict[str, Any]] = verify_candidate_frozen,
                 clock: Callable[[], float] = time.time) -> None:
        if not math.isfinite(cutoff_unix) or max_workers < 1 or max_events < 1:
            raise ValueError('finite cutoff and positive worker/event limits required')
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError('finite positive verification timeout required')
        self.challenges = challenges
        self.scratch_parent = scratch_parent
        self.cutoff_unix = cutoff_unix
        self.max_events = max_events
        self.timeout_seconds = timeout_seconds
        self.verifier = verifier
        self.clock = clock
        self.pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix='passive-verifier')
        self.inbox: Queue[tuple[str, bytes, dict[str, Any]]] = Queue(maxsize=max_events)
        self._overflow_lock = Lock()
        self.pending: dict[Future, dict[str, Any]] = {}
        self.seen: set[tuple[str, str, str, int, str]] = set()
        self.bank: list[dict[str, Any]] = []
        self.stats = {'observed': 0, 'queued': 0, 'duplicate': 0, 'over_limit': 0,
                      'submitted': 0, 'verified': 0, 'rejected': 0, 'worker_error': 0}

    def sink_for_task(self, task_id: str) -> Callable[[bytes, dict[str, Any]], None]:
        if task_id not in self.challenges:
            raise ValueError('candidate task is outside the pinned panel')

        def sink(source: bytes, event: dict[str, Any]) -> None:
            # The callback may run in a model-stream thread; do no CPU work here.
            try:
                self.inbox.put_nowait((task_id, source, dict(event)))
            except Full:
                with self._overflow_lock:
                    self.stats['over_limit'] += 1
        return sink

    def drain(self) -> bool:
        """Called by the outer single writer; return whether the bank grew."""
        while True:
            try:
                task_id, source, event = self.inbox.get_nowait()
            except Empty:
                break
            self.stats['observed'] += 1
            if self.clock() >= self.cutoff_unix:
                self.stats['rejected'] += 1
                continue
            if not isinstance(source, bytes) or not isinstance(event.get('fence_index'), int):
                self.stats['rejected'] += 1
                continue
            source_hash = hashlib.sha256(source).hexdigest()
            key = (task_id, str(event.get('message_id')), str(event.get('part_id')),
                   event['fence_index'], source_hash)
            if key in self.seen:
                self.stats['duplicate'] += 1
                continue
            self.seen.add(key)
            if len(self.seen) > self.max_events:
                self.stats['over_limit'] += 1
                continue
            if event.get('source_sha256') != source_hash:
                self.stats['rejected'] += 1
                continue
            self.stats['queued'] += 1
            future = self.pool.submit(
                self.verifier, source, source_sha256=source_hash,
                task=self.challenges[task_id], scratch_parent=self.scratch_parent,
                cutoff_unix=self.cutoff_unix, timeout_seconds=self.timeout_seconds,
            )
            self.pending[future] = {'task_id': task_id, **event}
            self.stats['submitted'] += 1
        grew = False
        for future in list(self.pending):
            if not future.done():
                continue
            event = self.pending.pop(future)
            try:
                receipt = future.result()
            except Exception:
                self.stats['worker_error'] += 1
                continue
            if receipt.get('status') not in ('verified', 'verified_partial'):
                self.stats['rejected'] += 1
                continue
            if self.clock() > self.cutoff_unix:
                self.stats['rejected'] += 1
                continue
            event['receipt'] = receipt
            self.bank.append(event)
            self.stats['verified'] += 1
            grew = True
        return grew

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
