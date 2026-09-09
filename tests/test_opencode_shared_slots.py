from __future__ import annotations

from collections.abc import Iterable
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import time

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.opencode_shared_slots import (
    PoolConfigError,
    SharedSlotPool,
    SlotAcquireCancelled,
    SlotOwner,
)


MODEL = "qwen38-nvfp4"
SERVER = "sha256:" + "a" * 64


def _pool(root: Path, capacity: int = 2, *, model: str = MODEL, server: str = SERVER) -> SharedSlotPool:
    return SharedSlotPool(
        root,
        pool_id="shared-test-pool",
        capacity=capacity,
        model_identity=model,
        server_fingerprint=server,
    )


def _owner(index: int) -> SlotOwner:
    return SlotOwner("run-test", "arm-a", f"task-{index}")


def _child_hold(
    root: str,
    index: int,
    active: mp.Value,
    maximum: mp.Value,
    active_lock: mp.Lock,
    completed: mp.Queue,
    hold_seconds: float,
) -> None:
    try:
        pool = _pool(Path(root), capacity=2)
        with pool.acquire(_owner(index), deadline=time.monotonic() + 8.0):
            with active_lock:
                active.value += 1
                maximum.value = max(maximum.value, active.value)
            time.sleep(hold_seconds)
            with active_lock:
                active.value -= 1
        pool.close()
        completed.put(("ok", index))
    except BaseException as exc:
        completed.put(("error", index, repr(exc)))
        raise


def _child_slow(
    root: str,
    acquired: mp.Event,
    release: mp.Event,
    completed: mp.Queue,
) -> None:
    try:
        pool = _pool(Path(root), capacity=2)
        lease = pool.acquire(SlotOwner("run-test", "slow", "slow-task"), deadline=time.monotonic() + 8.0)
        acquired.set()
        release.wait(8.0)
        lease.release()
        pool.close()
        completed.put(("slow-released", time.monotonic()))
    except BaseException as exc:
        completed.put(("error", "slow", repr(exc)))
        raise


def _child_short(
    root: str,
    acquired: mp.Event,
    completed: mp.Queue,
) -> None:
    try:
        pool = _pool(Path(root), capacity=2)
        with pool.acquire(SlotOwner("run-test", "short", "short-task"), deadline=time.monotonic() + 8.0):
            acquired.set()
            time.sleep(0.25)
        completed.put(("short-released", time.monotonic()))
        pool.close()
    except BaseException as exc:
        completed.put(("error", "short", repr(exc)))
        raise


def _child_waiter(
    root: str,
    acquired: mp.Event,
    release: mp.Event,
    completed: mp.Queue,
) -> None:
    try:
        pool = _pool(Path(root), capacity=2)
        lease = pool.acquire(SlotOwner("run-test", "waiter", "waiter-task"), deadline=time.monotonic() + 8.0)
        observed = time.monotonic()
        acquired.set()
        completed.put(("waiter-acquired", observed))
        release.wait(8.0)
        lease.release()
        pool.close()
    except BaseException as exc:
        completed.put(("error", "waiter", repr(exc)))
        raise


def _child_killed(root: str, acquired: mp.Event) -> None:
    pool = _pool(Path(root), capacity=1)
    lease = pool.acquire(SlotOwner("run-test", "killed", "killed-task"), deadline=time.monotonic() + 8.0)
    assert lease.slot_id == "slot-0000"
    acquired.set()
    os.kill(os.getpid(), signal.SIGKILL)


def _assert_children_clean(processes: Iterable[mp.Process], timeout: float = 10.0) -> None:
    for process in processes:
        process.join(timeout)
        if process.is_alive():
            process.kill()
            process.join(timeout)
        assert process.exitcode == 0


def test_global_capacity_and_slot_events_are_cross_process_bounded(tmp_path):
    context = mp.get_context("fork")
    active = context.Value("i", 0)
    maximum = context.Value("i", 0)
    active_lock = context.Lock()
    completed = context.Queue()
    processes = [
        context.Process(
            target=_child_hold,
            args=(str(tmp_path), index, active, maximum, active_lock, completed, 0.08),
        )
        for index in range(6)
    ]
    # The parent creates the immutable identity before children race to open it.
    pool = _pool(tmp_path, capacity=2)
    pool.close()
    for process in processes:
        process.start()
    rows = [completed.get(timeout=10) for _ in processes]
    _assert_children_clean(processes)
    assert all(row[:1] == ("ok",) for row in rows)
    assert maximum.value == 2
    events = [
        json.loads(line)
        for path in (tmp_path / "events").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert sum(event["event"] == "acquired" for event in events) == 6
    assert sum(event["event"] == "released" for event in events) == 6
    assert all("query_labels" not in event and "answer" not in event for event in events)


def test_backfill_acquires_released_slot_before_slow_peer_finishes(tmp_path):
    context = mp.get_context("fork")
    slow_acquired = context.Event()
    short_acquired = context.Event()
    waiter_acquired = context.Event()
    slow_release = context.Event()
    waiter_release = context.Event()
    completed = context.Queue()
    pool = _pool(tmp_path, capacity=2)
    pool.close()
    slow = context.Process(target=_child_slow, args=(str(tmp_path), slow_acquired, slow_release, completed))
    short = context.Process(target=_child_short, args=(str(tmp_path), short_acquired, completed))
    waiter = context.Process(target=_child_waiter, args=(str(tmp_path), waiter_acquired, waiter_release, completed))
    slow.start()
    short.start()
    assert slow_acquired.wait(5.0)
    assert short_acquired.wait(5.0)
    waiter.start()
    short_released_kind, short_released = completed.get(timeout=8.0)
    assert short_released_kind == "short-released"
    assert waiter_acquired.wait(5.0)
    waiter_kind, waiter_observed = completed.get(timeout=5.0)
    assert waiter_kind == "waiter-acquired"
    assert waiter_observed >= short_released
    assert slow.is_alive(), "the slow peer must still hold its other slot during backfill"
    slow_release.set()
    waiter_release.set()
    _assert_children_clean([slow, short, waiter])


def test_exception_release_and_cloexec(tmp_path):
    pool = _pool(tmp_path, capacity=1)
    owner = SlotOwner("run-test", "arm-a", "exception-task")
    with pytest.raises(RuntimeError, match="expected"), pool.acquire(owner):
        assert fcntl.fcntl(pool.try_acquire.__self__._pool_lock_fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC
        raise RuntimeError("expected")
    lease = pool.try_acquire(SlotOwner("run-test", "arm-a", "after-exception"))
    assert lease is not None
    assert fcntl.fcntl(lease.fileno, fcntl.F_GETFD) & fcntl.FD_CLOEXEC
    lease.release()
    pool.close()


def test_killed_owner_releases_flock_capacity(tmp_path):
    context = mp.get_context("fork")
    acquired = context.Event()
    pool = _pool(tmp_path, capacity=1)
    pool.close()
    process = context.Process(target=_child_killed, args=(str(tmp_path), acquired))
    process.start()
    assert acquired.wait(5.0)
    process.join(5.0)
    assert process.exitcode == -signal.SIGKILL
    replacement = _pool(tmp_path, capacity=1)
    deadline = time.monotonic() + 3.0
    lease = None
    while lease is None and time.monotonic() < deadline:
        lease = replacement.try_acquire(SlotOwner("run-test", "replacement", "replacement-task"))
        if lease is None:
            time.sleep(0.02)
    assert lease is not None
    lease.release()
    replacement.close()


def test_config_mismatch_and_owner_label_fields_fail_closed(tmp_path):
    pool = _pool(tmp_path, capacity=2)
    pool.close()
    with pytest.raises(PoolConfigError, match="capacity"):
        _pool(tmp_path, capacity=3)
    with pytest.raises(PoolConfigError, match="model_identity"):
        _pool(tmp_path, model="different-model")
    with pytest.raises(PoolConfigError, match="server_fingerprint"):
        _pool(tmp_path, server="sha256:" + "b" * 64)
    with pytest.raises(ValueError, match="unsupported fields"):
        SlotOwner.from_value({"run_id": "r", "arm": "a", "task_id": "t", "query_labels": False})


def test_wait_cancellation_is_logged_without_task_timeout(tmp_path):
    pool = _pool(tmp_path, capacity=1)
    held = pool.try_acquire(SlotOwner("run-test", "holder", "held-task"))
    assert held is not None
    checks = {"count": 0}

    def cancel() -> bool:
        checks["count"] += 1
        return checks["count"] >= 2

    with pytest.raises(SlotAcquireCancelled):
        pool.acquire(
            SlotOwner("run-test", "waiting", "waiting-task"),
            cancel=cancel,
            deadline=time.monotonic() + 3.0,
            poll_interval=0.01,
        )
    held.release()
    pool.close()
    events = [
        json.loads(line)
        for path in (tmp_path / "events").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert {event["event"] for event in events} >= {"acquired", "wait_started", "wait_cancelled", "released"}
