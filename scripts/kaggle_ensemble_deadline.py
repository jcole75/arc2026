"""Bound owned solver process trees; retain already committed submissions.

This module is embedded verbatim in the NVARC/Giotto notebook. It does not
signal the notebook process or processes outside the launched solver tree.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import time

import psutil


def run_bounded_stage(argv, *, deadline, cwd=None, env=None, progress=None,
                      poll_seconds=1.0, grace_seconds=30.0, receipt_path=None):
    started = time.time()
    # Convert the shared wall deadline once so clock adjustments cannot extend
    # an already running stage. The caller reserves notebook-finalization time.
    remaining = float(deadline) - started
    report = {'argv': list(argv), 'deadline': float(deadline), 'started': started,
              'timed_out': remaining <= 0, 'returncode': None, 'status': 'skipped',
              'observed_descendants': [], 'survivors': []}
    if remaining <= 0:
        _save_receipt(receipt_path, report)
        return report
    stop = time.monotonic() + remaining
    process = subprocess.Popen(argv, cwd=cwd, env=env, start_new_session=True)
    root = psutil.Process(process.pid)
    known = {}

    def observe():
        # Keep identities for grandchildren that detach into a new session or
        # outlive their immediate parent. psutil checks PID reuse on signals.
        for owner in [root, *list(known.values())]:
            try:
                for child in owner.children(recursive=True):
                    known[(child.pid, child.create_time())] = child
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

    def active():
        live = []
        for child in known.values():
            try:
                if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                    live.append(child)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return live

    def signal_owned(sig):
        observe()
        # The session created above is exclusively owned by this invocation.
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        # Also include descendants that deliberately started another session.
        for child in active():
            try:
                child.send_signal(sig)
            except psutil.NoSuchProcess:
                pass

    try:
        while process.poll() is None:
            observe()
            if time.monotonic() >= stop:
                report['timed_out'] = True
                break
            if progress is not None:
                progress()
            time.sleep(min(max(0.05, poll_seconds), max(0, stop - time.monotonic())))
    finally:
        observe()
        if process.poll() is None or active():
            signal_owned(signal.SIGTERM)
            grace_end = time.monotonic() + max(0, grace_seconds)
            while time.monotonic() < grace_end and (process.poll() is None or active()):
                observe()
                time.sleep(min(0.1, max(0, grace_end - time.monotonic())))
            # Re-scan while the root is still known; SIGKILL also covers workers
            # that ignored termination or were created during shutdown.
            signal_owned(signal.SIGKILL)
        try:
            report['returncode'] = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            report['survivors'].append(process.pid)
        live = active()
        if live:
            _, live = psutil.wait_procs(live, timeout=5)
        report['survivors'].extend(p.pid for p in live if p.status() != psutil.STATUS_ZOMBIE)
        report['observed_descendants'] = sorted({key[0] for key in known})
        report['finished'] = time.time()
        report['elapsed_seconds'] = report['finished'] - started
        report['status'] = 'deadline' if report['timed_out'] else 'finished'
        _save_receipt(receipt_path, report)
    # Never start a later GPU stage while an earlier owned process is stuck.
    if report['survivors']:
        raise RuntimeError('Owned solver processes survived SIGKILL: ' + repr(report['survivors']))
    return report


def _save_receipt(path, report):
    if path is not None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, sort_keys=True) + '\n')
        temporary.replace(target)
    print('Bounded solver stage:', json.dumps(report, sort_keys=True), flush=True)
