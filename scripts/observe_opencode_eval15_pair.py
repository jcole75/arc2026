#!/usr/bin/env python3
"""Read-only local scoring and archival observer for a frozen paired policy."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import textwrap
import time
from urllib.parse import urlsplit


VLLM_METRICS_SCHEMA = 'opencode-vllm-runtime-metrics-snapshot-v1'
VLLM_METRICS_DIRNAME = 'runtime_metrics_snapshots'
VLLM_METRICS_LATEST_FILENAME = 'LATEST.json'
VLLM_CONTAINER_START_TOLERANCE_SECONDS = 15.0
VLLM_REMOTE_PROBE_TIMEOUT_SECONDS = 15.0
VLLM_REMOTE_METRICS_MAX_BYTES = 2_000_000
FINAL_ARCHIVE_RECEIPT_FILENAME = 'FINAL_ARCHIVE_RECEIPT.json'
# This is rsync's socket inactivity limit, not a wall-clock limit for the
# archive.  Large terminal trees may legitimately take much longer.
FINAL_ARCHIVE_NETWORK_IDLE_TIMEOUT_SECONDS = 120
FINAL_ARCHIVE_RETRY_SLEEP_SECONDS = 30
EARLY_CAPTURE_WATCH_LAUNCH_FILENAME = 'WATCH_LAUNCH.json'
EARLY_CAPTURE_WATCH_SCRIPT = 'capture_registered_arc_candidates_20260909.py'
EARLY_CAPTURE_WATCH_POLL_SECONDS = 1.0
EARLY_CAPTURE_WATCH_MAX_WAIT_SECONDS = 300.0
DEFAULT_EARLY_CAPTURE_SOLUTIONS = (
    Path(__file__).resolve().parents[1] / 'data/arc-agi-2_evaluation_solutions.json'
)


# This program is sent as one read-only SSH command.  It deliberately receives
# only the frozen run identity, container, port, and allowed arm names.  It does
# not import the experiment code, execute a task, write the remote tree, or
# return prompts/completions.
_REMOTE_VLLM_PROBE = textwrap.dedent(
    r'''
    import datetime
    import json
    from pathlib import Path
    import subprocess
    import sys
    import time
    import urllib.error
    import urllib.request

    TOLERANCE = 15.0
    MAX_BYTES = 2000000

    remote_root = Path(sys.argv[1])
    expected_run_id = sys.argv[2]
    expected_container = sys.argv[3]
    model_port = int(sys.argv[4])
    allowed_arms = tuple(sys.argv[5:])

    def emit(status, reason=None, **extra):
        payload = {
            "schema_version": "opencode-vllm-remote-probe-v1",
            "status": status,
            "run_id": expected_run_id,
            "container": expected_container,
            "model_port": model_port,
            "observed_unix": time.time(),
        }
        if reason:
            payload["error"] = reason
        payload.update(extra)
        print(json.dumps(payload, sort_keys=True))
        raise SystemExit(0)

    def marker_names(path):
        return sorted(p.name for p in path.iterdir() if p.is_file())

    def parse_unix(path):
        try:
            return float(path.read_text().strip())
        except (OSError, TypeError, ValueError):
            return None

    def parse_started_at(value):
        # Docker can emit nanosecond timestamps while older remote Python
        # versions accept at most microseconds in fromisoformat().
        text = str(value).replace("Z", "+00:00")
        try:
            return datetime.datetime.fromisoformat(text).timestamp()
        except ValueError:
            if "." not in text:
                raise
            head, tail = text.split(".", 1)
            zone = ""
            for marker in ("+", "-"):
                index = tail.find(marker)
                if index > 0:
                    zone = tail[index:]
                    tail = tail[:index]
                    break
            return datetime.datetime.fromisoformat(
                head + "." + tail[:6] + zone
            ).timestamp()

    if not remote_root.is_absolute() or not expected_run_id or not allowed_arms:
        emit("unavailable", "invalid probe arguments")
    try:
        receipt_path = remote_root / "DISPATCH_RECEIPT.json"
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text())
            receipt_run_id = receipt.get("run_id")
            if receipt_run_id and receipt_run_id != expected_run_id:
                emit("unavailable", "remote dispatch run_id does not match frozen plan",
                     receipt_run_id=receipt_run_id)
    except (OSError, ValueError, TypeError) as exc:
        emit("unavailable", "remote dispatch receipt is unreadable: " + repr(exc))

    active = []
    for arm in allowed_arms:
        arm_root = remote_root / arm
        if not arm_root.is_dir() or arm_root.is_symlink():
            continue
        started = parse_unix(arm_root / "GLOBAL_STARTED_UNIX")
        if started is None or not (arm_root / "STARTED").is_file():
            continue
        terminal_markers = {
            "TERMINAL", "COMPLETED", "GENERATION_FROZEN", "GENERATION_TERMINAL",
        }
        markers = marker_names(arm_root)
        if terminal_markers.intersection(markers):
            continue
        active.append({"arm": arm, "arm_started_unix": started, "markers": markers})
    if len(active) != 1:
        emit("unavailable", "expected exactly one active arm", active_arms=active)
    active_arm = active[0]
    arm = active_arm["arm"]
    arm_started = active_arm["arm_started_unix"]

    try:
        inspected = subprocess.run(
            ["sudo", "-n", "docker", "inspect", expected_container],
            capture_output=True, text=True, timeout=4, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        emit("unavailable", "docker inspect failed: " + repr(exc), arm=arm,
             active_arms=active)
    if inspected.returncode != 0:
        emit("unavailable", "docker inspect returned nonzero", arm=arm,
             active_arms=active, docker_stderr=inspected.stderr[-1000:])
    try:
        rows = json.loads(inspected.stdout)
        if not isinstance(rows, list) or len(rows) != 1:
            raise ValueError("expected one docker inspect row")
        row = rows[0]
        state = row.get("State") or {}
        container_started_text = state.get("StartedAt")
        container_started = parse_started_at(container_started_text)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
        emit("unavailable", "docker State.StartedAt is invalid: " + repr(exc), arm=arm,
             active_arms=active)
    if abs(container_started - arm_started) > TOLERANCE:
        emit("unavailable", "docker State.StartedAt does not match active arm start",
             arm=arm, arm_started_unix=arm_started,
             container_started_unix=container_started, active_arms=active)
    if state.get("Running") is not True:
        emit("unavailable", "active arm container is not running", arm=arm,
             active_arms=active, container_state=state)

    endpoint = "http://127.0.0.1:%d/metrics" % model_port
    try:
        request = urllib.request.Request(endpoint, method="GET")
        with urllib.request.urlopen(request, timeout=4) as response:
            body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            emit("unavailable", "metrics response exceeded size limit", arm=arm,
                 active_arms=active)
        metrics = body.decode("utf-8")
    except (OSError, UnicodeError, urllib.error.URLError, ValueError) as exc:
        emit("unavailable", "metrics endpoint probe failed: " + repr(exc), arm=arm,
             active_arms=active)

    # Recheck the arm marker and container lifetime after reading metrics.  A
    # server restart or arm handoff during the request must not be attributed
    # to the earlier arm snapshot.
    recheck_started = parse_unix(remote_root / arm / "GLOBAL_STARTED_UNIX")
    recheck_markers = marker_names(remote_root / arm)
    if (recheck_started is None or abs(recheck_started - arm_started) > 0.001
            or terminal_markers.intersection(recheck_markers)):
        emit("unavailable", "active arm changed while probing metrics", arm=arm,
             active_arms=active)
    try:
        inspected_after = subprocess.run(
            ["sudo", "-n", "docker", "inspect", expected_container],
            capture_output=True, text=True, timeout=2, check=False,
        )
        rows_after = json.loads(inspected_after.stdout)
        state_after = rows_after[0]["State"]
        started_after_text = state_after["StartedAt"]
        container_started_after = parse_started_at(started_after_text)
    except (OSError, subprocess.TimeoutExpired, ValueError, TypeError,
            KeyError, IndexError, json.JSONDecodeError) as exc:
        emit("unavailable", "container changed while probing metrics: " + repr(exc),
             arm=arm, active_arms=active)
    if (state_after.get("Running") is not True
            or abs(container_started_after - arm_started) > TOLERANCE):
        emit("unavailable", "container changed while probing metrics", arm=arm,
             active_arms=active)
    state = {
        "status": state_after.get("Status"),
        "running": state_after.get("Running"),
        "started_at": started_after_text,
        "container_id": rows_after[0].get("Id"),
    }

    emit(
        "available", arm=arm, active_arms=active,
        arm_started_unix=arm_started, endpoint=endpoint, metrics=metrics,
        container_state_verified={
            "status": state.get("status"),
            "running": state.get("running"),
            "started_at": state.get("started_at"),
            "container_id": state.get("container_id"),
        },
    )
    '''
).strip()


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _atomic_json(path, value):
    """Publish one compact host-side receipt without exposing a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f'.{path.name}.', suffix='.tmp', dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _load_early_capture_config(path):
    """Load one registered native-capture arm only when explicitly enabled."""
    try:
        from scripts.score_native_pair_early_capture_20260909 import load_arm_config
    except ModuleNotFoundError:  # direct ``python scripts/observe_...`` launch
        from score_native_pair_early_capture_20260909 import load_arm_config

    return load_arm_config(Path(path))


def _score_early_capture(config, *, solutions_path=None, generated_unix=None):
    """Publish one host-side early-capture score curve.

    The import and all writes are behind the optional observer flag.  The
    normal paired observer therefore retains its existing scoring contract
    when no native capture config is supplied.
    """
    try:
        from scripts.score_native_pair_early_capture_20260909 import score_arm
    except ModuleNotFoundError:  # direct ``python scripts/observe_...`` launch
        from score_native_pair_early_capture_20260909 import score_arm

    return score_arm(
        config,
        solutions_path=Path(solutions_path or DEFAULT_EARLY_CAPTURE_SOLUTIONS),
        generated_unix=generated_unix,
    )


def _attach_early_capture_score(result, config, *, control, solutions_path=None,
                                generated_unix=None):
    """Attach and durably publish a single-arm early score projection."""
    try:
        curve = _score_early_capture(
            config, solutions_path=solutions_path, generated_unix=generated_unix,
        )
    except Exception as exc:  # optional sidecar must not stop canonical observation
        curve = {
            'status': 'unavailable',
            'arm': config.arm,
            'run_id': config.run_id,
            'execution_id': config.execution_id,
            'error_type': type(exc).__name__,
            'error': str(exc),
            'generation_query_labels_read': False,
            'host_solutions_read': False,
            'query_labels_read': False,
        }
    result.setdefault('early_capture', {})[config.arm] = curve
    # score()/attach_vllm_runtime_metrics() already publish this path.  The
    # optional hook republishes the fully augmented object so the dashboard
    # cannot observe an old score while the sidecar curve is current.
    _atomic_json(Path(control) / 'live_score/LIVE_SCORE.json', result)
    return result


def _read_proc_cmdline(pid, *, proc_root=Path('/proc')):
    raw = (Path(proc_root) / str(pid) / 'cmdline').read_bytes()
    return [part.decode('utf-8', errors='replace') for part in raw.split(b'\0') if part]


def _registered_early_capture_watcher_alive(config, *, proc_root=Path('/proc')):
    """Return true only for the exact live watcher registered for this arm.

    A missing, malformed, stale, or PID-reused launch receipt is deliberately
    treated as no watcher.  This keeps a terminal observer from waiting on an
    unrelated process or on a watcher that was never registered.
    """
    launch_path = config.config_path.parent / EARLY_CAPTURE_WATCH_LAUNCH_FILENAME
    launch = read(launch_path)
    if not isinstance(launch, dict):
        return False
    try:
        pid = int(launch.get('pid'))
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    argv = launch.get('argv')
    if (not isinstance(argv, list) or not argv
            or not all(isinstance(item, str) for item in argv)):
        return False
    if launch.get('role') != config.arm:
        return False
    if launch.get('config_sha256') != config.config_sha256:
        return False
    if launch.get('remote_writes') is not False or launch.get('query_labels_read') is not False:
        return False
    if len(argv) < 3 or Path(argv[2]).name != EARLY_CAPTURE_WATCH_SCRIPT:
        return False
    try:
        config_index = argv.index('--config')
        if argv[config_index + 1] != str(config.config_path):
            return False
    except (IndexError, ValueError):
        return False
    try:
        actual = _read_proc_cmdline(pid, proc_root=proc_root)
    except (OSError, UnicodeDecodeError):
        return False
    return actual == argv


def _wait_for_registered_early_capture_watcher(
    config,
    *,
    sleep=time.sleep,
    monotonic=time.monotonic,
    proc_root=Path('/proc'),
    poll_seconds=EARLY_CAPTURE_WATCH_POLL_SECONDS,
    max_wait_seconds=EARLY_CAPTURE_WATCH_MAX_WAIT_SECONDS,
):
    """Wait for a registered watcher, then let the final scorer read snapshots.

    The initial exact registration check is the admission gate.  If it fails,
    this returns immediately; an absent handle must never delay the canonical
    observer.  A bounded timeout protects the observer from a broken watcher,
    while the returned state makes that limitation visible in the terminal
    receipt.
    """
    if not _registered_early_capture_watcher_alive(config, proc_root=proc_root):
        return {
            'status': 'not_waited',
            'reason': 'missing_or_stale_exact_watch_launch',
            'polls': 0,
            'waited_seconds': 0.0,
        }
    started = float(monotonic())
    polls = 0
    while True:
        if not _registered_early_capture_watcher_alive(config, proc_root=proc_root):
            return {
                'status': 'waited',
                'reason': 'exact_watcher_exited',
                'polls': polls,
                'waited_seconds': max(0.0, float(monotonic()) - started),
            }
        elapsed = float(monotonic()) - started
        if max_wait_seconds is not None and elapsed >= float(max_wait_seconds):
            return {
                'status': 'timeout',
                'reason': 'exact_watcher_still_live_at_deadline',
                'polls': polls,
                'waited_seconds': max(0.0, elapsed),
            }
        polls += 1
        sleep(max(0.01, float(poll_seconds)))


def _runtime_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _runtime_unix(value):
    number = _runtime_number(value)
    if number is not None:
        return number
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def _runtime_integer(value):
    number = _runtime_number(value)
    if number is None or number < 0 or not number.is_integer():
        return None
    return int(number)


def _runtime_prometheus_series(text, metric_name):
    """Return one unambiguous Prometheus series value, or ``None``."""
    if not isinstance(text, str):
        return None
    pattern = re.compile(
        rf'^{re.escape(metric_name)}(?:\{{[^}}]*\}})?\s+([^\s]+)(?:\s+.*)?$'
    )
    values = []
    for line in text.splitlines():
        match = pattern.match(line.strip())
        if match:
            values.append(match.group(1))
    # Multiple engine/model series cannot safely be attributed to one arm.
    if len(values) != 1:
        return None
    return _runtime_integer(values[0])


def _runtime_metric_value(raw_metrics, text, name):
    if isinstance(raw_metrics, dict) and name in raw_metrics:
        return _runtime_integer(raw_metrics.get(name))
    return _runtime_prometheus_series(text, name)


def _runtime_snapshot_candidates(snapshot_root):
    if not snapshot_root.is_dir() or snapshot_root.is_symlink():
        return []
    # A successful probe publishes one atomic pointer after the raw and
    # attribution files are durable.  Prefer it so a long-lived run does not
    # rescan every historical sample on each 30-second observer tick.
    latest_path = snapshot_root / VLLM_METRICS_LATEST_FILENAME
    pointer = read(latest_path)
    if isinstance(pointer, dict):
        snapshot_name = pointer.get('snapshot_name')
        if isinstance(snapshot_name, str) and snapshot_name:
            candidate = snapshot_root / snapshot_name
            if (candidate.parent == snapshot_root and candidate.suffix == '.json'
                    and candidate.name != VLLM_METRICS_LATEST_FILENAME
                    and not candidate.is_symlink() and candidate.is_file()):
                payload = read(candidate)
                observed = _runtime_unix(payload.get('observed_unix')) if isinstance(payload, dict) else None
                if isinstance(payload, dict) and payload and observed is not None:
                    return [(observed, candidate, payload)]
    candidates = []
    try:
        entries = snapshot_root.iterdir()
    except OSError:
        return []
    for path in entries:
        if (not path.is_file() or path.is_symlink() or path.suffix != '.json'
                or path.name == VLLM_METRICS_LATEST_FILENAME
                or path.name.endswith('_attribution.json')
                or path.name.endswith('_compact.json')):
            continue
        payload = read(path)
        if not isinstance(payload, dict) or not payload:
            continue
        observed = _runtime_unix(payload.get('observed_unix'))
        if observed is not None:
            candidates.append((observed, path, payload))
    return sorted(candidates, key=lambda item: (item[0], item[1].name))


def _runtime_unavailable(plan, arm, reason, *, snapshot_path=None,
                         archive=None, observed_unix=None):
    run_id = plan.get('run_id') if isinstance(plan, dict) else None
    return {
        'schema_version': VLLM_METRICS_SCHEMA,
        'status': 'unavailable',
        'run_id': run_id,
        'arm': arm,
        'observed_unix': observed_unix,
        'snapshot_path': str(snapshot_path) if snapshot_path else None,
        'archive_root': str(archive) if archive else None,
        'error': reason,
        'available': False,
        'exact': False,
        'incomplete': True,
        'counter_scope': 'server_lifetime_unavailable',
        'usage_is_billed_or_per_item': False,
    }


def _last_observed_vllm_metrics(plan, archive, arm):
    """Return the latest archived sample as historical, never as current.

    A completed arm may have useful counters after its container is gone.  The
    current probe remains unavailable in that case; this separate projection
    carries only the last identity-bound sample and is explicitly not fresh,
    exact, billed, or itemized.
    """
    current = capture_vllm_metrics_snapshot(plan, archive, arm)
    if current.get('status') != 'available' or current.get('available') is not True:
        result = dict(current)
        result.update({
            'status': 'unavailable',
            'historical': True,
            'fresh': False,
            'exact': False,
            'incomplete': True,
        })
        return result
    result = dict(current)
    observed = result.get('observed_unix')
    observed_utc = result.get('observed_utc')
    result.update({
        'status': 'last_observed',
        'available': True,
        'historical': True,
        'fresh': False,
        'exact': False,
        'incomplete': True,
        'as_of_observed_unix': observed,
        'as_of_observed_utc': observed_utc,
        'counter_scope': 'last-observed vLLM server-lifetime cumulative counters',
        'usage_is_billed_or_per_item': False,
        'limitations': [
            'This is the latest identity-bound archived sample, not a live probe.',
            'Counters include preflight, native compaction, and in-flight work.',
            'Counters are not completed-task receipt usage or billed-token totals.',
            'This snapshot does not allocate counters to individual tasks or items.',
        ],
    })
    return result


def _remote_probe_unavailable(plan, archive, arms, reason, *, observed_unix=None,
                              active_arms=None):
    """Return one explicit unavailable result per frozen arm."""
    results = {}
    for arm in arms:
        result = _runtime_unavailable(
            plan, arm, reason, archive=archive, observed_unix=observed_unix,
        )
        result['remote_probe_status'] = 'unavailable'
        if active_arms is not None:
            result['active_arms'] = active_arms
        results[arm] = result
    return results


def _remote_probe_command(remote_root, plan, arms, ssh_base):
    """Build one shell-safe SSH command for the read-only remote probe."""
    remote_command = ' '.join(shlex.quote(part) for part in (
        'python3', '-c', _REMOTE_VLLM_PROBE, str(remote_root),
        str(plan['run_id']), str(plan['container']), str(plan['model_port']),
        *arms,
    ))
    return [*ssh_base, remote_command]


def collect_remote_vllm_metrics(remote_root, plan, archive, *,
                                ssh_base=None, ssh_runner=None,
                                timeout=VLLM_REMOTE_PROBE_TIMEOUT_SECONDS):
    """Probe the uniquely active remote arm and archive its raw metrics.

    The SSH call is bounded and read-only.  A remote failure, ambiguous arm
    state, or provenance mismatch is returned as per-arm ``unavailable`` data;
    it never changes the observer's run terminal state or reuses an older
    sample as if it were current.

    ``ssh_runner`` is a small test seam receiving ``(argv, timeout)`` and
    returning a CompletedProcess-like object.  Production uses ``subprocess``.
    """
    archive = Path(archive)
    if not isinstance(plan, dict):
        return {}
    names = arm_names(plan)
    if not (plan.get('public_eval_comparison') or plan.get('public_eval_single_arm')):
        return _remote_probe_unavailable(
            plan, archive, names, 'remote metrics require a public evaluation plan',
        )
    if not isinstance(plan.get('run_id'), str) or not plan.get('run_id'):
        return _remote_probe_unavailable(plan, archive, names, 'plan run_id is missing')
    try:
        model_port = _runtime_integer(plan.get('model_port'))
    except (TypeError, ValueError):
        model_port = None
    if model_port is None or model_port <= 0:
        return _remote_probe_unavailable(plan, archive, names, 'plan model_port is missing or invalid')
    if not isinstance(plan.get('container'), str) or not plan.get('container'):
        return _remote_probe_unavailable(plan, archive, names, 'plan container is missing')
    if ssh_base is None:
        ssh_base = [
            'ssh', '-i', '/home/jcole75/.ssh/tpu_key',
            '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
            'ubuntu@192.222.56.189',
        ]
    command = _remote_probe_command(remote_root, plan, names, ssh_base)
    if ssh_runner is None:
        def ssh_runner(argv, call_timeout):
            return subprocess.run(
                argv, capture_output=True, text=True,
                timeout=call_timeout, check=False,
            )
    try:
        completed = ssh_runner(command, timeout)
    except (OSError, subprocess.SubprocessError, TimeoutError) as exc:
        return _remote_probe_unavailable(
            plan, archive, names, f'remote vLLM probe failed: {exc!r}',
        )
    stdout = getattr(completed, 'stdout', '') or ''
    stderr = getattr(completed, 'stderr', '') or ''
    returncode = getattr(completed, 'returncode', 1)
    if returncode != 0:
        detail = stderr.strip().replace('\n', ' ')[:1000]
        reason = f'remote vLLM probe SSH returned {returncode}'
        if detail:
            reason += f': {detail}'
        return _remote_probe_unavailable(plan, archive, names, reason)
    try:
        payload = json.loads(stdout.strip())
    except (TypeError, ValueError) as exc:
        return _remote_probe_unavailable(
            plan, archive, names, f'remote vLLM probe returned invalid JSON: {exc}',
        )
    if not isinstance(payload, dict):
        return _remote_probe_unavailable(plan, archive, names, 'remote vLLM probe returned a non-object')
    observed = _runtime_unix(payload.get('observed_unix'))
    if payload.get('run_id') != plan.get('run_id'):
        return _remote_probe_unavailable(
            plan, archive, names, 'remote vLLM probe run_id does not match frozen plan',
            observed_unix=observed, active_arms=payload.get('active_arms'),
        )
    if payload.get('status') != 'available':
        reason = payload.get('error') or 'remote vLLM probe unavailable'
        return _remote_probe_unavailable(
            plan, archive, names, reason, observed_unix=observed,
            active_arms=payload.get('active_arms'),
        )
    active_arm = payload.get('arm')
    active_arms = payload.get('active_arms')
    if (active_arm not in names or not isinstance(active_arms, list)
            or len(active_arms) != 1 or not isinstance(active_arms[0], dict)
            or active_arms[0].get('arm') != active_arm):
        return _remote_probe_unavailable(
            plan, archive, names,
            'remote vLLM probe active-arm attribution is invalid',
            observed_unix=observed, active_arms=active_arms,
        )
    if payload.get('container') != plan.get('container'):
        return _remote_probe_unavailable(
            plan, archive, names, 'remote vLLM probe container does not match frozen plan',
            observed_unix=observed, active_arms=active_arms,
        )
    if _runtime_integer(payload.get('model_port')) != model_port:
        return _remote_probe_unavailable(
            plan, archive, names, 'remote vLLM probe model_port does not match frozen plan',
            observed_unix=observed, active_arms=active_arms,
        )
    metrics = payload.get('metrics')
    endpoint = payload.get('endpoint')
    if observed is None or not isinstance(metrics, str) or not metrics:
        return _remote_probe_unavailable(
            plan, archive, names, 'remote vLLM probe omitted observed metrics',
            observed_unix=observed, active_arms=active_arms,
        )
    try:
        endpoint_port = urlsplit(str(endpoint)).port
    except ValueError:
        endpoint_port = None
    if endpoint_port != model_port:
        return _remote_probe_unavailable(
            plan, archive, names, 'remote vLLM probe endpoint does not match frozen plan',
            observed_unix=observed, active_arms=active_arms,
        )
    arm_started = _runtime_unix(payload.get('arm_started_unix'))
    state = payload.get('container_state_verified')
    if arm_started is None or not isinstance(state, dict):
        return _remote_probe_unavailable(
            plan, archive, names, 'remote vLLM probe omitted container/arm start evidence',
            observed_unix=observed, active_arms=active_arms,
        )
    results = _remote_probe_unavailable(
        plan, archive, names,
        f'remote probe attributed metrics to active arm {active_arm}',
        observed_unix=observed, active_arms=active_arms,
    )
    results[active_arm] = _runtime_unavailable(
        plan, active_arm,
        'remote metrics sample written but local attribution has not been verified',
        archive=archive, observed_unix=observed,
    )
    results[active_arm]['remote_probe_status'] = 'available'
    try:
        stem = str(int(observed * 1_000_000))
        metrics_root = archive / active_arm / VLLM_METRICS_DIRNAME
        snapshot_path = metrics_root / f'{stem}.json'
        attribution_path = metrics_root / f'{stem}_attribution.json'
        raw = {
            'schema_version': 'opencode-vllm-remote-probe-v1',
            'observed_unix': observed,
            'endpoint': endpoint,
            'metrics': metrics,
            'run_id': plan['run_id'],
            'arm': active_arm,
            'container': plan['container'],
            'model_port': model_port,
            'arm_started_unix': arm_started,
            'container_state_verified': state,
            'active_arms': active_arms,
            'remote_root': str(remote_root),
        }
        attribution = {
            'schema_version': 'opencode-vllm-remote-probe-attribution-v1',
            'run_id': plan['run_id'],
            'arm': active_arm,
            'metrics_snapshot': str(snapshot_path),
            'observed_unix': observed,
            'container': plan['container'],
            'model_port': model_port,
            'endpoint': endpoint,
            'container_state_verified': state,
            'arm_started_unix': arm_started,
            'active_arms': active_arms,
            'remote_root': str(remote_root),
            'source': 'bounded_read_only_ssh_probe',
        }
        _atomic_json(snapshot_path, raw)
        _atomic_json(attribution_path, attribution)
    except OSError as exc:
        results[active_arm] = _runtime_unavailable(
            plan, active_arm, f'could not archive remote metrics snapshot: {exc}',
            archive=archive, observed_unix=observed,
        )
        results[active_arm]['remote_probe_status'] = 'unavailable'
        return results
    # Validate the exact sample just written.  Do not let an existing
    # LATEST.json pointer send this fresh probe back to the previous sample.
    results[active_arm] = capture_vllm_metrics_snapshot(
        plan, archive, active_arm, snapshot_path=snapshot_path,
    )
    results[active_arm]['remote_probe_status'] = 'available'
    return results


def capture_vllm_metrics_snapshot(plan, archive, arm, *, tolerance=None,
                                   snapshot_path=None):
    """Read and compact one explicitly attributed vLLM metrics snapshot.

    This is intentionally a local archive projection.  It never contacts or
    mutates Docker/vLLM.  The frozen plan supplies the expected port/container;
    the current arm's ``GLOBAL_STARTED_UNIX`` and the attribution sidecar bind
    the server lifetime to that arm before any counters are accepted.
    """
    archive = Path(archive)
    tolerance = (VLLM_CONTAINER_START_TOLERANCE_SECONDS if tolerance is None
                 else float(tolerance))
    if not isinstance(plan, dict):
        return _runtime_unavailable({}, arm, 'plan is not an object', archive=archive)
    run_id = plan.get('run_id')
    model_port = _runtime_integer(plan.get('model_port'))
    container = plan.get('container')
    if not isinstance(run_id, str) or not run_id:
        return _runtime_unavailable(plan, arm, 'plan run_id is missing', archive=archive)
    if model_port is None or model_port <= 0:
        return _runtime_unavailable(plan, arm, 'plan model_port is missing or invalid', archive=archive)
    if not isinstance(container, str) or not container:
        return _runtime_unavailable(plan, arm, 'plan container is missing', archive=archive)
    arm_root = archive / str(arm)
    if arm_root.is_symlink():
        return _runtime_unavailable(plan, arm, 'arm archive crosses a symlink', archive=archive)
    started_path = arm_root / 'GLOBAL_STARTED_UNIX'
    try:
        arm_started = _runtime_unix(started_path.read_text().strip())
    except OSError:
        arm_started = None
    if arm_started is None:
        return _runtime_unavailable(plan, arm, 'current arm GLOBAL_STARTED_UNIX is unavailable', archive=archive)

    metrics_root = arm_root / VLLM_METRICS_DIRNAME
    if snapshot_path is None:
        candidates = _runtime_snapshot_candidates(metrics_root)
        if not candidates:
            return _runtime_unavailable(
                plan, arm, 'no readable vLLM metrics snapshot is available', archive=archive,
            )
        observed_unix, snapshot_path, raw = candidates[-1]
    else:
        # The remote producer passes the exact path it just wrote.  This must
        # bypass LATEST.json: the pointer still names the previous sample
        # until this new sample has passed all attribution/series checks.
        snapshot_path = Path(snapshot_path)
        if (snapshot_path.parent != metrics_root or snapshot_path.is_symlink()
                or snapshot_path.name == VLLM_METRICS_LATEST_FILENAME
                or snapshot_path.suffix != '.json' or not snapshot_path.is_file()):
            return _runtime_unavailable(
                plan, arm, 'explicit vLLM metrics snapshot path is invalid',
                snapshot_path=snapshot_path, archive=archive,
            )
        raw = read(snapshot_path)
        observed_unix = _runtime_unix(raw.get('observed_unix')) if isinstance(raw, dict) else None
        if not isinstance(raw, dict) or not raw or observed_unix is None:
            return _runtime_unavailable(
                plan, arm, 'explicit vLLM metrics snapshot is unreadable',
                snapshot_path=snapshot_path, archive=archive, observed_unix=observed_unix,
            )
    attribution_path = snapshot_path.with_name(f'{snapshot_path.stem}_attribution.json')
    attribution = read(attribution_path)
    if not isinstance(attribution, dict) or not attribution:
        return _runtime_unavailable(
            plan, arm, 'metrics attribution sidecar is unavailable',
            snapshot_path=snapshot_path, archive=archive, observed_unix=observed_unix,
        )
    if attribution.get('run_id') != run_id:
        return _runtime_unavailable(
            plan, arm, 'metrics attribution run_id does not match frozen plan',
            snapshot_path=snapshot_path, archive=archive, observed_unix=observed_unix,
        )
    if attribution.get('arm') != arm:
        return _runtime_unavailable(
            plan, arm, 'metrics attribution arm does not match current arm',
            snapshot_path=snapshot_path, archive=archive, observed_unix=observed_unix,
        )
    if attribution.get('container') != container:
        return _runtime_unavailable(
            plan, arm, 'metrics attribution container does not match frozen plan',
            snapshot_path=snapshot_path, archive=archive, observed_unix=observed_unix,
        )
    expected_endpoint = f'http://127.0.0.1:{model_port}/metrics'
    endpoint = raw.get('endpoint') or attribution.get('endpoint')
    try:
        endpoint_port = urlsplit(str(endpoint)).port
    except ValueError:
        endpoint_port = None
    if endpoint_port != model_port:
        return _runtime_unavailable(
            plan, arm, 'metrics endpoint port does not match frozen plan model_port',
            snapshot_path=snapshot_path, archive=archive, observed_unix=observed_unix,
        )
    state = attribution.get('container_state_verified')
    if not isinstance(state, dict):
        state = attribution.get('container_state')
    if not isinstance(state, dict):
        return _runtime_unavailable(
            plan, arm, 'docker State.StartedAt attribution is unavailable',
            snapshot_path=snapshot_path, archive=archive, observed_unix=observed_unix,
        )
    container_started = _runtime_unix(state.get('started_at') or state.get('StartedAt'))
    if container_started is None:
        return _runtime_unavailable(
            plan, arm, 'docker State.StartedAt is invalid',
            snapshot_path=snapshot_path, archive=archive, observed_unix=observed_unix,
        )
    attribution_arm_started = _runtime_unix(attribution.get('arm_started_unix'))
    if attribution_arm_started is not None and abs(attribution_arm_started - arm_started) > tolerance:
        return _runtime_unavailable(
            plan, arm, 'attribution arm start does not match current arm GLOBAL_STARTED_UNIX',
            snapshot_path=snapshot_path, archive=archive, observed_unix=observed_unix,
        )
    start_delta = container_started - arm_started
    if abs(start_delta) > tolerance:
        return _runtime_unavailable(
            plan, arm, 'docker State.StartedAt does not match current arm start',
            snapshot_path=snapshot_path, archive=archive, observed_unix=observed_unix,
        )
    if observed_unix < arm_started - tolerance:
        return _runtime_unavailable(
            plan, arm, 'metrics sample predates current arm start',
            snapshot_path=snapshot_path, archive=archive, observed_unix=observed_unix,
        )
    metrics_text = raw.get('metrics')
    raw_metrics = metrics_text if isinstance(metrics_text, dict) else {}
    required = {
        'prompt_tokens_total': 'vllm:prompt_tokens_total',
        'generation_tokens_total': 'vllm:generation_tokens_total',
        'running_requests': 'vllm:num_requests_running',
        'waiting_requests': 'vllm:num_requests_waiting',
    }
    values = {
        key: _runtime_metric_value(raw_metrics, metrics_text, metric)
        for key, metric in required.items()
    }
    missing = [key for key, value in values.items() if value is None]
    if missing:
        return _runtime_unavailable(
            plan, arm, f'metrics snapshot is missing required series: {", ".join(missing)}',
            snapshot_path=snapshot_path, archive=archive, observed_unix=observed_unix,
        )
    compact = {
        'schema_version': VLLM_METRICS_SCHEMA,
        'status': 'available', 'available': True, 'run_id': run_id, 'arm': arm,
        'model_port': model_port, 'container': container,
        'endpoint': expected_endpoint, 'observed_unix': observed_unix,
        'observed_utc': datetime.fromtimestamp(observed_unix, timezone.utc).isoformat(),
        'arm_started_unix': arm_started,
        'container_started_unix': container_started,
        'container_start_delta_seconds': start_delta,
        **values,
        'exact': False,
        'incomplete': True,
        'snapshot_path': str(snapshot_path),
        'attribution_path': str(attribution_path),
        'counter_scope': 'vLLM server-lifetime cumulative counters',
        'usage_is_billed_or_per_item': False,
        'limitations': [
            'Counters include preflight, native compaction, and in-flight work.',
            'Counters are not completed-task receipt usage or billed-token totals.',
            'This snapshot does not allocate counters to individual tasks or items.',
        ],
    }
    compact_path = snapshot_path.with_name(f'{snapshot_path.stem}_compact.json')
    compact['compact_snapshot_path'] = str(compact_path)
    try:
        _atomic_json(compact_path, compact)
    except OSError as exc:
        return _runtime_unavailable(
            plan, arm, f'could not publish compact metrics snapshot: {exc}',
            snapshot_path=snapshot_path, archive=archive, observed_unix=observed_unix,
        )
    # Keep the hot-path lookup bounded.  The raw snapshot and attribution are
    # already durable before this pointer is atomically replaced.  Store only
    # a filename so the pointer cannot redirect reads outside this arm's
    # snapshot directory.
    latest_pointer = snapshot_path.parent / VLLM_METRICS_LATEST_FILENAME
    try:
        _atomic_json(latest_pointer, {
            'schema_version': VLLM_METRICS_SCHEMA,
            'run_id': run_id,
            'arm': arm,
            'snapshot_name': snapshot_path.name,
            'compact_snapshot_name': compact_path.name,
            'observed_unix': observed_unix,
            'updated_utc': datetime.now(timezone.utc).isoformat(),
        })
        compact['latest_pointer_path'] = str(latest_pointer)
    except OSError as exc:
        # The sample itself is still valid and remains visible; a later read
        # can fall back to the compatibility scan if pointer publication was
        # interrupted.
        compact['latest_pointer_error'] = str(exc)
    return compact


def attach_vllm_runtime_metrics(result, plan, archive, control, *,
                                probe_results=None):
    """Attach read-only server metrics to a score payload and republish it.

    Metrics are deliberately a sidecar to host scoring.  An unavailable or
    stale metrics sample cannot change score, task readiness, or run status.
    ``archive`` is the local 8T mirror, so this helper performs no remote
    requests or Docker operations.
    """
    if not isinstance(result, dict) or not isinstance(plan, dict):
        return result
    if not (plan.get('public_eval_comparison') or plan.get('public_eval_single_arm')):
        return result
    projected = {}
    historical_projected = {}
    for arm, payload in result.get('arms', {}).items():
        if isinstance(probe_results, dict) and arm in probe_results:
            metrics = probe_results[arm]
        else:
            metrics = capture_vllm_metrics_snapshot(plan, archive, arm)
        historical = _last_observed_vllm_metrics(plan, archive, arm)
        projected[arm] = metrics
        historical_projected[arm] = historical
        if isinstance(payload, dict):
            payload['vllm_runtime_metrics'] = metrics
            payload['vllm_runtime_metrics_last_observed'] = historical
    result['vllm_runtime_metrics'] = projected
    result['vllm_runtime_metrics_last_observed'] = historical_projected
    _atomic_json(Path(control) / 'live_score/LIVE_SCORE.json', result)
    return result


def task_points(guesses, expected, attempts):
    if not expected:
        raise ValueError('A scored task must have at least one query')
    return sum(any(guesses[i].get(f'attempt_{k}') == target for k in range(1, attempts + 1))
               for i, target in enumerate(expected) if i < len(guesses)) / len(expected)


def arm_names(plan):
    if 'public_eval_single_arm' in plan and plan.get('public_eval_single_arm') is not False:
        if plan.get('public_eval_single_arm') is not True:
            raise ValueError('public_eval_single_arm must be literal true')
        # The independently queued original baseline references a comparison
        # in its frozen metadata, but contains only one actual solver arm.
        # Preserve that frozen plan and score the explicit original arm.
        if plan.get('arms') == [{'name': 'original', 'policy': 'original', 'vision': False}]:
            return ('original',)
        if plan.get('public_eval_comparison') is True:
            raise ValueError('Single-arm public eval cannot be a matched comparison')
        arms = plan.get('arms')
        if (not isinstance(arms, list) or len(arms) != 1 or
                not isinstance(arms[0], dict) or arms[0].get('name') != 'text'):
            raise ValueError('Expected one text arm for public single-arm eval')
        return ('text',)
    if not plan.get('public_eval_comparison'):
        return ('original_digits', 'v3_digits')
    names = tuple(arm['name'] for arm in plan['arms'])
    if len(names) != 2 or set(names) != {'original', 'rlm'}:
        raise ValueError('Expected matched original/RLM public comparison')
    return names


def reported_task_tokens(records):
    """Expose available completed-task usage without duplicating query rows.

    This is a lower bound pending final capture accounting. Native compaction,
    active tasks and incomplete helper receipts must not be invented as zero.
    """
    if __package__:
        from .watch_vast_l4fix4_dashboard import _token_usage
    else:
        from watch_vast_l4fix4_dashboard import _token_usage
    seen = set()
    total = {'prompt': 0, 'completion': 0, 'total': 0}
    measured = 0
    for row in records:
        task = row.get('task_id')
        if not task or task in seen:
            continue
        seen.add(task)
        usage = _token_usage(row)
        if usage['total']:
            measured += 1
            for key in total:
                total[key] += usage[key]
    return {**total, 'available': measured > 0, 'exact': False, 'incomplete': True,
            'measured_completed_tasks': measured,
            'tokens_per_measured_completed_task': total['total'] / measured if measured else None,
            'basis': 'Completed task records, first query row per task; lower bound pending final HTTP and helper accounting.'}


def reported_task_metrics(records):
    """One shared-solver record per task; query rows must not multiply cost."""
    result = {}
    for record in records:
        task = record.get('task_id')
        if not task or task in result:
            continue
        seconds = record.get('seconds')
        if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
            seconds = None
        tokens = reported_task_tokens([record])
        result[task] = {
            'seconds': seconds,
            'seconds_basis': 'completed shared-solver task record; not per-query or batch wall',
            'tokens': tokens,
            'tokens_available': tokens['available'],
            'token_usage_incomplete': True,
            'training_ok': record.get('training_ok_final') if isinstance(record.get('training_ok_final'), bool) else None,
            'source_written': record.get('source_written') if isinstance(record.get('source_written'), bool) else None,
        }
    return result


def completed_public_tasks(records, tasks):
    """Require every query row before labeling a public task complete.

    Older single-query records can omit test_index without ambiguity. A
    duplicate first-query row cannot stand in for the second query, and an
    invalid index cannot establish terminal coverage.
    """
    seen = {task: set() for task in tasks}
    invalid = set()
    for row in records:
        task = row.get('task_id')
        if task not in tasks:
            continue
        count = len(tasks[task].get('test', []))
        index = row.get('test_index', 0 if count == 1 else None)
        if type(index) is not int or not 0 <= index < count:
            invalid.add(task)
        else:
            seen[task].add(index)
    return {task for task, indices in seen.items()
            if task not in invalid and indices
            and indices == set(range(len(tasks[task].get('test', []))))}


def score(control, archive, remote_root, *, solutions_path=None):
    tasks = read(control / 'challenges.json')
    solutions = read(solutions_path or Path('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))
    plan = read(control / 'PLAN.json')
    assert hashlib.sha256((control / 'challenges.json').read_bytes()).hexdigest() == plan['challenge_sha256']
    assert tasks and all(t in solutions for t in tasks)
    names = arm_names(plan)
    public = bool(plan.get('public_eval_comparison') or
                  plan.get('public_eval_single_arm'))
    frozen = (archive / 'ALL_ARMS_FROZEN').exists()
    if public:
        frozen = all((archive / name / 'GENERATION_FROZEN').is_file() for name in names)
    now = datetime.now(timezone.utc).isoformat()
    result = dict(schema='opencode-eval15-live-host-score-v1', generated_utc=now,
                  panel_ids=list(tasks), remote_run_root=remote_root,
                  all_arms_frozen=frozen,
                  query_outputs_and_labels_absent_from_remote=True, arms={})
    if plan.get('public_eval_single_arm'):
        result['public_eval_single_arm'] = True
        result['comparison_mode'] = 'single_arm'
    if public:
        result['run_terminal'] = (archive / 'TERMINAL').is_file()
        result['status'] = ('complete' if (archive / 'COMPLETED').is_file() else
                            'terminal_incomplete' if result['run_terminal'] else
                            'running' if (archive / 'STARTED').is_file() else 'queued')
    result['score_is_diagnostic_until_frozen'] = not result['all_arms_frozen']
    for arm in names:
        root = archive / arm
        sub = read(root / 'pilot/submission.json')
        record_payload = read(root / 'pilot/records.json')
        records = record_payload.get('records', [])
        metadata = record_payload.get('metadata', {})
        if public and sub:
            digest = hashlib.sha256(json.dumps(sub, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            if metadata.get('last_checkpoint_submission_sha256') != digest:
                # rsync can observe the output-first journal between files.
                # Never combine a new submission with an older task frontier.
                result['arms'][arm] = {'arm': arm, 'status': 'awaiting_consistent_checkpoint'}
                result['all_arms_frozen'] = False
                result['score_is_diagnostic_until_frozen'] = True
                continue
        recorded = {r.get('task_id') for r in records}
        done = completed_public_tasks(records, tasks) if public else recorded
        task_metrics = reported_task_metrics(records) if public else {}
        rows = []
        for task, challenge in tasks.items():
            expected = solutions[task]
            assert len(expected) == len(challenge['test'])
            guesses = sub.get(task, [])
            points = {}
            for n in (1, 2):
                # Banked partial predictions still use the full task/query
                # denominator; scoring does not imply terminal task coverage.
                points[f'top{n}_points'] = task_points(guesses, expected, n) if task in recorded else 0.0
            rows.append(dict(task_id=task, ready=task in done, **points,
                             **(task_metrics.get(task, {}) if task in done else {})))
        payload = dict(arm=arm, observed_utc=now, panel_task_count=len(tasks),
                       complete_tasks=len(done & tasks.keys()), available_query_rows=len(records),
                       submission_snapshot='available' if sub else 'unavailable_or_partial',
                       query_labels_used_only_host_side=True, task_rows=rows,
                       clock=read(root / 'ARM_CLOCK.json') or read(root / 'CLOCK.json'),
                       frozen=(root / ('GENERATION_FROZEN' if public else 'ARM_FROZEN')).exists(),
                       started=(root / 'GLOBAL_STARTED_UNIX').exists())
        for n in (1, 2):
            points = sum(r[f'top{n}_points'] for r in rows)
            payload[f'official_top{n}_points'] = points
            payload[f'official_top{n}_rate'] = points / len(tasks)
        if public:
            payload['tokens'] = reported_task_tokens(
                [row for row in records if row.get('task_id') in done])
            payload['recorded_tasks'] = len(recorded & tasks.keys())
            payload['incomplete_query_record_tasks'] = sorted((recorded & tasks.keys()) - done)
            payload['task_readiness_basis'] = 'all expected query indices recorded; missing predictions still score zero'
            payload['checkpoint_unix'] = metadata.get('last_checkpoint_unix')
            payload['checkpoint_sequence'] = metadata.get('checkpoint_sequence')
            payload['submission_sha256'] = metadata.get('last_checkpoint_submission_sha256')
            payload['status'] = 'frozen' if payload['frozen'] else 'running' if payload['started'] else 'queued'
            if payload['checkpoint_unix'] is not None and payload['started']:
                start = float((root / 'GLOBAL_STARTED_UNIX').read_text())
                payload['checkpoint_startup_inclusive_seconds'] = payload['checkpoint_unix'] - start
                snapshot = control / 'live_score/checkpoints' / arm / f"{payload['checkpoint_sequence']:08d}-{payload['submission_sha256']}.json"
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                if not snapshot.exists():
                    with snapshot.open('x') as handle:
                        json.dump(payload, handle, indent=2)
        result['arms'][arm] = payload
    dest = control / 'live_score/LIVE_SCORE.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(dest)
    return result


def _final_archive_command(remote_root, archive, *, ssh_command):
    """Build a resumable terminal archive command.

    ``--partial`` and ``--partial-dir`` preserve an interrupted transfer in
    the destination archive.  The rsync ``--timeout`` value is an inactivity
    timeout; there is deliberately no Python subprocess wall timeout here.
    """
    return [
        'rsync', '-az',
        '--partial', '--partial-dir=.rsync-partial',
        f'--timeout={FINAL_ARCHIVE_NETWORK_IDLE_TIMEOUT_SECONDS}',
        '-e', ssh_command,
        f'ubuntu@192.222.56.189:{remote_root}/', str(Path(archive)) + '/',
    ]


def _final_archive_receipt_path(archive):
    return Path(archive) / FINAL_ARCHIVE_RECEIPT_FILENAME


def _write_final_archive_receipt(archive, receipt):
    """Atomically publish terminal-archive lifecycle state."""
    _atomic_json(_final_archive_receipt_path(archive), receipt)
    return receipt


def _archive_final_once(remote_root, archive, plan, *, ssh_command,
                        run=subprocess.run):
    """Run one resumable terminal archive attempt and persist its outcome.

    A prior matching ``complete`` receipt makes this idempotent, so a service
    restart does not repeat a full archive after scoring already finished.
    On an rsync idle timeout or transport error, the receipt remains ``error``
    and the partial directory is intentionally retained for the next attempt.
    """
    archive = Path(archive)
    archive.mkdir(parents=True, exist_ok=True)
    receipt_path = _final_archive_receipt_path(archive)
    prior = read(receipt_path)
    run_id = plan.get('run_id') if isinstance(plan, dict) else None
    if (prior.get('schema') == 'opencode-eval15-final-archive-v1'
            and prior.get('run_id') == run_id
            and prior.get('remote_root') == str(remote_root)
            and prior.get('status') == 'complete'):
        return prior

    command = _final_archive_command(remote_root, archive,
                                     ssh_command=ssh_command)
    attempt = int(prior.get('attempt', 0) or 0) + 1
    started = time.time()
    running = {
        'schema': 'opencode-eval15-final-archive-v1',
        'run_id': run_id,
        'remote_root': str(remote_root),
        'archive_root': str(archive),
        'status': 'running',
        'attempt': attempt,
        'started_unix': started,
        'network_idle_timeout_seconds': FINAL_ARCHIVE_NETWORK_IDLE_TIMEOUT_SECONDS,
        'python_subprocess_wall_timeout_seconds': None,
        'resumable': True,
        'partial_dir': str(archive / '.rsync-partial'),
        'command_options': [
            '--partial', '--partial-dir=.rsync-partial',
            f'--timeout={FINAL_ARCHIVE_NETWORK_IDLE_TIMEOUT_SECONDS}',
        ],
    }
    _write_final_archive_receipt(archive, running)
    try:
        # Do not pass subprocess.run(timeout=...).  The transfer can be long;
        # rsync itself bounds only socket inactivity and preserves progress.
        completed = run(command, check=False, capture_output=True, text=True)
    except (OSError, subprocess.SubprocessError) as exc:
        finished = dict(running, status='error', finished_unix=time.time(),
                        error_type=type(exc).__name__, error=str(exc),
                        partial_resume_preserved=True)
        return _write_final_archive_receipt(archive, finished)

    if completed.returncode == 0:
        finished = dict(running, status='complete', finished_unix=time.time(),
                        returncode=0, partial_resume_preserved=True)
        return _write_final_archive_receipt(archive, finished)

    error_type = ('rsync_idle_timeout' if completed.returncode == 30
                  else 'rsync_transport_or_archive_error')
    finished = dict(
        running, status='error', finished_unix=time.time(),
        returncode=completed.returncode, error_type=error_type,
        stderr_tail=(completed.stderr or '')[-2000:],
        stdout_tail=(completed.stdout or '')[-2000:],
        partial_resume_preserved=True,
    )
    return _write_final_archive_receipt(archive, finished)


def _archive_final_until_complete(remote_root, archive, plan, *, ssh_command,
                                  sleep=time.sleep,
                                  run=subprocess.run):
    """Await terminal archival without imposing a total transfer deadline."""
    while True:
        receipt = _archive_final_once(
            remote_root, archive, plan, ssh_command=ssh_command, run=run,
        )
        if receipt.get('status') == 'complete':
            return receipt
        sleep(FINAL_ARCHIVE_RETRY_SLEEP_SECONDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--remote-root', required=True)
    parser.add_argument('--local-only', action='store_true')
    parser.add_argument(
        '--early-capture-config', type=Path, default=None,
        help='optionally score one registered native-capture arm after each observation',
    )
    parser.add_argument(
        '--early-capture-solutions', type=Path,
        default=DEFAULT_EARLY_CAPTURE_SOLUTIONS,
        help='host-only query solutions used by the optional early-capture scorer',
    )
    args = parser.parse_args()
    args.archive.mkdir(parents=True, exist_ok=True)
    ssh = 'ssh -i /home/jcole75/.ssh/tpu_key -o BatchMode=yes -o ConnectTimeout=10'
    ssh_base = [
        'ssh', '-i', '/home/jcole75/.ssh/tpu_key',
        '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
        'ubuntu@192.222.56.189',
    ]
    plan = read(args.control / 'PLAN.json')
    early_capture_config = (
        _load_early_capture_config(args.early_capture_config)
        if args.early_capture_config is not None else None
    )
    while True:
        if not args.local_only:
            try:
                subprocess.run(['rsync', '-az', '-e', ssh, '--exclude=scratch/', '--exclude=http_capture/',
                                f'ubuntu@192.222.56.189:{args.remote_root}/', str(args.archive) + '/'],
                               check=True, timeout=120)
            except (subprocess.SubprocessError, OSError) as exc:
                print(json.dumps({'observation_error': str(exc), 'generation_state': 'unknown'}), flush=True)
                time.sleep(30)
                continue
        probe_results = {} if args.local_only else collect_remote_vllm_metrics(
            args.remote_root, plan, args.archive, ssh_base=ssh_base,
        )
        result = score(args.control, args.archive, args.remote_root)
        result = attach_vllm_runtime_metrics(
            result, plan, args.archive, args.control, probe_results=probe_results,
        )
        if early_capture_config is not None:
            result = _attach_early_capture_score(
                result, early_capture_config, control=args.control,
                solutions_path=args.early_capture_solutions,
            )
        print(json.dumps({'time': result['generated_utc'], 'frozen': result['all_arms_frozen'],
                          'arms': {k: [v.get('complete_tasks'), v.get('official_top2_points')]
                                   for k, v in result['arms'].items()}}), flush=True)
        terminal = result.get('run_terminal') if 'run_terminal' in result else result['all_arms_frozen']
        if terminal or args.local_only:
            if not args.local_only:
                archive_receipt = _archive_final_until_complete(
                    args.remote_root, args.archive, plan, ssh_command=ssh,
                )
                print(json.dumps({
                    'final_archive_status': archive_receipt.get('status'),
                    'final_archive_attempt': archive_receipt.get('attempt'),
                    'final_archive_receipt': str(_final_archive_receipt_path(args.archive)),
                }), flush=True)
                probe_results = collect_remote_vllm_metrics(
                    args.remote_root, plan, args.archive, ssh_base=ssh_base,
                )
                result = score(args.control, args.archive, args.remote_root)
                result = attach_vllm_runtime_metrics(
                    result, plan, args.archive, args.control, probe_results=probe_results,
                )
            if early_capture_config is not None:
                watcher = _wait_for_registered_early_capture_watcher(
                    early_capture_config,
                )
                print(json.dumps({
                    'early_capture_watcher': watcher,
                    'early_capture_config': str(early_capture_config.config_path),
                }), flush=True)
                result = _attach_early_capture_score(
                    result, early_capture_config, control=args.control,
                    solutions_path=args.early_capture_solutions,
                )
            break
        time.sleep(30)


if __name__ == '__main__':
    main()
