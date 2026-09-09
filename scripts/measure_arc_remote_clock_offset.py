#!/usr/bin/env python3
"""Read-only SSH clock samples; no claim of validity outside each observation."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time


def bound_sample(host_sent, host_received, remote_unix, monotonic_elapsed):
    values = (host_sent, host_received, remote_unix, monotonic_elapsed)
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError('clock sample requires finite timestamps')
    elapsed = host_received - host_sent
    if elapsed < 0 or monotonic_elapsed < 0 or abs(elapsed - monotonic_elapsed) > 0.05:
        raise ValueError('host wall clock moved during observation')
    return {
        'host_sent_unix': host_sent, 'host_received_unix': host_received,
        'remote_sample_unix': remote_unix,
        'round_trip_seconds': elapsed,
        'remote_minus_host_lower_seconds': remote_unix - host_received,
        'remote_minus_host_upper_seconds': remote_unix - host_sent,
        'scope': 'One sample lies within this host request interval; no future or historical validity implied.',
    }


def collect(host, key, samples=3):
    if not host or host.startswith('-') or any(c.isspace() for c in host):
        raise ValueError('invalid SSH host')
    if not 1 <= samples <= 10:
        raise ValueError('samples must be between 1 and 10')
    code = 'import json,time; print(json.dumps({"remote_unix":time.time()}))'
    argv = ['ssh', '-i', str(key), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
            host, 'python3', '-c', shlex.quote(code)]
    results = []
    for _ in range(samples):
        sent, monotonic = time.time(), time.monotonic()
        completed = subprocess.run(argv, capture_output=True, text=True, check=True, timeout=20)
        received, elapsed = time.time(), time.monotonic() - monotonic
        results.append(bound_sample(sent, received, json.loads(completed.stdout)['remote_unix'], elapsed))
    return {
        'schema': 'arc-remote-clock-observations-v1', 'ssh_host': host,
        'samples': results, 'remote_writes': False, 'model_requests': 0,
        'query_labels_read': False, 'clock_adjustment_performed': False,
        'extrapolation_allowed': False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', required=True)
    parser.add_argument('--key', required=True, type=Path)
    parser.add_argument('--samples', default=3, type=int)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('refusing to overwrite a clock receipt')
    result = collect(args.host, args.key, args.samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=args.output.parent, delete=False) as f:
        tmp = Path(f.name)
        json.dump(result, f, indent=2)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    try:
        os.link(tmp, args.output)  # no-clobber publication
    finally:
        tmp.unlink()
    print(json.dumps({'output': str(args.output), 'samples': result['samples']}))


if __name__ == '__main__':
    main()
