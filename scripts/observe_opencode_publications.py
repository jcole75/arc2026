#!/usr/bin/env python3
"""Preserve coherent published submissions with conservative observation times."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def coherent_snapshot(submission_path, records_path):
    records_bytes = records_path.read_bytes()
    records = json.loads(records_bytes)
    submission_bytes = submission_path.read_bytes()
    submission = json.loads(submission_bytes)
    meta = records['metadata']
    canonical = json.dumps(submission, sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(canonical).hexdigest() != meta['last_checkpoint_submission_sha256']:
        return None
    if records_path.read_bytes() != records_bytes:
        return None
    return submission_bytes, meta


def durable(path, payload):
    with path.open('xb') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--unit', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-seconds', type=int, default=5400)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    durable(args.output/'observer.json', json.dumps(dict(
        started_unix=started, source_run=str(args.run_root), source_unit=args.unit,
        semantics='observed_unix is a conservative availability upper bound, not the exact publication time; earlier checkpoints may be absent',
        solutions_read=False)).encode())
    seen = set()
    while time.time() - started < args.max_seconds:
        frozen_before_read = (args.run_root/'GENERATION_FROZEN').exists()
        try:
            snapshot = coherent_snapshot(args.run_root/'pilot/submission.json', args.run_root/'pilot/records.json')
        except (FileNotFoundError, KeyError, json.JSONDecodeError):
            snapshot = None
        if snapshot:
            raw, meta = snapshot
            sequence = int(meta['checkpoint_sequence'])
            if sequence not in seen:
                observed = time.time()
                name = f'checkpoint_{sequence:06d}'
                durable(args.output/f'{name}.submission.json', raw)
                receipt = dict(checkpoint_sequence=sequence, observed_unix=observed,
                               observed_elapsed_seconds=observed-float(meta['started_unix']),
                               source_checkpoint_unix=meta['last_checkpoint_unix'],
                               submission_sha256=hashlib.sha256(raw).hexdigest(),
                               record_count=meta['last_checkpoint_record_count'])
                durable(args.output/f'{name}.receipt.json', json.dumps(receipt,indent=2).encode())
                seen.add(sequence)
                print(json.dumps(receipt), flush=True)
        state = subprocess.run(['systemctl','show',args.unit,'-p','ActiveState','--value'],capture_output=True,text=True,check=True).stdout.strip()
        if (frozen_before_read and snapshot) or state not in ('active','activating','deactivating'):
            durable(args.output/'OBSERVER_COMPLETE',json.dumps({'unit_state':state,'observed_checkpoints':sorted(seen)}).encode())
            return
        time.sleep(2)
    durable(args.output/'OBSERVER_TIMEOUT',b'bounded observer time expired; source job was not stopped\n')


if __name__ == '__main__':
    main()
