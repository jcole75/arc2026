"""Host-only lifecycle telemetry. Never reads query labels or affects decisions."""
from __future__ import annotations
import copy
import hashlib
import json
import os
import threading
import time
from functools import wraps
from pathlib import Path


def update(args, **fields):
    task_id = getattr(args, '_lifecycle_task_id', None)
    if task_id is None:
        return
    try:
        directory = Path(args.records_output).parent / 'lifecycle'
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = directory / (hashlib.sha256(task_id.encode()).hexdigest() + '.json')
        prior = json.loads(path.read_text()) if path.exists() else {}
        prior.update(fields, task_id=task_id, updated_unix=time.time())
        temporary = path.with_suffix(f'.{os.getpid()}.{threading.get_ident()}.tmp')
        temporary.write_text(json.dumps(prior, sort_keys=True) + '\n')
        os.replace(temporary, path)
        with path.with_suffix(".events.jsonl").open("a") as stream:
            stream.write(json.dumps(prior, sort_keys=True) + "\n")
    except Exception as exc:
        print('ARC_TELEMETRY_ERROR ' + type(exc).__name__, flush=True)


def instrument_job(function):
    @wraps(function)
    def wrapped(job, challenges, args, endpoint):
        local = copy.copy(args)
        local._lifecycle_task_id = str(job['task_id'])
        update(local, started_unix=time.time(), status='running', stage='initializing',
               test_count=len(challenges[local._lifecycle_task_id].get('test', [])))
        try:
            records = function(job, challenges, local, endpoint)
        except Exception as exc:
            update(local, status='worker_error', finished_unix=time.time(),
                   error_type=type(exc).__name__, stage=None)
            raise
        try:
            stages = records[0].get('stages', []) if records else []
            verified = bool(records) and all(r.get('training_verified') for r in records)
            expired = any(s.get('model_result', {}).get('timed_out') or
                          s.get('model_result', {}).get('stop_reason') == 'global_or_stage_deadline'
                          for s in stages)
            status = 'deadline_censored' if expired and not verified else 'completed'
            update(local, status=status, finished_unix=time.time(), stage=None,
                   training_verified=verified, record_count=len(records),
                   source_written=bool(records and records[0].get('source_written')))
        except Exception as exc:
            update(local, status="telemetry_error", error_type=type(exc).__name__, finished_unix=time.time())
        return records
    return wrapped


def instrument_stage(function):
    @wraps(function)
    def wrapped(scratch_dir, **kwargs):
        args = kwargs['args']
        name = kwargs['name']
        update(args, stage=name, stage_started_unix=time.time())
        try:
            result = function(scratch_dir, **kwargs)
        except Exception as exc:
            update(args, stage_error_type=type(exc).__name__)
            raise
        try:
            model = result.get('model_result', {})
            update(args, stage='finalizing_stage', last_stage=name,
                   last_stage_seconds=result.get('seconds'),
                   last_stage_stop_reason=model.get('stop_reason'),
                   last_stage_timed_out=bool(model.get('timed_out')),
                   last_stage_steps=(model.get('usage') or {}).get('steps'),
                   last_stage_output_tokens=(model.get('usage') or {}).get('output_tokens'))
        except Exception as exc:
            update(args, telemetry_error_type=type(exc).__name__)
        return result
    return wrapped
