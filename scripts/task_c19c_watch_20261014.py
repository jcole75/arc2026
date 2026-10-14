#!/usr/bin/env python3
"""Read-only local observer: returned requests/counters/spend, never accuracy.

Only the observer journal is written. No server, provider or scoring call occurs.
"""
import argparse
import datetime
import json
from pathlib import Path
import re
import time
from zoneinfo import ZoneInfo


def read_json(path):
    try:
        value=json.loads(path.read_text())
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError):
        return {}


def tail_jsonl(path, limit=262144):
    try:
        with path.open('rb') as f:
            f.seek(0,2);n=f.tell();f.seek(max(0,n-limit));lines=f.read().splitlines()
    except OSError:
        return {}
    for line in reversed(lines):
        try:
            value=json.loads(line)
            if isinstance(value,dict):
                return value
        except (ValueError,UnicodeError):
            continue
    return {}


def central(value):
    return datetime.datetime.fromtimestamp(value,ZoneInfo('America/Chicago')).strftime('%H:%M:%S CT') if value else None


def snapshot(root, name):
    progress=tail_jsonl(root/'evidence/progress.jsonl')
    status=progress.get('runs',{}).get(name,{})
    budget=read_json(root/'state/attempt1/budget_status.json')
    run=root/'evidence/remote/runs'/name
    metrics=tail_jsonl(run/'metrics.jsonl')
    raw=metrics.get('metrics','')
    def counter(key):
        values=re.findall('^'+re.escape(key)+r'(?:\{[^}]*\})?\s+(\S+)',raw,re.M)
        return sum(float(x) for x in values) if values else None
    records=[]
    path=run/'workload/records.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            try:records.append(json.loads(line))
            except ValueError:continue
    returned=sum(not r.get('error') and isinstance((r.get('usage') or {}).get('completion_tokens'),(int,float)) for r in records)
    debit=budget.get('observed_debit')
    return dict(unix=progress.get('unix'),at=central(progress.get('unix')),phase='dev40',
                api_returned=returned,errors=sum(bool(r.get('error')) for r in records),
                exported_generation_tokens=counter('vllm:generation_tokens_total'),
                exported_preemptions=counter('vllm:num_preemptions_total'),
                metrics_at=central(metrics.get('unix')),
                observed_debit=round(debit,4) if isinstance(debit,(int,float)) else None,
                failure=status.get('failure.json'),teardown=status.get('teardown.json'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--name',default='C19c_dev40_native_bf16ple_mtp0_off4')
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    last=None
    for _ in range(840):
        row=snapshot(args.root,args.name)
        if row.get('unix')!=last or args.once:
            last=row.get('unix')
            with (args.root/'state/dev40_watch.jsonl').open('a') as out:
                out.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
            if args.once or row['failure'] or row['teardown'] or (args.root/'state/finished.json').exists():
                return
        time.sleep(15)


if __name__=='__main__':main()
