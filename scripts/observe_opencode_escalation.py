"""Publish immutable cascade snapshots while preserving valid student slots."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from observe_opencode_publications import coherent_snapshot,durable
from opencode_selective_escalation import preserve_and_merge


def recorded_predictions(submission,records):
    """Exclude baseline placeholders lacking a completed prediction record."""
    result={}
    seen=set()
    for record in records:
        task=record['task_id'];index=int(record['test_index'])
        if task not in submission or not 0<=index<len(submission[task]) or (task,index) in seen:
            raise ValueError('teacher record coverage differs')
        seen.add((task,index))
        result.setdefault(task,[{'attempt_1':[],'attempt_2':[]} for _ in submission[task]])
        for key in ('attempt_1','attempt_2'):
            prediction=record.get(key)
            if prediction is not None and record.get(key+'_source'):
                if prediction!=submission[task][index][key]:raise ValueError('record prediction differs from publication')
                result[task][index][key]=prediction
    return result


def publish(output,submission,sequence,started,source):
    raw=json.dumps(submission,sort_keys=True,separators=(',',':')).encode()
    name=f'checkpoint_{sequence:06d}'
    durable(output/f'{name}.submission.json',raw)
    observed=time.time()
    if observed>started+3600:
        return None
    receipt={'checkpoint_sequence':sequence,'observed_unix':observed,
             'submission_sha256':hashlib.sha256(raw).hexdigest(),'source':source}
    durable(output/f'{name}.receipt.json',json.dumps(receipt,indent=2).encode())
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','challenges'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--started-unix',type=float,required=True)
    args=p.parse_args();root=args.root;started=args.started_unix
    tasks=json.loads(args.challenges.read_text())
    if any(set(q)!={'input'} for t in tasks.values() for q in t['test']):raise ValueError('query labels forbidden')
    primary_path=root/'student/evaluation/submission.json'
    primary_raw=primary_path.read_bytes();primary=json.loads(primary_raw)
    primary_sha=hashlib.sha256(primary_raw).hexdigest()
    output=root/'publication_observations';output.mkdir()
    current=primary;sequence=0;seen=set()
    receipt=publish(output,current,sequence,started,{'phase':'student','submission_sha256':primary_sha})
    if receipt is None:raise ValueError('student snapshot reached observer after global deadline')
    while time.time()<started+3600:
        try:
            snapshot=coherent_snapshot(root/'teacher/pilot/submission.json',root/'teacher/pilot/records.json')
        except (FileNotFoundError,KeyError,json.JSONDecodeError):snapshot=None
        if snapshot:
            raw,meta=snapshot;key=int(meta['checkpoint_sequence'])
            if key not in seen:
                records_raw=(root/'teacher/pilot/records.json').read_bytes()
                records=json.loads(records_raw)
                canonical=json.dumps(json.loads(raw),sort_keys=True,separators=(',',':')).encode()
                if records['metadata']['checkpoint_sequence']!=key or records['metadata']['last_checkpoint_submission_sha256']!=hashlib.sha256(canonical).hexdigest():
                    continue
                candidate,replacements=preserve_and_merge(primary,recorded_predictions(json.loads(raw),records['records']),tasks)
                sequence+=1
                durable(output/f'teacher_{sequence:06d}.records.json',records_raw)
                durable(output/f'teacher_{sequence:06d}.submission.json',raw)
                result=publish(output,candidate,sequence,started,{'phase':'teacher','checkpoint_sequence':key,
                    'submission_sha256':hashlib.sha256(raw).hexdigest(),'student_submission_sha256':primary_sha,
                    'records_sha256':hashlib.sha256(records_raw).hexdigest(),
                    'replacements':replacements})
                if result is not None:current=candidate
                seen.add(key)
        if (root/'teacher/GENERATION_FROZEN').exists() or (root/'TEACHER_SKIPPED').exists():break
        time.sleep(1)
    if primary_path.read_bytes()!=primary_raw:raise ValueError('student primary changed during escalation')
    durable(root/'submission.json',json.dumps(current,indent=2).encode())
    durable(root/'CASCADE_FROZEN.json',json.dumps({'status':'CASCADE_FROZEN_NOT_SCORED',
        'global_started_unix':started,'completed_unix':time.time(),'global_deadline_unix':started+3600,
        'query_labels_read':False,'promoted':False}).encode())


if __name__=='__main__':main()
