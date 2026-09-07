"""Prepare the original reserved inputs without labels or model execution."""
import argparse
import hashlib
import json
from pathlib import Path

MASTER_SHA='3650adbda07de7ddd9ab9d686fe9f5f5084b63d9e562e10585f7e74213e5a4f4'


def select_inputs(source,split):
    ids=split['confirmation_ids']
    if len(ids)!=16 or len(set(ids))!=16:raise ValueError('reserved panel size differs')
    if set(ids)&(set(split['development_ids'])|set(split['training_pool_ids'])):
        raise ValueError('reserved IDs overlap development or training')
    tasks={task:source[task] for task in ids}
    if any(set(t)!={'train','test'} or any(set(q)!={'input'} for q in t['test']) for t in tasks.values()):
        raise ValueError('query labels or unexpected task fields forbidden')
    return tasks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','split','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    split_raw=args.split.read_bytes()
    if hashlib.sha256(split_raw).hexdigest()!=MASTER_SHA:raise ValueError('master split identity differs')
    split=json.loads(split_raw);source_raw=args.source.read_bytes()
    if hashlib.sha256(source_raw).hexdigest()!=split['source_sha256']:raise ValueError('source challenge identity differs')
    tasks=select_inputs(json.loads(source_raw),split)
    args.output.mkdir(parents=True)
    (args.output/'challenges.json').write_text(json.dumps(tasks,indent=2)+'\n')
    (args.output/'split_manifest.json').write_bytes(split_raw)
    (args.output/'EVALUATION_PANEL').write_text('confirmation\n')
    (args.output/'panel_receipt.json').write_text(json.dumps({'panel':'confirmation','master_split_sha256':MASTER_SHA,
        'source_sha256':split['source_sha256'],'tasks':len(tasks),'queries':sum(len(t['test']) for t in tasks.values()),
        'query_labels_read':False,'model_execution_started':False,'selected_policy_required_before_execution':True},indent=2)+'\n')
    (args.output/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(args.output.iterdir())))
    print((args.output/'panel_receipt.json').read_text())


if __name__=='__main__':main()
