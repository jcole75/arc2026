#!/usr/bin/env python3
"""Audit frozen OpenCode training eligibility without reading query solutions."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def validate(split, training, evaluation_ids):
    names = ('training_pool_ids','development_ids','confirmation_ids')
    partitions = {name:set(split[name]) for name in names}
    for name, ids in partitions.items():
        if len(ids) != len(split[name]) or not ids or not ids <= set(training):
            raise ValueError(f'invalid partition: {name}')
        if ids & set(evaluation_ids):
            raise ValueError(f'official evaluation overlap: {name}')
        if ids & set(split['excluded_ids']):
            raise ValueError(f'historical exclusion overlap: {name}')
    for i, left in enumerate(names):
        for right in names[i+1:]:
            if partitions[left] & partitions[right]:
                raise ValueError('task-ID split overlap')
    if not set(split['pilot_ids']) <= partitions['training_pool_ids']:
        raise ValueError('pilot not entirely in training pool')
    fingerprints = {}
    for name, ids in partitions.items():
        fingerprints[name] = {}
        for tid in ids:
            # Demonstration order does not create an independent task.
            signature = digest(sorted(digest(pair) for pair in training[tid]['train']))
            fingerprints[name].setdefault(signature, []).append(tid)
    overlaps = []
    for i,left in enumerate(names):
        for right in names[i+1:]:
            for signature in sorted(set(fingerprints[left]) & set(fingerprints[right])):
                overlaps.append({'left':left,'right':right,'left_ids':fingerprints[left][signature],
                                 'right_ids':fingerprints[right][signature],'signature':signature})
    if overlaps:
        raise ValueError('duplicate demonstration-set leakage: '+json.dumps(overlaps))
    return {'status':'PASS','partition_counts':{k:len(v) for k,v in partitions.items()},
            'pilot_ids':split['pilot_ids'],'exact_demonstration_set_overlap':False,
            'query_solutions_read':False,'query_outputs_used':False,
            'mechanism_family_disjointness':'not established by task IDs or exact-duplicate checks',
            'historical_exclusion_scope':split['historical_coverage']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',type=Path,required=True)
    p.add_argument('--training-challenges',type=Path,required=True)
    p.add_argument('--evaluation-challenges',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise SystemExit('refusing overwrite')
    blobs={str(path):path.read_bytes() for path in [args.split,args.training_challenges,args.evaluation_challenges]}
    hashes={path:hashlib.sha256(raw).hexdigest() for path,raw in blobs.items()}
    split=json.loads(blobs[str(args.split)])
    if (hashes[str(args.training_challenges)]!=split['source_sha256']
            or hashes[str(args.evaluation_challenges)]!=split['evaluation_source_sha256']):
        raise ValueError('source challenge hash changed')
    report=validate(split,json.loads(blobs[str(args.training_challenges)]),json.loads(blobs[str(args.evaluation_challenges)]).keys())
    report['source_sha256']=hashes
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
