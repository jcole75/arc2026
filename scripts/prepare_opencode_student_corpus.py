#!/usr/bin/env python3
"""Bind the unchanged first admitted teacher corpus to the frozen student plan."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from prepare_opencode_compaction_requests import verify_manifest

PARENT_MANIFEST='b8910afbcefe57b6c875e485e370f563622b4ece83e6805f74020c78b59fb81d'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','student-plan','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    identity=verify_manifest(args.source)
    if identity!=PARENT_MANIFEST:raise ValueError('student corpus must be the first admitted 27B corpus')
    parent=json.loads((args.source/'manifest.json').read_text())
    plan=json.loads(args.student_plan.read_text())
    if parent['status']!='READY_FOR_TOKENIZATION' or parent['tasks']<12 or parent['genuine_repairs']<4:
        raise ValueError('parent corpus was not admitted')
    if plan['schema']!='opencode-pro-single-student-gate-v1' or plan['model']!='Qwen/Qwen3.5-4B':
        raise ValueError('unplanned student')
    args.output.mkdir(parents=True)
    shutil.copy2(args.source/'train.jsonl',args.output/'train.jsonl')
    report={**parent,'plan_sha256':sha(args.student_plan),'parent_manifest_sha256':identity,
            'parent_plan_sha256':parent['plan_sha256'],'student_model':plan['model'],
            'training_approved':False,'status':'READY_FOR_TOKENIZATION'}
    (args.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.output/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(args.output.iterdir()) if p.is_file()))
    print(json.dumps({'status':report['status'],'rows':report['rows'],'tasks':report['tasks'],
        'training_bytes_unchanged':sha(args.output/'train.jsonl')==sha(args.source/'train.jsonl')}))


if __name__=='__main__':main()
