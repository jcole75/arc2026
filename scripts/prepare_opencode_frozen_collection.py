#!/usr/bin/env python3
"""Prepare a further batch from the original training-pool order, without resplitting."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from prepare_opencode_compaction_requests import verify_manifest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-bundle', type=Path, required=True)
    p.add_argument('--challenges', type=Path, required=True)
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--count', type=int, default=16)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('refusing overwrite')
    reference_sha = verify_manifest(args.reference_bundle, allow_python_cache=True)
    split = json.loads((args.reference_bundle/'split_manifest.json').read_text())
    if sha(args.challenges) != split['source_sha256']:
        raise ValueError('training challenge source changed')
    if args.start < 0 or args.count < 1:
        raise ValueError('invalid pool slice')
    selected = split['training_pool_ids'][args.start:args.start+args.count]
    if len(selected) != args.count:
        raise ValueError('pool exhausted')
    excluded = set(split['development_ids'])|set(split['confirmation_ids'])|set(split['excluded_ids'])
    if set(selected)&excluded:
        raise ValueError('prohibited collection task')
    source = json.loads(args.challenges.read_text())
    tasks = {task:{'train':source[task]['train'], 'test':[{'input':q['input']} for q in source[task]['test']]} for task in selected}
    shutil.copytree(args.reference_bundle, args.output, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    def save(name, value):
        (args.output/name).write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    save('data/challenges.json', tasks)
    save('data/empty_baseline.json', {task:[{'attempt_1':[[0]],'attempt_2':[[0]]} for q in tasks[task]['test']] for task in selected})
    save('data/panel.json', {'protocol':'arc-label-free-fixed-panels-v1',
        'source':{'sha256':sha(args.output/'data/challenges.json'),'task_count':len(tasks)},
        'dev_task_ids':selected,'confirm_task_ids':[], 'role':'teacher_training_collection_only'})
    from run_nvarc_opencode_fallback import load_task_panel
    load_task_panel(args.output/'data/panel.json', panel='dev', challenges_path=args.output/'data/challenges.json', challenges=tasks)
    save('collection_slice.json', {'reference_bundle_sha256':reference_sha,
        'split_sha256':sha(args.output/'split_manifest.json'), 'start':args.start,'count':args.count,
        'task_ids':selected,'query_outputs_used':False,'selection':'unchanged frozen training-pool order'})
    manifest = args.output/'SHA256SUMS'
    manifest.write_text(''.join(f'{sha(path)}  {path.relative_to(args.output)}\n'
        for path in sorted(args.output.rglob('*')) if path.is_file() and path != manifest))
    print(json.dumps({'bundle_sha256':sha(manifest),'task_ids':selected,'output':str(args.output)}))


if __name__ == '__main__':
    main()
