#!/usr/bin/env python3
"""Freeze the original development panel with query inputs only."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',type=Path,required=True)
    parser.add_argument('--challenges',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    split=json.loads(args.split.read_text())
    if sha(args.challenges)!=split['source_sha256']:raise ValueError('source challenge identity mismatch')
    selected=split['development_ids']
    if len(selected)!=16 or len(set(selected))!=16 or set(selected)&(set(split['training_pool_ids'])|set(split['confirmation_ids'])):
        raise ValueError('development split mismatch')
    source=json.loads(args.challenges.read_text())
    tasks={task:{'train':source[task]['train'],'test':[{'input':q['input']} for q in source[task]['test']]} for task in selected}
    args.output.mkdir(parents=True)
    (args.output/'challenges.json').write_text(json.dumps(tasks,indent=2)+'\n')
    shutil.copy2(args.split,args.output/'split_manifest.json')
    repo=Path(__file__).resolve().parents[1]
    for name in ['run_opencode_compact_policy.py','opencode_compact_policy.py',
                 'generate_opencode_compact_explanations.py','prepare_opencode_compaction_requests.py']:
        shutil.copy2(repo/'scripts'/name,args.output/name)
    manifest={'schema':'opencode-compact-development-v1','task_ids':selected,
        'split_sha256':sha(args.split),'source_sha256':sha(args.challenges),
        'query_outputs_in_bundle':False,'training_use_permitted':False,
        'challenge_sha256':sha(args.output/'challenges.json')}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    paths=sorted(args.output.iterdir())
    (args.output/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in paths))
    print(json.dumps({'bundle_sha256':sha(args.output/'SHA256SUMS'),'tasks':len(tasks),
                      'queries':sum(len(t['test']) for t in tasks.values())}))


if __name__=='__main__':main()
