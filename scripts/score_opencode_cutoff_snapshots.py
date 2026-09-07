#!/usr/bin/env python3
"""Score frozen publication snapshots offline using global, startup-inclusive time."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

from analyze_opencode_candidate_delivery import grid


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def points(submission, solutions, task_ids):
    if set(submission)!=set(task_ids):raise ValueError('submission task panel differs')
    task_points=[];hits=0
    for task in task_ids:
        truth=solutions[task]
        rows=submission[task]
        if not truth or len(rows)!=len(truth):raise ValueError('query count differs')
        correct=0
        for row,target in zip(rows,truth):
            if not grid(target):raise ValueError('invalid scoring target')
            if set(row)!={'attempt_1','attempt_2'}:raise ValueError('submission slot schema differs')
            correct+=any(grid(row[key]) and row[key]==target for key in ('attempt_1','attempt_2'))
        hits+=correct;task_points.append(correct/len(truth))
    return {'task_macro':sum(task_points)/len(task_points),'task_points':sum(task_points),
            'query_hits':hits,'tasks':len(task_points),'queries':sum(len(solutions[t]) for t in task_ids)}


def curve(snapshots, solutions, task_ids, started, cutoffs):
    empty={task:[{'attempt_1':[],'attempt_2':[]} for q in solutions[task]] for task in task_ids}
    snapshots=sorted(snapshots,key=lambda row:row['observed_unix'])
    if any(row['observed_unix']<started for row in snapshots):raise ValueError('snapshot precedes global start')
    result=[]
    for cutoff in cutoffs:
        eligible=[r for r in snapshots if r['observed_unix']<=started+cutoff]
        chosen=eligible[-1] if eligible else None
        result.append({'cutoff_seconds':cutoff,'observed_elapsed_seconds':chosen['observed_unix']-started if chosen else None,
                       **points(chosen['submission'] if chosen else empty,solutions,task_ids)})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True,help='Frozen JSON list of name, kind (compact/champion), root')
    p.add_argument('--split',type=Path,required=True)
    p.add_argument('--solutions',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--panel',choices=('development','confirmation'),default='development')
    args=p.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    specs=json.loads(args.runs.read_text())
    if not specs or len({s['name'] for s in specs})!=len(specs):raise ValueError('empty or duplicate arms')
    task_ids=json.loads(args.split.read_text())[args.panel+'_ids']
    frozen=[];arm_metadata={};challenge_hashes=set()
    inputs={str(args.runs):sha(args.runs),str(args.split):sha(args.split)}
    # Validate every arm is frozen before opening the labels file.
    for spec in specs:
        root=Path(spec['root']);snapshots=[]
        if spec['kind']=='compact':
            complete=root/'COMPLETE.json';generation=root/'GENERATION_FROZEN.json';run_path=root/'run.json'
            run=json.loads(run_path.read_text());done=json.loads(complete.read_text())
            if run.get('panel','development')!=args.panel:raise ValueError('compact panel role differs')
            json.loads(generation.read_text())
            if run['split_sha256']!=sha(args.split):raise ValueError('compact split identity differs')
            if run['global_budget_seconds']!=3600 or done['status']!='GENERATED_AND_HOST_FINALIZED_NOT_SCORED':
                raise ValueError('unexpected compact completion contract')
            started=run['global_started_unix']
            replicate=run['replicate']
            finished=done['completed_unix']
            if done['global_deadline_unix']!=started+3600:raise ValueError('compact cutoff changed')
            challenge_hashes.add(run['challenges_sha256'])
            for item in done['deliveries']:
                rel=Path(item['snapshot'])
                if rel.is_absolute() or '..' in rel.parts:raise ValueError('unsafe snapshot path')
                snapshots.append((root/rel,item))
            required=[complete,generation,run_path]
        elif spec['kind']=='champion':
            generation=root/'GENERATION_FROZEN';generation.read_bytes()
            started=float((root/'GLOBAL_STARTED_UNIX').read_text())
            replicate=spec['replicate']
            panel=json.loads((root/'panel.json').read_text())
            panel_key='dev_task_ids' if args.panel=='development' else 'confirm_task_ids'
            if set(panel[panel_key])!=set(task_ids):raise ValueError('champion panel differs')
            challenge_hashes.add(panel['source']['sha256'])
            finished=datetime.fromisoformat(generation.read_text().strip()).timestamp()
            for receipt in sorted((root/'publication_observations').glob('*.receipt.json')):
                item=json.loads(receipt.read_text());inputs[str(receipt)]=sha(receipt)
                snapshots.append((receipt.with_name(receipt.name.replace('.receipt.json','.submission.json')),item))
            required=[generation,root/'GLOBAL_STARTED_UNIX',root/'panel.json']
        elif spec['kind']=='cascade':
            generation=root/'CASCADE_FROZEN.json';done=json.loads(generation.read_text())
            run_path=root/'student/evaluation/run.json';run=json.loads(run_path.read_text())
            if run.get('panel','development')!=args.panel:raise ValueError('cascade panel role differs')
            started=run['global_started_unix'];replicate=run['replicate'];finished=done['completed_unix']
            if (done['status']!='CASCADE_FROZEN_NOT_SCORED' or done['global_started_unix']!=started
                    or done['global_deadline_unix']!=started+3600 or run['global_budget_seconds']!=1200
                    or run['split_sha256']!=sha(args.split)):
                raise ValueError('cascade scope or clock differs')
            (root/'ESCALATION_ARM_COMPLETE').read_bytes()
            challenge_hashes.add(run['challenges_sha256'])
            for receipt in sorted((root/'publication_observations').glob('*.receipt.json')):
                item=json.loads(receipt.read_text());inputs[str(receipt)]=sha(receipt)
                snapshots.append((receipt.with_name(receipt.name.replace('.receipt.json','.submission.json')),item))
            required=[generation,run_path,root/'ESCALATION_ARM_COMPLETE']
        else:raise ValueError('unsupported arm kind')
        captured=[]
        for path,item in snapshots:
            actual=sha(path)
            if actual!=item['submission_sha256']:raise ValueError('snapshot identity mismatch')
            inputs[str(path)]=actual
            captured.append({'observed_unix':item['observed_unix'],'submission':json.loads(path.read_text())})
        for path in required:inputs[str(path)]=sha(path)
        if finished<started:raise ValueError('completion precedes global start')
        if replicate not in (0,1):raise ValueError('unexpected replicate')
        arm_metadata[spec['name']]={'kind':spec['kind'],'global_started_unix':started,
            'replicate':replicate,
            'observed_completion_seconds':finished-started,
            'budget_capped_completion_seconds':min(3600,finished-started)}
        frozen.append((spec['name'],started,captured))
    if len(challenge_hashes)!=1:raise ValueError('compared challenge contents differ')
    solutions=json.loads(args.solutions.read_text());inputs[str(args.solutions)]=sha(args.solutions)
    results={name:curve(snapshots,solutions,task_ids,started,[600,1200,1800,2400,3000,3600])
             for name,started,snapshots in frozen}
    if any(sha(Path(path))!=expected for path,expected in inputs.items()):raise ValueError('scoring input changed')
    report={'schema':'opencode-observed-cutoff-score-v1','results':results,'arm_metadata':arm_metadata,
            'panel':args.panel,
            'challenges_sha256':next(iter(challenge_hashes)),'source_sha256':inputs,
            'solutions_path':str(args.solutions),
            'time_semantics':'conservative observed availability; includes startup via external global start',
            'labels_used_only_after_all_arms_frozen':True,'promotion':False,
            'scope':'delivered top-2 snapshot correctness; protocol audits and paired advancement gate remain separate'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
