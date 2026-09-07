"""Terminal-only CPU scoring and paired group-cluster analysis."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from audit_drm_memory_definitive_group import audit as audit_group
from audit_drm_memory_native_stage import sha
from drm_memory_paired_statistics import paired_group_summary

ARMS=[f'{s}_{t}_standard' for s in ('base','ttt') for t in ('frozen','reset','memory')]


def valid_grid(value):
    return (isinstance(value,list) and 1<=len(value)<=30
            and isinstance(value[0],list) and 1<=len(value[0])<=30
            and all(isinstance(row,list) and len(row)==len(value[0])
                    and all(type(cell) is int and 0<=cell<=9 for cell in row)
                    for row in value))


def score(root,solutions):
    marker=json.loads((root/'ALL_GENERATION_COMPLETE').read_text())
    assert marker['groups']==16 and marker['seeds']==3 and marker['arms']==6
    manifest=json.loads((root/'panel_manifest.json').read_text())
    execution=json.loads((root/'execution_scripts.json').read_text())
    assert execution, 'Execution fingerprints required'
    assert all(sha(Path(__file__).parent/name)==h for name,h in execution.items())
    panel=json.loads((root/'challenges.json').read_text())
    panel_digest=hashlib.sha256(json.dumps(panel,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert panel_digest==manifest['panel_content_sha256']
    groups=manifest['groups'];seeds=manifest['paired_seeds']
    assert len(groups)==16 and len(seeds)==3
    task_ids=[t for group in groups for t in group]
    assert len(task_ids)==len(set(task_ids))==48
    records={}
    all_audits=[]
    # Verify every stage before the solution file is even opened.
    for seed in seeds:
        for group,tasks in enumerate(groups):
            stage=root/f'comparison_seed{seed}_group{group:02d}'
            checked=audit_group(stage)
            assert checked==json.loads((stage/'STRUCTURAL_AUDIT.json').read_text())
            job=json.loads((stage/'job.json').read_text())
            assert job['seed']==seed and job['cohort']['task_ids']==tasks
            assert job['panel_content_sha256']==manifest['panel_content_sha256']
            all_audits.append(checked)
            for arm in ARMS:
                records.setdefault((seed,arm),{}).update(json.loads((stage/f'submission_{arm}.json').read_text()))
    assert all(set(x)==set(task_ids) for x in records.values())
    gold=json.loads(solutions.read_text())
    scores={arm:{'top1':[],'top2':[]} for arm in ARMS}
    counts={arm:[] for arm in ARMS}
    hits={}
    for arm in ARMS:
        for seed in seeds:
            per_k={}
            for k in (1,2):
                task_hits={t:[any(row[f'attempt_{a}']==answer for a in range(1,k+1))
                              for row,answer in zip(records[seed,arm][t],gold[t],strict=True)] for t in task_ids}
                assert all(task_hits.values())
                scores[arm][f'top{k}'].append([sum(task_hits[t])/len(task_hits[t]) for t in task_ids])
                per_k[f'top{k}']=dict(official_points=sum(scores[arm][f'top{k}'][-1]),
                     exact_tasks=sum(all(v) for v in task_hits.values()),query_hits=sum(map(sum,task_hits.values())))
                hits[f'{seed}/{arm}/top{k}']=task_hits
            rows=[row for t in task_ids for row in records[seed,arm][t]]
            coverage=dict(queries=len(rows),
                valid_attempt1=sum(valid_grid(r['attempt_1']) for r in rows),
                valid_attempt2=sum(valid_grid(r['attempt_2']) for r in rows),
                both_empty=sum(r['attempt_1']==[] and r['attempt_2']==[] for r in rows),
                malformed_nonempty_slots=sum(r[a]!=[] and not valid_grid(r[a])
                    for r in rows for a in ('attempt_1','attempt_2')))
            counts[arm].append(dict(seed=seed,metrics=per_k,output_coverage=coverage))
    indices=[list(range(i,i+3)) for i in range(0,48,3)]
    pairs={'primary_memory_after_ttt':('ttt_reset_standard','ttt_memory_standard'),
           'memory_after_ttt_vs_native':('ttt_frozen_standard','ttt_memory_standard'),
           'memory_from_base':('base_reset_standard','base_memory_standard'),
           'ordinary_ttt_benefit':('base_frozen_standard','ttt_frozen_standard')}
    comparisons={name:{k:paired_group_summary(scores[a][k],scores[b][k],indices)
                       for k in ('top1','top2')} for name,(a,b) in pairs.items()}
    primary=comparisons['primary_memory_after_ttt']['top2']
    vs_native=comparisons['memory_after_ttt_vs_native']['top2']
    costs={arm:dict(curriculum_training_seconds=0.,inference_seconds=0.) for arm in ARMS}
    for report in all_audits:
        for row in report['timings']:
            cost=costs[row['arm']+'_standard']
            cost['curriculum_training_seconds']+=row.get('training_seconds',0)
            cost['inference_seconds']+=row.get('eval_seconds',0)
    native_seconds=sum(json.loads((root/f'native_seed{seed}_group{g:02d}_audit.json').read_text())['wall_seconds']
                       for seed in seeds for g in range(16))
    generation_seconds=sum(json.loads((root/f'comparison_seed{seed}_group{g:02d}'/'GENERATION_COMPLETE').read_text())['wall_seconds']
                           for seed in seeds for g in range(16))
    for arm,cost in costs.items():
        cost['native_ttt_seconds_if_used']=native_seconds if arm.startswith('ttt_') else 0.
        cost['per_seed_total_seconds']=sum(cost.values())/3
    return dict(panel_tasks=48,panel_queries=manifest['query_count'],seeds=seeds,
        source_solution_sha256=sha(solutions),scorer_sha256=sha(Path(__file__)),
        scores=counts,per_query_hits=hits,comparisons=comparisons,costs=costs,
        native_training_wall_seconds_once=native_seconds,
        six_arm_generation_wall_seconds=generation_seconds,
        actual_stage_wall_seconds=native_seconds+generation_seconds,
        cost_scope='Sum of sequential stage wall times, excluding inter-stage waits and CPU audits; native TTT counted once',
        decision=('POSITIVE_PRIMARY_EVIDENCE_NOT_DEPLOYED' if primary['delta_points_ci95'][0]>0
                   and vs_native['mean_delta_points']>=0 else 'NO_CONCLUSIVE_DEPLOYMENT_ADVANTAGE'),
        promotion=False,uncertainty='16 group clusters; three fixed paired seeds; secondary comparisons exploratory; no equivalence claim')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--solutions',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    assert not args.output.exists()
    result=score(args.root,args.solutions)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(result['decision'])
