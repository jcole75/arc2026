#!/usr/bin/env python3
"""Apply the frozen paired correctness/time gate after independent protocol audit."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def assess(candidate, controls):
    if len(candidate)!=2 or any(len(control)!=2 for control in controls) or len(controls)!=2:
        raise ValueError('two paired replicates and two controls required')
    if any(not math.isfinite(row['score']) or not 0<=row['score']<=1 or not math.isfinite(row['seconds']) or row['seconds']<0
           for arm in [candidate,*controls] for row in arm):raise ValueError('invalid score or timing metric')
    if any(not row['protocol_clean'] for arm in [candidate,*controls] for row in arm):
        return {'eligible':False,'reason':'protocol_audit_not_clean'}
    if any(candidate[i]['score']<control[i]['score'] for control in controls for i in range(2)):
        return {'eligible':False,'reason':'per_replicate_quality_regression'}
    total=sum(row['score'] for row in candidate)
    mean_time=sum(row['seconds'] for row in candidate)/2
    wins=[]
    for control in controls:
        control_total=sum(row['score'] for row in control)
        control_time=sum(row['seconds'] for row in control)/2
        wins.append(total>control_total or (total==control_total and mean_time<=0.85*control_time))
    return {'eligible':all(wins),'reason':'paired_gate_pass' if all(wins) else 'no_required_quality_or_time_gain',
            'pooled_score':total/2,'mean_seconds':mean_time}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores',type=Path,required=True)
    p.add_argument('--protocol-audit',type=Path,required=True)
    p.add_argument('--mapping',type=Path,required=True,help='Two base names, two champion names, and candidate checkpoint-to-two-names mapping')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--candidate-kind',choices=('compact','cascade'),default='compact')
    args=p.parse_args()
    if args.output.exists():raise ValueError('refusing overwrite')
    raw=args.scores.read_bytes();scores=json.loads(raw)
    audit=json.loads(args.protocol_audit.read_text());mapping=json.loads(args.mapping.read_text())
    if audit['score_file_sha256']!=hashlib.sha256(raw).hexdigest():raise ValueError('protocol audit refers to different score evidence')
    if audit['status']!='COMPLETE':raise ValueError('protocol audit incomplete')
    if not 1<=len(mapping['candidates'])<=2:raise ValueError('unexpected checkpoint sweep')
    all_names=mapping['base']+mapping['champion']+[name for pair in mapping['candidates'].values() for name in pair]
    if len(all_names)!=len(set(all_names)) or set(all_names)!=set(scores['results']):raise ValueError('arm mapping coverage differs')
    def arm(names):
        if [scores['arm_metadata'][name]['replicate'] for name in names]!=[0,1]:
            raise ValueError('replicates must be paired in frozen order')
        rows=[]
        for name in names:
            cutoff=[r for r in scores['results'][name] if r['cutoff_seconds']==3600]
            if len(cutoff)!=1:raise ValueError('missing global cutoff score')
            rows.append({'score':cutoff[0]['task_macro'],
                         'seconds':scores['arm_metadata'][name]['observed_completion_seconds'],
                         'protocol_clean':audit['arms'][name]['protocol_clean'] is True})
        return rows
    if any(scores['arm_metadata'][name]['kind']!='champion' for name in mapping['champion']):raise ValueError('champion kind mismatch')
    if any(scores['arm_metadata'][name]['kind']!='compact' for name in mapping['base']):raise ValueError('base kind mismatch')
    if any(scores['arm_metadata'][name]['kind']!=args.candidate_kind for pair in mapping['candidates'].values() for name in pair):raise ValueError('candidate kind mismatch')
    controls=[arm(mapping['base']),arm(mapping['champion'])]
    results={name:assess(arm(names),controls) for name,names in mapping['candidates'].items()}
    passed=[name for name,result in results.items() if result['eligible']]
    selected=sorted(passed,key=lambda name:(-results[name]['pooled_score'],results[name]['mean_seconds'],name))[0] if passed else None
    report={'schema':'opencode-paired-compression-selection-v1','selected_checkpoint':selected,
            'candidate_kind':args.candidate_kind,
            'candidate_results':results,'scores_sha256':hashlib.sha256(raw).hexdigest(),
            'protocol_audit_sha256':hashlib.sha256(args.protocol_audit.read_bytes()).hexdigest(),
            'mapping_sha256':hashlib.sha256(args.mapping.read_bytes()).hexdigest(),
            'confirmation_complete':False,'four_l4_complete':False,'promoted':False}
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
