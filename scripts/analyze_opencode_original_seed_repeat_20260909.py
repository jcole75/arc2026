#!/usr/bin/env python3
"""Host-only score check for the two frozen original-policy repetitions."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=Path('/media/jcole75/8T/arc2026-runs')
RUNS=['opencode_original_current_source_random15_20260909',
      'opencode_original_current_source_random15_seed09_20260909_seedfix1']

def main():
    labels_path=ROOT/'data/arc-agi-2_evaluation_solutions.json'
    labels=json.loads(labels_path.read_text())
    runs=[]
    for run_id in RUNS:
        control=ROOT/'eval_out'/run_id
        live=json.loads((control/'live_score/LIVE_SCORE.json').read_text())
        assert live['run_terminal'] and live['all_arms_frozen']
        arm=live['arms']['original']
        submission_path=ARCHIVE/run_id/'original/pilot/submission.json'
        submission=json.loads(submission_path.read_text())
        records=json.loads((submission_path.parent/'records.json').read_text())['records']
        panel=live['panel_ids']
        seen={(row['task_id'],row['test_index']) for row in records}
        rows=[]
        for task in panel:
            expected=labels[task]
            actual=submission[task]
            assert len(actual)==len(expected)
            assert all((task,i) in seen for i in range(len(expected)))
            top1=sum(p['attempt_1']==g for p,g in zip(actual,expected))/len(expected)
            top2=sum(p['attempt_1']==g or p['attempt_2']==g for p,g in zip(actual,expected))/len(expected)
            rows.append({'task_id':task,'query_count':len(expected),'top1_points':top1,'top2_points':top2})
        top1=sum(row['top1_points'] for row in rows)
        top2=sum(row['top2_points'] for row in rows)
        assert top1==arm['official_top1_points'] and top2==arm['official_top2_points']
        elapsed=arm['clock']['startup_inclusive_elapsed_seconds']
        runs.append({'run_id':run_id,'task_count':len(panel),'query_count':len(seen),
                     'top1_points':top1,'top2_points':top2,'top2_percent':100*top2/len(panel),
                     'startup_inclusive_seconds':elapsed,'points_per_hour':3600*top2/elapsed,
                     'tokens':arm['tokens'],'rows':rows,
                     'submission_sha256':hashlib.sha256(submission_path.read_bytes()).hexdigest()})
    assert [r['task_id'] for r in runs[0]['rows']]==[r['task_id'] for r in runs[1]['rows']]
    paired=[{'task_id':a['task_id'],'seed10':a['top2_points'],'seed09':b['top2_points'],
             'delta':b['top2_points']-a['top2_points']} for a,b in zip(runs[0]['rows'],runs[1]['rows'])]
    report={'scope':'Host-only analysis; never deploy this report or labels to generation.',
            'independent_task_count':15,'repeated_runs':2,'runs':runs,'paired':paired,
            'mean_top2_points':sum(r['top2_points'] for r in runs)/2,
            'limitations':['Two seeds over the same exposed15tasks are not30 independent tasks.',
                           'Natural controller completion includes existing stage/rescue time limits; failed delivery does not prove semantic impossibility.',
                           'These repetitions do not validate a winning treatment or a confirmation panel.']}
    target=ROOT/'docs/experiments/opencode_original_seed_repeat_20260909.json'
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({**{k:v for k,v in report.items() if k not in ('runs','paired')},
                      'runs':[{k:v for k,v in r.items() if k not in ('rows','tokens')} for r in runs]},indent=2))

if __name__=='__main__':main()
