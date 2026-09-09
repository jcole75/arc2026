"""Host-side scoring of a completed, frozen corrected-snake TTT probe."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def pixel_accuracy(prediction, truth):
    if len(prediction)!=len(truth) or any(len(a)!=len(b) for a,b in zip(prediction,truth)):
        return 0.0
    return sum(a==b for p,t in zip(prediction,truth) for a,b in zip(p,t))/sum(map(len,truth))


def score(output, solutions):
    protocol=json.loads((output/'protocol.json').read_text())
    status=json.loads((output/'status.json').read_text())
    if status['stage']!='complete':
        raise RuntimeError('Do not score an unfinished probe')
    records=[json.loads(line) for line in (output/'predictions.jsonl').read_text().splitlines() if line]
    expected={(task,arm) for task in protocol['task_ids'] for arm in protocol['arms']}
    indexed={(r['task_id'],r['arm']):r for r in records}
    assert set(indexed)==expected and len(records)==len(expected)
    for record in records:
        assert record['optimizer_steps']==protocol['task_steps'][record['task_id']]
    # Labels are opened only after the complete, prespecified prediction set
    # has been verified. They never enter the training/inference process.
    truths=json.loads(solutions.read_text())
    rows=[]
    for task in protocol['task_ids']:
        truth=truths[task][0]
        row={'task_id':task}
        for arm in protocol['arms']:
            record=indexed[task,arm]
            grids=record['result'][task+'_0']['predecoded_grids']
            row[arm]={'top1':bool(grids and grids[0]==truth),'top2':truth in grids[:2],
                      'pixel_at2':max([pixel_accuracy(p,truth) for p in grids[:2]] or [0.0]),
                      'train_seconds':record['train_seconds'],'inference_seconds':record['inference_seconds']}
        rows.append(row)
    report={'tasks':len(rows),'seed':protocol['seed'],'rows':rows,
            'solutions_sha256':hashlib.sha256(solutions.read_bytes()).hexdigest(),
            'protocol_sha256':hashlib.sha256((output/'protocol.json').read_bytes()).hexdigest(),
            'predictions_sha256':hashlib.sha256((output/'predictions.jsonl').read_bytes()).hexdigest(),
            'elapsed_seconds':status['elapsed_seconds'],'summary':{}}
    for arm in protocol['arms']:
        report['summary'][arm]={key:sum(r[arm][key] for r in rows) for key in ['top1','top2','train_seconds','inference_seconds']}
        report['summary'][arm]['mean_pixel_at2']=sum(r[arm]['pixel_at2'] for r in rows)/len(rows)
    report['mixed_gains']=[r['task_id'] for r in rows if r['row_snake']['top2'] and not r['row']['top2']]
    report['mixed_losses']=[r['task_id'] for r in rows if r['row']['top2'] and not r['row_snake']['top2']]
    (output/'scored_results.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# Corrected snake TTT: paired Hard10 results','',
           '| Arm | Top-1 | Top-2 | Pixel @2 | Training seconds | Inference seconds |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for arm,values in report['summary'].items():
        lines.append(f"| {arm} | {values['top1']}/{len(rows)} | {values['top2']}/{len(rows)} | {values['mean_pixel_at2']:.4f} | {values['train_seconds']:.1f} | {values['inference_seconds']:.1f} |")
    lines+=['',f"Mixed-arm gains: {report['mixed_gains']}; losses: {report['mixed_losses']}.",'',
            'One seed on the historical development panel. This is a matched local pilot, not a hidden benchmark or an exact rerun of the earlier LoRA experiments.','']
    (output/'results.md').write_text('\n'.join(lines))
    print(json.dumps(report['summary'],indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--solutions',type=Path,default=Path('data/arc-agi-1-5_eval_set_100_hard_solutions.json'))
    args=parser.parse_args()
    score(args.output,args.solutions)
