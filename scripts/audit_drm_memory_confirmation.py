"""CPU-only independent audit; never mutates the sealed generation archive."""
import hashlib
import json
from pathlib import Path
import subprocess
import torch
import math
import numpy as np

ROOT=Path('/media/jcole75/8T/arc2026-runs/drm_memory_stablemax_confirm12_20260905')


def main():
    torch.set_num_threads(4)
    subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],cwd=ROOT,check=True)
    plan=json.loads((ROOT/'plan.json').read_text())
    seal=json.loads((ROOT/'GENERATION_COMPLETE').read_text())
    assert hashlib.sha256((ROOT/'drm_memory_stablemax_confirmation.py').read_bytes()).hexdigest()==plan['script_sha256']
    for relative,digest in plan['runtime_sha256'].items():
        assert hashlib.sha256((ROOT/'runtime'/relative).read_bytes()).hexdigest()==digest
    tasks=[t for c in plan['cohorts'] for t in c['task_ids']]
    query_file=Path('/media/jcole75/8T/arc2026-runs/drm_w1280_step1600k_projected_group_best_20260822_v2/g3_s1750_total17500/suite/solutions.json')
    gold=json.loads(query_file.read_text())
    scores={}
    assert set(seal['prediction_hashes'])=={'frozen_standard','reset_standard','memory_standard'}
    dev=json.loads(Path('/media/jcole75/8T/arc2026-runs/drm_memory_stablemax_all_demo_dev6_20260905/plan.json').read_text())
    assert len(tasks)==12 and not set(tasks).intersection(t for c in dev['cohorts'] for t in c['task_ids'])
    for name,digest in seal['prediction_hashes'].items():
        path=ROOT/f'submission_{name}.json'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        pred=json.loads(path.read_text())
        assert set(pred)==set(tasks)
        scores[name]={}
        for k in (1,2):
            hits={t:[any(row[f'attempt_{a}']==target for a in range(1,k+1))
                      for row,target in zip(pred[t],gold[t],strict=True)] for t in tasks}
            scores[name][f'top{k}']={'official':sum(sum(v)/len(v) for v in hits.values()),
                        'exact_tasks':sum(all(v) for v in hits.values()),
                        'query_hits':sum(map(sum,hits.values())), 'per_task':hits}
    assert scores==json.loads((ROOT/'audit.json').read_text())['scores']
    weights={}
    support={}
    learning={}
    for c in plan['cohorts']:
        assert hashlib.sha256(Path(c['checkpoint']).read_bytes()).hexdigest()==c['checkpoint_sha256']
        original=torch.load(c['checkpoint'],map_location='cpu',weights_only=False)['model_state_dict']
        original={k.removeprefix('model.'):v for k,v in original.items()}
        weights[c['name']]={}
        for arm in ('reset','memory'):
            trained=torch.load(ROOT/f'{c["name"]}_{arm}.pt',map_location='cpu',weights_only=True)
            assert original.keys()==trained.keys()
            weights[c['name']][arm]={'changed_tensors':sum(not torch.equal(v,trained[k]) for k,v in original.items()),
                                   'total_tensors':len(original)}
            assert weights[c['name']][arm]['changed_tensors']>0
            record=json.loads((ROOT/f'{c["name"]}_{arm}_learning.json').read_text())
            for k,delta in record['weight_max_abs_deltas'].items():
                actual=float((trained[k].float()-original[k].float()).abs().max())
                assert actual==delta
            for row in record['updates']:
                assert row['loss']>1e-8 and math.isfinite(row['loss'])
                assert row['gradient_norm']>0 and math.isfinite(row['gradient_norm'])
                g=row['memory_gradient_norm']
                assert math.isfinite(g) and (g>0 if arm=='memory' else g==0)
            learning[c['name']+'_'+arm]=record['updates']
        batches=torch.load(ROOT/f'{c["name"]}_training_batches.pt',map_location='cpu',weights_only=True)
        data=Path(c['original_airv_data'])
        names=json.loads((data/'identifiers.json').read_text())
        identifiers=np.load(data/'train/all__puzzle_identifiers.npy')
        spans=np.load(data/'train/all__puzzle_indices.npy')
        inputs=np.load(data/'train/all__inputs.npy')
        labels=np.load(data/'train/all__labels.npy')
        expected=[]
        for task in c['task_ids']:
            identifier=names.index(task)
            pos=int(np.flatnonzero(identifiers==identifier)[0])
            start,end=map(int,spans[pos:pos+2])
            expected.extend((identifier,i) for i in range(start,end))
        assert len(batches)==len(expected)
        for batch,(identifier,i) in zip(batches,expected,strict=True):
            assert batch['puzzle_identifiers'].item()==identifier
            assert np.array_equal(batch['inputs'][0].numpy(),inputs[i])
            assert np.array_equal(batch['labels'][0].numpy(),labels[i])
        for arm in ('reset','memory'):
            assert len(learning[c['name']+'_'+arm])==8*len(batches)
        support[c['name']]=[]
        for batch in batches:
            mask=batch['support_mask'][0]
            assert mask.any()
            same_input=(batch['support_inputs'][0][mask]==batch['inputs'][0]).all(-1)
            same_target=(batch['support_labels'][0][mask]==batch['labels'][0]).all(-1)
            assert not (same_input & same_target).any(), 'target demo duplicated in context'
            support[c['name']].append(int(mask.sum()))
    losses=[row['loss'] for rows in learning.values() for row in rows]
    report={'manifest_verified':True,'scores_verified':True,'weights':weights,'support_counts':support,
            'training_logged_updates':len(losses),'nonzero_logged_losses':sum(v!=0 for v in losses),
            'classification':'VALID_LEARNING_TASK_DISJOINT_CONFIRMATION',
            'generation':seal,'scores':scores,'promotion':False,
            'timings':json.loads((ROOT/'timings.json').read_text())}
    output=Path('/home/jcole75/arc2026/docs/experiments/drm_memory_stablemax_confirm12_20260905_audit.json')
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='scores'},indent=2))


if __name__=='__main__':
    main()
