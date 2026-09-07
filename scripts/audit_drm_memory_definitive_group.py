"""Validate six-arm artifacts and learning without accessing query solutions."""
import argparse
import json
import math
from pathlib import Path

from audit_drm_memory_native_stage import normalize, sha


def audit(root):
    import torch
    import numpy as np
    torch.set_num_threads(4)
    seal=json.loads((root/'GENERATION_COMPLETE').read_text())
    job=json.loads((root/'job.json').read_text())
    plan=json.loads((root/'plan.json').read_text())
    assert plan['job']==job
    for rel,h in job['runtime_hashes'].items():
        assert sha(root/'runtime'/rel)==h
    for path,h in job['data_hashes'].items():
        assert sha(Path(path))==h
    cohort=job['cohort']
    panel=json.loads((root.parent/'challenges.json').read_text())
    expected_names={f'{start}_{t}_standard' for start in ('base','ttt') for t in ('frozen','reset','memory')}
    assert set(seal['prediction_hashes'])==expected_names
    for name,h in seal['prediction_hashes'].items():
        path=root/f'submission_{name}.json'
        assert sha(path)==h
        pred=json.loads(path.read_text())
        assert set(pred)==set(cohort['task_ids'])
        assert all(len(pred[t])==len(panel[t]['test']) for t in pred)
        assert all(set(row)=={'attempt_1','attempt_2'} for rows in pred.values() for row in rows)
    batches=torch.load(root/f'{cohort["name"]}_training_batches.pt',map_location='cpu',weights_only=True)
    assert len(batches)==sum(len(panel[t]['train']) for t in cohort['task_ids'])
    data=Path(cohort['original_airv_data'])
    names=json.loads((data/'identifiers.json').read_text())
    identifiers=np.load(data/'train/all__puzzle_identifiers.npy')
    spans=np.load(data/'train/all__puzzle_indices.npy')
    source_in=np.load(data/'train/all__inputs.npy')
    source_out=np.load(data/'train/all__labels.npy')
    expected=[]
    for t in cohort['task_ids']:
        identifier=names.index(t)
        pos=int(np.flatnonzero(identifiers==identifier)[0])
        start,end=map(int,spans[pos:pos+2])
        expected.extend((identifier,i,start,end) for i in range(start,end))
    assert len(expected)==len(batches)
    for b,(identifier,i,start,end) in zip(batches,expected,strict=True):
        assert b['puzzle_identifiers'].item()==identifier
        assert np.array_equal(b['inputs'][0].numpy(),source_in[i])
        assert np.array_equal(b['labels'][0].numpy(),source_out[i])
        capacity=b['support_inputs'].shape[1]
        peers=[j for j in range(start,end) if j!=i][:capacity]
        assert b['support_mask'][0].tolist()==[True]*len(peers)+[False]*(capacity-len(peers))
        assert np.array_equal(b['support_inputs'][0,:len(peers)].numpy(),source_in[peers])
        assert np.array_equal(b['support_labels'][0,:len(peers)].numpy(),source_out[peers])
    for b in batches:
        mask=b['support_mask'][0]
        assert mask.any()
        same_in=(b['support_inputs'][0,mask]==b['inputs'][0]).all(-1)
        same_out=(b['support_labels'][0,mask]==b['labels'][0]).all(-1)
        assert not (same_in & same_out).any()
    details={}
    for start in ('base','ttt'):
        initial=job['starting_points'][start]
        assert sha(Path(initial['checkpoint']))==initial['sha256']
        before=normalize(torch.load(initial['checkpoint'],map_location='cpu',weights_only=False)['model_state_dict'])
        for treatment in ('reset','memory'):
            arm=start+'_'+treatment
            record=json.loads((root/f'{cohort["name"]}_{arm}_learning.json').read_text())
            updates=record['updates']
            assert len(updates)==8*len(batches)
            assert [u['update'] for u in updates]==list(range(1,len(updates)+1))
            for row in updates:
                assert row['loss']>1e-8 and math.isfinite(row['loss'])
                assert 0<row['gradient_norm']<float('inf')
                g=row['memory_gradient_norm']
                assert math.isfinite(g) and (g>0 if treatment=='memory' else g==0)
            after=normalize(torch.load(root/f'{cohort["name"]}_{arm}.pt',map_location='cpu',weights_only=True))
            assert before.keys()==after.keys()
            changed=0
            for k,v in after.items():
                assert v.shape==before[k].shape and torch.isfinite(v).all()
                delta=float((v.float()-before[k].float()).abs().max())
                if k in record['weight_max_abs_deltas']:
                    assert delta==record['weight_max_abs_deltas'][k]
                changed+=int(delta>0)
            assert changed>0
            details[arm]=dict(updates=len(updates),changed_tensors=changed,
                              min_loss=min(u['loss'] for u in updates))
    timings=json.loads((root/'timings.json').read_text())
    evals=[x for x in timings if 'eval_seconds' in x]
    assert len(evals)==6 and len({x['forward_calls'] for x in evals})==1
    return dict(valid=True,query_scoring=False,learning=details,timings=timings,
                generation=seal,job_sha256=sha(root/'job.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    report=audit(args.root)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
