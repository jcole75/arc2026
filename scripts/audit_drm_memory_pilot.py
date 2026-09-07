"""CPU-only independent audit; never mutates the sealed generation archive."""
import hashlib
import json
from pathlib import Path
import subprocess
import torch

ROOT=Path('/media/jcole75/8T/arc2026-runs/drm_persistent_memory_curriculum_dev6_retry4_20260905')


def main():
    torch.set_num_threads(4)
    subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],cwd=ROOT,check=True)
    plan=json.loads((ROOT/'plan.json').read_text())
    seal=json.loads((ROOT/'GENERATION_COMPLETE').read_text())
    tasks=[t for c in plan['cohorts'] for t in c['task_ids']]
    query_file=Path('/media/jcole75/8T/arc2026-runs/drm_w1280_step1600k_projected_group_best_20260822_v2/g3_s1750_total17500/suite/solutions.json')
    gold=json.loads(query_file.read_text())
    scores={}
    assert len(seal['prediction_hashes'])==7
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
    for c in plan['cohorts']:
        original=torch.load(c['checkpoint'],map_location='cpu',weights_only=False)['model_state_dict']
        original={k.removeprefix('model.'):v for k,v in original.items()}
        weights[c['name']]={}
        for arm in ('reset','memory'):
            trained=torch.load(ROOT/f'{c["name"]}_{arm}.pt',map_location='cpu',weights_only=True)
            assert original.keys()==trained.keys()
            weights[c['name']][arm]={'changed_tensors':sum(not torch.equal(v,trained[k]) for k,v in original.items()),
                                   'total_tensors':len(original)}
        batches=torch.load(ROOT/f'{c["name"]}_training_batches.pt',map_location='cpu',weights_only=True)
        assert len(batches)==3
        support[c['name']]=[]
        for batch in batches:
            mask=batch['support_mask'][0]
            assert mask.any()
            same_input=(batch['support_inputs'][0][mask]==batch['inputs'][0]).all(-1)
            same_target=(batch['support_labels'][0][mask]==batch['labels'][0]).all(-1)
            assert not (same_input & same_target).any(), 'target demo duplicated in context'
            support[c['name']].append(int(mask.sum()))
    journal=subprocess.check_output(['journalctl','--user','-u','arc-drm-memory-curriculum-dev6-retry4-20260905','--no-pager'],text=True)
    losses=[float(line.split()[-1]) for line in journal.splitlines() if ': TRAIN cohort_' in line]
    report={'manifest_verified':True,'scores_verified':True,'weights':weights,'support_counts':support,
            'training_logged_updates':len(losses),'nonzero_logged_losses':sum(v!=0 for v in losses),
            'classification':'INCONCLUSIVE_TRAINING_SIGNAL_NO_WEIGHT_CHANGE' if all(
                a['changed_tensors']==0 for c in weights.values() for a in c.values()) else 'AUDITED',
            'generation':seal,'scores':scores,'promotion':False}
    output=Path('/home/jcole75/arc2026/docs/experiments/drm_persistent_memory_curriculum_20260905_audit.json')
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='scores'},indent=2))


if __name__=='__main__':
    main()
