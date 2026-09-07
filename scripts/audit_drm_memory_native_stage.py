"""CPU-only native TTT validation; deliberately contains no query scoring."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(state):
    result={}
    legacy=False
    for key,value in state.items():
        for prefix in ('_orig_mod.model.','model.','_orig_mod.'):
            if key.startswith(prefix):
                key=key[len(prefix):]
                break
        if key.startswith('inner.'):
            key='core.'+key[len('inner.'):]
            legacy=True
        key=key.replace('L_level.','recurrent_block.').replace('H_init','decode_init').replace('L_init','scratchpad_init').replace('diffusion_scheduler.','masking_scheduler.')
        assert key not in result
        result[key]=value
    if legacy and 'core.embed_tokens_labels.weight' not in result:
        result['core.embed_tokens_labels.weight']=result['core.embed_tokens.weight'].clone()
    return result


def audit(stage):
    import torch
    torch.set_num_threads(4)
    finish=json.loads((stage/'NATIVE_FINISHED').read_text())
    report_path=stage/'adapt/finetune_report.json'
    assert sha(report_path)==finish['report_sha256']
    plan=json.loads((stage/'plan.json').read_text())
    report=json.loads(report_path.read_text())
    a=report['adaptation']
    assert a['optimizer_steps']==a['invocation_optimizer_steps']==a['estimated_target_steps']==1750
    assert a['fresh_stage_initial_step']==0 and a['global_batch_size']==12
    assert a['ema']['enabled'] and a['ema']['rate']==.999
    cfg=a['config']
    assert cfg['lr']==6e-5 and cfg['lr_warmup_steps']==250
    assert cfg['optimizer']=='adam_atan2'
    assert all(cfg[k] for k in ('augment_train','augment_dihedral','augment_color','augment_translate'))
    source=Path(report['source']['checkpoint'])
    assert sha(source)==plan['checkpoint_sha256']
    checkpoint=Path(a['checkpoint'])
    assert checkpoint.is_relative_to(stage/'adapt')
    before=normalize(torch.load(source,map_location='cpu',weights_only=False)['model_state_dict'])
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    after=normalize(payload['model_state_dict'])
    assert before.keys()==after.keys()
    changes={}
    for k,v in before.items():
        assert v.shape==after[k].shape and torch.isfinite(after[k]).all()
        changes[k]=float((v.float()-after[k].float()).abs().max())
    assert any(v>0 for v in changes.values())
    runtime=stage.parent/'runtime'
    for p,h in plan['runtime_hashes'].items():
        assert sha(runtime/p)==h
    for name,views in [('ttt',0),('airv',128)]:
        m=json.loads((stage/name/'submission_dataset_manifest.json').read_text())
        assert m['num_aug']==views and not m['query_labels_available']
        assert set(m['task_ids'])==set(plan['task_ids'])
    return dict(valid=True,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
                changed_tensors=sum(v>0 for v in changes.values()),weight_deltas=changes,
                steps=1750,wall_seconds=finish['wall_seconds'],query_scoring=False,
                timings=report['runtime_seconds'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    assert not args.output.exists(), 'Audit output must be new'
    result=audit(args.stage)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
