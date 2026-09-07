"""Bounded support-only training pilot of arXiv:2609.01449 ideas in DRM."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def support_batches(data, task_ids, max_examples):
    import numpy as np
    import torch
    names=json.loads((data/'identifiers.json').read_text())
    ids=np.load(data/'train/all__puzzle_identifiers.npy')
    spans=np.load(data/'train/all__puzzle_indices.npy')
    inputs=np.load(data/'train/all__inputs.npy')
    labels=np.load(data/'train/all__labels.npy')
    batches=[]
    for task in task_ids:
        identifier=names.index(task)
        position=int(np.flatnonzero(ids==identifier)[0])
        start,end=map(int,spans[position:position+2])
        assert end-start>=2, 'leave-one-out requires two demonstrations'
        for target in range(start,end):
            batches.append(_support_batch(inputs,labels,identifier,start,end,target,max_examples))
    return batches


def _support_batch(inputs,labels,identifier,start,end,target,max_examples):
        import numpy as np
        import torch
        peers=[i for i in range(start,end) if i != target][:max_examples]
        context_in=np.zeros((1,max_examples,inputs.shape[1]),dtype=inputs.dtype)
        context_out=np.zeros_like(context_in)
        context_in[0,:len(peers)]=inputs[peers]
        context_out[0,:len(peers)]=labels[peers]
        valid=np.zeros((1,max_examples),dtype=bool)
        valid[0,:len(peers)]=True
        batch={'inputs':torch.from_numpy(inputs[target:target+1].copy()).long(),
               'labels':torch.from_numpy(labels[target:target+1].copy()).long(),
               'puzzle_identifiers':torch.tensor([identifier]),
               'support_inputs':torch.from_numpy(context_in).long(),
               'support_labels':torch.from_numpy(context_out).long(),
               'support_mask':torch.from_numpy(valid)}
        assert batch['support_mask'].any()
        return batch


def check_gpu():
    assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).strip(), 'GPU occupied'
    # Check controllers in addition to NVML, including not-yet-loaded successors.
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            command = path.read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except OSError:
            continue
        if int(path.parent.name) == os.getpid():
            continue
        if any(p in command for p in ('run_local_mdlarc_checkpoint_progression.sh',
                  'run_nvarc_qwen2b_', 'nvarc_qwen_task_aug_embedding', 'ttt_airv.py', 'pretrain.py')):
            raise RuntimeError('GPU owner/controller present: '+command[:250])


def main(args):
    root = args.root
    assert not (root / 'STARTED').exists(), 'new root required for retry'
    lock = open('/tmp/arc3090-memory-curriculum.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check_gpu()
    time.sleep(15)
    check_gpu()
    os.environ.update(DISABLE_COMPILE='1', WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1')
    sys.path.insert(0, str(root / 'runtime'))
    import torch
    from hydra import compose, initialize_config_dir
    from pretrain import create_dataloader, create_model, load_synced_config, _get_base_model
    from evaluators.arc import ARC
    from models.recursive_reasoning.rm import RecurrentState
    from models.losses import stablemax_cross_entropy
    torch.set_num_threads(4)
    job = json.loads((root/'job.json').read_text())
    cohorts = [job['cohort']]
    seed = job['seed']
    assert seed in (20260905,20260906,20260907)
    assert len(cohorts[0]['task_ids']) == 3
    for relative,expected in job['runtime_hashes'].items():
        assert sha(root/'runtime'/relative)==expected, relative
    for absolute,expected in job['data_hashes'].items():
        assert sha(Path(absolute))==expected, absolute
    for start in job['starting_points'].values():
        assert sha(Path(start['checkpoint'])) == start['sha256']
    plan = {'paper': 'https://arxiv.org/abs/2609.01449', 'cohorts': cohorts,
            'selection': 'one fixed group from frozen48 panel', 'job': job,
            'train': {'optimizer_updates': '8 per demonstration; all identity-view demonstrations', 'window': 4, 'episode_steps': 32, 'batch': 1,
                      'lr': 1e-5, 'objective': 'StableMax CE on demonstrations only, PAD ignored, EOS weighted equally',
                      'corruption': 'ordered discrete MASK fraction 0.99 to 0.01, fresh independent draws',
                      'controls': 'reset vs carry scratchpad, identical batches/noise/NFE/LR; full core gradients in both'},
            'eval': {'AIRV': 128, 'batch': 32, 'depths': [16],
                     'query_labels_available': False, 'selected_policy': 'standard16 only'},
            'caveat': 'adaptation of memory curriculum to pretrained categorical DRM, not continuous-diffusion paper reproduction',
            'script_sha256': sha(Path(__file__)), 'runtime_sha256': {
                str(p.relative_to(root/'runtime')): sha(p) for p in (root/'runtime').rglob('*')
                if p.is_file() and p.suffix in ('.py', '.yaml')}}
    write(root/'plan.json', plan)
    write(root/'STARTED', {'time': time.time(), 'wall_bound_seconds': 5400})
    started = time.monotonic()
    combined, costs = {}, []
    for cohort in cohorts:
        data = Path(cohort['original_airv_data'])
        data_manifest=json.loads((data/'submission_dataset_manifest.json').read_text())
        assert not data_manifest['query_labels_available']
        assert data_manifest['num_aug']==128
        assert set(data_manifest['task_ids'])==set(cohort['task_ids'])
        with initialize_config_dir(config_dir=str(root/'runtime/configs'), version_base=None):
            hydra_config = compose(config_name='cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval',
                      overrides=['global_batch_size=32', f'data_paths=[{data}]', f'data_paths_test=[{data}]',
                                 'support_aux_loss=none', 'support_aux_weight=0.0', 'eval_trajectory_mode=off'])
        cfg = load_synced_config(hydra_config, rank=0, world_size=1)
        cfg.checkpoint_path = str(root/cohort['name'])
        loader_kw = dict(rank=0, world_size=1, epochs_per_iter=1)
        _, meta = create_dataloader(cfg, split='train', test_set_mode=False, global_batch_size=16, **loader_kw)
        # Use complete identity-view spans; a random loader batch need not contain peers.
        # Every demonstration is a target; only its peers enter its support context.
        train_batches = support_batches(data, cohort['task_ids'], cfg.support_max_examples)
        torch.save(train_batches, root / f'{cohort["name"]}_training_batches.pt')
        arms=['base_frozen','base_reset','base_memory','ttt_frozen','ttt_reset','ttt_memory']
        rotation=job['order_rotation'] % len(arms)
        arms=arms[rotation:]+arms[:rotation]
        for arm in arms:
            start_name,treatment=arm.split('_')
            cfg.load_checkpoint=job['starting_points'][start_name]['checkpoint']
            torch.manual_seed(seed)
            wrapped, optimizers, _, payload = create_model(cfg, meta, rank=0, world_size=1)
            del optimizers, payload
            model = _get_base_model(wrapped)
            assert not model.config.recurrent_conditioning
            assert model.config.route_loop_num_experts == 0
            maskid = model.config.mask_token_id
            if treatment != 'frozen':
                model.train()
                model.core.curriculum_bptt = True
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.0)
                before = {k:v.detach().cpu().clone() for k,v in model.named_parameters()}
                learning = []
                memory = None
                train_start = time.monotonic()
                for update in range(8*len(train_batches)):
                    phase = update % 8
                    if phase == 0:
                        memory = None
                    batch = {k: v.cuda() for k, v in train_batches[update//8].items()}
                    clean = batch['labels'].clone()
                    clean[clean < 0] = 0
                    optimizer.zero_grad(set_to_none=True)
                    losses = []
                    for inner in range(4):
                        fraction = .99 - .98 * (phase*4+inner)/31
                        torch.manual_seed(seed+update*4+inner)
                        corrupted = clean.masked_fill(torch.rand(clean.shape, device='cuda') < fraction, maskid)
                        prefix = model.core.encode_task(batch)
                        initial = model.core.inference_state(batch, prefix)
                        state = RecurrentState(decode_latent=model.core._embed_labels(corrupted, prefix),
                                   scratchpad_latent=(memory if treatment=='memory' and memory is not None else initial.scratchpad_latent),
                                   outer_timestep=torch.zeros(clean.shape[0], device='cuda'),
                                   mask_fraction=torch.full((clean.shape[0],), fraction, device='cuda'))
                        next_state, logits, _, _ = model.core(state, batch, prefix)
                        memory = next_state.scratchpad_latent
                        if inner == 0:
                            first_memory = memory
                        loss = stablemax_cross_entropy(logits, clean.long(), ignore_index=0)[clean != 0].mean()
                        losses.append(loss)
                    objective = torch.stack(losses).mean()
                    assert torch.isfinite(objective) and float(objective.detach()) > 1e-8
                    memory_grad = torch.autograd.grad(losses[-1], first_memory, retain_graph=True, allow_unused=True)[0]
                    memory_norm = 0.0 if memory_grad is None else float(memory_grad.float().norm())
                    assert (memory_norm > 0) if treatment == 'memory' else (memory_norm == 0)
                    objective.backward()
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    assert 0 < grad_norm < float('inf')
                    optimizer.step()
                    memory = memory.detach()
                    learning.append(dict(update=update+1, loss=float(objective.detach()), gradient_norm=grad_norm, memory_gradient_norm=memory_norm))
                    print('TRAIN', cohort['name'], arm, update+1, float(objective.detach()), flush=True)
                    write(root/'progress.json', {'cohort':cohort['name'], 'arm':arm, 'update':update+1,
                                                'wall_seconds':time.monotonic()-started})
                torch.cuda.synchronize()
                costs.append({'cohort':cohort['name'], 'arm':arm, 'training_seconds':time.monotonic()-train_start})
                target = root / f'{cohort["name"]}_{arm}.pt'
                changes = {k:float((v.detach().cpu().float()-before[k].float()).abs().max()) for k,v in model.named_parameters()}
                assert any(v > 0 for v in changes.values()), 'No weight change; forbid evaluation'
                write(root/f'{cohort["name"]}_{arm}_learning.json', {'updates':learning,'weight_max_abs_deltas':changes})
                torch.save(model.state_dict(), target)
                del optimizer, memory, losses, objective, next_state, logits, state, initial, before, first_memory, memory_grad
            model.eval().requires_grad_(False)
            model.core.curriculum_bptt = False
            policies = [('standard', None)]
            for policy, depth in policies:
                eval_loader, evalmeta = create_dataloader(cfg, split='test', test_set_mode=True, global_batch_size=32, **loader_kw)
                evaluator = ARC(str(data), evalmeta)
                evaluator.begin_eval()
                torch.manual_seed(seed)
                eval_start = time.monotonic()
                calls = 0
                with torch.inference_mode():
                    for _, batch, _ in eval_loader:
                        batch = {k:v.cuda() for k,v in batch.items()}
                        batch['labels'] = torch.zeros_like(batch['inputs'])
                        carry = model.initial_carry(batch)
                        prefix = model.get_drm_eval_puzzle_prefix(carry)
                        steps = model.get_drm_inference_timesteps() if depth is None else [0]*depth
                        for step in steps:
                            carry, out = model(carry, batch)
                            out['preds'] = out['logits'].argmax(dim=-1)
                            calls += 1
                            if depth is None:
                                carry = model.update_drm_eval_carry(carry, out, step, maskid, prefix)
                            else:
                                # Explore only the visible categorical channel. Never perturb memory or conditions.
                                draft = out['preds'].masked_fill(torch.rand(out['preds'].shape,device='cuda')<.5, maskid)
                                recurrent = RecurrentState(model.core._embed_labels(draft, carry.task_prefix),
                                            carry.recurrent_state.scratchpad_latent,
                                            torch.zeros(draft.shape[0],device='cuda'),
                                            (draft==maskid).float().mean(-1))
                                carry.recurrent_state = recurrent
                        evaluator.update_batch(batch, out)
                outdir = root / f'{cohort["name"]}_{arm}_{policy}'
                outdir.mkdir()
                evaluator.result(str(outdir), rank=0, world_size=1)
                prediction = json.loads((outdir/'submission.json').read_text())
                assert set(prediction)==set(cohort['task_ids'])
                combined.setdefault(arm+'_'+policy, {}).update(prediction)
                costs.append({'cohort':cohort['name'],'arm':arm,'policy':policy,'eval_seconds':time.monotonic()-eval_start,'forward_calls':calls})
                print('EVAL_DONE',cohort['name'],arm,policy,flush=True)
            del wrapped, model, carry, out
            torch.cuda.empty_cache()
    for name, prediction in combined.items():
        write(root / f'submission_{name}.json', prediction)
    write(root/'timings.json', costs)
    write(root/'GENERATION_COMPLETE', {'wall_seconds':time.monotonic()-started,
                'prediction_hashes': {n:sha(root/f'submission_{n}.json') for n in combined},
                'peak_allocated_bytes':torch.cuda.max_memory_allocated()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    try:
        main(args)
    except BaseException as exc:
        write(args.root/'FAILED',{'error':repr(exc),'time':time.time()})
        raise
