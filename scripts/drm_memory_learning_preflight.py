"""Fail-closed demonstration-only StableMax/memory learning check; no evaluation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

from drm_persistent_memory_curriculum_probe import check_gpu, sha, support_batches, write


def main(root):
    assert not (root / 'STARTED').exists(), 'Never reuse a started root'
    lock = open('/tmp/arc3090-memory-curriculum.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check_gpu()
    time.sleep(15)
    check_gpu()
    os.environ.update(DISABLE_COMPILE='1', WANDB_MODE='disabled')
    sys.path.insert(0, str(root / 'runtime'))
    import torch
    from hydra import compose, initialize_config_dir
    from pretrain import create_dataloader, create_model, load_synced_config, _get_base_model
    from models.losses import stablemax_cross_entropy
    from models.recursive_reasoning.rm import RecurrentState

    torch.set_num_threads(4)
    source = Path('/media/jcole75/8T/arc2026-runs/drm_w1280_g3_s1750_airv128_replay_20260904/plan.json')
    cohort = json.loads(source.read_text())['cohorts'][0]
    data = Path(cohort['original_airv_data'])
    checkpoint = Path(cohort['checkpoint'])
    assert sha(checkpoint) == cohort['checkpoint_sha256']
    assert not json.loads((data/'submission_dataset_manifest.json').read_text())['query_labels_available']
    write(root/'STARTED', {'time': time.time(), 'checkpoint': str(checkpoint),
          'checkpoint_sha256': sha(checkpoint), 'script_sha256': sha(Path(__file__)),
          'purpose': 'learning validation only; no query evaluation or scoring',
          'objective': 'StableMax CE, PAD ignored', 'updates': 2, 'calls_per_update': 4})
    with initialize_config_dir(config_dir=str(root/'runtime/configs'), version_base=None):
        hydra = compose(config_name='cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval',
            overrides=['global_batch_size=16', f'data_paths=[{data}]', f'data_paths_test=[{data}]',
                       'support_aux_loss=none', 'support_aux_weight=0.0', 'eval_trajectory_mode=off'])
    cfg = load_synced_config(hydra, rank=0, world_size=1)
    cfg.load_checkpoint = str(checkpoint)
    cfg.checkpoint_path = str(root/'unused_checkpoints')
    _, meta = create_dataloader(cfg, split='train', test_set_mode=False,
          global_batch_size=16, rank=0, world_size=1, epochs_per_iter=1)
    batches = support_batches(data, cohort['task_ids'], cfg.support_max_examples)
    torch.save(batches, root/'demonstration_batches.pt')
    results = []
    for arm in ('reset', 'memory'):
        torch.manual_seed(20260905)
        wrapped, old_opt, _, payload = create_model(cfg, meta, rank=0, world_size=1)
        del old_opt, payload
        model = _get_base_model(wrapped)
        model.train()
        model.core.curriculum_bptt = True
        before = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.0)
        batch = {k: v.cuda() for k, v in batches[0].items()}
        clean = batch['labels'].clamp_min(0)
        valid = clean != 0
        assert valid.any()
        memory = None
        for update in range(2):
            optimizer.zero_grad(set_to_none=True)
            losses, prior = [], None
            for inner in range(4):
                fraction = .99 - .98 * (update*4+inner)/31
                torch.manual_seed(20260905+update*4+inner)
                corrupt = clean.masked_fill(torch.rand(clean.shape, device='cuda') < fraction, model.config.mask_token_id)
                prefix = model.core.encode_task(batch)
                initial = model.core.inference_state(batch, prefix)
                state = RecurrentState(model.core._embed_labels(corrupt, prefix),
                    memory if arm == 'memory' and memory is not None else initial.scratchpad_latent,
                    torch.zeros(1, device='cuda'), torch.full((1,), fraction, device='cuda'))
                nxt, logits, _, _ = model.core(state, batch, prefix)
                loss = stablemax_cross_entropy(logits, clean, ignore_index=0)[valid].mean()
                losses.append(loss)
                memory = nxt.scratchpad_latent
                if inner == 0:
                    prior = memory
            # Prove later-call intended loss depends on the first call's memory.
            memory_grad = torch.autograd.grad(losses[-1], prior, retain_graph=True,
                                             allow_unused=True)[0]
            memory_norm = 0.0 if memory_grad is None else float(memory_grad.float().norm())
            objective = torch.stack(losses).mean()
            assert torch.isfinite(objective) and float(objective) > 1e-8, 'No usable loss'
            objective.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            assert grad > 0 and grad < float('inf'), 'Invalid parameter gradient'
            assert (memory_norm > 0) if arm == 'memory' else (memory_norm == 0)
            optimizer.step()
            memory = memory.detach()
            row = dict(arm=arm, update=update+1, loss=float(objective.detach()),
                       gradient_norm=grad, carried_memory_gradient_norm=memory_norm)
            results.append(row)
            print(json.dumps(row), flush=True)
        changes = {k: float((v.detach().cpu().float()-before[k].float()).abs().max())
                   for k, v in model.named_parameters()}
        assert any(v > 0 for v in changes.values()), 'No parameter changed'
        write(root/f'{arm}_weight_changes.json', changes)
        del model, wrapped, optimizer, before, memory, losses, objective, logits, nxt, state, initial, prior, memory_grad
        torch.cuda.empty_cache()
    write(root/'PREFLIGHT_PASS.json', {'checks': results, 'query_evaluation_performed': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args.root)
    except BaseException as exc:
        write(args.root/'FAILED', {'error': repr(exc)})
        raise
