"""Label-blind FRM-inspired discrete DRM recovery probe; separate score phase."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import time


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(rows, mode):
    groups = collections.defaultdict(list)
    for row in rows:
        grid = row['repair'] if mode == 'repair_votes' else row['grid']
        if grid and grid[0]:
            groups[json.dumps(grid)].append(row)
    def key(item):
        _grid, values = item
        votes = len(values)
        quality = sum(v['quality'] for v in values) / votes
        if mode in ('votes', 'repair_votes'):
            return (-votes, -quality)
        return (sum(v[mode] for v in values) / votes, -votes, -quality)
    ordered = [json.loads(g) for g, _ in sorted(groups.items(), key=key)]
    return {'attempt_1': ordered[0] if ordered else [],
            'attempt_2': ordered[1] if len(ordered) > 1 else []}


def generate(root, runtime, replay, cohorts):
    import sys
    sys.path.insert(0, str(runtime))
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from pretrain import create_dataloader, create_model, load_synced_config, _get_base_model
    from evaluators.arc import ARC, _crop
    from dataset.build_arc_dataset import inverse_aug

    source_plan = json.loads((replay / 'plan.json').read_text())
    selected = source_plan['cohorts'][:cohorts]
    challenges = json.loads(Path(source_plan['challenge_path']).read_text())
    plan = {'paper': 'https://arxiv.org/abs/2606.29150', 'mechanism': 'discrete_mask_recovery_not_full_FRM',
            'cohorts': selected, 'selection': 'first cohorts in frozen historical plan; not selected by score',
            'fractions': [.25, .6], 'draws': 2, 'seed': 20260905, 'batch': 16,
            'query_labels_accessed': False, 'training': False, 'development_panel': True,
            'runtime': str(runtime), 'script_sha256': sha(Path(__file__)),
            'runtime_sha256': {str(p.relative_to(runtime)): sha(p) for p in runtime.rglob('*')
                               if p.is_file() and p.suffix in ('.py', '.yaml')},
            'challenge_sha256': sha(Path(source_plan['challenge_path']))}
    dump(root / 'plan.json', plan)
    modes = ['votes', 'ce25', 'ce60', 'masked60', 'repair_votes']
    submissions = {m: {} for m in modes}
    all_rows, timings = [], []
    started = time.monotonic()
    torch.set_num_threads(4)
    with torch.inference_mode():
        for cohort_index, cohort in enumerate(selected):
            checkpoint = Path(cohort['checkpoint'])
            assert sha(checkpoint) == cohort['checkpoint_sha256']
            data = Path(cohort['original_airv_data'])
            assert json.loads((data / 'submission_dataset_manifest.json').read_text())['query_labels_available'] is False
            with initialize_config_dir(config_dir=str(runtime / 'configs'), version_base=None):
                cfg = compose(config_name='cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval',
                              overrides=['global_batch_size=16', f'data_paths=[{data}]', f'data_paths_test=[{data}]',
                                         'eval_trajectory_mode=off', 'support_aux_loss=none', 'support_aux_weight=0.0'])
            config = load_synced_config(cfg, rank=0, world_size=1)
            config.load_checkpoint = str(checkpoint)
            config.checkpoint_path = str(root / cohort['name'])
            loader, metadata = create_dataloader(config, split='test', rank=0, world_size=1,
                                                test_set_mode=True, epochs_per_iter=1, global_batch_size=16)
            _, trainmeta = create_dataloader(config, split='train', rank=0, world_size=1,
                                             test_set_mode=False, epochs_per_iter=1, global_batch_size=16)
            torch.manual_seed(20260817)
            wrapped, optimizers, _, payload = create_model(config, trainmeta, rank=0, world_size=1)
            del optimizers, payload
            model = _get_base_model(wrapped).eval().requires_grad_(False)
            evaluator = ARC(str(data), metadata)
            evaluator.begin_eval()
            names = json.loads((data / 'identifiers.json').read_text())
            steps = model.get_drm_inference_timesteps()
            maskid = model.config.mask_token_id
            rows = []
            torch.manual_seed(20260817)
            for batch_index, (_, raw, _) in enumerate(loader):
                batch = {k: v.cuda() for k, v in raw.items()}
                # Placeholder query labels are never passed to a loss head.
                batch['labels'] = torch.zeros_like(batch['inputs'])
                before = {k: v.clone() for k, v in batch.items()}
                t0 = time.monotonic()
                carry = model.initial_carry(batch)
                prefix = model.get_drm_eval_puzzle_prefix(carry)
                for step in steps:
                    carry, out = model(carry, batch)
                    carry = model.update_drm_eval_carry(carry, out, step, maskid, prefix)
                torch.cuda.synchronize()
                base_seconds = time.monotonic() - t0
                evaluator.update_batch(batch, out)
                draft = out['preds'].clone()
                quality = out['q_halt_logits'].float().sigmoid().cpu().tolist()
                metrics = {}
                # Separate RNG scope prevents verification draws changing the next baseline batch.
                with torch.random.fork_rng(devices=[0]):
                    for fraction in (.25, .6):
                        values, masked_values = [], []
                        for draw in range(2):
                            torch.manual_seed(20260905 + cohort_index*1000 + batch_index*10 + draw)
                            corrupted_mask = torch.rand(draft.shape, device=draft.device) < fraction
                            corrupted = draft.masked_fill(corrupted_mask, maskid)
                            schedule = [max(1, round(int(s)*fraction)) for s in steps]
                            probe = model.initialize_drm_refinement_carry(carry, corrupted,
                                        initial_timestep=schedule[0], mask_token_id=maskid)
                            for step in schedule:
                                probe, recovery = model(probe, batch)
                                probe = model.update_drm_eval_carry(probe, recovery, step, maskid, prefix)
                            ce = torch.nn.functional.cross_entropy(recovery['logits'].float().transpose(1, 2),
                                                                   draft.long(), reduction='none')
                            # Candidate content plus EOS boundary; PAD excluded to avoid background domination.
                            support = (draft >= 1) & (draft <= 11)
                            values.append((ce*support).sum(-1)/support.sum(-1).clamp_min(1))
                            support = support & corrupted_mask
                            masked_values.append((ce*support).sum(-1)/support.sum(-1).clamp_min(1))
                            if fraction == .6 and draw == 0:
                                repaired = recovery['preds'].cpu().numpy()
                        tag = str(round(fraction*100))
                        metrics['ce'+tag] = torch.stack(values).mean(0).cpu().tolist()
                        metrics['masked'+tag] = torch.stack(masked_values).mean(0).cpu().tolist()
                assert all(torch.equal(v, before[k]) for k, v in batch.items()), 'conditioning mutated'
                torch.cuda.synchronize()
                timings.append({'cohort': cohort['name'], 'batch': batch_index,
                                'baseline_seconds': base_seconds, 'total_seconds': time.monotonic()-t0,
                                'forward_calls': len(steps)*5, 'rows': int((batch['puzzle_identifiers'] != 0).sum())})
                for i, ident in enumerate(batch['puzzle_identifiers'].cpu().tolist()):
                    if not ident:
                        continue
                    task, inverse = inverse_aug(names[ident])
                    inp = inverse(_crop(batch['inputs'][i].cpu().numpy())).tolist()
                    indexes = [j for j, q in enumerate(challenges[task]['test']) if q['input'] == inp]
                    assert indexes, 'input inverse transform failed'
                    row = {'task': task, 'queries': indexes, 'view': names[ident],
                           'grid': inverse(_crop(draft[i].cpu().numpy())).tolist(),
                           'repair': inverse(_crop(repaired[i])).tolist(), 'quality': quality[i],
                           **{k: v[i] for k, v in metrics.items()}}
                    rows.append(row)
                dump(root / 'progress.json', {'cohort': cohort['name'], 'batch': batch_index,
                                             'view_rows': len(rows), 'wall_seconds': time.monotonic()-started})
                print('PROGRESS', cohort['name'], batch_index, len(rows), flush=True)
            for task in cohort['task_ids']:
                for mode in modes:
                    submissions[mode][task] = [rank([r for r in rows if r['task']==task and j in r['queries']], mode)
                                              for j in range(len(challenges[task]['test']))]
            # Standard evaluator is an independent check of the custom vote reducer.
            outdir = root / cohort['name']
            outdir.mkdir(exist_ok=True)
            evaluator.result(str(outdir), rank=0, world_size=1, group=None)
            official = json.loads((outdir / 'submission.json').read_text())
            assert all(official[t] == submissions['votes'][t] for t in cohort['task_ids']), 'vote parity failed'
            all_rows.extend(rows)
            del model, wrapped, loader, batch, carry, probe, out, recovery
            torch.cuda.empty_cache()
        for mode, pred in submissions.items():
            dump(root / ('submission_'+mode+'.json'), pred)
        dump(root / 'candidate_rows.json', all_rows)
        dump(root / 'timings.json', timings)
        dump(root / 'GENERATION_COMPLETE', {'wall_seconds': time.monotonic()-started,
              'prediction_hashes': {m: sha(root / ('submission_'+m+'.json')) for m in modes},
              'peak_allocated_bytes': torch.cuda.max_memory_allocated()})


def score(root, solutions):
    assert (root / 'GENERATION_COMPLETE').exists()
    seal = json.loads((root / 'GENERATION_COMPLETE').read_text())
    for mode, digest in seal['prediction_hashes'].items():
        assert sha(root / ('submission_'+mode+'.json')) == digest
    gold = json.loads(solutions.read_text())
    report = {}
    for mode in seal['prediction_hashes']:
        pred = json.loads((root / ('submission_'+mode+'.json')).read_text())
        metrics = {}
        for k in (1, 2):
            hits = {t: [any(row[f'attempt_{a}'] == g for a in range(1, k+1))
                        for row, g in zip(rows, gold[t], strict=True)] for t, rows in pred.items()}
            metrics[f'top{k}'] = {'official': sum(sum(h)/len(h) for h in hits.values()),
                                 'exact_tasks': sum(all(h) for h in hits.values()),
                                 'query_hits': sum(map(sum, hits.values())), 'per_task': hits}
        report[mode] = metrics
    dump(root / 'audit.json', {'scores': report, 'generation': seal, 'promotion': False,
                             'interpretation': 'development probe; no deployment or held-out generalization claim'})
    dump(root / 'COMPLETE', {'time': time.time()})
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['generate', 'score'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--runtime', type=Path)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--cohorts', type=int, default=2)
    parser.add_argument('--solutions', type=Path)
    args = parser.parse_args()
    os.environ['DISABLE_COMPILE'] = '1'
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    if args.phase == 'generate':
        assert not args.solutions
        args.root.mkdir(exist_ok=False)
        generate(args.root, args.runtime, args.replay, args.cohorts)
    else:
        score(args.root, args.solutions)
