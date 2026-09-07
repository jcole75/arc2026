"""Freeze saved g3 weights for inference-only AIRV comparison; uses no GPU."""
import hashlib
import json
from pathlib import Path


SOURCE = Path('/media/jcole75/8T/arc2026-runs/drm_w1280_step1600k_projected_group_best_20260822_v2/g3_s1750_total17500')
DEST = Path('/media/jcole75/8T/arc2026-runs/drm_w1280_g3_s1750_airv128_replay_20260904')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    report = json.loads((SOURCE / 'output/run_report.json').read_text())
    assert (SOURCE / 'COMPLETE').is_file()
    cohorts = []
    for name, row in sorted(report['cohorts'].items()):
        assert row['status'] == 'complete'
        checkpoint = Path(row['adapted_checkpoint'])
        assert checkpoint.is_file() and checkpoint.name == 'step_1750'
        assert row['effective_max_steps'] == 1750
        cohorts.append({'name': name, 'task_ids': row['task_ids'],
                        'checkpoint': str(checkpoint), 'checkpoint_bytes': checkpoint.stat().st_size,
                        'checkpoint_sha256': sha(checkpoint),
                        'original_airv_data': row['dataset_manifest']['airv_data_path']})
    assert len(cohorts) == 10
    ids = [task for cohort in cohorts for task in cohort['task_ids']]
    assert len(ids) == len(set(ids)) == 30
    payload = {'status': 'PREPARED_WAITING_FOR_GPU_RESERVATION_RELEASE',
               'source': str(SOURCE), 'source_run_report_sha256': sha(SOURCE / 'output/run_report.json'),
               'challenge_path': str(SOURCE / 'suite/challenges.json'),
               'challenge_sha256': sha(SOURCE / 'suite/challenges.json'),
               'cohorts': cohorts, 'training_allowed': False,
               'airv_augmentations': 128, 'eval_batch_size': 32, 'seed': 20260817,
               'baseline_airv_augmentations': 8, 'baseline_official_points': 5.5,
               'scoring': 'Only after all prediction cohorts freeze; no solution path passed to generation',
               'comparison': 'Reuse exact saved weights and task grouping; verify AIRV view-prefix compatibility before evaluation',
               'gpu_owner_blocker': 'wait_run_nvarc_qwen2b_noid_horizon_group30_adaptive_extension.sh'}
    DEST.mkdir(exist_ok=True)
    target = DEST / 'plan.json'
    if target.exists():
        assert json.loads(target.read_text()) == payload
    else:
        target.write_text(json.dumps(payload, indent=2) + '\n')
    print(f'Verified {len(cohorts)} saved checkpoints over 30 tasks. Plan: {target}', flush=True)


if __name__ == '__main__':
    main()
