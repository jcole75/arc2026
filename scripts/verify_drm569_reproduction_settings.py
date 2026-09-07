"""Read-only settings/provenance checks; never reads query solutions."""
import hashlib
import json
from pathlib import Path

ROOT = Path('/media/jcole75/8T/arc2026-runs/drm569_local_reproduction_20260904')


def verify():
    plan = json.loads((ROOT / 'plan.json').read_text())
    effective = json.loads((ROOT / 'effective_settings.json').read_text())
    report = json.loads((ROOT / 'output/run_report.json').read_text())
    operational = {'DRM_NUM_GPUS', 'DRM_OUTPUT_DIR', 'DRM_SUBMISSION_PATH', 'DRM_SCORE_REPORT_PATH'}
    compared = []
    for key, value in plan['original_user_config'].items():
        if not key.startswith('DRM_') or key in operational:
            continue
        assert effective[key] == value, (key, effective.get(key), value)
        compared.append(key)
    for name, digest in plan['runtime_sha256'].items():
        assert hashlib.sha256((ROOT / 'runtime' / name).read_bytes()).hexdigest() == digest, name
    expected = {'training_seed': 0, 'eval_seed': 20260803,
                'ttt_augmentation_pool_per_parent': 583, 'ttt_task_epochs_per_parent': 1750,
                'ttt_max_steps_per_cohort_cap': 1750, 'airv_augmentations_per_test_item': 8,
                'ttt_ema_rate': 0.999, 'resolved_group_size': 3,
                'competition_rerun': True, 'public_task_limit_applied': 0,
                'solutions_path': None, 'task_count': 30, 'query_count': 50}
    for key, value in expected.items():
        assert report[key] == value, (key, report.get(key), value)
    assert not (ROOT / 'arc-agi_test_solutions.json').exists()
    if not (ROOT / 'GENERATION_COMPLETE').exists():
        assert not (ROOT / 'result.json').exists()
    return {'status': 'PASS_SETTINGS_AND_RUNTIME_ONLY',
            'not_a_completion_or_score_audit': True,
            'matched_notebook_setting_count': len(compared),
            'verified_runtime_files': len(plan['runtime_sha256']),
            'matched_settings': compared,
            'runner_fields': expected,
            'planned_updates': report['planning_estimate']['total_ttt_steps']}


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
