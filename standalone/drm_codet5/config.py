"""Editable settings for the notebook. Item budgets and optimizer steps differ."""
from copy import deepcopy
import os


CONFIG = {
    'visible_challenges': '/kaggle/input/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json',
    'hidden_challenges': '/kaggle/input/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json',
    'visible_task_limit': 8,
    'visible_smoke': True,
    'output_dir': '/kaggle/working/ensemble_run',
    'submission_path': '/kaggle/working/submission.json',
    'max_gpus': 4,
    'minimum_gpus': 4,
    'runtime_seconds': 11 * 3600 + 45 * 60,
    'finalize_seconds': 120,
    'strict_smoke': True,
    'selection': 'agreement_rank',  # Or one_each for an explicit model-priority rule.
    'candidate_limit': 2,
    'priority': ['drm2048', 'drm1280', 'codet5'],
    'weights': {'drm2048': 1.0, 'drm1280': 1.0, 'codet5': 1.0},
    'models': {
        'drm2048': {
            'enabled': True,
            'checkpoint_path': '/kaggle/input/arc2026-drm-w2048-step1800k/step_1800000',
            'checkpoint_sha256': '753e0d70c7f58b687fd7b92da6abdc1802cb952875c90b465ef622a9072b3825',
            'width': 2048, 'group_size': 30, 'steps': 3500,
            'halt_loss_backprop_to_backbone': False,
            'elastic_recurrence_depths': [2, 3, 4, 5, 6],
            'elastic_recurrence_schedule': [4, 2, 4, 3, 4, 5, 4, 6, 4, 4],
            'microbatch': 8, 'grad_accum': 4, 'warmup': 500,
            'augmentation_pool': 300, 'online_augmentation': True,
            'lr': 6e-5, 'min_ratio': 0.1, 'weight_decay': 0.1,
            'ema': 0.999, 'airv_views': 32, 'seed': 20260817,
        },
        'drm1280': {
            'enabled': True,
            'checkpoint_path': '/kaggle/input/arc2026-drm-w1280-step1600k/step_1600000',
            'checkpoint_sha256': 'd4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00',
            'width': 1280, 'group_size': 30, 'steps': 3500,
            'halt_loss_backprop_to_backbone': False,
            'microbatch': 8, 'grad_accum': 4, 'warmup': 500,
            'augmentation_pool': 300, 'online_augmentation': True,
            'lr': 6e-5, 'min_ratio': 0.1, 'weight_decay': 0.1,
            'ema': 0.999, 'airv_views': 128, 'seed': 20260817,
        },
        'codet5': {
            'enabled': True, 'model_path': '/kaggle/input/codet5-large',
            'checkpoint_sha256': '57a2a353e9f2e2262cdcbe8beac190d88db8f2455bcb37fc3da14986d4c6c0e5',
            'group_size': 30, 'ttt_items': 11250, 'inference_items': 3000,
            'inference_batch': 8,
            'microbatch': 1, 'grad_accum': 16, 'epochs': 1,
            'lr': 2e-5, 'weight_decay': 0.03,
            'max_input': 2100, 'max_target': 1000, 'max_generation': 1000,
            'train_tokenizer_dropout': 0.2, 'inference_tokenizer_dropout': 0.1,
            'beams': 2, 'bf16': True, 'seed': 20260817,
        },
    },
}


def resolved_config(config=CONFIG):
    """Smoke budgets never carry over into a competition rerun."""
    result = deepcopy(config)
    hidden = str(os.environ.get('KAGGLE_IS_COMPETITION_RERUN', '')).lower() in ('1', 'true', 'yes')
    if result['visible_smoke'] and not hidden:
        result['runtime_seconds'] = 30 * 60
        for name, settings in result['models'].items():
            if name.startswith('drm'):
                settings.update(steps=8, warmup=0, airv_views=2)
            else:
                settings.update(ttt_items=64, inference_items=32)
    return result
