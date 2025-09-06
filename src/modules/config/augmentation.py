from __future__ import annotations

from typing import Any, Dict


AUGMENTATION_CONFIG: Dict[str, Any] = {
    'geometric_color': {
        'enabled': True,
        'reversible': True,
        'use_for_ttt': True,
        'use_for_inference': True,
        'weight': 1.0,
        'description': 'Combined geometric + color augmentation',
    },
    'mixup': {
        'enabled': True,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.1,
        'description': 'Mixup augmentation that combines tasks (mod 10)',
    },
    'input_output_swap': {
        'enabled': False,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.2,
        'swap_probability': 0.3,
        'description': 'Input-output swap augmentation',
    },
    'combine': {
        'enabled': False,
        'reversible': True,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 1.0,
        'max_tasks_to_combine': 2,
        'test_board_combination_methods': ['horizontal', 'vertical'],
        'augment_train_pairs': True,
        'description': 'Combine multiple riddles in various ways',
    },
}

