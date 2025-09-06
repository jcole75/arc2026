from __future__ import annotations

from typing import Any, Dict


AUGMENTATION_CONFIG: Dict[str, Any] = {
    'geometric_color': {
        'enabled': True,
        'reversible': True,
        'use_for_ttt': True,
        'use_for_inference': True,
        'weight': 0.5,
        # Optional specialized weights per use-case (fallback to 'weight')
        # 'weight_ttt': 1.0,
        # 'weight_inference': 1.0,
        # Optional: apply another augmentation before this one (e.g., 'color')
        # 'aug_before_with': 'color',
        'description': 'Combined geometric + color augmentation',
    },
    'mixup': {
        'enabled': True,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.1,
        # 'weight_ttt': 1.0,
        'aug_before_with': 'geometric_color',
        'description': 'Mixup augmentation that combines tasks (mod 10)',
    },
    'input_output_swap': {
        'enabled': False,
        'reversible': False,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.2,
        # 'weight_ttt': 0.2,
        'aug_before_with': 'geometric_color',
        'swap_probability': 0.3,
        'description': 'Input-output swap augmentation',
    },
    'combine': {
        'enabled': True,
        'reversible': True,
        'use_for_ttt': True,
        'use_for_inference': False,
        'weight': 0.2,
        # 'weight_ttt': 1.0,
        'aug_before_with': 'geometric_color',
        'max_tasks_to_combine': 2,
        'test_board_combination_methods': [
            'horizontal',
            'vertical',
            'color_separator_horizontal',
            'color_separator_vertical'
        ],
        'augment_train_pairs': True,
        'description': 'Combine with augmented boards of the same task',
    },
}
