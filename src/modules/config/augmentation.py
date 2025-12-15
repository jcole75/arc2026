from __future__ import annotations

from typing import Any

# AUGMENTATION_CONFIG: dict[str, Any] = {
#     "duplicate": {
#         "enabled": True,
#         "reversible": False,
#         "use_for_ttt": True,
#         "use_for_inference": True,
#         "weight": 1.0,
#         "description": "Duplicate the item",
#     },
#     # "color": {
#     #     "enabled": [True, False],
#     #     "reversible": True,
#     #     "use_for_ttt": True,
#     #     "use_for_inference": True,
#     #     "weight": 1.0,
#     #     "description": "Combined geometric + color augmentation",
#     # },    
# }


AUGMENTATION_CONFIG: dict[str, Any] = {
    "geometric_color": {
        "enabled": True,
        "reversible": True,
        "use_for_ttt": True,
        "use_for_inference": True,
        "weight": 0.6,
        # Optional specialized weights per use-case (fallback to 'weight')
        # 'weight_ttt': 1.0,
        # 'weight_inference': 1.0,
        # Optional: apply another augmentation before this one (e.g., 'color')
        # 'aug_before_with': 'color',
        "description": "Combined geometric + color augmentation",
    },
    "geometric": {
        "enabled": False,
        "reversible": True,
        "use_for_ttt": True,
        "use_for_inference": True,
        "weight": 0.4,
        "description": "Pure geometric transforms without color remapping",
    },
    "color": {
        "enabled": False,
        "reversible": True,
        "use_for_ttt": True,
        "use_for_inference": True,
        "weight": 0.4,
        "description": "Color permutation augmentation only",
    },
    "mixup": {
        "enabled": True,
        "reversible": False,
        "use_for_ttt": True,
        "use_for_inference": False,
        "weight": 0.2,
        # 'weight_ttt': 1.0,
        "aug_before_with": "geometric_color",
        # Overlay mode: 'replace_nonzero' or 'add_mod'
        "overlay_mode": "add_mod",
        # Optional color shift applied to the smaller (foreground) task before overlay
        "color_shift_increment": 1,
        "description": "Mixup augmentation with aligned overlay",
    },
    "cutmix": {
        "enabled": True,
        "reversible": False,
        "use_for_ttt": True,
        "use_for_inference": False,
        "weight": 0.15,
        "aug_before_with": "geometric_color",
        # Fraction of the grid area to cut (min and max bounds)
        "cut_ratio_min": 0.1,
        "cut_ratio_max": 0.6,
        # Optional color shift applied to the cut region before pasting
        "color_shift_increment": 1,
        "description": "CutMix augmentation: cut rectangular region from one task and paste onto another",
    },
    "inset": {
        "enabled": True,
        "reversible": False,
        "use_for_ttt": True,
        "use_for_inference": False,
        "weight": [0.3, 0.2, 0.1],
        "aug_before_with": "geometric_color",
        # Minimum inset size as fraction of base grid dimensions
        "min_inset_fraction": 0.2,
        # Color shift applied to inset region to differentiate from base
        "color_shift_increment": 1,
        "description": "Inset augmentation: non-destructively place task boards into solid color regions",
    },
    "color_gradient": {
        "enabled": False,
        "reversible": True,
        "use_for_ttt": True,
        "use_for_inference": False,
        "weight": 0.05,
        "aug_before_with": "geometric_color",
        # Base increment for gradient (1 = +1 per step, 2 = +2 per step, etc.)
        "base_increment": 1,
        "description": "Apply additive color gradients across rows, columns, or diagonals (reversible)",
    },
    "input_output_swap": {
        "enabled": True,
        "reversible": False,
        "use_for_ttt": True,
        "use_for_inference": False,
        "weight": 0.1,
        # 'weight_ttt': 0.2,
        "aug_before_with": "geometric_color",
        "swap_probability": 0.3,
        "description": "Input-output swap augmentation",
    },
    "combine": {
        "enabled": True,  # Enable/disable via env_mod.COMBINE_AUGMENTATION
        "reversible": True,
        "use_for_ttt": True,
        "use_for_inference": False,
        # 'weight': 0.1,
        "weight_ttt": 0.1,
        "weight_inference": 0.1,
        "aug_before_with": "geometric_color",
        # Allow up to 4 to enable 2x2 grid combinations
        "max_tasks_to_combine": 2,
        "test_board_combination_methods": [
            "horizontal",
            "vertical",
            "color_separator_horizontal",
            "color_separator_vertical",
            # Placeholder; resolved to 'grid_RxC' at runtime (e.g., grid_2x2)
            "grid",
        ],
        # Ensure each subsequent combined board is color-shifted by +1 mod 10
        # relative to the previous board to keep a consistent pattern.
        "enforce_sequential_color_shift": True,
        "color_shift_increment": 1,
        "augment_train_pairs": True,
        "description": "Combine with augmented boards of the same task",
    },
    "mixup_combine": {
        "enabled": True,
        "reversible": True,
        "use_for_ttt": True,
        "use_for_inference": False,
        "weight_ttt": 0.05,
        "weight_inference": 0.05,
        # Optionally apply a pre-augmentation to the base task before mixing
        "aug_before_with": "geometric_color",
        # Select how many distinct tasks to concatenate (>=2)
        "max_tasks_to_combine": 2,
        "test_board_combination_methods": [
            "horizontal",
            "vertical",
            "color_separator_horizontal",
            "color_separator_vertical",
            # Placeholder; resolved to 'grid_RxC' at runtime (e.g., grid_2x2)
            "grid",
        ],
        # Require truly distinct tasks (by test input signature). If not enough
        # distinct tasks exist in the pool, skip generating this variant.
        "require_distinct_tasks": True,
        "allow_duplicates_if_insufficient": False,
        # Maintain reversibility by ensuring each subsequent task is color-shifted.
        "enforce_sequential_color_shift": True,
        "color_shift_increment": 1,
        # Build combined training pairs across selected tasks
        "augment_train_pairs": True,
        "description": "Combine multiple different tasks side-by-side (reversible)",
    },
}


# GRID_AUGMENTATION_CONDITIONS: list[dict[str, Any]] = [
#     {
#         "label": "current_settings_plus_input_output_swap",
#         "description": "Baseline config (geometric_color + mixup + combine + mixup_combine) with swap enabled.",
#         "toggles": {
#             "geometric_color": True,
#             "geometric": False,
#             "color": False,
#             "mixup": True,
#             "combine": True,
#             "mixup_combine": True,
#             "input_output_swap": True,
#         },
#     },
#     {
#         "label": "geometric_color_only",
#         "description": "Only the combined geometric+color augmentation is active.",
#         "toggles": {
#             "geometric_color": True,
#         },
#     },
#     {
#         "label": "geometric_only",
#         "description": "Only pure geometric transforms are active.",
#         "toggles": {
#             "geometric": True,
#         },
#     },
#     {
#         "label": "color_only",
#         "description": "Only pure color remapping is active.",
#         "toggles": {
#             "color": True,
#         },
#     },
#     {
#         "label": "geometric_color_plus_mixup",
#         "description": "Combined geometric+color plus mixup overlay.",
#         "toggles": {
#             "geometric_color": True,
#             "mixup": True,
#         },
#     },
#     {
#         "label": "geometric_color_plus_combine",
#         "description": "Combined geometric+color plus task combination.",
#         "toggles": {
#             "geometric_color": True,
#             "combine": True,
#         },
#     },
#     {
#         "label": "geometric_color_plus_mixup_combine",
#         "description": "Combined geometric+color plus mixup_combine augmentation.",
#         "toggles": {
#             "geometric_color": True,
#             "mixup_combine": True,
#         },
#     },
# ]


# def _apply_grid_condition_lists() -> None:
#     """Convert the boolean toggles above into list-valued implicit grid params."""

#     if not GRID_AUGMENTATION_CONDITIONS:
#         return

#     toggle_targets = (
#         "geometric_color",
#         "geometric",
#         "color",
#         "mixup",
#         "combine",
#         "mixup_combine",
#         "input_output_swap",
#     )
#     cond_names = [cond["label"] for cond in GRID_AUGMENTATION_CONDITIONS]
#     cond_desc = [cond["description"] for cond in GRID_AUGMENTATION_CONDITIONS]

#     grid_condition_cfg = AUGMENTATION_CONFIG.setdefault(
#         "grid_condition",
#         {
#             "enabled": [False] * len(GRID_AUGMENTATION_CONDITIONS),
#             "reversible": False,
#             "use_for_ttt": False,
#             "use_for_inference": False,
#             "weight": 0.0,
#             "description": "Metadata helper for implicit grid sweeps",
#         },
#     )
#     grid_condition_cfg["enabled"] = [False] * len(GRID_AUGMENTATION_CONDITIONS)
#     grid_condition_cfg["condition_name"] = cond_names
#     grid_condition_cfg["condition_description"] = cond_desc

#     for aug_key in toggle_targets:
#         entry = AUGMENTATION_CONFIG.get(aug_key)
#         if not isinstance(entry, dict):
#             continue
#         entry["enabled"] = [
#             bool(cond["toggles"].get(aug_key, False)) for cond in GRID_AUGMENTATION_CONDITIONS
#         ]

#     AUGMENTATION_CONFIG["_grid_zip_groups"] = [
#         [
#             *[f"{aug}.enabled" for aug in toggle_targets],
#             "grid_condition.condition_name",
#             "grid_condition.condition_description",
#             "grid_condition.enabled",
#         ]
#     ]


# _apply_grid_condition_lists()
