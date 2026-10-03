# NVARC Qwen-4B hard11 learning-rate confirmation

Status: dispatched

This is a prospective matched stress comparison of four training augmentation
passes at learning rates `2.5e-5` and `5e-5`. All other notebook settings are
fixed: 32 training examples per task, 16 inference augmentations, 8 rescore
augmentations, singleton task groups, and `score_kgmon` selection with `both`
rescoring mode.

The panel is the historical ARC-1.5 hard11 dataset: `task_18`, `task_31`,
`task_32`, `task_35`, `task_37`, `task_38`, `task_41`, `task_53`, `task_54`,
`task_57`, and `task_62`. It is useful as a difficult transfer panel but is not
a clean holdout. Tasks 53, 54, and 57 overlap the preceding dev10 sweep.

The primary comparison is official-equivalent top-2 exact outputs. Secondary
metrics are correct outputs per complete wall-clock hour, top-1 exact, top-1
pixel accuracy, best-of-two diagnostic pixel accuracy, valid-shape rate, and
paired task wins and losses. Missing or wrong-sized grids receive zero pixel
credit. Test labels are unavailable to the inference worker and are opened
host-side only after each arm returns.

Run root:
`/media/jcole75/8T/arc2026-runs/nvarc93k_arc15_hard11_lr_pair_20260919`
