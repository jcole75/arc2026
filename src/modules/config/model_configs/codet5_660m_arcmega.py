from __future__ import annotations

import copy

from .codet5_660m import DEFAULT_ACTIVE as BASE_DEFAULT_ACTIVE
from .codet5_660m import MODEL_CONFIG as BASE_MODEL_CONFIG
from .codet5_660m import MODEL_PATH as BASE_MODEL_PATH


MODEL_PATH = BASE_MODEL_PATH
DEFAULT_ACTIVE = BASE_DEFAULT_ACTIVE

MODEL_CONFIG = copy.deepcopy(BASE_MODEL_CONFIG)

training_cfg = MODEL_CONFIG.get("training", {})
if isinstance(training_cfg, dict):
    for key in [
        "encoder_layer_numbers_for_training",
        "decoder_layer_numbers_for_training",
        "use_torch_compile",
        "model_averaging",
        "loss_variant",
        "label_smoothing",
        "focal_gamma",
        "focal_alpha",
        "eos_weight",
        "position_weight_scheme",
        "position_weight_max",
        "power_sampling",
        "add_gradient_noise",
        "gradient_noise_scale",
        "use_swp",
        "swp_scale",
        "swp_step_interval",
        "swp_apply_at_start",
        "refine",
        "early_stopping",
        "rearc_pretraining",
    ]:
        training_cfg.pop(key, None)

inference_cfg = MODEL_CONFIG.get("inference", {})
if isinstance(inference_cfg, dict):
    for key in [
        "use_diverse_beam_search",
        "diverse_num_groups",
        "diverse_penalty",
        "refine",
    ]:
        inference_cfg.pop(key, None)

hf_pretrain_cfg = {
    "enabled": True,
    "dataset_name": "mindware/arc-agi-mega",
    "split": "train",
    "data_root": "data/train",
    "arc_source": "arc_mindsai",  # switch to 'arc_json' to use canonical JSON puzzles
    "non_arc_fraction": 0.25,  # 25% of samples from non-ARC mindsai partition by default
    "streaming": True,
    "shuffle_buffer_size": 4096,
    "arc_mindsai": {
        "data_dir": "data/train/arc_mindsai",
    },
    "non_arc_mindsai": {
        "data_dir": "data/train/non_arc_mindsai",
    },
    "arc_json": {
        "data_dir": "data/train/arc_json",
        "apply_augs": False,
        "variants_per_task": 1,
        "enable_color_shift": True,
        "prompt_format": "legacy",
    },
}

MODEL_CONFIG.setdefault("training", {})
MODEL_CONFIG["training"]["hf_pretraining"] = hf_pretrain_cfg
